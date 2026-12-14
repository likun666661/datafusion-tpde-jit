//! Cache-line blocked Bloom SIP for CollectLeft hash joins.
use crate::Plan;
use arrow::{
    array::{Array, BooleanArray, Int64Array, RecordBatch},
    compute::filter_record_batch,
};
use datafusion::{
    common::{
        Result,
        tree_node::{Transformed, TransformedResult, TreeNode, TreeNodeRecursion},
    },
    execution::{SendableRecordBatchStream, TaskContext},
    physical_expr::PhysicalExpr,
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, PlanProperties,
        stream::RecordBatchStreamAdapter,
    },
};
use futures::{TryStreamExt, stream};
use std::{
    collections::HashMap,
    fmt,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

#[derive(Clone, Default, Debug)]
#[repr(align(64))]
struct Line([u64; 8]);

#[derive(Debug)]
pub struct BlockedBloomFilter(Vec<Line>);
impl BlockedBloomFilter {
    pub fn new(keys: usize) -> Self {
        Self(vec![Line::default(); (keys * 10).div_ceil(512).max(1)])
    }
    #[inline]
    fn hash(&self, key: i64) -> (usize, u64) {
        let mut x = (key as u64).wrapping_mul(0x9E3779B97F4A7C15);
        let block = ((x >> 32) * self.0.len() as u64) >> 32;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^= x >> 31;
        (block as usize, x)
    }
    #[inline]
    pub fn insert(&mut self, key: i64) {
        let (i, mut x) = self.hash(key);
        for _ in 0..7 {
            self.0[i].0[(x as usize >> 6) & 7] |= 1 << (x & 63);
            x = x.rotate_right(9);
        }
    }
    #[inline]
    pub fn contains(&self, key: i64) -> bool {
        let (i, mut x) = self.hash(key);
        for _ in 0..7 {
            if self.0[i].0[(x as usize >> 6) & 7] & (1 << (x & 63)) == 0 {
                return false;
            }
            x = x.rotate_right(9);
        }
        true
    }
    pub fn filter_batch(&self, keys: &[i64], out: &mut Vec<bool>) {
        out.clear();
        out.extend(keys.iter().map(|&v| self.contains(v)));
    }
    pub fn filter_record_batch(&self, batch: &RecordBatch, key: usize) -> Result<RecordBatch> {
        let col = batch
            .column(key)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        let mask = BooleanArray::from_iter(col.iter().map(|k| k.map(|x| self.contains(x))));
        Ok(filter_record_batch(batch, &mask)?)
    }
}

#[derive(Debug, Default)]
pub(crate) struct Shared {
    bloom: Arc<OnceLock<BlockedBloomFilter>>,
    seen: AtomicUsize,
    kept: AtomicUsize,
}
#[derive(Clone, Debug)]
enum Role {
    Pipeline,
    Build(usize, Arc<Shared>),
    Probe(Vec<(usize, Arc<Shared>)>),
}
#[derive(Debug, Clone)]
pub struct SipFilterExec {
    input: Plan,
    role: Role,
}
impl SipFilterExec {
    fn wrap(input: Plan, role: Role) -> Plan {
        Arc::new(Self { input, role })
    }
    pub(crate) fn build(input: Plan, key: usize, shared: Arc<Shared>) -> Plan {
        Self::wrap(input, Role::Build(key, shared))
    }
    pub(crate) fn probe(input: Plan, filters: Vec<(usize, Arc<Shared>)>) -> Plan {
        Self::wrap(input, Role::Probe(filters))
    }
    pub(crate) fn pipeline(input: Plan) -> Plan {
        Self::wrap(input, Role::Pipeline)
    }
    pub fn counters(&self) -> Option<(usize, usize)> {
        if let Role::Probe(filters) = &self.role {
            let state = &filters[0].1;
            Some((
                state.seen.load(Ordering::Relaxed),
                state.kept.load(Ordering::Relaxed),
            ))
        } else {
            None
        }
    }
}
impl DisplayAs for SipFilterExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}", self.name())?;
        if let Role::Build(i, _) = self.role {
            write!(f, ": key@{i}")?;
        }
        if let Role::Probe(filters) = &self.role {
            for (i, _) in filters {
                write!(f, " key@{i}")?;
            }
        }
        Ok(())
    }
}
impl ExecutionPlan for SipFilterExec {
    fn name(&self) -> &'static str {
        match self.role {
            Role::Build(..) => "SipBuildExec",
            Role::Probe(..) => "SipFilterExec",
            Role::Pipeline => "SipPipelineExec",
        }
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        self.input.properties()
    }
    fn children(&self) -> Vec<&Plan> {
        vec![&self.input]
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(self: Arc<Self>, mut children: Vec<Plan>) -> Result<Plan> {
        Ok(Self::wrap(children.remove(0), self.role.clone()))
    }
    fn reset_state(self: Arc<Self>) -> Result<Plan> {
        if !matches!(self.role, Role::Pipeline) {
            return Ok(self);
        }
        // reset_plan_states visits siblings independently. Reconnect each pair
        // with its own fresh OnceLock, leaving the prior plan untouched.
        let mut fresh = HashMap::new();
        let input = self
            .input
            .clone()
            .transform_up(|node| {
                let Some(s) = node.downcast_ref::<Self>() else {
                    return Ok(Transformed::no(node));
                };
                let mut role = s.role.clone();
                let mut reset = |state: &mut Arc<Shared>| {
                    *state = fresh
                        .entry(Arc::as_ptr(state))
                        .or_insert_with(|| Arc::new(Shared::default()))
                        .clone();
                };
                match &mut role {
                    Role::Build(_, state) => reset(state),
                    Role::Probe(filters) => {
                        for (_, state) in filters {
                            reset(state);
                        }
                    }
                    Role::Pipeline => (),
                }
                Ok(Transformed::yes(Self::wrap(s.input.clone(), role)))
            })
            .data()?;
        Ok(Self::pipeline(input))
    }
    fn execute(
        &self,
        partition: usize,
        ctx: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        let input = self.input.execute(partition, ctx)?;
        match self.role.clone() {
            Role::Pipeline => Ok(input),
            Role::Build(i, state) => {
                // CollectLeft has exactly one coalesced build partition. Publish
                // before yielding any batches to the hash table.
                let batches = stream::once(async move {
                    let batches: Vec<RecordBatch> = input.try_collect().await?;
                    let mut bloom =
                        BlockedBloomFilter::new(batches.iter().map(RecordBatch::num_rows).sum());
                    for batch in &batches {
                        let keys = batch
                            .column(i)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .unwrap();
                        for key in keys.iter().flatten() {
                            bloom.insert(key);
                        }
                    }
                    let _ = state.bloom.set(bloom);
                    Ok::<_, datafusion::error::DataFusionError>(stream::iter(
                        batches.into_iter().map(Ok),
                    ))
                })
                .try_flatten();
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    self.schema(),
                    batches,
                )))
            }
            Role::Probe(filters) => {
                let batches = input.and_then(move |batch| {
                    let state = &filters[0].1;
                    state.seen.fetch_add(batch.num_rows(), Ordering::Relaxed);
                    // Resolve once per batch, short-circuit in selectivity order,
                    // and gather surviving fact rows only once. Speculative reads
                    // may safely skip any filter that has not yet been published.
                    let ready: Vec<_> = filters
                        .iter()
                        .filter_map(|(i, s)| {
                            Some((
                                batch.column(*i).as_any().downcast_ref::<Int64Array>()?,
                                s.bloom.get()?,
                            ))
                        })
                        .collect();
                    let mask = BooleanArray::new(
                        arrow::buffer::BooleanBuffer::collect_bool(batch.num_rows(), |r| {
                            ready.iter().all(|(keys, bloom)| {
                                keys.is_valid(r) && bloom.contains(keys.value(r))
                            })
                        }),
                        None,
                    );
                    let out = filter_record_batch(&batch, &mask).map_err(Into::into);
                    if let Ok(b) = &out {
                        state.kept.fetch_add(b.num_rows(), Ordering::Relaxed);
                    }
                    futures::future::ready(out)
                });
                Ok(Box::pin(RecordBatchStreamAdapter::new(
                    self.schema(),
                    batches,
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    proptest! {
        #[test]
        fn no_false_negatives(keys in prop::collection::vec(any::<i64>(),0..1024)){
            let mut f=BlockedBloomFilter::new(keys.len());
            for &key in &keys{f.insert(key);}
            let mut mask=vec![false];
            f.filter_batch(&keys,&mut mask);
            prop_assert_eq!(mask,vec![true;keys.len()]);
        }
    }
    #[test]
    fn false_positive_rate() {
        assert_eq!(std::mem::size_of::<Line>(), 64);
        let mut f = BlockedBloomFilter::new(200_000);
        for i in 0..200_000 {
            f.insert(i);
        }
        let fp = (200_000..1_200_000).filter(|&k| f.contains(k)).count();
        assert!(fp < 10000, "{fp} per million");
    }
}
