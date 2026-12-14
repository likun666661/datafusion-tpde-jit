use crate::{
    Plan,
    colt::{Colt, Cursor, EagerSortedTrie},
    hypergraph::Field,
    sip::BlockedBloomFilter,
};
use arrow::{
    array::{
        Array, ArrayRef, Float64Array, Int64Array, RecordBatch, RecordBatchOptions, UInt32Array,
    },
    compute::{concat_batches, take},
    datatypes::SchemaRef,
};
use datafusion::{
    common::{Result, exec_err, tree_node::TreeNodeRecursion},
    execution::{SendableRecordBatchStream, TaskContext},
    physical_expr::{EquivalenceProperties, PhysicalExpr},
    physical_plan::{
        DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning, PlanProperties, collect,
        execution_plan::{Boundedness, EmissionType},
        stream::RecordBatchReceiverStreamBuilder,
    },
};
use futures::future::try_join_all;
use std::{
    fmt,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    thread,
};
use tokio::sync::mpsc::Sender;

#[derive(Debug, Clone, Copy)]
pub(crate) enum Aggregate {
    Count,
    Sum(Field, Option<Field>, bool),
}
#[derive(Debug, Default, Clone, Copy)]
struct Total {
    count: i64,
    int: Option<i64>,
    float: Option<f64>,
}
impl Total {
    fn add(&mut self, other: Self) {
        self.count += other.count;
        if let Some(i) = other.int {
            let val = self.int.get_or_insert(0);
            *val = val.wrapping_add(i);
        }
        if let Some(x) = other.float {
            *self.float.get_or_insert(0.) += x;
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Output {
    Fused(Vec<Aggregate>),
    Rows(Vec<Field>),
}

#[derive(Debug, Clone)]
pub struct FreeJoinExec {
    inputs: Vec<Plan>,
    variables: Vec<Vec<Field>>,
    output: Output,
    props: Arc<PlanProperties>,
    threads: usize,
    eager: bool,
    sip: bool,
}

impl FreeJoinExec {
    pub(crate) fn new(
        inputs: Vec<Plan>,
        variables: Vec<Vec<Field>>,
        output: Output,
        schema: SchemaRef,
        threads: usize,
        eager: bool,
        sip: bool,
    ) -> Self {
        let props = Arc::new(PlanProperties::new(
            EquivalenceProperties::new(schema),
            Partitioning::UnknownPartitioning(1),
            EmissionType::Final,
            Boundedness::Bounded,
        ));
        Self {
            inputs,
            variables,
            output,
            props,
            threads,
            eager,
            sip,
        }
    }

    fn run(mut self, batches: Vec<RecordBatch>, tx: Sender<Result<RecordBatch>>) -> Result<()> {
        // Bind high-degree variables early. Prefer constraints adjacent to
        // an already bound variable, breaking ties by the smallest input.
        let mut keys = vec![Vec::new(); batches.len()];
        let mut levels = Vec::new();
        while !self.variables.is_empty() {
            let (i, _) = self
                .variables
                .iter()
                .enumerate()
                .max_by_key(|(_, v)| {
                    (
                        v.iter().filter(|f| !keys[f.0].is_empty()).count(),
                        v.len(),
                        // A key that appears in different positions (e.g.
                        // both source and destination) intersects domains
                        // earlier than one repeated in the same position.
                        v.iter().any(|f| f.1 != v[0].1),
                        std::cmp::Reverse(v.iter().map(|f| batches[f.0].num_rows()).min()),
                    )
                })
                .unwrap();
            let mut level = Vec::new();
            for Field(t, i) in self.variables.remove(i) {
                level.push((t, keys[t].len()));
                keys[t].push(i);
            }
            levels.push(level);
        }
        if batches.iter().any(|b| b.num_rows() > u32::MAX as usize) {
            return exec_err!("COLT row id exceeds 32 bits");
        }
        let col = |t: usize, i: usize| {
            batches[t]
                .column(i)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
        };
        // Unary dimensions have a single hash directory. Filter core edges
        // before building their tries, then check the exact directory at bind.
        let mut filters: Vec<Vec<(usize, Arc<BlockedBloomFilter>)>> = vec![vec![]; keys.len()];
        if self.sip && levels.len() > 1 {
            for level in &levels {
                for &(d, _) in level.iter().filter(|(t, _)| keys[*t].len() == 1) {
                    let values = col(d, keys[d][0]);
                    let mut bloom = BlockedBloomFilter::new(values.len());
                    for k in values.iter().flatten() {
                        bloom.insert(k);
                    }
                    let shared = Arc::new(bloom);
                    for &(t, l) in level {
                        if keys[t].len() > 1 {
                            filters[t].push((keys[t][l], shared.clone()));
                        }
                    }
                }
            }
        }
        let build = |t: usize| {
            let cols: Vec<_> = keys[t].iter().map(|&i| col(t, i)).collect();
            let rows = (0..batches[t].num_rows())
                .filter(|&r| {
                    cols.iter().all(|c| c.is_valid(r))
                        && filters[t]
                            .iter()
                            .all(|(i, b)| b.contains(col(t, *i).value(r)))
                })
                .map(|i| i as u32)
                .collect();
            let columns = cols.iter().map(|c| c.values().to_vec()).collect();
            if self.eager {
                EagerSortedTrie::new(columns, rows).0
            } else {
                Colt::new(columns, rows)
            }
        };
        let mut tries = Vec::new();
        for chunk in (0..keys.len()).step_by(self.threads) {
            let end = (chunk + self.threads).min(keys.len());
            thread::scope(|scope| {
                let handles: Vec<_> = (chunk + 1..end)
                    .map(|i| scope.spawn(move || build(i)))
                    .collect();
                tries.push(build(chunk));
                tries.extend(handles.into_iter().map(|h| h.join().unwrap()));
            });
        }
        let aggs = match &self.output {
            Output::Fused(a) => a.as_slice(),
            Output::Rows(_) => &[],
        };
        let engine = Engine {
            levels,
            tries,
            batches,
            aggs,
        };
        let next = AtomicUsize::new(0);
        let worker = || -> Result<Vec<Total>> {
            let mut totals = vec![Total::default(); aggs.len()];
            let mut output = match &self.output {
                Output::Fused(_) => None,
                Output::Rows(fields) => {
                    Some(RowSink::new(fields, &engine.batches, self.schema(), &tx))
                }
            };
            let cursors: Vec<_> = engine.tries.iter().map(Colt::root).collect();
            let (_, n) = engine.driver(0, &cursors);
            loop {
                let start = next.fetch_add(64, Ordering::Relaxed);
                if start >= n || tx.is_closed() {
                    break;
                }
                engine.intersect(0, &cursors, start..(start + 64).min(n), &mut |bound| {
                    if let Some(sink) = &mut output {
                        sink.emit(bound, 0)
                    } else {
                        engine.aggregate(bound, &mut totals);
                        Ok(())
                    }
                })?;
            }
            if let Some(mut sink) = output {
                sink.flush()?;
            }
            Ok(totals)
        };
        let totals = thread::scope(|scope| {
            let tasks: Vec<_> = (1..self.threads).map(|_| scope.spawn(worker)).collect();
            let mut result = worker()?;
            for task in tasks {
                for (total, part) in result.iter_mut().zip(task.join().unwrap()?) {
                    total.add(part);
                }
            }
            Ok::<_, datafusion::error::DataFusionError>(result)
        })?;
        if matches!(self.output, Output::Rows(_)) {
            return Ok(());
        }
        let cols = aggs
            .iter()
            .zip(totals)
            .map(|(agg, t)| -> ArrayRef {
                match agg {
                    Aggregate::Count => Arc::new(Int64Array::from(vec![t.count])),
                    Aggregate::Sum(_, _, true) => Arc::new(Float64Array::from(vec![t.float])),
                    Aggregate::Sum(_, _, false) => Arc::new(Int64Array::from(vec![t.int])),
                }
            })
            .collect();
        let batch = RecordBatch::try_new(self.schema(), cols)?;
        let _ = tx.blocking_send(Ok(batch));
        Ok(())
    }
}

/// Materialize only final result rows in bounded chunks for unfused SQL.
struct RowSink<'a> {
    fields: &'a [Field],
    batches: &'a [RecordBatch],
    schema: SchemaRef,
    tx: &'a Sender<Result<RecordBatch>>,
    current: Vec<u32>,
    ids: Vec<Vec<u32>>,
}
impl<'a> RowSink<'a> {
    fn new(
        fields: &'a [Field],
        batches: &'a [RecordBatch],
        schema: SchemaRef,
        tx: &'a Sender<Result<RecordBatch>>,
    ) -> Self {
        Self {
            fields,
            batches,
            schema,
            tx,
            current: vec![0; batches.len()],
            ids: vec![vec![]; batches.len()],
        }
    }
    fn emit(&mut self, cursors: &[Cursor], depth: usize) -> Result<()> {
        if depth == cursors.len() {
            for (col, &id) in self.ids.iter_mut().zip(&self.current) {
                col.push(id);
            }
            if self.ids[0].len() == 4096 {
                self.flush()?;
            }
        } else {
            for id in cursors[depth].rows() {
                self.current[depth] = id;
                self.emit(cursors, depth + 1)?;
            }
        }
        Ok(())
    }
    fn flush(&mut self) -> Result<()> {
        let n = self.ids[0].len();
        if n == 0 {
            return Ok(());
        }
        let indices: Vec<_> = self
            .ids
            .iter_mut()
            .map(|v| UInt32Array::from(std::mem::take(v)))
            .collect();
        let cols = self
            .fields
            .iter()
            .map(|&Field(t, i)| take(self.batches[t].column(i), &indices[t], None))
            .collect::<std::result::Result<_, _>>()?;
        let batch = RecordBatch::try_new_with_options(
            self.schema.clone(),
            cols,
            &RecordBatchOptions::new().with_row_count(Some(n)),
        )?;
        if self.tx.blocking_send(Ok(batch)).is_err() {
            return exec_err!("FreeJoin stream cancelled");
        }
        Ok(())
    }
}

struct Engine<'a> {
    levels: Vec<Vec<(usize, usize)>>,
    tries: Vec<Colt>,
    batches: Vec<RecordBatch>,
    aggs: &'a [Aggregate],
}
impl Engine<'_> {
    fn driver(&self, depth: usize, cursors: &[Cursor]) -> ((usize, usize), usize) {
        self.levels[depth]
            .iter()
            .map(|&p| (p, cursors[p.0].cardinality()))
            .min_by_key(|p| p.1)
            .unwrap()
    }
    fn intersect<'a>(
        &'a self,
        depth: usize,
        cursors: &[Cursor<'a>],
        range: std::ops::Range<usize>,
        emit: &mut impl FnMut(&[Cursor]) -> Result<()>,
    ) -> Result<()> {
        let ((t, l), _) = self.driver(depth, cursors);
        // One stack frame per variable, no tuple vectors or pairwise joins.
        let mut child = [Cursor::Leaf(&[]); 32];
        let child = &mut child[..cursors.len()];
        child.copy_from_slice(cursors);
        'key: for i in range {
            let Some(k) = self.tries[t].key(cursors[t], l, i) else {
                continue;
            };
            for &(r, j) in &self.levels[depth] {
                let Some(slice) = self.tries[r].probe(cursors[r], j, k) else {
                    continue 'key;
                };
                child[r] = slice;
            }
            if depth + 1 == self.levels.len() {
                emit(child)?;
            } else {
                let (_, n) = self.driver(depth + 1, child);
                self.intersect(depth + 1, child, 0..n, emit)?;
            }
        }
        Ok(())
    }
    fn aggregate(&self, cursors: &[Cursor], totals: &mut [Total]) {
        let count = cursors
            .iter()
            .map(|c| c.cardinality() as i64)
            .product::<i64>();
        for (agg, total) in self.aggs.iter().zip(totals) {
            let &Aggregate::Sum(a, b, float) = agg else {
                total.count += count;
                continue;
            };
            let col = |f: Field| self.batches[f.0].column(f.1);
            let mut copies = count / cursors[a.0].cardinality() as i64;
            if let Some(b) = b
                && a.0 != b.0
            {
                copies /= cursors[b.0].cardinality() as i64;
            }
            cursors[a.0].for_each_row(|i| {
                let mut add = |j| {
                    if col(a).is_null(i) || b.is_some_and(|b| col(b).is_null(j)) {
                        return;
                    }
                    if float {
                        let get = |f, r| {
                            col(f)
                                .as_any()
                                .downcast_ref::<Float64Array>()
                                .unwrap()
                                .value(r)
                        };
                        *total.float.get_or_insert(0.) +=
                            get(a, i) * b.map_or(1., |b| get(b, j)) * copies as f64;
                    } else {
                        let get = |f, r| {
                            col(f)
                                .as_any()
                                .downcast_ref::<Int64Array>()
                                .unwrap()
                                .value(r)
                        };
                        let val = get(a, i)
                            .wrapping_mul(b.map_or(1, |b| get(b, j)))
                            .wrapping_mul(copies);
                        let x = total.int.get_or_insert(0);
                        *x = x.wrapping_add(val);
                    }
                };
                if let Some(b) = b
                    && a.0 != b.0
                {
                    cursors[b.0].for_each_row(add);
                } else {
                    add(i);
                }
            });
        }
    }
}
impl DisplayAs for FreeJoinExec {
    fn fmt_as(&self, _: DisplayFormatType, f: &mut fmt::Formatter) -> fmt::Result {
        write!(
            f,
            "FreeJoinExec: {}, variables={}, threads={}, sip={}, output={:?}",
            if self.eager {
                "EagerSortedTrie"
            } else {
                "COLT"
            },
            self.variables.len(),
            self.threads,
            self.sip,
            self.output
        )
    }
}
impl ExecutionPlan for FreeJoinExec {
    fn name(&self) -> &'static str {
        "FreeJoinExec"
    }
    fn properties(&self) -> &Arc<PlanProperties> {
        &self.props
    }
    fn children(&self) -> Vec<&Plan> {
        self.inputs.iter().collect()
    }
    fn apply_expressions(
        &self,
        _: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        Ok(TreeNodeRecursion::Continue)
    }
    fn with_new_children(self: Arc<Self>, inputs: Vec<Plan>) -> Result<Plan> {
        Ok(Arc::new(Self {
            inputs,
            ..(*self).clone()
        }))
    }
    fn execute(&self, p: usize, ctx: Arc<TaskContext>) -> Result<SendableRecordBatchStream> {
        if p != 0 {
            return exec_err!("FreeJoinExec emits one partition");
        }
        let exec = self.clone();
        let mut stream = RecordBatchReceiverStreamBuilder::new(self.schema(), 2);
        let tx = stream.tx();
        stream.spawn(async move {
            let batches = try_join_all(exec.inputs.iter().map(|input| {
                let ctx = ctx.clone();
                async move {
                    let data = collect(input.clone(), ctx).await?;
                    Ok::<_, datafusion::error::DataFusionError>(concat_batches(
                        &input.schema(),
                        &data,
                    )?)
                }
            }))
            .await?;
            tokio::task::spawn_blocking(move || exec.run(batches, tx))
                .await
                .map_err(|e| datafusion::error::DataFusionError::External(Box::new(e)))?
        });
        Ok(stream.build())
    }
}
