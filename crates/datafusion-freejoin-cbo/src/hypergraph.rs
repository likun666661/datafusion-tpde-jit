//! Track physical column lineage through join projections, including empty
//! projections below COUNT(*). Each equality class is one join variable.
use crate::Plan;
use arrow::datatypes::DataType;
use datafusion::{
    common::{JoinType, NullEquality},
    physical_expr::{PhysicalExpr, expressions::Column},
    physical_plan::{
        ExecutionPlanProperties, coalesce_partitions::CoalescePartitionsExec,
        execution_plan::Boundedness, joins::HashJoinExec, projection::ProjectionExec,
        repartition::RepartitionExec,
    },
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Field(pub usize, pub usize);
pub fn column(e: &Arc<dyn PhysicalExpr>) -> Option<usize> {
    Some(e.downcast_ref::<Column>()?.index())
}
#[derive(Default, Debug)]
pub struct Hypergraph {
    pub inputs: Vec<Plan>,
    pub edges: Vec<(Field, Field)>,
    pub output: Vec<Field>,
    pub variables: Vec<Vec<Field>>,
}

impl Hypergraph {
    pub fn extract(plan: &Plan) -> Option<Self> {
        let mut g = Self::default();
        g.output = g.visit(plan)?;
        if !(2..=32).contains(&g.inputs.len()) {
            return None;
        }
        for &(x, y) in &g.edges {
            let mut class = vec![x, y];
            g.variables.retain(|v| {
                if v.contains(&x) || v.contains(&y) {
                    class.extend(v);
                    false
                } else {
                    true
                }
            });
            class.sort_unstable();
            class.dedup();
            // Repeated variables within a relation need an additional row predicate.
            if class.windows(2).any(|w| w[0].0 == w[1].0) {
                return None;
            }
            g.variables.push(class);
        }
        Some(g)
    }
    fn visit(&mut self, node: &Plan) -> Option<Vec<Field>> {
        if node.fetch().is_some() || node.boundedness() != Boundedness::Bounded {
            return None;
        }
        if node.is::<CoalescePartitionsExec>() || node.is::<RepartitionExec>() {
            return self.visit(node.children()[0]);
        }
        if let Some(p) = node.downcast_ref::<ProjectionExec>() {
            let src = self.visit(p.input())?;
            return p
                .expr()
                .iter()
                .map(|e| Some(src[column(&e.expr)?]))
                .collect();
        }
        if let Some(j) = node.downcast_ref::<HashJoinExec>() {
            if *j.join_type() != JoinType::Inner
                || j.filter().is_some()
                || j.null_equality() != NullEquality::NullEqualsNothing
                || j.on().is_empty()
            {
                return None;
            }
            let mut l = self.visit(j.left())?;
            let r = self.visit(j.right())?;
            for (a, b) in j.on() {
                let (x, y) = (l[column(a)?], r[column(b)?]);
                for Field(t, i) in [x, y] {
                    if self.inputs[t].schema().field(i).data_type() != &DataType::Int64 {
                        return None;
                    }
                }
                self.edges.push((x, y));
            }
            l.extend(r);
            return Some(match &j.projection {
                Some(ix) => ix.iter().map(|&i| l[i]).collect(),
                None => l,
            });
        }
        let t = self.inputs.len();
        self.inputs.push(node.clone());
        Some(
            (0..node.schema().fields().len())
                .map(|i| Field(t, i))
                .collect(),
        )
    }
    pub fn cyclic(&self) -> bool {
        let mut relations = vec![Vec::new(); self.inputs.len()];
        for (v, class) in self.variables.iter().enumerate() {
            for &Field(t, _) in class {
                relations[t].push(v);
            }
        }
        cyclic(relations)
    }
}

/// GYO reduction. A shared key on three relations is a star, even though
/// the pairwise relation adjacency graph would contain a triangle.
pub fn cyclic(mut relations: Vec<Vec<usize>>) -> bool {
    loop {
        let Some(i) = relations.iter().enumerate().position(|(i, r)| {
            let shared: Vec<_> = r
                .iter()
                .filter(|v| {
                    relations
                        .iter()
                        .enumerate()
                        .any(|(j, s)| i != j && s.contains(v))
                })
                .collect();
            shared.is_empty()
                || relations
                    .iter()
                    .enumerate()
                    .any(|(j, s)| i != j && shared.iter().all(|v| s.contains(v)))
        }) else {
            return !relations.is_empty();
        };
        relations.swap_remove(i);
    }
}
