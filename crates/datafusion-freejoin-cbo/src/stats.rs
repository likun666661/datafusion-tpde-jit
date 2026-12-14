use arrow::array::{Array, Int64Array, RecordBatch};
use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct ColumnStats {
    pub ndv: usize,
    pub min: Option<i64>,
    pub max: Option<i64>,
    pub null_fraction: f64,
    /// (value, frequency), decreasing by frequency.
    pub mcv: Vec<(i64, usize)>,
}

#[derive(Debug, Clone)]
pub struct TableStats {
    pub rows: usize,
    pub columns: Vec<ColumnStats>,
}

impl TableStats {
    pub fn analyze(batch: &RecordBatch, k: usize) -> Self {
        let columns = batch
            .columns()
            .iter()
            .map(|a| {
                let mut counts = HashMap::new();
                if let Some(values) = a.as_any().downcast_ref::<Int64Array>() {
                    for v in values.iter().flatten() {
                        *counts.entry(v).or_insert(0usize) += 1;
                    }
                }
                let min = counts.keys().min().copied();
                let max = counts.keys().max().copied();
                let ndv = counts.len();
                let mut mcv: Vec<_> = counts.into_iter().collect();
                let order = |(x, n): &(i64, usize)| (std::cmp::Reverse(*n), *x);
                if mcv.len() > k {
                    mcv.select_nth_unstable_by_key(k, order);
                    mcv.truncate(k);
                }
                mcv.sort_unstable_by_key(order);
                ColumnStats {
                    ndv,
                    min,
                    max,
                    mcv,
                    null_fraction: a.null_count() as f64 / a.len().max(1) as f64,
                }
            })
            .collect();
        Self {
            rows: batch.num_rows(),
            columns,
        }
    }

    /// Fraction of the Cartesian product expected to satisfy equality.
    /// Account for common heavy hitters exactly, then assume uniform residuals.
    pub fn selectivity(&self, i: usize, other: &Self, j: usize) -> f64 {
        let (a, b) = (&self.columns[i], &other.columns[j]);
        if a.max.zip(b.min).is_some_and(|(hi, lo)| hi < lo)
            || b.max.zip(a.min).is_some_and(|(hi, lo)| hi < lo)
            || self.rows == 0
            || other.rows == 0
        {
            return 0.;
        }
        let (mut x, mut y) = (1. - a.null_fraction, 1. - b.null_fraction);
        let mut ndv = a.ndv.max(b.ndv);
        let mut hits = 0.;
        for &(key, n) in &a.mcv {
            if let Some(&(_, m)) = b.mcv.iter().find(|p| p.0 == key) {
                let (p, q) = (n as f64 / self.rows as f64, m as f64 / other.rows as f64);
                hits += p * q;
                x -= p;
                y -= q;
                ndv = ndv.saturating_sub(1);
            }
        }
        hits + x.max(0.) * y.max(0.) / ndv.max(1) as f64
    }
}

#[test]
fn skew_and_nulls() {
    let col = std::sync::Arc::new(Int64Array::from(vec![None, Some(-2), Some(1), Some(1)]))
        as arrow::array::ArrayRef;
    let b = RecordBatch::try_from_iter(vec![("k", col)]).unwrap();
    let s = TableStats::analyze(&b, 1);
    let k = &s.columns[0];
    assert_eq!(
        (k.min, k.max, k.ndv, k.null_fraction),
        (Some(-2), Some(1), 2, 0.25)
    );
    assert_eq!(k.mcv, vec![(1, 2)]);
    assert_eq!(s.selectivity(0, &s, 0), 5. / 16.);
}
