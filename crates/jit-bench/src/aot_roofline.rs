use crate::dataset::{col_f, col_i};
use arrow::array::{Array, Float64Array, RecordBatch};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub enum Expression {
    Breakeven,
    Depth(usize),
    Spill48,
    Dirty,
}

pub fn project(batch: &RecordBatch, work: Expression) -> Float64Array {
    let a = col_f(batch, 0);
    let b = col_f(batch, 1);
    let c = col_f(batch, 2);
    let d = col_f(batch, 3);
    let a0 = a.values();
    let b0 = b.values();
    let c0 = c.values();
    let d0 = d.values();
    let n = batch.num_rows();
    match work {
        Expression::Breakeven => Float64Array::from_iter_values(
            (0..n).map(|i| (a0[i] * b0[i] + c0[i] - d0[i]) * 0.5 + (a0[i] - c0[i]) * (b0[i] + 1.5)),
        ),
        Expression::Depth(d) => match d {
            1 => depth::<1>(a0, b0, c0),
            2 => depth::<2>(a0, b0, c0),
            4 => depth::<4>(a0, b0, c0),
            8 => depth::<8>(a0, b0, c0),
            16 => depth::<16>(a0, b0, c0),
            32 => depth::<32>(a0, b0, c0),
            _ => unreachable!(),
        },
        Expression::Spill48 => Float64Array::from_iter_values(a0.iter().map(|&a| {
            (0..48)
                .map(|i| a + (i as f64 * 0.125))
                .reduce(|a, b| a + b)
                .unwrap()
        })),
        Expression::Dirty => {
            let x = col_i(batch, 4);
            let y = col_i(batch, 5);
            let z = col_i(batch, 6);
            Float64Array::from_iter((0..n).map(|i| {
                let flags = (
                    x.is_valid(i).then(|| x.value(i) > 0),
                    y.is_valid(i).then(|| y.value(i) < 50),
                );
                let yes = (flags.0 == Some(true) && flags.1 == Some(true)) || z.is_null(i);
                let (a, b) = (
                    a.is_valid(i).then(|| a.value(i))?,
                    b.is_valid(i).then(|| b.value(i))?,
                );
                if yes {
                    let c = c.is_valid(i).then(|| c.value(i))?;
                    let d = d.is_valid(i).then(|| d.value(i))?;
                    (d.to_bits() != 0).then(|| (a * b + c) / d)
                } else {
                    Some((a - b) * 0.25)
                }
            }))
        }
    }
}

fn depth<const D: usize>(a: &[f64], b: &[f64], c: &[f64]) -> Float64Array {
    Float64Array::from_iter_values((0..a.len()).map(|i| {
        let mut x = a[i];
        for j in 0..D {
            x = if j % 2 == 0 { x * b[i] } else { x + c[i] };
        }
        x
    }))
}

#[derive(Clone, Copy)]
pub enum Aggregate {
    Selectivity(f64),
    Q6,
    Q1,
    HighCard,
    MemBw,
    Llc,
}

#[derive(Default, Clone, Copy)]
pub struct State {
    pub sum: [f64; 5],
    pub count: [u64; 5],
}

impl State {
    fn add(&mut self, i: usize, v: f64) {
        self.sum[i] += v;
        self.count[i] += 1;
    }

    pub fn merge(&mut self, other: &Self) {
        for i in 0..self.sum.len() {
            self.sum[i] += other.sum[i];
            self.count[i] += other.count[i];
        }
    }
}

pub type Groups = HashMap<[i64; 2], State>;

pub fn aggregate(batches: &[RecordBatch], work: Aggregate) -> Groups {
    let mut groups = Groups::new();
    let mut compact = [State::default(); 16];
    let mut global = State::default();
    for batch in batches {
        let len = batch.num_rows();
        match work {
            Aggregate::Selectivity(threshold) => {
                let (a, b, c, p1, p2) = (
                    col_f(batch, 0).values(),
                    col_f(batch, 1).values(),
                    col_f(batch, 2).values(),
                    col_f(batch, 3).values(),
                    col_f(batch, 4).values(),
                );
                for i in 0..len {
                    if p1[i] > threshold && p2[i] < 0.8 {
                        global.add(0, a[i] * b[i] + c[i]);
                    }
                }
            }
            Aggregate::Q6 => {
                let (date, disc, qty, price) = (
                    col_i(batch, 0).values(),
                    col_f(batch, 1).values(),
                    col_f(batch, 2).values(),
                    col_f(batch, 3).values(),
                );
                for i in 0..len {
                    if (8766..9131).contains(&date[i])
                        && (0.05..=0.07).contains(&disc[i])
                        && qty[i] < 24.0
                    {
                        global.add(0, price[i] * disc[i]);
                    }
                }
            }
            Aggregate::Q1 => {
                let (date, disc, qty, price, tax, flag, status) = (
                    col_i(batch, 0).values(),
                    col_f(batch, 1).values(),
                    col_f(batch, 2).values(),
                    col_f(batch, 3).values(),
                    col_f(batch, 4).values(),
                    col_i(batch, 5).values(),
                    col_i(batch, 6).values(),
                );
                for i in 0..len {
                    if date[i] <= 10471 {
                        let group = &mut compact[(flag[i] * 4 + status[i]) as usize];
                        let net = price[i] * (1.0 - disc[i]);
                        group.add(0, qty[i]);
                        group.add(1, price[i]);
                        group.add(2, net);
                        group.add(3, net * (1.0 + tax[i]));
                        group.count[4] += 1;
                    }
                }
            }
            Aggregate::HighCard => {
                let (disc, qty, price, key) = (
                    col_f(batch, 1).values(),
                    col_f(batch, 2).values(),
                    col_f(batch, 3).values(),
                    col_i(batch, 7).values(),
                );
                for i in 0..len {
                    if qty[i] < 40.0 {
                        let group = groups.entry([key[i], 0]).or_default();
                        group.add(0, price[i] * (1.0 - disc[i]));
                        group.count[1] += 1;
                    }
                }
            }
            Aggregate::MemBw => {
                global.sum[0] += col_f(batch, 0).values().iter().sum::<f64>();
                global.count[0] += len as u64;
            }
            Aggregate::Llc => {
                let (key, a, b) = (
                    col_i(batch, 0).values(),
                    col_f(batch, 1).values(),
                    col_f(batch, 2).values(),
                );
                for i in 0..len {
                    groups.entry([key[i], 0]).or_default().add(0, a[i] * b[i]);
                }
            }
        }
    }
    match work {
        Aggregate::Selectivity(_) | Aggregate::Q6 | Aggregate::MemBw => {
            groups.insert([0, 0], global);
        }
        Aggregate::Q1 => {
            for (i, state) in compact.into_iter().enumerate() {
                if state.count[4] != 0 {
                    groups.insert([(i / 4) as i64, (i % 4) as i64], state);
                }
            }
        }
        _ => {}
    }
    groups
}
