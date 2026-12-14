//! Connected subgraph / connected complement enumeration (Moerkotte & Neumann).
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Graph {
    neighbors: Vec<u64>,
    factors: Vec<[f64; 32]>,
    pub rows: Vec<f64>,
    pub sip: bool,
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Entry {
    pub build: u64,
    pub probe: u64,
    pub cost: f64,
    pub rows: f64,
    pub pass: f64,
}
pub enum Memo {
    Dense(Vec<Entry>),
    Sparse(HashMap<u64, Entry>),
}
impl Memo {
    fn slot(&mut self, s: u64) -> &mut Entry {
        match self {
            Self::Dense(d) => &mut d[s as usize],
            Self::Sparse(d) => d.entry(s).or_default(),
        }
    }
    pub fn get(&self, s: u64) -> Option<Entry> {
        match self {
            Self::Dense(d) => d
                .get(s as usize)
                .copied()
                .filter(|e| e.build != 0 || s.is_power_of_two()),
            Self::Sparse(d) => d.get(&s).copied(),
        }
    }
}
fn bits(mut s: u64) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if s == 0 {
            return None;
        }
        let i = s.trailing_zeros() as usize;
        s &= s - 1;
        Some(i)
    })
}
// Ascending subset order ensures proper subsets precede their supersets.
fn subsets(n: u64) -> impl Iterator<Item = u64> {
    let mut v = 0u64;
    std::iter::from_fn(move || {
        v = v.wrapping_sub(n) & n;
        (v != 0).then_some(v)
    })
}

impl Graph {
    pub fn new(rows: Vec<f64>, sip: bool) -> Self {
        assert!((1..=32).contains(&rows.len()));
        Self {
            neighbors: vec![0; rows.len()],
            factors: vec![[1.; 32]; rows.len()],
            rows,
            sip,
        }
    }
    pub fn edge(&mut self, i: usize, j: usize, selectivity: f64) {
        assert_ne!(i, j);
        self.neighbors[i] |= 1 << j;
        self.neighbors[j] |= 1 << i;
        self.factors[i][j] *= selectivity;
        self.factors[j][i] *= selectivity;
    }
    fn neighbors(&self, s: u64) -> u64 {
        bits(s).fold(0, |m, i| m | self.neighbors[i]) & !s
    }
    pub fn enumerate(&self, mut emit: impl FnMut(u64, u64)) {
        for i in (0..self.rows.len()).rev() {
            let s = 1 << i;
            self.emit_csg(s, &mut emit);
            self.enumerate_csg_rec(s, 2 * s - 1, &mut emit);
        }
    }
    fn enumerate_csg_rec(&self, s: u64, x: u64, emit: &mut impl FnMut(u64, u64)) {
        let n = self.neighbors(s) & !x;
        for a in subsets(n) {
            self.emit_csg(s | a, emit);
        }
        for a in subsets(n) {
            self.enumerate_csg_rec(s | a, x | n, emit);
        }
    }
    fn emit_csg(&self, s: u64, emit: &mut impl FnMut(u64, u64)) {
        // The minimum vertex of the union belongs to S. For the complement
        // choose its smallest neighbor of S as the unique seed.
        let x = s | s.isolate_lowest_one().wrapping_sub(1);
        let mut n = self.neighbors(s) & !x;
        while n != 0 {
            let b = 1u64 << (63 - n.leading_zeros());
            n ^= b;
            emit(s, b);
            self.enumerate_cmp_rec(s, b, x | n | b, emit);
        }
    }
    fn enumerate_cmp_rec(&self, s: u64, b: u64, x: u64, emit: &mut impl FnMut(u64, u64)) {
        let n = self.neighbors(b) & !x;
        for a in subsets(n) {
            emit(s, b | a);
        }
        for a in subsets(n) {
            self.enumerate_cmp_rec(s, b | a, x | n, emit);
        }
    }
    pub fn combine(&self, a: u64, b: u64, left: Entry, right: Entry) -> Entry {
        let mut rows = left.rows * right.rows;
        for i in bits(a) {
            for j in bits(self.neighbors[i] & b) {
                rows *= self.factors[i][j];
            }
        }
        let oriented = |build, probe, l: Entry, r: Entry| {
            let pass = if self.sip && l.rows < r.rows && rows < r.rows * 0.8 {
                0.01 + 0.99 * rows / r.rows
            } else {
                1.
            };
            Entry {
                build,
                probe,
                rows,
                pass,
                cost: l.cost + r.cost + 1.5 * l.rows + pass * r.rows + rows,
            }
        };
        let x = oriented(a, b, left, right);
        let y = oriented(b, a, right, left);
        if x.cost <= y.cost { x } else { y }
    }
    // Both sides are already optimal. Cost the two physical orientations
    // of this unordered pair exactly once and relax the union's memo slot.
    fn emit_csg_cmp(&self, memo: &mut Memo, a: u64, b: u64) {
        let entry = self.combine(a, b, memo.get(a).unwrap(), memo.get(b).unwrap());
        let slot = memo.slot(a | b);
        if slot.build == 0 || entry.cost < slot.cost {
            *slot = entry;
        }
    }
    pub fn solve(&self) -> Memo {
        let n = self.rows.len();
        let mut memo = if n <= 16 {
            Memo::Dense(vec![Entry::default(); 1 << n])
        } else {
            Memo::Sparse(HashMap::new())
        };
        for (i, &rows) in self.rows.iter().enumerate() {
            memo.slot(1 << i).rows = rows;
        }
        self.enumerate(|a, b| self.emit_csg_cmp(&mut memo, a, b));
        memo
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use std::{collections::HashSet, time::Instant};

    fn verify(g: &Graph) {
        let n = 1 << g.rows.len();
        let mut best = vec![None; n as usize];
        let mut pairs = HashSet::new();
        for s in 1u64..n {
            if s.is_power_of_two() {
                best[s as usize] = Some(Entry {
                    rows: g.rows[s.trailing_zeros() as usize],
                    ..Default::default()
                });
                continue;
            }
            for a in 1..s {
                if a & s != a || a & s.isolate_lowest_one() == 0 {
                    continue;
                }
                let b = s ^ a;
                if g.neighbors(a) & b == 0 {
                    continue;
                }
                if let (Some(l), Some(r)) = (best[a as usize], best[b as usize]) {
                    pairs.insert((a, b));
                    let e = g.combine(a, b, l, r);
                    let slot = &mut best[s as usize];
                    if slot.is_none_or(|prev| e.cost < prev.cost) {
                        *slot = Some(e);
                    }
                }
            }
        }
        g.enumerate(|a, b| assert!(pairs.remove(&(a, b)), "duplicate or invalid pair {a} {b}"));
        assert!(pairs.is_empty());
        let actual = g.solve();
        for s in 1..n {
            match (best[s as usize], actual.get(s)) {
                (None, None) => (),
                (Some(x), Some(y)) => assert!((x.cost - y.cost).abs() <= 1e-9 * x.cost.max(1.)),
                _ => panic!("missing connected set {s}"),
            }
        }
    }
    proptest! {
        #[test]
        fn exhaustive(n in 3usize..=8,seed in any::<u64>(),rows in prop::collection::vec(1u32..10000,8),sip in any::<bool>()){
            let mut g=Graph::new(rows[..n].iter().map(|&r|r as f64).collect(),sip);
            for i in 1..n{
                for j in 0..i{
                    if j==seed as usize%i || seed&(1<<(8*i+j))!=0{
                        g.edge(i,j,1./g.rows[i].max(g.rows[j]));
                    }
                }
            }
            verify(&g);
        }
    }
    #[test]
    fn sparse_chain_32() {
        let mut graph = Graph::new(vec![100.; 32], false);
        for i in 1..32 {
            graph.edge(i - 1, i, 0.01);
        }
        let memo = graph.solve();
        assert_eq!(memo.get(u32::MAX as u64).unwrap().rows, 100.);
        assert!(memo.get(0b101).is_none());
    }
    #[test]
    fn star_chain_snowflake() {
        for n in 5..=10 {
            for shape in 0..3 {
                let mut g = Graph::new((1..=n).map(|i| 100. * i as f64).collect(), true);
                for i in 1..n {
                    g.edge(
                        i,
                        match shape {
                            0 => 0,
                            1 => i - 1,
                            _ => (i - 1) / 2,
                        },
                        0.001,
                    );
                }
                verify(&g);
                // Test the latency target in optimized builds, excluding the oracle.
                if !cfg!(debug_assertions) {
                    let best = (0..10)
                        .map(|_| {
                            let start = Instant::now();
                            std::hint::black_box(g.solve());
                            start.elapsed()
                        })
                        .min()
                        .unwrap();
                    assert!(best.as_micros() < 200, "{n} {shape}: {best:?}");
                }
            }
        }
    }
}
