//! Column-oriented lazy trie. Keys and payloads never move. A directory
//! permutes only row ids, with an individual OnceLock per large child.
use std::sync::OnceLock;

#[derive(Debug)]
struct Bucket {
    key: i64,
    start: usize,
    end: usize,
    child: Option<Box<OnceLock<Directory>>>,
}
#[derive(Debug)]
pub struct Directory {
    slots: Vec<u32>,
    runs: Vec<Bucket>,
    ids: Vec<u32>,
}
fn hash(k: i64) -> usize {
    let x = (k as u64).wrapping_mul(0x9e3779b97f4a7c15);
    (x ^ (x >> 32)) as usize
}
impl Directory {
    fn slot(&self, k: i64) -> usize {
        let mask = self.slots.len() - 1;
        let mut i = hash(k) & mask;
        loop {
            let s = self.slots[i];
            if s == 0 || self.runs[s as usize - 1].key == k {
                return i;
            }
            i = (i + 1) & mask;
        }
    }
    fn lookup(&self, k: i64) -> Option<usize> {
        if self.slots.is_empty() {
            self.runs.binary_search_by_key(&k, |r| r.key).ok()
        } else {
            self.slots[self.slot(k)].checked_sub(1).map(|i| i as usize)
        }
    }
    fn lazy(ids: &[u32], keys: &[i64], last: bool) -> Self {
        let mut d = Self {
            slots: vec![0; (2 * ids.len()).next_power_of_two()],
            runs: Vec::new(),
            ids: vec![0; ids.len()],
        };
        for &row in ids {
            let key = keys[row as usize];
            let i = d.slot(key);
            if d.slots[i] == 0 {
                d.runs.push(Bucket {
                    key,
                    start: 0,
                    end: 0,
                    child: None,
                });
                d.slots[i] = d.runs.len() as u32;
            }
            d.runs[d.slots[i] as usize - 1].end += 1;
        }
        let mut start = 0;
        for run in &mut d.runs {
            if !last && run.end > 16 {
                run.child = Some(Box::default());
            }
            run.start = start;
            start += run.end;
            run.end = run.start;
        }
        for &row in ids {
            let key = keys[row as usize];
            let i = d.lookup(key).unwrap();
            let run = &mut d.runs[i];
            d.ids[run.end] = row;
            run.end += 1;
        }
        d
    }
    fn sorted(ids: Vec<u32>, cols: &[Vec<i64>]) -> Self {
        let mut runs = Vec::new();
        let mut start = 0;
        while start < ids.len() {
            let key = cols[0][ids[start] as usize];
            let mut end = start + 1;
            while end < ids.len() && cols[0][ids[end] as usize] == key {
                end += 1;
            }
            let child = (cols.len() > 1).then(|| {
                Box::new(OnceLock::from(Self::sorted(
                    ids[start..end].to_vec(),
                    &cols[1..],
                )))
            });
            runs.push(Bucket {
                key,
                start,
                end,
                child,
            });
            start = end;
        }
        Self {
            slots: vec![],
            runs,
            ids,
        }
    }
}

#[derive(Debug)]
pub struct Colt {
    columns: Vec<Vec<i64>>,
    root: Directory,
}
pub struct EagerSortedTrie(pub Colt);
impl EagerSortedTrie {
    pub fn new(columns: Vec<Vec<i64>>, mut rows: Vec<u32>) -> Self {
        rows.sort_unstable_by(|&a, &b| {
            columns
                .iter()
                .map(|c| c[a as usize])
                .cmp(columns.iter().map(|c| c[b as usize]))
        });
        let root = Directory::sorted(rows, &columns);
        Self(Colt { columns, root })
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Cursor<'a> {
    Indexed(&'a Directory),
    Linear(&'a [u32], u16),
    Leaf(&'a [u32]),
}
impl<'a> Cursor<'a> {
    pub fn cardinality(self) -> usize {
        match self {
            Self::Indexed(d) => d.runs.len(),
            Self::Linear(_, m) => m.count_ones() as usize,
            Self::Leaf(ids) => ids.len(),
        }
    }
    pub fn rows(self) -> impl Iterator<Item = u32> {
        let (ids, mask) = match self {
            Self::Leaf(ids) => (ids, None),
            Self::Linear(ids, m) => (ids, Some(m)),
            _ => unreachable!("expected bound tuple"),
        };
        ids.iter()
            .enumerate()
            .filter_map(move |(i, &id)| mask.is_none_or(|m| m & (1 << i) != 0).then_some(id))
    }
}
impl Colt {
    pub fn new(columns: Vec<Vec<i64>>, rows: Vec<u32>) -> Self {
        let root = Directory::lazy(&rows, &columns[0], columns.len() == 1);
        Self { columns, root }
    }
    pub fn root(&self) -> Cursor<'_> {
        Cursor::Indexed(&self.root)
    }
    pub fn key(&self, cursor: Cursor<'_>, level: usize, i: usize) -> Option<i64> {
        match cursor {
            Cursor::Indexed(d) => Some(d.runs[i].key),
            Cursor::Linear(ids, original) => {
                let mut mask = original;
                for _ in 0..i {
                    mask &= mask - 1;
                }
                let row = mask.trailing_zeros() as usize;
                let key = self.columns[level][ids[row] as usize];
                (0..row)
                    .all(|j| {
                        original & (1 << j) == 0 || self.columns[level][ids[j] as usize] != key
                    })
                    .then_some(key)
            }
            Cursor::Leaf(_) => unreachable!(),
        }
    }
    pub fn probe<'a>(&'a self, cursor: Cursor<'a>, level: usize, key: i64) -> Option<Cursor<'a>> {
        let last = level + 1 == self.columns.len();
        match cursor {
            Cursor::Indexed(d) => {
                let run = &d.runs[d.lookup(key)?];
                let ids = &d.ids[run.start..run.end];
                if last {
                    return Some(Cursor::Leaf(ids));
                }
                Some(if let Some(lock) = &run.child {
                    Cursor::Indexed(lock.get_or_init(|| {
                        Directory::lazy(
                            ids,
                            &self.columns[level + 1],
                            level + 2 == self.columns.len(),
                        )
                    }))
                } else {
                    Cursor::Linear(ids, ((1u32 << ids.len()) - 1) as u16)
                })
            }
            Cursor::Linear(ids, mask) => {
                let mut next = 0u16;
                for (i, &id) in ids.iter().enumerate() {
                    if (mask & (1 << i)) != 0 && self.columns[level][id as usize] == key {
                        next |= 1 << i;
                    }
                }
                (next != 0).then_some(Cursor::Linear(ids, next))
            }
            Cursor::Leaf(_) => unreachable!(),
        }
    }
}

impl Cursor<'_> {
    pub fn for_each_row(self, mut f: impl FnMut(usize)) {
        match self {
            Self::Linear(ids, mut mask) => {
                while mask != 0 {
                    f(ids[mask.trailing_zeros() as usize] as usize);
                    mask &= mask - 1;
                }
            }
            Self::Leaf(ids) => {
                for &id in ids {
                    f(id as usize);
                }
            }
            Self::Indexed(_) => unreachable!(),
        }
    }
}

#[test]
fn lazy_slice_and_small_scan() {
    let cols = vec![
        (0..50).map(|i| i / 20).collect(),
        (0..50).map(|i| i % 3).collect(),
    ];
    let t = Colt::new(cols, (0..50).collect());
    let built = || {
        t.root
            .runs
            .iter()
            .filter(|r| r.child.as_ref().is_some_and(|c| c.get().is_some()))
            .count()
    };
    assert_eq!(built(), 0);
    let s = t.probe(t.root(), 0, 2).unwrap();
    assert!(matches!(s, Cursor::Linear(..)));
    assert_eq!(t.probe(s, 1, 1).unwrap().cardinality(), 4);
    assert_eq!(built(), 0);
    for _ in 0..2 {
        let s = t.probe(t.root(), 0, 0).unwrap();
        assert_eq!(s.cardinality(), 3);
        assert_eq!(built(), 1);
    }
}
