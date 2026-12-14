use arrow::{
    array::{ArrayRef, BooleanArray, Float64Array, Int64Array, RecordBatch},
    compute::filter_record_batch,
};
use datafusion_freejoin_cbo::stats::TableStats;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};
pub type Tables = BTreeMap<&'static str, RecordBatch>;
pub type Stats = HashMap<Vec<String>, TableStats>;
pub const FILES: [&str; 4] = [
    "suite_j1_cyclic.csv",
    "suite_j2_cbo_sip.csv",
    "suite_j3_hybrid.csv",
    "suite_j4_adversarial.csv",
];
pub fn queries(suite: usize) -> Vec<(&'static str, &'static str)> {
    match suite {
        1 => vec![
            (
                "Triangle",
                "SELECT COUNT(*) FROM e1 JOIN e2 ON e1.dst=e2.src JOIN e3 ON e2.dst=e3.src AND e3.dst=e1.src",
            ),
            (
                "4-Cycle",
                "SELECT COUNT(*) FROM e1 JOIN e2 ON e1.dst=e2.src JOIN e3 ON e2.dst=e3.src JOIN e4 ON e3.dst=e4.src AND e4.dst=e1.src",
            ),
            // The oriented graph contains only src < dst, so a < b < c < d.
            (
                "4-Clique",
                "SELECT COUNT(*) FROM oriented ab JOIN oriented bc ON ab.dst=bc.src JOIN oriented ac ON ac.src=ab.src AND ac.dst=bc.dst JOIN oriented cd ON cd.src=bc.dst JOIN oriented bd ON bd.src=ab.dst AND bd.dst=cd.dst JOIN oriented ad ON ad.src=ab.src AND ad.dst=cd.dst",
            ),
            (
                "Bowtie",
                "SELECT COUNT(*) FROM e1 ab JOIN e2 bc ON ab.dst=bc.src JOIN e3 ca ON bc.dst=ca.src AND ca.dst=ab.src JOIN e4 bd ON bd.src=ab.dst JOIN e5 da ON da.src=bd.dst AND da.dst=ab.src",
            ),
        ],
        2 => vec![(
            "Star-Snowflake",
            "SELECT SUM(f.extendedprice * (1.0 - f.discount)) FROM lineitem_fact f JOIN customer c ON c.custkey=f.custkey JOIN supplier s ON s.suppkey=f.suppkey JOIN nation n ON n.nationkey=f.nationkey JOIN region r ON r.regionkey=n.regionkey WHERE r.code=1 AND s.tier=1 AND c.mktsegment=1",
        )],
        3 => vec![(
            "Hybrid",
            "SELECT SUM(v_src.weight * v_dst.score), COUNT(*) FROM e1 JOIN e2 ON e1.dst=e2.src JOIN e3 ON e3.src=e1.src AND e3.dst=e2.dst JOIN v_src ON v_src.id=e1.src JOIN v_dst ON v_dst.id=e2.dst WHERE v_src.tier=1 AND v_dst.region<=2",
        )],
        4 => vec![(
            "Two-Table",
            "SELECT SUM(probe.val * build.rate) FROM probe JOIN build ON probe.id=build.id",
        )],
        _ => unreachable!(),
    }
}
fn ints(n: usize, f: impl Fn(usize) -> usize) -> ArrayRef {
    Arc::new(Int64Array::from_iter_values((0..n).map(|i| f(i) as i64)))
}
fn hash(mut i: usize) -> usize {
    i = (i ^ (i >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    i = (i ^ (i >> 27)).wrapping_mul(0x94d049bb133111eb);
    i ^ (i >> 31)
}
fn batch(cols: Vec<(&str, ArrayRef)>) -> RecordBatch {
    RecordBatch::try_from_iter(cols).unwrap()
}

fn graph(small: bool) -> (RecordBatch, usize) {
    // Feed-forward hubs create many two-hop paths, but cannot form longer
    // paths through another hub. Separate small dense communities control
    // the number of genuine cycles. Both parts use the same vertex space.
    let (side, hubs, peak, communities) = if small {
        (240, 8, 220, 12)
    } else {
        (7000, 32, 3000, 320)
    };
    let mut edges = vec![];
    for i in 0..hubs {
        let degree = (peak as f64 / ((i + 1) as f64).powf(0.65)) as usize;
        let center = side + i;
        for j in 0..degree {
            edges.push(((j * 37 + hash(i) % side) % side, center));
            edges.push((center, side + hubs + (j * 41 + hash(i + 17) % side) % side));
        }
    }
    for i in 0..side {
        for j in 0..9 {
            edges.push((i, side + hubs + (hash(i) % side + j * 19) % side));
        }
    }
    let base = 2 * side + hubs;
    for i in 0..communities {
        for a in 0..6 {
            for b in 0..6 {
                if a != b {
                    edges.push((base + i * 6 + a, base + i * 6 + b));
                }
            }
        }
    }
    for i in 1..edges.len() {
        edges.swap(i, hash(i) % (i + 1));
    }
    (
        batch(vec![
            ("src", ints(edges.len(), |i| edges[i].0)),
            ("dst", ints(edges.len(), |i| edges[i].1)),
        ]),
        base + 6 * communities,
    )
}
pub fn tables(suite: usize, small: bool) -> (Tables, Stats) {
    let mut data = Tables::new();
    let mut stats = Stats::new();
    match suite {
        1 | 3 => {
            let (edges, n) = graph(small);
            for name in ["e1", "e2", "e3"] {
                data.insert(name, edges.clone());
            }
            if suite == 1 {
                for name in ["e4", "e5"] {
                    data.insert(name, edges.clone());
                }
                let col = |i| {
                    edges
                        .column(i)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                };
                let mask = BooleanArray::from_iter(
                    (0..edges.num_rows()).map(|i| Some(col(0).value(i) < col(1).value(i))),
                );
                data.insert("oriented", filter_record_batch(&edges, &mask).unwrap());
            } else {
                data.insert(
                    "v_src",
                    batch(vec![
                        ("id", ints(n, |i| i)),
                        ("tier", ints(n, |i| hash(i) % 4)),
                        ("weight", ints(n, |i| i % 17 + 1)),
                    ]),
                );
                data.insert(
                    "v_dst",
                    batch(vec![
                        ("id", ints(n, |i| i)),
                        ("region", ints(n, |i| hash(i + 31) % 8)),
                        ("score", ints(n, |i| i % 13 + 1)),
                    ]),
                );
            }
        }
        2 => {
            let (n, c, s) = if small {
                (40_000, 2000, 400)
            } else {
                (2_000_000, 100_000, 20_000)
            };
            let floats = |f: fn(usize) -> f64| {
                Arc::new(Float64Array::from_iter_values((0..n).map(f))) as ArrayRef
            };
            // Binary fractions keep every subtotal exactly representable across reduction orders.
            data.insert(
                "lineitem_fact",
                batch(vec![
                    ("orderkey", ints(n, |i| i)),
                    ("custkey", ints(n, |i| hash(i) % c)),
                    ("suppkey", ints(n, |i| hash(i + n) % s)),
                    ("nationkey", ints(n, |i| hash(i + 2 * n) % 25)),
                    ("extendedprice", floats(|i| (i % 1000 + 10) as f64)),
                    ("discount", floats(|i| (i % 5) as f64 / 16.)),
                ]),
            );
            data.insert(
                "customer",
                batch(vec![
                    ("custkey", ints(c, |i| i)),
                    ("nationkey", ints(c, |i| i % 25)),
                    ("mktsegment", ints(c, |i| i % 2)),
                ]),
            );
            data.insert(
                "supplier",
                batch(vec![
                    ("suppkey", ints(s, |i| i)),
                    ("nationkey", ints(s, |i| i % 25)),
                    ("tier", ints(s, |i| i % 5)),
                ]),
            );
            data.insert(
                "nation",
                batch(vec![
                    ("nationkey", ints(25, |i| i)),
                    ("regionkey", ints(25, |i| i % 5)),
                ]),
            );
            data.insert(
                "region",
                batch(vec![
                    ("regionkey", ints(5, |i| i)),
                    ("code", ints(5, |i| i)),
                ]),
            );
            for (name, idx, filter) in [
                ("lineitem_fact", vec![1, 2, 3, 4, 5], None),
                ("customer", vec![0], Some(2)),
                ("supplier", vec![0], Some(2)),
                ("nation", vec![0, 1], None),
                ("region", vec![0], Some(1)),
            ] {
                let mut b = data[name].clone();
                if let Some(i) = filter {
                    let values = b.column(i).as_any().downcast_ref::<Int64Array>().unwrap();
                    let mask = BooleanArray::from_iter(values.iter().map(|v| Some(v == Some(1))));
                    b = filter_record_batch(&b, &mask).unwrap();
                }
                let b = b.project(&idx).unwrap();
                stats.insert(
                    b.schema()
                        .fields()
                        .iter()
                        .map(|f| f.name().clone())
                        .collect(),
                    TableStats::analyze(&b, 16),
                );
            }
        }
        4 => {
            let n = if small { 2000 } else { 100_000 };
            data.insert(
                "probe",
                batch(vec![
                    ("id", ints(10 * n, |i| i % (2 * n))),
                    ("val", ints(10 * n, |i| i % 97)),
                ]),
            );
            data.insert(
                "build",
                batch(vec![
                    ("id", ints(n, |i| i)),
                    ("rate", ints(n, |i| i % 11 + 1)),
                ]),
            );
        }
        _ => unreachable!(),
    }
    (data, stats)
}
