use arrow::{
    array::{ArrayRef, Int64Array, RecordBatch},
    util::pretty::pretty_format_batches,
};
use datafusion::{
    physical_plan::{collect, displayable, execution_plan::reset_plan_states},
    prelude::*,
};
use datafusion_freejoin_cbo::{CboConfig, freejoin_session};
use datafusion_tpde_jit::{JitConfig, JitFusionRule};
use proptest::prelude::*;
use std::sync::Arc;
const TRIANGLE: &str =
    "SELECT count(*) FROM e a JOIN e b ON a.y=b.x JOIN e c ON b.y=c.x AND c.y=a.x";
const CYCLE: &str = "SELECT count(*) FROM e a JOIN e b ON a.y=b.x JOIN e c ON b.y=c.x JOIN e d ON d.x=c.y AND d.y=a.x";
const CLIQUE: &str = "SELECT count(*) FROM e ab JOIN e bc ON ab.y=bc.x JOIN e ac ON ac.x=ab.x AND ac.y=bc.y JOIN e cd ON cd.x=bc.y JOIN e bd ON bd.x=bc.x AND bd.y=cd.y JOIN e ad ON ad.x=ab.x AND ad.y=cd.y";
const HYBRID: &str = "SELECT sum(s.y*d.y), count(*) FROM e a JOIN e b ON a.y=b.x JOIN e c ON a.x=c.x AND c.y=b.y JOIN e s ON s.x=a.x JOIN e d ON d.x=b.y WHERE s.y=1 AND d.y<=2";
const BOWTIE: &str = "SELECT count(*) FROM e a JOIN e b ON a.y=b.x JOIN e c ON b.y=c.x AND c.y=a.x JOIN e d ON d.x=a.y JOIN e f ON f.x=d.y AND f.y=a.x";
fn batch(pairs: &[(i64, i64)]) -> RecordBatch {
    let arr = |v: Vec<i64>| Arc::new(Int64Array::from(v)) as ArrayRef;
    RecordBatch::try_from_iter(vec![
        ("x", arr(pairs.iter().map(|p| p.0).collect())),
        ("y", arr(pairs.iter().map(|p| p.1).collect())),
    ])
    .unwrap()
}
async fn compare(ctx: &SessionContext, sql: &str, native: &[RecordBatch], operator: &str) {
    let plan = ctx
        .sql(sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let explain = displayable(plan.as_ref()).indent(true).to_string();
    assert!(explain.contains(operator), "{sql}\n{explain}");
    for _ in 0..2 {
        let p = reset_plan_states(plan.clone()).unwrap();
        let result = collect(p, ctx.task_ctx()).await.unwrap();
        assert_eq!(result, native, "{sql}\n{explain}");
    }
}
async fn parity(edges: RecordBatch) {
    for t in [1, 8] {
        let cfg = SessionConfig::new().with_target_partitions(t);
        let native = SessionContext::new_with_config(cfg.clone());
        native.register_batch("e", edges.clone()).unwrap();
        let contexts = [false, true].map(|eager| {
            let ctx = freejoin_session(
                cfg.clone(),
                CboConfig {
                    eager,
                    sip: !eager,
                    ..Default::default()
                },
                None,
            );
            ctx.register_batch("e", edges.clone()).unwrap();
            ctx
        });
        for sql in [TRIANGLE, CYCLE, CLIQUE, BOWTIE, HYBRID] {
            let expected = native.sql(sql).await.unwrap().collect().await.unwrap();
            for ctx in &contexts {
                compare(ctx, sql, &expected, "FreeJoinExec").await;
            }
        }
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(32))]
    #[test]
    fn random_cyclic_and_hybrid(edges in prop::collection::vec((-2i64..7,-2i64..7),1..35)){
        tokio::runtime::Builder::new_multi_thread().worker_threads(8).enable_all().build().unwrap().block_on(parity(batch(&edges)));
    }
}
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn empty_duplicate_and_hub() {
    parity(batch(&[])).await;
    let mut edges: Vec<_> = (1..140).flat_map(|i| [(0, i), (i, 0)]).collect();
    edges.extend([(0, 1), (0, 1), (1, 2), (2, 3), (1, 3)]);
    parity(batch(&edges)).await;
    let values = |v| Arc::new(Int64Array::from(v)) as ArrayRef;
    parity(
        RecordBatch::try_from_iter(vec![
            ("x", values(vec![Some(1), None, Some(2), Some(1), Some(1)])),
            ("y", values(vec![Some(2), Some(1), Some(1), Some(1), None])),
        ])
        .unwrap(),
    )
    .await;
}
#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn explain_and_jit() {
    let rule = Arc::new(JitFusionRule::new(JitConfig {
        force_jit: true,
        ..Default::default()
    }));
    let config = SessionConfig::new().with_target_partitions(8);
    let ctx = freejoin_session(config.clone(), Default::default(), Some(rule.clone()));
    let native = SessionContext::new_with_config(config);
    let edges = batch(
        &(0..10_000)
            .map(|i| (i, (i + 1) % 10_000))
            .collect::<Vec<_>>(),
    );
    let small = batch(&(0..1000).map(|i| (i, i % 10)).collect::<Vec<_>>());
    for session in [&ctx, &native] {
        session.register_batch("e", edges.clone()).unwrap();
        session.register_batch("dim", small.clone()).unwrap();
    }
    let star =
        "SELECT sum(e.x) FROM e JOIN dim a ON e.x=a.x JOIN dim b ON e.y=b.x WHERE a.y=1 AND b.y=2";
    for (sql, operator) in [
        (TRIANGLE, "FreeJoinExec"),
        (star, "SipFilterExec"),
        ("SELECT sum(x*y) FROM e WHERE x<200", "Jit"),
        (
            "SELECT count(*) FROM e JOIN dim ON e.x=dim.x",
            "HashJoinExec",
        ),
    ] {
        let batches = ctx
            .sql(&format!("EXPLAIN {sql}"))
            .await
            .unwrap()
            .collect()
            .await
            .unwrap();
        let explain = pretty_format_batches(&batches).unwrap().to_string();
        assert!(explain.contains(operator), "{explain}");
        let expected = native.sql(sql).await.unwrap().collect().await.unwrap();
        compare(&ctx, sql, &expected, operator).await;
    }
    assert!(rule.compilations() > 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn streaming_join_duplicates() {
    let ctx = freejoin_session(
        SessionConfig::new().with_target_partitions(8),
        Default::default(),
        None,
    );
    let edges = batch(&[(1, 1); 17]);
    ctx.register_batch("e", edges).unwrap();
    let sql = TRIANGLE.replace("count(*)", "a.x as src, b.x as mid, c.y as dst");
    let plan = ctx
        .sql(&sql)
        .await
        .unwrap()
        .create_physical_plan()
        .await
        .unwrap();
    let explain = displayable(plan.as_ref()).indent(true).to_string();
    assert!(explain.contains("FreeJoinExec"), "{explain}");
    let result = collect(plan, ctx.task_ctx()).await.unwrap();
    assert_eq!(
        result.iter().map(RecordBatch::num_rows).sum::<usize>(),
        17usize.pow(3)
    );
    for b in result {
        assert_eq!(b.num_columns(), 3);
        assert!(b.num_rows() <= 4096);
        for c in b.columns() {
            assert!(
                c.as_any()
                    .downcast_ref::<Int64Array>()
                    .unwrap()
                    .iter()
                    .all(|x| x == Some(1))
            );
        }
    }
}

#[tokio::test]
async fn nullable_float_sum_and_empty_input() {
    let cfg = SessionConfig::new().with_target_partitions(8);
    let native = SessionContext::new_with_config(cfg.clone());
    let ctx = freejoin_session(
        cfg,
        CboConfig {
            force_wcoj: true,
            ..Default::default()
        },
        None,
    );
    let data = RecordBatch::try_from_iter(vec![
        (
            "k",
            Arc::new(Int64Array::from(vec![Some(1), Some(1), Some(2), None])) as ArrayRef,
        ),
        (
            "v",
            Arc::new(arrow::array::Float64Array::from(vec![
                Some(1.25),
                Some(0.5),
                None,
                Some(5.),
            ])) as ArrayRef,
        ),
    ])
    .unwrap();
    for session in [&ctx, &native] {
        session.register_batch("d", data.clone()).unwrap();
        session
            .register_batch("empty_dim", data.slice(0, 0))
            .unwrap();
    }
    for table in ["d", "empty_dim"] {
        let sql =
            format!("SELECT count(*),sum(a.v*b.v),sum(b.v) FROM d a JOIN {table} b ON a.k=b.k");
        let expected = native.sql(&sql).await.unwrap().collect().await.unwrap();
        compare(&ctx, &sql, &expected, "FreeJoinExec").await;
    }
}
