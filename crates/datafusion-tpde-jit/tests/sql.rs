#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use arrow::array::{Array, ArrayRef, Float64Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema};
use datafusion::common::Result;
use datafusion::datasource::MemTable;
use datafusion::prelude::{SessionConfig, SessionContext};
use datafusion_tpde_jit::{CodegenMode, JitConfig, jit_session_with_rule};
use std::sync::Arc;

fn lineitem(start: usize, rows: usize) -> RecordBatch {
    let i64_col = |f: fn(usize) -> i64| -> ArrayRef {
        Arc::new(Int64Array::from_iter_values((start..start + rows).map(f)))
    };
    let f64_col = |f: fn(usize) -> f64| -> ArrayRef {
        Arc::new(Float64Array::from_iter_values((start..start + rows).map(f)))
    };
    let names = [
        "l_shipdate",
        "l_discount",
        "l_quantity",
        "l_extendedprice",
        "l_tax",
        "l_returnflag",
        "l_linestatus",
        "l_partkey",
    ];
    let columns = vec![
        i64_col(|i| 8650 + (i % 420) as i64),
        f64_col(|i| (i % 3) as f64 * 0.0625),
        f64_col(|i| {
            if i >= 100_000 {
                10.0
            } else {
                (i % 50 + 1) as f64
            }
        }),
        f64_col(|i| (i % 499 + 100) as f64),
        f64_col(|i| (i % 3) as f64 * 0.03125),
        i64_col(|i| (i % 3) as i64),
        i64_col(|i| (i / 3 % 2) as i64),
        i64_col(|i| (i % 100_000) as i64),
    ];
    let schema = Arc::new(Schema::new(
        names
            .into_iter()
            .zip(&columns)
            .map(|(name, column)| Field::new(name, column.data_type().clone(), false))
            .collect::<Vec<_>>(),
    ));
    RecordBatch::try_new(schema, columns).unwrap()
}

fn dirty() -> RecordBatch {
    let a = Float64Array::from(vec![
        Some(4.),
        Some(12.),
        None,
        Some(-0.),
        Some(f64::NAN),
        Some(1.),
        None,
        Some(7.),
        Some(-2.),
        None,
    ]);
    let b = Float64Array::from(vec![
        Some(1.),
        Some(2.),
        Some(3.),
        None,
        Some(3.),
        Some(3.),
        None,
        Some(0.),
        Some(5.),
        Some(7.),
    ]);
    let d = Float64Array::from(vec![
        Some(1.),
        Some(2.),
        Some(3.),
        None,
        Some(0.),
        Some(-0.),
        Some(f64::NAN),
        Some(1.),
        Some(5.),
        None,
    ]);
    let flag = Int64Array::from(vec![
        Some(0),
        Some(0),
        Some(4),
        None,
        Some(1),
        Some(3),
        Some(i64::MAX),
        Some(i64::MIN),
        Some(-1),
        None,
    ]);
    RecordBatch::try_from_iter([
        ("a", Arc::new(a) as ArrayRef),
        ("b", Arc::new(b)),
        ("d", Arc::new(d)),
        ("flag", Arc::new(flag)),
    ])
    .unwrap()
    .slice(3, 7)
}

async fn explain(ctx: &SessionContext, sql: &str) -> Result<String> {
    let batches = ctx.sql(&format!("EXPLAIN {sql}")).await?.collect().await?;
    Ok(batches
        .iter()
        .flat_map(|b| {
            b.column(1)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .iter()
        })
        .flatten()
        .collect::<Vec<_>>()
        .join("\n"))
}

async fn query(ctx: &SessionContext, sql: &str) -> Result<RecordBatch> {
    let df = ctx.sql(sql).await?;
    let schema = Arc::new(df.schema().as_arrow().clone());
    let batches = df.collect().await?;
    Ok(arrow::compute::concat_batches(&schema, &batches)?)
}

fn assert_exact(expected: &RecordBatch, actual: &RecordBatch, sql: &str) {
    assert_eq!(actual.schema(), expected.schema(), "{sql}");
    assert_eq!(actual.num_rows(), expected.num_rows(), "{sql}");
    for (expected, actual) in expected.columns().iter().zip(actual.columns()) {
        if expected.data_type() == &DataType::Float64 {
            let e = expected.as_any().downcast_ref::<Float64Array>().unwrap();
            let a = actual.as_any().downcast_ref::<Float64Array>().unwrap();
            for (row, (e, a)) in e.iter().zip(a.iter()).enumerate() {
                assert_eq!(e.map(f64::to_bits), a.map(f64::to_bits), "row {row}, {sql}");
            }
        } else {
            assert_eq!(expected, actual, "{sql}");
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn exact_sql_parity_at_one_and_eight_partitions() -> Result<()> {
    let q6 = "SELECT SUM(l_extendedprice*l_discount) AS revenue FROM lineitem WHERE l_shipdate>=8766 AND l_shipdate<9131 AND l_discount>=0.05 AND l_discount<=0.07 AND l_quantity<24.0";
    let q1 = "SELECT l_returnflag,l_linestatus,SUM(l_quantity),SUM(l_extendedprice),SUM(l_extendedprice*(1.0-l_discount)),SUM(l_extendedprice*(1.0-l_discount)*(1.0+l_tax)),COUNT(l_quantity) FROM lineitem WHERE l_shipdate<=10471 GROUP BY l_returnflag,l_linestatus ORDER BY 1,2";
    let high_card = "SELECT l_partkey,SUM(l_extendedprice*(1.0-l_discount)),COUNT(l_quantity) FROM lineitem WHERE l_quantity<40.0 GROUP BY l_partkey ORDER BY 1";
    let mixed = "SELECT l_linestatus,AVG(l_quantity),MIN(l_quantity),MAX(l_extendedprice),SUM(l_shipdate),COUNT(*) FROM lineitem WHERE l_quantity<40.0 GROUP BY l_linestatus ORDER BY 1";
    let dirty_sql = "SELECT CASE WHEN (flag>0 AND a<b) OR b IS NULL THEN (a*b+1.0)/NULLIF(d,0.0) ELSE (a-b)*0.25 END AS x FROM dirty ORDER BY x NULLS FIRST";
    let filter = "SELECT (a*b + d)*0.5 AS x, flag FROM dirty WHERE a > b OR d IS NULL ORDER BY flag NULLS FIRST";
    let empty = "SELECT SUM(a),COUNT(a),AVG(a),MIN(a),MAX(a) FROM dirty WHERE flag=42";

    for threads in [1, 8] {
        let config = SessionConfig::new().with_target_partitions(threads);
        let native = SessionContext::new_with_config(config.clone());
        let (jit, rule) = jit_session_with_rule(
            config,
            JitConfig {
                mode: CodegenMode::NeonSimd,
                force_jit: true,
                ..Default::default()
            },
        );
        let partitions = (0..threads)
            .map(|i| vec![lineitem(i * (200_000 / threads), 200_000 / threads)])
            .collect::<Vec<_>>();
        let schema = partitions[0][0].schema();
        let table = Arc::new(MemTable::try_new(schema, partitions)?);
        let dirty_table = dirty();
        let dirty_table = Arc::new(MemTable::try_new(
            dirty_table.schema(),
            vec![vec![dirty_table]],
        )?);
        for ctx in [&native, &jit] {
            ctx.register_table("lineitem", table.clone())?;
            ctx.register_table("dirty", dirty_table.clone())?;
        }
        for (sql, node) in [
            (q6, "JitFusedFilterAggExec"),
            (q1, "JitFusedFilterAggExec"),
            (high_card, "JitFusedFilterAggExec"),
            (mixed, "JitFusedFilterAggExec"),
            (empty, "JitFusedFilterAggExec"),
            (dirty_sql, "JitProjectionExec"),
            (filter, "JitFilterProjectExec"),
        ] {
            let plan = explain(&jit, sql).await?;
            assert!(plan.contains(node), "{sql}\n{plan}");
            if threads == 8 && [q1, high_card, mixed].contains(&sql) {
                assert!(
                    plan.contains("FinalPartitioned") && plan.contains("state=Partial"),
                    "{plan}"
                );
            }
            let expected = query(&native, sql).await?;
            if sql == high_card {
                assert_eq!(expected.num_rows(), 100_000);
            }
            assert_exact(&expected, &query(&jit, sql).await?, sql);
        }
        let before = rule.compilations();
        let _ = query(&jit, q6).await?;
        assert_eq!(rule.compilations(), before);
    }
    Ok(())
}

#[tokio::test]
async fn cost_guard_and_unsupported_expressions_fall_back() -> Result<()> {
    let config = SessionConfig::new().with_target_partitions(1);
    let (jit, rule) = jit_session_with_rule(config, JitConfig::default());
    let batch = dirty();
    jit.register_batch("dirty", batch)?;
    for sql in [
        "SELECT SUM(a) FROM dirty",
        "SELECT a+b*d+a FROM dirty",
        "SELECT concat('x', CAST(flag AS VARCHAR)) FROM dirty",
    ] {
        let plan = explain(&jit, sql).await?;
        assert!(!plan.contains("Jit"), "{plan}");
    }
    assert_eq!(rule.compilations(), 0);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dictionary_and_null_groups_match_partial_merges() -> Result<()> {
    let key_type = DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Int64));
    let keys = Int64Array::from(vec![
        Some(1),
        Some(9),
        None,
        Some(1),
        Some(-1),
        None,
        Some(9),
    ]);
    let keys = arrow::compute::cast(&keys, &key_type)?;
    let values = Arc::new(Float64Array::from(vec![
        Some(0.),
        None,
        Some(2.),
        Some(8.),
        None,
        Some(-2.),
        None,
    ]));
    let batch = RecordBatch::try_from_iter([("k", keys), ("v", values as ArrayRef)])?;
    let sql = "SELECT k, COUNT(v), SUM(v), AVG(v), MIN(v), MAX(v) FROM t GROUP BY k ORDER BY k NULLS FIRST";
    for threads in [1, 8] {
        let config = SessionConfig::new().with_target_partitions(threads);
        let native = SessionContext::new_with_config(config.clone());
        let (jit, _) = jit_session_with_rule(
            config,
            JitConfig {
                force_jit: true,
                mode: CodegenMode::NeonSimd,
                ..Default::default()
            },
        );
        let partitions = (0..threads).map(|_| vec![batch.clone()]).collect();
        let table = Arc::new(MemTable::try_new(batch.schema(), partitions)?);
        native.register_table("t", table.clone())?;
        jit.register_table("t", table)?;
        let plan = explain(&jit, sql).await?;
        assert!(plan.contains("JitFusedFilterAggExec"), "{plan}");
        assert_exact(&query(&native, sql).await?, &query(&jit, sql).await?, sql);
    }
    Ok(())
}

#[tokio::test]
async fn compact_groups_widen_when_nulls_arrive_between_non_null_batches() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, false),
        Field::new("v", DataType::Float64, true),
    ]));
    let batch = |a: Vec<Option<i64>>, values: Vec<Option<f64>>| {
        let b = Arc::new(Int64Array::from(vec![1; a.len()]));
        RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(a)),
                b,
                Arc::new(Float64Array::from(values)),
            ],
        )
    };
    let batches = vec![
        batch(
            vec![Some(1), Some(9), Some(-2)],
            vec![Some(2.), Some(5.), Some(11.)],
        )?,
        batch(vec![Some(1), Some(9), None], vec![None, Some(7.), Some(3.)])?,
        batch(
            vec![Some(1), Some(9), Some(-2)],
            vec![Some(13.), Some(17.), Some(19.)],
        )?,
    ];
    let table = Arc::new(MemTable::try_new(schema, vec![batches])?);
    let config = SessionConfig::new()
        .with_target_partitions(1)
        .with_batch_size(3);
    let native = SessionContext::new_with_config(config.clone());
    let (jit, _) = jit_session_with_rule(
        config,
        JitConfig {
            force_jit: true,
            ..Default::default()
        },
    );
    native.register_table("t", table.clone())?;
    jit.register_table("t", table)?;
    for sql in [
        "SELECT a, COUNT(v), SUM(v), AVG(v), MIN(v), MAX(v) FROM t GROUP BY a ORDER BY a NULLS FIRST",
        "SELECT a, b, COUNT(v), SUM(v), AVG(v) FROM t GROUP BY a, b ORDER BY a NULLS FIRST, b",
    ] {
        let plan = explain(&jit, sql).await?;
        assert!(plan.contains("mode=NeonSimd"), "{plan}");
        assert_exact(&query(&native, sql).await?, &query(&jit, sql).await?, sql);
    }
    Ok(())
}
