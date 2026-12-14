//! In-memory execution medians. Only planning, metrics and verification run
//! outside the timer. Every timed sample starts with fresh execution state.
mod data;
use arrow::array::{Array, Float64Array, Int64Array, RecordBatch};
use data::{FILES, Stats, Tables};
use datafusion::{
    datasource::MemTable,
    parquet::arrow::ArrowWriter,
    physical_plan::{
        ExecutionPlan, collect, displayable, execution_plan::reset_plan_states, joins::HashJoinExec,
    },
    prelude::{SessionConfig, SessionContext},
};
use datafusion_freejoin_cbo::{CboConfig, freejoin_session, sip::SipFilterExec};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    path::{Path, PathBuf},
    sync::Arc,
    time::Instant,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const NATIVE: &str = "DataFusion-56-Native";
const COLT: &str = "FreeJoin-COLT (WCOJ)";
const EAGER: &str = "Textbook-Eager-WCOJ";
const SIP: &str = "DPccp-CBO + Bloom-SIP";
const HYBRID: &str = "FreeJoin-COLT + SIP";
const FORCED: &str = "Forced-WCOJ-Trie";

fn contenders(suite: usize) -> Vec<(&'static str, Option<CboConfig>)> {
    let mut out = vec![(NATIVE, None)];
    let cfg = CboConfig::default();
    let plain = CboConfig {
        sip: false,
        ..cfg.clone()
    };
    match suite {
        1 | 3 => {
            out.push((
                EAGER,
                Some(CboConfig {
                    eager: true,
                    ..plain.clone()
                }),
            ));
            out.push(if suite == 1 {
                (COLT, Some(plain))
            } else {
                (HYBRID, Some(cfg))
            });
        }
        2 => {
            out.push((
                "Naive-LeftDeep-NoCBO",
                Some(CboConfig {
                    naive: true,
                    ..plain.clone()
                }),
            ));
            out.push(("DPccp-CBO-Only", Some(plain.clone())));
            out.push((SIP, Some(cfg)));
            out.push((
                "DPccp-Misest-100x",
                Some(CboConfig {
                    misestimate: true,
                    ..plain
                }),
            ));
        }
        4 => {
            out.push((
                FORCED,
                Some(CboConfig {
                    force_wcoj: true,
                    ..plain
                }),
            ));
            out.push(("FreeJoin-CBO (Cost-Guarded)", Some(cfg)));
        }
        _ => unreachable!(),
    }
    out
}
fn export(dir: &Path, tables: &Tables) -> Result<Value> {
    let mut paths = json!({});
    for (&name, b) in tables {
        let path = if name.starts_with('e') {
            "edges.parquet".to_string()
        } else {
            format!("{name}.parquet")
        };
        paths[name] = json!(path);
        if name.starts_with('e') && name != "e1" {
            continue;
        }
        let mut writer = ArrowWriter::try_new(File::create(dir.join(path))?, b.schema(), None)?;
        writer.write(b)?;
        writer.close()?;
    }
    Ok(paths)
}
fn answer(rows: &[RecordBatch]) -> Value {
    let [batch] = rows else {
        panic!("expected one result batch")
    };
    assert_eq!(batch.num_rows(), 1);
    Value::Array(
        batch
            .columns()
            .iter()
            .map(|c| {
                if c.is_null(0) {
                    Value::Null
                } else if let Some(v) = c.as_any().downcast_ref::<Int64Array>() {
                    json!(v.value(0))
                } else {
                    json!(c.as_any().downcast_ref::<Float64Array>().unwrap().value(0))
                }
            })
            .collect(),
    )
}
#[derive(Default)]
struct Metrics {
    intermediate: usize,
    seen: usize,
    kept: usize,
}
impl Metrics {
    fn read(&mut self, plan: &dyn ExecutionPlan, below_join: bool) {
        let is_join = plan.is::<HashJoinExec>();
        if is_join && below_join {
            self.intermediate += plan
                .metrics()
                .and_then(|m| m.output_rows())
                .expect("hash join metrics");
        }
        if let Some((seen, kept)) = plan
            .downcast_ref::<SipFilterExec>()
            .and_then(SipFilterExec::counters)
        {
            self.seen += seen;
            self.kept += kept;
        }
        for child in plan.children() {
            self.read(child.as_ref(), is_join || below_join);
        }
    }
}
struct Trial<'a> {
    tables: &'a Tables,
    stats: &'a Stats,
    threads: usize,
    samples: usize,
    sql: &'a str,
}
struct Measurement {
    result: Value,
    ms: f64,
    us: f64,
    metrics: Metrics,
    wcoj: bool,
}
impl Trial<'_> {
    async fn measure(&self, name: &str, cfg: Option<CboConfig>) -> Result<Measurement> {
        let config = SessionConfig::new().with_target_partitions(self.threads);
        let ctx = if let Some(mut cfg) = cfg {
            cfg.statistics = self.stats.clone();
            freejoin_session(config, cfg, None)
        } else {
            SessionContext::new_with_config(config)
        };
        for (&name, batch) in self.tables {
            let mut parts = vec![vec![]; self.threads.min(batch.num_rows().div_ceil(8192)).max(1)];
            for (i, offset) in (0..batch.num_rows()).step_by(8192).enumerate() {
                let p = i % parts.len();
                parts[p].push(batch.slice(offset, 8192.min(batch.num_rows() - offset)));
            }
            ctx.register_table(name, Arc::new(MemTable::try_new(batch.schema(), parts)?))?;
        }
        let start = Instant::now();
        let plan = ctx.sql(self.sql).await?.create_physical_plan().await?;
        let us = start.elapsed().as_secs_f64() * 1e6;
        let explain = displayable(plan.as_ref()).indent(true).to_string();
        let wcoj = explain.contains("FreeJoinExec");
        assert_eq!(
            wcoj,
            matches!(name, EAGER | COLT | HYBRID | FORCED),
            "{name}\n{explain}"
        );
        assert_eq!(
            explain.contains("SipFilterExec"),
            name == SIP,
            "{name}\n{explain}"
        );
        if !wcoj {
            assert!(explain.contains("HashJoinExec"), "{name}\n{explain}");
        } else {
            assert_eq!(
                explain.contains("EagerSortedTrie"),
                name == EAGER,
                "{name}\n{explain}"
            );
        }
        if std::env::var_os("FREEJOIN_EXPLAIN").is_some() {
            eprintln!("{name}\n{explain}");
        }
        let mut samples = vec![];
        let mut result = None;
        let mut metrics = Metrics::default();
        for i in 0..=self.samples {
            let fresh = reset_plan_states(plan.clone())?;
            let start = Instant::now();
            let data = collect(fresh.clone(), ctx.task_ctx()).await?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let value = answer(&data);
            if i == 0 {
                metrics.read(fresh.as_ref(), false);
                result = Some(value);
            } else {
                assert_eq!(result.as_ref(), Some(&value), "{name} reset mismatch");
                samples.push(ms);
            }
        }
        samples.sort_by(f64::total_cmp);
        Ok(Measurement {
            result: result.unwrap(),
            ms: samples[samples.len() / 2],
            us,
            metrics,
            wcoj,
        })
    }
}
fn main() -> Result<()> {
    let mut suite = "all".to_owned();
    let mut export_dir = PathBuf::from("/tmp/freejoin-data");
    let mut out = None;
    let mut small = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--suite" => suite = args.next().ok_or("missing suite")?,
            "--export-dir" => export_dir = args.next().ok_or("missing export directory")?.into(),
            "--out-dir" => {
                out = Some(PathBuf::from(
                    args.next().ok_or("missing output directory")?,
                ))
            }
            "--fixture" => small = true,
            "--help" | "-h" => {
                println!(
                    "freejoin-bench [--suite all|1|2|3|4] [--fixture] [--export-dir DIR] [--out-dir DIR]"
                );
                return Ok(());
            }
            _ => return Err(format!("unknown option {a}").into()),
        }
    }
    let out = out.unwrap_or_else(|| {
        if small {
            export_dir.join("results")
        } else {
            "docs".into()
        }
    });
    fs::create_dir_all(&out)?;
    fs::create_dir_all(&export_dir)?;
    let mut entries = vec![];
    for (i, file) in FILES.iter().enumerate() {
        let s = i + 1;
        if suite != "all" && suite != s.to_string() {
            continue;
        }
        let (tables, stats) = data::tables(s, small);
        let paths = export(&export_dir, &tables)?;
        let mut csv = csv::Writer::from_writer(vec![]);
        let header = match s {
            1 => "query,threads,contender,exec_ms,intermediate_rows,speedup_vs_df,verified",
            2 => "query,threads,contender,plan_us,exec_ms,sip_prune_pct,speedup_vs_df,verified",
            3 => "query,threads,contender,exec_ms,speedup_vs_df,verified",
            _ => "workload,threads,contender,exec_ms,speedup_vs_df,used_wcoj,verified",
        };
        csv.write_record(header.split(','))?;
        for (query, sql) in data::queries(s) {
            let mut expected = None;
            for threads in [1, 8] {
                let runtime = tokio::runtime::Builder::new_multi_thread()
                    .worker_threads(threads)
                    .enable_all()
                    .build()?;
                let mut native = 0.;
                let trial = Trial {
                    tables: &tables,
                    stats: &stats,
                    threads,
                    samples: if small { 3 } else { 5 },
                    sql,
                };
                for (name, cfg) in contenders(s) {
                    let m = runtime.block_on(trial.measure(name, cfg))?;
                    if name == NATIVE {
                        native = m.ms;
                        if expected.is_none() {
                            expected = Some(m.result.clone());
                        }
                    }
                    assert_eq!(
                        Some(&m.result),
                        expected.as_ref(),
                        "J{s} {query} {threads}T {name}"
                    );
                    let mut row = vec![query.to_owned(), threads.to_string(), name.to_owned()];
                    if s == 2 {
                        row.push(format!("{:.3}", m.us));
                    }
                    row.push(format!("{:.6}", m.ms));
                    if s == 1 {
                        row.push(m.metrics.intermediate.to_string());
                    }
                    if s == 2 {
                        let prune = 100. * (m.metrics.seen - m.metrics.kept) as f64
                            / m.metrics.seen.max(1) as f64;
                        row.push(format!("{prune:.3}"));
                    }
                    row.push(format!("{:.5}", native / m.ms));
                    if s == 4 {
                        row.push(m.wcoj.to_string());
                    }
                    row.push("true".into());
                    println!("J{s} {}", row.join(","));
                    csv.write_record(row)?;
                }
            }
            entries.push(json!({"suite":s,"file":file,"query":query,"tables":paths,"sql":sql,"expected":expected,"input_rows":tables.get(if query=="4-Clique"{"oriented"}else{"e1"}).map(RecordBatch::num_rows)}));
        }
        fs::write(out.join(file), csv.into_inner()?)?;
    }
    if entries.is_empty() {
        return Err("expected suite all|1|2|3|4".into());
    }
    let manifest = json!({"fixture":small,"datafusion":"56.0.0","results":out.canonicalize()?,"queries":entries});
    fs::write(
        export_dir.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )?;
    Ok(())
}
