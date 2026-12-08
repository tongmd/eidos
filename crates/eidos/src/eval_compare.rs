mod discovery;
mod ground;
mod numeric;
mod protocol;

use anyhow::{Result, ensure};
use clap::{Args, ValueEnum};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    io::Write,
    path::{Path, PathBuf},
};

pub const LATEST_REPORT: &str = "eval-compare.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Harness {
    Agy,
    Codex,
    Dsh,
    Qwen,
    Zcode,
    Mock,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Suite {
    Boxinggym,
    Discoverybench,
    FeynmanSrbench,
    All,
}

impl Suite {
    fn label(self) -> &'static str {
        match self {
            Self::Boxinggym => "boxinggym",
            Self::Discoverybench => "discoverybench",
            Self::FeynmanSrbench => "feynman-srbench",
            Self::All => "all",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, ValueEnum, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Arm {
    Bare,
    GraphOnly,
    EidosFull,
}

impl Arm {
    fn label(self) -> &'static str {
        match self {
            Self::Bare => "bare",
            Self::GraphOnly => "graph-only",
            Self::EidosFull => "eidos-full",
        }
    }
}

#[derive(Args, Debug)]
pub struct Options {
    #[arg(long, value_enum, default_value = "agy")]
    harness: Harness,
    #[arg(long, value_enum, default_value = "all")]
    suite: Suite,
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        default_value = "bare,graph-only,eidos-full"
    )]
    arms: Vec<Arm>,
    #[arg(long, default_value_t = 6)]
    budget: usize,
    #[arg(long, default_value_t = 3)]
    tasks: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    pyro: bool,
    #[arg(long, default_value = "/tmp/eidos-bench-upstream/boxing-gym/src")]
    boxinggym_src: PathBuf,
    #[arg(
        long,
        default_value = "/tmp/eidos-bench-upstream/discoverybench/discoverybench/real/test"
    )]
    discoverybench_dir: PathBuf,
    #[arg(long, default_value_os_t = default_python())]
    python: PathBuf,
    #[arg(long)]
    output: Option<PathBuf>,
}

fn adapters() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../adapters")
}

fn default_python() -> PathBuf {
    let venv = adapters().join(".venv/bin/python");
    if venv.is_file() {
        venv
    } else {
        "python3".into()
    }
}

#[derive(Default, Serialize)]
struct ArmReport {
    metrics: BTreeMap<String, f64>,
    trace: Vec<Value>,
    error: Option<String>,
}

impl ArmReport {
    fn failure(error: anyhow::Error) -> Self {
        Self {
            error: Some(format!("{error:#}")),
            ..Self::default()
        }
    }
}

#[derive(Serialize)]
struct TaskReport {
    task: String,
    seed: u64,
    context: Value,
    arms: BTreeMap<Arm, ArmReport>,
}

struct Eval<'a> {
    options: &'a Options,
    scratch: &'a Path,
}

pub async fn run(options: Options) -> Result<()> {
    let report = evaluate(&options).await?;
    let bytes = serde_json::to_vec_pretty(&report)?;
    write_report(Path::new(LATEST_REPORT), &bytes)?;
    if let Some(output) = &options.output
        && output != Path::new(LATEST_REPORT)
    {
        write_report(output, &bytes)?;
    }
    println!("| Suite | Metric | Bare | Graph only | Eidos full | Paired Δ [95% CI] |");
    println!("|---|---|---:|---:|---:|---:|");
    for suite in report["suites"].as_array().into_iter().flatten() {
        let name = suite["suite"].as_str().unwrap_or_default();
        if let Some(error) = suite["error"].as_str() {
            eprintln!("{name}: {error}");
        }
        for (metric, values) in suite["summary"].as_object().into_iter().flatten() {
            let cell = |arm: Arm| {
                values["means"][arm.label()]
                    .as_f64()
                    .map_or("—".into(), |mean| format!("{mean:.4}"))
            };
            let paired = &values["paired"];
            let delta = match (
                paired["mean"].as_f64(),
                paired["low"].as_f64(),
                paired["high"].as_f64(),
            ) {
                (Some(mean), Some(low), Some(high)) => {
                    format!("{mean:+.4} [{low:+.4}, {high:+.4}] (n={})", paired["n"])
                }
                (Some(mean), _, _) => format!("{mean:+.4} (n=1)"),
                _ => "—".into(),
            };
            println!(
                "| {name} | {metric} | {} | {} | {} | {delta} |",
                cell(Arm::Bare),
                cell(Arm::GraphOnly),
                cell(Arm::EidosFull)
            );
        }
    }
    ensure!(
        report["successful_runs"].as_u64().unwrap_or_default() > 0,
        "all comparison runs failed; see {LATEST_REPORT}"
    );
    Ok(())
}

fn write_report(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    file.write_all(bytes)?;
    file.write_all(b"\n")?;
    file.persist(path)?;
    Ok(())
}

async fn evaluate(options: &Options) -> Result<Value> {
    ensure!(
        (1..=64).contains(&options.budget) && (1..=256).contains(&options.tasks),
        "budget must be 1–64 and tasks 1–256"
    );
    ensure!(
        options.arms.iter().collect::<BTreeSet<_>>().len() == options.arms.len()
            && !options.arms.is_empty(),
        "select unique comparison arms"
    );
    let directory = tempfile::tempdir()?;
    let eval = Eval {
        options,
        scratch: directory.path(),
    };
    let mut suites = vec![];
    let mut successful_runs = 0;
    for (index, suite) in [
        Suite::Boxinggym,
        Suite::Discoverybench,
        Suite::FeynmanSrbench,
    ]
    .into_iter()
    .enumerate()
    {
        let mut rng = ChaCha8Rng::seed_from_u64(
            options.seed ^ (index as u64).wrapping_mul(0x9E3779B97F4A7C15),
        );
        if options.suite != Suite::All && options.suite != suite {
            continue;
        }
        let seeds = (0..options.tasks)
            .map(|_| rng.gen_range(0..u32::MAX) as u64)
            .collect::<Vec<_>>();
        let result = match suite {
            Suite::Discoverybench => discovery::run(&eval, &seeds).await,
            _ => numeric::run(&eval, suite, &seeds).await,
        };
        match result {
            Ok(tasks) => {
                successful_runs += tasks
                    .iter()
                    .flat_map(|task| task.arms.values())
                    .filter(|report| report.error.is_none())
                    .count();
                let summary = summarize(&tasks, options.seed);
                suites.push(json!({"suite":suite.label(),"summary":summary,"tasks":tasks}));
            }
            Err(error) => {
                suites.push(json!({"suite":suite.label(),"error":format!("{error:#}"),"tasks":[]}))
            }
        }
    }
    Ok(
        json!({"schema_version":1,"harness":options.harness,"budget":options.budget,"tasks_per_suite":options.tasks,
        "seed":options.seed,"arms":options.arms,"pyro":options.pyro,
        "mock":options.harness == Harness::Mock,"successful_runs":successful_runs,"suites":suites}),
    )
}

fn summarize(tasks: &[TaskReport], seed: u64) -> Value {
    let metrics = tasks
        .iter()
        .flat_map(|task| task.arms.values())
        .flat_map(|report| report.metrics.keys())
        .collect::<BTreeSet<_>>();
    let mut output = BTreeMap::new();
    for metric in metrics {
        let mut means = BTreeMap::new();
        let mut counts = BTreeMap::new();
        let value = |task: &TaskReport, arm| task.arms.get(&arm)?.metrics.get(metric).copied();
        for arm in [Arm::Bare, Arm::GraphOnly, Arm::EidosFull] {
            let rows = tasks
                .iter()
                .filter_map(|task| value(task, arm))
                .collect::<Vec<_>>();
            counts.insert(arm.label(), rows.len());
            if !rows.is_empty() {
                means.insert(arm.label(), mean(&rows));
            }
        }
        let deltas = tasks
            .iter()
            .filter_map(|task| Some(value(task, Arm::EidosFull)? - value(task, Arm::Bare)?))
            .collect::<Vec<_>>();
        output.insert(
            metric,
            json!({"means":means,"counts":counts,"paired":bootstrap(&deltas,seed)}),
        );
    }
    json!(output)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn bootstrap(values: &[f64], seed: u64) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    if values.len() == 1 {
        return json!({"n":1,"mean":values[0]});
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut draws = (0..4000)
        .map(|_| {
            (0..values.len())
                .map(|_| values[rng.gen_range(0..values.len())])
                .sum::<f64>()
                / values.len() as f64
        })
        .collect::<Vec<_>>();
    draws.sort_by(f64::total_cmp);
    json!({"n":values.len(),"mean":mean(values),"low":draws[100],"high":draws[3899]})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn mock_paired_suites_and_bootstrap() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let report = evaluate(&Options {
            harness: Harness::Mock,
            suite: Suite::All,
            arms: vec![Arm::Bare, Arm::GraphOnly, Arm::EidosFull],
            budget: 3,
            tasks: 2,
            seed: 42,
            pyro: false,
            boxinggym_src: dir.path().join("no-boxing"),
            discoverybench_dir: dir.path().join("no-discovery"),
            python: "python3".into(),
            output: None,
        })
        .await?;
        assert_eq!(report["successful_runs"], 18, "{report}");
        for (suite, metric) in ["held_out_rmse", "grounded_evidence_ratio", "ood_rmse"]
            .iter()
            .enumerate()
        {
            let paired = &report["suites"][suite]["summary"][metric]["paired"];
            assert_eq!(paired["n"], 2);
            assert!(paired["low"].is_number() && paired["high"].is_number());
        }
        assert_eq!(
            report["suites"][1]["tasks"][0]["arms"]["eidos-full"]["metrics"]["failure_isolation"],
            1.0
        );
        Ok(())
    }
}
