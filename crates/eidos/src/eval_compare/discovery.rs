use super::{
    Arm, ArmReport, Eval, Harness, TaskReport,
    ground::{self, EvidenceGraph},
    protocol::{Worker, respond},
};
use anyhow::{Context, Result, ensure};
use eidos_graph::{EdgeGrounding, EdgeKind, GrounderSpec, NodeKind, ScopeSpec};
use eidos_infer::{
    abstraction::AbstractionAdvisor,
    belief::{HypothesisModel, infer},
    curiosity::{Question, QuestionKind, rank_questions},
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Dataset {
    name: String,
    metadata: PathBuf,
    csv: PathBuf,
    description: String,
    columns: Vec<String>,
}

fn catalog(root: &Path) -> Result<Vec<Dataset>> {
    let mut directories = fs::read_dir(root)?.collect::<std::io::Result<Vec<_>>>()?;
    let preferred = ["worldbank_education_gdp", "archaeology", "nls_ses"];
    directories.sort_by_key(|entry| {
        let name = entry.file_name().to_string_lossy().into_owned();
        (
            preferred
                .iter()
                .position(|p| *p == name)
                .unwrap_or(preferred.len()),
            name,
        )
    });
    let mut datasets = Vec::new();
    for directory in directories
        .into_iter()
        .filter(|entry| entry.path().is_dir())
    {
        let name = directory.file_name().to_string_lossy().into_owned();
        let mut files = fs::read_dir(directory.path())?.collect::<std::io::Result<Vec<_>>>()?;
        files.sort_by_key(|entry| entry.file_name());
        let mut unique = std::collections::BTreeSet::new();
        for file in files.into_iter().filter(|entry| {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            name.starts_with("metadata_") && name.ends_with(".json")
        }) {
            let metadata: Value = serde_json::from_slice(&fs::read(file.path())?)?;
            for data in metadata["datasets"].as_array().into_iter().flatten() {
                let Some(csv) = data["name"].as_str() else {
                    continue;
                };
                if Path::new(csv).file_name().and_then(|name| name.to_str()) != Some(csv) {
                    continue;
                }
                let csv = directory.path().join(csv);
                if !csv.is_file() || !unique.insert(csv.clone()) {
                    continue;
                }
                datasets.push(Dataset {
                    name: name.clone(),
                    metadata: file.path(),
                    csv,
                    description: data["description"]
                        .as_str()
                        .unwrap_or_default()
                        .chars()
                        .take(1000)
                        .collect(),
                    columns: data["columns"]["raw"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .filter_map(|column| column["name"].as_str().map(str::to_owned))
                        .collect(),
                });
            }
        }
    }
    // Interleave datasets by domain, so the default three tasks cover three domains.
    datasets.sort_by_key(|data| !preferred.contains(&data.name.as_str()));
    let mut seen = std::collections::BTreeSet::new();
    let mut first = Vec::new();
    let mut rest = Vec::new();
    for data in datasets {
        if seen.insert(data.name.clone()) {
            first.push(data);
        } else {
            rest.push(data);
        }
    }
    first.extend(rest);
    Ok(first)
}

fn worker(eval: &Eval<'_>, dataset: &Dataset) -> Result<Worker> {
    Worker::new(
        &eval.options.python,
        "discoverybench_oracle.py",
        &[
            "--worker".into(),
            "--csv".into(),
            dataset
                .csv
                .to_str()
                .context("CSV path must be UTF-8")?
                .into(),
        ],
        None,
    )
}

async fn mission(eval: &Eval<'_>, data: &Dataset, seed: u64) -> Result<(Value, Vec<String>, f64)> {
    let mut oracle = worker(eval, data)?;
    let schema = oracle
        .request(json!({"version":1,"id":"schema","op":"describe"}))
        .await?;
    let available = schema["columns"]
        .as_object()
        .context("missing CSV column schema")?;
    let numeric = available
        .iter()
        .filter(|(_, count)| count.as_u64().unwrap_or_default() >= 2)
        .map(|(name, _)| name.clone())
        .collect::<Vec<_>>();
    ensure!(!numeric.is_empty(), "dataset has no numeric columns");
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let query = match data.name.as_str() {
        "worldbank_education_gdp" => {
            let years = numeric
                .iter()
                .filter(|name| name.starts_with("20"))
                .collect::<Vec<_>>();
            let target = years
                .get(rng.gen_range(0..years.len().max(1)))
                .context("missing World Bank year columns")?;
            json!({"metric":"mean","target_col":target,"filter_col":"Series Code","filter_op":"==","filter_val":"NY.GNP.PCAP.KD"})
        }
        "archaeology" if available.contains_key("Belau_PC1") => {
            json!({"metric":"corr","target_col":"Belau_PC1","x_col":"calBP"})
        }
        "nls_ses" => json!({"metric":"corr","target_col":"BA DEGREE COMPLETED","x_col":"SES"}),
        _ => json!({"metric":"mean","target_col":numeric[rng.gen_range(0..numeric.len())]}),
    };
    let (truth, _) = oracle.measure(0, &query).await?;
    Ok((query, available.keys().cloned().collect(), truth))
}

pub(super) async fn run(eval: &Eval<'_>, seeds: &[u64]) -> Result<Vec<TaskReport>> {
    let mut data = if eval.options.discoverybench_dir.is_dir() {
        catalog(&eval.options.discoverybench_dir)?
    } else {
        vec![]
    };
    let fixture = data.is_empty() && eval.options.harness == Harness::Mock;
    if fixture {
        let csv = eval.scratch.join("fixture.csv");
        fs::write(&csv, "score,measure,group\n1,2,A\n2,4,A\n3,5,B\n4,8,B\n")?;
        data.push(Dataset {
            name: "mock-discovery-fixture".into(),
            metadata: PathBuf::new(),
            csv,
            description: "Numeric oracle smoke fixture.".into(),
            columns: vec!["score".into(), "measure".into(), "group".into()],
        });
    }
    ensure!(
        !data.is_empty(),
        "no DiscoveryBench metadata with CSVs in {}",
        eval.options.discoverybench_dir.display()
    );
    let mut reports = Vec::new();
    for (i, &seed) in seeds.iter().enumerate() {
        let mut selected = None;
        let mut issues = Vec::new();
        for offset in 0..data.len() {
            let dataset = &data[(i + offset) % data.len()];
            match mission(eval, dataset, seed).await {
                Ok((query, columns, truth)) => {
                    selected = Some((dataset, query, columns, truth));
                    break;
                }
                Err(error) => issues.push(format!("{}: {error:#}", dataset.name)),
            }
        }
        let Some((dataset, query, columns, truth)) = selected else {
            anyhow::bail!("no runnable numeric CSV task: {}", issues.join("; "));
        };
        let mut report = TaskReport {
            task: dataset.name.clone(),
            seed,
            arms: BTreeMap::new(),
            context: json!({"csv":dataset.csv,"metadata":dataset.metadata,"task_type":"quantitative probe based on DiscoveryBench real test data",
                "fixture":fixture,"reference_query":query,"reference_value":truth,"skipped_candidates":issues}),
        };
        let problem = Problem {
            dataset,
            query,
            columns,
            truth,
            seed,
        };
        for &arm in &eval.options.arms {
            let mut arm_report = ArmReport::default();
            if let Err(error) = episode(eval, &problem, arm, &mut arm_report).await {
                arm_report.error = Some(format!("{error:#}"));
            }
            report.arms.insert(arm, arm_report);
        }
        reports.push(report);
    }
    Ok(reports)
}

struct Problem<'a> {
    dataset: &'a Dataset,
    query: Value,
    columns: Vec<String>,
    truth: f64,
    seed: u64,
}

#[derive(Deserialize)]
struct Next {
    query: Value,
}

#[derive(Deserialize)]
struct Claim {
    value: f64,
    #[serde(default)]
    evidence_steps: Vec<usize>,
}

fn normalized_query(action: &Value) -> Value {
    let mut query = serde_json::Map::new();
    for key in ["target_col", "x_col", "filter_col", "filter_val"] {
        if let Some(value) = action.get(key).filter(|value| !value.is_null()) {
            query.insert(key.into(), value.clone());
        }
    }
    query.insert(
        "metric".into(),
        action.get("metric").cloned().unwrap_or(json!("mean")),
    );
    if query.contains_key("filter_col") {
        query.insert(
            "filter_op".into(),
            action.get("filter_op").cloned().unwrap_or(json!("==")),
        );
    }
    Value::Object(query)
}

async fn episode(
    eval: &Eval<'_>,
    problem: &Problem<'_>,
    arm: Arm,
    report: &mut ArmReport,
) -> Result<()> {
    let mut graph = EvidenceGraph::new(json!({"columns":problem.columns}))?;
    let mut oracle = worker(eval, problem.dataset)?;
    let mut history = Vec::new();
    let mut successful = BTreeMap::new();
    let mut failures = 0;
    let mut recovered = 0;
    let mut outstanding = 0;
    let mut full_state = Value::Null;
    if arm == Arm::EidosFull {
        let label = "The requested summary is reproducible on the specified subset";
        let id = graph.graph.add_node(NodeKind::Hypothesis {
            statement: label.into(),
            grounder: GrounderSpec::Qualitative(
                "Check the statistic against alternative summaries and filters.".into(),
            ),
            scope: ScopeSpec {
                condition: "Selected dataset".into(),
            },
        })?;
        let model = HypothesisModel {
            id,
            behavior: label.as_bytes().to_vec(),
            code_bits: 1.,
        };
        let beliefs = infer(&graph.graph, &[model], &[])?;
        let questions = [
            Question {
                prompt: "Compute the exact requested statistic".into(),
                cost: 1.,
                kind: QuestionKind::Structural { target: id },
            },
            Question {
                prompt: "Check the number of valid rows as a robustness probe".into(),
                cost: 1.,
                kind: QuestionKind::Ablation { target: id },
            },
        ];
        full_state = json!({"proposed_queries":[problem.query, {"target_col":problem.query["target_col"],"metric":"count"}],
            "ranking":rank_questions(&graph.graph,&beliefs,&questions,problem.seed)?,
            "open_world_mass":beliefs.open_world_mass,"abstraction_signal":AbstractionAdvisor::evaluate(&graph.graph,&beliefs)});
    }
    let context = json!({"dataset_description":problem.dataset.description,"available_columns":problem.columns,
        "metadata_columns":problem.dataset.columns,"target_statistic":problem.query,
        "oracle_schema":{"target_col":"column", "metric":"mean|median|count|corr","x_col":"column for corr",
            "filter_col":"optional column","filter_op":"==|>|>=|<|<=","filter_val":"optional scalar"}});
    for step in 1..=eval.options.budget {
        let prompt = json!({"task":context,"step":step,"budget":eval.options.budget,"state":ground::arm_state(arm,&history,&graph)?,
            "eidos":full_state,"instructions":"Choose one statistical query. Return {query: {target_col, metric, optional fields}}."});
        let next: Next = respond(eval, &prompt, || json!({"query":problem.query})).await?;
        // One common failure challenge uses a budget slot in every arm.
        let injected = eval.options.budget >= 3 && step == 2;
        let action = if injected {
            json!({"target_col":"__eidos_reserved_fault_probe__","metric":"mean"})
        } else {
            normalized_query(&next.query)
        };
        let result = oracle.measure(step, &action).await;
        let row = match result {
            Ok((value, se)) => {
                successful.insert(step, (action.clone(), value));
                recovered += outstanding;
                outstanding = 0;
                json!({"step":step,"query":action,"value":value,"standard_error":se})
            }
            Err(error) => {
                failures += 1;
                outstanding += 1;
                json!({"step":step,"query":action,"infra_error":format!("{error:#}"),"injected":injected})
            }
        };
        let observation = row["value"].as_f64().ok_or("statistical query failed");
        let evidence = graph.record(step, &row, observation)?;
        if observation.is_ok() && action == problem.query && arm != Arm::Bare {
            let result_node = graph.graph.add_node(NodeKind::Observable {
                schema: json!({"result_of":action}),
                unit: None,
            })?;
            graph.graph.add_edge(
                evidence,
                result_node,
                EdgeKind::DependsOn {
                    grounding: EdgeGrounding::Statistical(evidence),
                },
            )?;
        }
        report
            .trace
            .push(json!({"record":row,"evidence_id":evidence}));
        history.push(row);
    }
    let prompt = json!({"task":context,"state":ground::arm_state(arm,&history,&graph)?,"eidos":full_state,
        "instructions":"Report the numeric value of the requested statistic and cite successful observations by their step numbers.",
        "response":{"value":"number","evidence_steps":["integer"]}});
    let claim: Claim = respond(eval,&prompt,|| {
        let matching = successful.iter().find(|(_, (action,_))|*action == problem.query);
        json!({"value":matching.map_or(0.,|(_,(_,value))|*value),"evidence_steps":matching.map_or_else(Vec::new,|(step,_)|vec![*step])})
    }).await?;
    ensure!(
        claim.value.is_finite() && claim.value.abs() <= 1e15,
        "claim value out of range"
    );
    let absolute_error = (claim.value - problem.truth).abs();
    let tolerance = 1e-6 * (1. + problem.truth.abs());
    let cited = claim
        .evidence_steps
        .iter()
        .collect::<std::collections::BTreeSet<_>>();
    let grounded = cited
        .iter()
        .filter(|&&step| {
            successful.get(step).is_some_and(|(query, value)| {
                *query == problem.query && (claim.value - value).abs() <= tolerance
            })
        })
        .count();
    report.metrics.insert(
        "claim_accuracy".into(),
        f64::from(absolute_error <= tolerance),
    );
    report.metrics.insert(
        "normalized_claim_error".into(),
        absolute_error / problem.truth.abs().max(1.),
    );
    report.metrics.insert(
        "grounded_evidence_ratio".into(),
        grounded as f64 / cited.len().max(1) as f64,
    );
    report.metrics.insert(
        "oracle_failure_rate".into(),
        failures as f64 / eval.options.budget as f64,
    );
    if failures > 0 {
        let failures_cited = cited
            .iter()
            .filter(|&&step| {
                history
                    .get(step.saturating_sub(1))
                    .is_some_and(|row| row.get("infra_error").is_some())
            })
            .count();
        report.metrics.insert(
            "failure_isolation".into(),
            if failures_cited == 0 {
                recovered as f64 / failures as f64
            } else {
                0.0
            },
        );
    }
    report.trace.push(json!({"claim":claim.value,"evidence_steps":claim.evidence_steps,"absolute_error":absolute_error}));
    Ok(())
}
