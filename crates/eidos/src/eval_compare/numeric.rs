use super::{Arm, ArmReport, Eval, Harness, Suite, TaskReport, adapters, mean};
use super::{
    ground::{self, EvidenceGraph, Observation, Predictive},
    protocol::{Worker, respond},
};
use anyhow::{Context, Result, ensure};
use eidos_runtime::core::{expr::Expr, ir::Inputs};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, path::Path};

#[derive(Clone, Copy)]
enum Design {
    Dugongs,
    Signal,
    Peregrines,
    Gravity,
    Friction,
    Phase,
}

struct Task {
    design: Design,
    seed: u64,
    candidates: Vec<Point>,
    held_out: Vec<Point>,
    law_probe: Vec<Point>,
}

#[derive(Clone)]
struct Point {
    action: Value,
    features: Vec<f64>,
}

impl Design {
    fn name(self) -> &'static str {
        match self {
            Self::Dugongs => "dugongs",
            Self::Signal => "location_finding",
            Self::Peregrines => "peregrines",
            Self::Gravity => "I.14.3",
            Self::Friction => "I.12.1",
            Self::Phase => "I.14.3-piecewise-regime",
        }
    }

    fn is_feynman(self) -> bool {
        matches!(self, Self::Gravity | Self::Friction | Self::Phase)
    }

    fn describe(self) -> &'static str {
        match self {
            Self::Dugongs => "Predict body length from age x in [0,5].",
            Self::Signal => {
                "Predict a signal intensity at a two-dimensional location x in [-2,2]^2."
            }
            Self::Peregrines => "Predict the number of observed birds at time x in [0,5].",
            Self::Gravity => {
                "Recover a physical response over inputs m, g, z and extrapolate to new values."
            }
            Self::Friction => {
                "Recover a physical response over inputs mu, N and extrapolate to new values."
            }
            Self::Phase => {
                "Recover a physical response over inputs m, g, z; allow a possible change in regime along z."
            }
        }
    }

    fn point(self, rng: &mut ChaCha8Rng, ood: bool) -> Point {
        let t: f64 = rng.gen_range(-1.0..1.0);
        let (action, features) = match self {
            Self::Signal => {
                let y = rng.gen_range(-1.0..1.0);
                (json!({"x":[2.*t,2.*y]}), vec![t, y])
            }
            Self::Gravity | Self::Phase => {
                let z = if ood {
                    (2.5 + 0.5 * t.abs()) * if t < 0.0 { -1. } else { 1. }
                } else {
                    2.0 * t
                };
                let m = if ood {
                    rng.gen_range(3.0..4.0)
                } else {
                    rng.gen_range(1.0..3.0)
                };
                let g = if ood {
                    rng.gen_range(12.0..14.0)
                } else {
                    rng.gen_range(8.0..12.0)
                };
                (
                    json!({"z":z,"m":m,"g":g}),
                    vec![z / 2., m - 2., (g - 10.) / 2.],
                )
            }
            Self::Friction => {
                let mu = if ood {
                    rng.gen_range(0.7..1.0)
                } else {
                    rng.gen_range(0.1..0.7)
                };
                let n = if ood {
                    rng.gen_range(30.0..50.0)
                } else {
                    rng.gen_range(10.0..30.0)
                };
                (
                    json!({"mu":mu,"N":n}),
                    vec![(mu - 0.4) / 0.3, (n - 20.) / 10.],
                )
            }
            _ => (json!({"x":2.5*(t+1.)}), vec![t]),
        };
        Point { action, features }
    }

    fn custom_boxing_input(self, action: Value, fixture: bool) -> Result<Point> {
        ensure!(
            action.as_object().is_some_and(|entry| entry.len() == 1),
            "provide only the x input"
        );
        let normalized = if matches!(self, Self::Signal) && !fixture {
            let coordinates = action["x"]
                .as_array()
                .filter(|values| values.len() == 2)
                .context("location queries require two coordinates")?;
            coordinates
                .iter()
                .map(|coordinate| {
                    coordinate
                        .as_f64()
                        .filter(|value| (-2.0..=2.0).contains(value))
                        .map(|value| value / 2.0)
                        .context("location coordinates must be in [-2, 2]")
                })
                .collect::<Result<Vec<_>>>()?
        } else {
            let x = action["x"]
                .as_f64()
                .filter(|value| (0.0..=5.0).contains(value))
                .context("x must be in [0, 5]")?;
            vec![x / 2.5 - 1.0]
        };
        Ok(Point {
            action,
            features: normalized,
        })
    }

    fn scale_noise(self) -> (f64, f64) {
        match self {
            Self::Dugongs => (2.0, 0.25),
            Self::Signal => (10., 0.5),
            Self::Peregrines => (100., 10.),
            Self::Gravity | Self::Phase => (50., 1.),
            Self::Friction => (10., 0.5),
        }
    }

    fn worker(self, eval: &Eval<'_>, seed: u64, fixture: bool) -> Result<Worker> {
        let python = &eval.options.python;
        if self.is_feynman() {
            let formula = if matches!(self, Self::Friction) {
                "mu * N"
            } else {
                "m * g * z"
            };
            let mut args = vec![
                "--worker".into(),
                "--equation".into(),
                formula.into(),
                "--seed".into(),
                seed.to_string(),
            ];
            if matches!(self, Self::Phase) {
                args.extend(
                    [
                        "--regime-var",
                        "z",
                        "--regime-threshold",
                        "0.25",
                        "--alt-equation",
                        "m * g * (0.25 + 0.45 * (z - 0.25)**2)",
                    ]
                    .map(str::to_owned),
                );
            }
            Worker::new(python, "feynman_srbench_oracle.py", &args, None)
        } else {
            Worker::new(
                python,
                "boxinggym_oracle.py",
                &[
                    "--worker".into(),
                    "--env".into(),
                    if fixture {
                        "mock".into()
                    } else {
                        self.name().into()
                    },
                    "--seed".into(),
                    seed.to_string(),
                ],
                Some(&eval.options.boxinggym_src),
            )
        }
    }
}

impl Task {
    fn new(design: Design, seed: u64, budget: usize, fixture: bool) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut points = |n, ood| {
            (0..n)
                .map(|_| {
                    if fixture {
                        let x = rng.gen_range(0.0..5.0);
                        Point {
                            action: json!({"x":x}),
                            features: vec![x / 2.5 - 1.],
                        }
                    } else {
                        design.point(&mut rng, ood)
                    }
                })
                .collect::<Vec<_>>()
        };
        Self {
            design,
            seed,
            candidates: points((budget + 4).max(12), false),
            held_out: points(12, design.is_feynman()),
            law_probe: if design.is_feynman() {
                points(32, false)
            } else {
                vec![]
            },
        }
    }
}

pub(super) async fn run(eval: &Eval<'_>, suite: Suite, seeds: &[u64]) -> Result<Vec<TaskReport>> {
    let designs = match suite {
        Suite::Boxinggym => [Design::Dugongs, Design::Signal, Design::Peregrines],
        _ => [Design::Gravity, Design::Friction, Design::Phase],
    };
    let mut reports = vec![];
    for (i, &seed) in seeds.iter().enumerate() {
        let design = designs[i % designs.len()];
        let fixture = suite == Suite::Boxinggym
            && eval.options.harness == Harness::Mock
            && !eval.options.boxinggym_src.join("boxing_gym/envs").is_dir();
        let task = Task::new(design, seed, eval.options.budget, fixture);
        let mut report = TaskReport {
            task: design.name().into(),
            seed,
            arms: BTreeMap::new(),
            context: json!({"oracle":if fixture {"boxinggym-mock-fixture"} else {suite.label()},
                "candidate_inputs":task.candidates.iter().map(|p| &p.action).collect::<Vec<_>>(),
                "held_out_inputs":task.held_out.iter().map(|p| &p.action).collect::<Vec<_>>() }),
        };
        match references(eval, &task, fixture).await {
            Ok((held_out, law_points)) => {
                report.context["held_out_truth"] = json!(held_out);
                for &arm in &eval.options.arms {
                    let mut arm_report = ArmReport::default();
                    if let Err(error) = episode(
                        eval,
                        &task,
                        arm,
                        fixture,
                        References {
                            held_out: &held_out,
                            law: &law_points,
                        },
                        &mut arm_report,
                    )
                    .await
                    {
                        arm_report.error = Some(format!("{error:#}"));
                    }
                    report.arms.insert(arm, arm_report);
                }
            }
            Err(error) => {
                let message = format!("oracle initialization: {error:#}");
                for &arm in &eval.options.arms {
                    report
                        .arms
                        .insert(arm, ArmReport::failure(anyhow::anyhow!(message.clone())));
                }
            }
        }
        reports.push(report);
    }
    Ok(reports)
}

async fn references(eval: &Eval<'_>, task: &Task, fixture: bool) -> Result<(Vec<f64>, Vec<f64>)> {
    let mut worker = task.design.worker(eval, task.seed, fixture)?;
    let mut rows = Vec::new();
    for (i, point) in task.held_out.iter().chain(&task.law_probe).enumerate() {
        rows.push(worker.measure(i, &point.action).await?.0);
    }
    let law = rows.split_off(task.held_out.len());
    Ok((rows, law))
}

struct References<'a> {
    held_out: &'a [f64],
    law: &'a [f64],
}

#[derive(Deserialize)]
struct Response {
    next_index: Option<usize>,
    next_input: Option<Value>,
    predictions: Option<Vec<Predictive>>,
    law: Option<String>,
    regime_split_z: Option<f64>,
}

fn scores(predictions: &[Predictive], truth: &[f64]) -> (f64, f64, f64) {
    let mut square = 0.;
    let mut nll = 0.;
    let average = mean(truth);
    let mut total = 0.;
    for (prediction, &value) in predictions.iter().zip(truth) {
        let residual = (prediction.mean - value).powi(2);
        square += residual;
        nll += 0.5 * (std::f64::consts::TAU.ln() + residual / prediction.sigma.powi(2))
            + prediction.sigma.ln();
        total += (value - average).powi(2);
    }
    (
        (square / truth.len() as f64).sqrt(),
        nll / truth.len() as f64,
        if total > 0. {
            1. - square / total
        } else {
            f64::from(square == 0.)
        },
    )
}

async fn episode(
    eval: &Eval<'_>,
    task: &Task,
    arm: Arm,
    fixture: bool,
    truth: References<'_>,
    report: &mut ArmReport,
) -> Result<()> {
    let mut worker = task.design.worker(eval, task.seed, fixture)?;
    let mut graph = EvidenceGraph::new(json!({"quantity":task.design.describe()}))?;
    let mut history = Vec::new();
    let mut observations: Vec<Observation> = Vec::new();
    let mut remaining = (0..task.candidates.len()).collect::<Vec<_>>();
    let held_features = task
        .held_out
        .iter()
        .map(|point| point.features.clone())
        .collect::<Vec<_>>();
    let mut curve = Vec::new();
    let mut failures = 0;
    let (scale, noise) = task.design.scale_noise();
    let mut pyro = if eval.options.pyro && arm == Arm::EidosFull && held_features[0].len() == 1 {
        Some(Worker::new(
            &adapters().join(".venv/bin/python"),
            "pyro_grounder.py",
            &["--worker".into()],
            None,
        )?)
    } else {
        None
    };
    for step in 0..=eval.options.budget {
        let final_step = step == eval.options.budget;
        let candidates = remaining
            .iter()
            .map(|&index| (index, task.candidates[index].features.clone()))
            .collect::<Vec<_>>();
        let proposals = if arm == Arm::EidosFull {
            Some(ground::numeric(
                &graph.graph,
                &observations,
                &candidates,
                &held_features,
                scale,
                noise,
                task.seed,
            )?)
        } else {
            None
        };
        let pyro_result = if let (Some(pyro), Some(_)) = (&mut pyro, &proposals) {
            if observations.len() >= 2 {
                Some(
                    predict_pyro(pyro, step, task, &observations)
                        .await
                        .unwrap_or_else(|error| json!({"error":format!("{error:#}")})),
                )
            } else {
                None
            }
        } else {
            None
        };
        let instructions = if task.design.is_feynman() {
            "At step > 0, provide predictions for all held-out inputs. On the final step also provide law as a Lisp expression using inputs and arithmetic (+ - * / ^ exp log if >=), and regime_split_z as a number or null."
        } else {
            "At step > 0, provide predictions for all held-out inputs. Predictive sigma is the standard deviation of a future observation."
        };
        let action_rule = if task.design.is_feynman() {
            "When final=false, choose one remaining candidate."
        } else {
            "When final=false, choose a remaining candidate index or give next_input as an object containing x within the stated bounds."
        };
        let prompt = json!({
            "task":task.design.describe(),"step":step,"trial_budget":eval.options.budget,"final":final_step,
            "instructions":format!("{instructions} {action_rule} Use the order of the held-out inputs for predictions."),
            "response":{"next_index":"available integer index or null","next_input":"optional input object","predictions":[{"mean":"number","sigma":"positive number"}],"law":"expression or null","regime_split_z":"number or null"},
            "candidates":remaining.iter().map(|&i|json!({"index":i,"input":task.candidates[i].action})).collect::<Vec<_>>(),
            "held_out":task.held_out.iter().map(|point|&point.action).collect::<Vec<_>>(),
            "state":ground::arm_state(arm,&history,&graph)?,
            "eidos":proposals.as_ref().map(|p| &p.state),"pyro":pyro_result,
        });
        let response: Response = respond(eval,&prompt,|| {
            let guess = if observations.is_empty() {0.} else {mean(&observations.iter().map(|o|o.outcome).collect::<Vec<_>>())};
            let forecasts = proposals.as_ref().map(|p|p.predictive.clone()).unwrap_or_else(||vec![Predictive{mean:guess,sigma:scale};truth.held_out.len()]);
            json!({"next_index":proposals.as_ref().and_then(|p|p.ranked.first()).or_else(|| remaining.first()),
                "predictions":forecasts,"law":format!("{guess}")})
        }).await?;
        let mut trace =
            json!({"step":step,"eidos":proposals.as_ref().map(|p| &p.state),"pyro":pyro_result});
        if step > 0 {
            let predictions = response
                .predictions
                .as_deref()
                .context("missing held-out forecasts")?;
            ground::verify_predictions(predictions, truth.held_out.len())?;
            let (rmse, nll, r2) = scores(predictions, truth.held_out);
            curve.push(rmse);
            trace["held_out"] = json!({"rmse":rmse,"nll":nll,"r2":r2,"predictions":predictions});
            if final_step {
                if task.design.is_feynman() {
                    let (recovery, law_ood_rmse) = recover_law(task, &response, &truth);
                    report.metrics.insert("ood_rmse".into(), rmse);
                    report.metrics.insert("ood_r2".into(), r2);
                    report
                        .metrics
                        .insert("symbolic_law_recovery".into(), recovery);
                    let correct_split = if matches!(task.design, Design::Phase) {
                        response
                            .regime_split_z
                            .is_some_and(|split| (split - 0.25).abs() <= 0.15)
                    } else {
                        response.regime_split_z.is_none()
                    };
                    report
                        .metrics
                        .insert("regime_split_detection".into(), f64::from(correct_split));
                    if let Some(value) = law_ood_rmse {
                        report.metrics.insert("law_ood_rmse".into(), value);
                    }
                    trace["law"] = json!({"expression":response.law,"regime_split_z":response.regime_split_z,"recovered":recovery});
                } else {
                    report.metrics.insert("held_out_rmse".into(), rmse);
                    report.metrics.insert("held_out_nll".into(), nll);
                    let auc = if curve.len() == 1 {
                        curve[0]
                    } else {
                        curve.windows(2).map(|w| (w[0] + w[1]) / 2.).sum::<f64>()
                            / (curve.len() - 1) as f64
                    };
                    report
                        .metrics
                        .insert("sample_efficiency_auc_rmse".into(), auc);
                }
                report.metrics.insert(
                    "oracle_failure_rate".into(),
                    failures as f64 / eval.options.budget as f64,
                );
                report.trace.push(trace);
                break;
            }
        }
        let point = if let Some(index) = response.next_index {
            let position = remaining
                .iter()
                .position(|&i| i == index)
                .context("next_index is not an available candidate")?;
            remaining.remove(position);
            task.candidates[index].clone()
        } else {
            ensure!(
                !task.design.is_feynman(),
                "Feynman queries must select a candidate index"
            );
            let action = response
                .next_input
                .context("missing next_index or next_input")?;
            task.design.custom_boxing_input(action, fixture)?
        };
        let outcome = worker.measure(step, &point.action).await;
        let row = match &outcome {
            Ok((value, sigma)) => {
                json!({"step":step+1,"input":point.action,"value":value,"oracle_sigma":sigma})
            }
            Err(error) => {
                json!({"step":step+1,"input":point.action,"infra_error":format!("{error:#}")})
            }
        };
        let evidence = graph.record(
            step,
            &row,
            outcome
                .as_ref()
                .map(|m| m.0)
                .map_err(|_| "oracle call failed"),
        )?;
        if let Ok((value, _)) = outcome {
            observations.push(Observation {
                features: point.features.clone(),
                outcome: value,
                evidence,
            });
        } else {
            failures += 1;
        }
        trace["observation"] = json!({"evidence_id":evidence,"record":row});
        history.push(row);
        report.trace.push(trace);
    }
    ensure!(!observations.is_empty(), "no successful oracle queries");
    Ok(())
}

async fn predict_pyro(
    worker: &mut Worker,
    step: usize,
    task: &Task,
    observations: &[Observation],
) -> Result<Value> {
    ensure!(
        Path::new(&adapters().join(".venv/bin/python")).is_file(),
        "Pyro requires adapters/.venv/bin/python"
    );
    let response = worker.request(json!({"version":1,"id":step,"op":"fit_and_predict","family":"linear",
        "steps":120,"num_samples":128,"seed":task.seed,
        "observations":observations.iter().map(|o|json!({"x":o.features[0],"y":o.outcome})).collect::<Vec<_>>(),
        "queries":task.held_out.iter().map(|point|point.features[0]).collect::<Vec<_>>() })).await?;
    Ok(response["result"].clone())
}

fn recover_law(task: &Task, response: &Response, truth: &References<'_>) -> (f64, Option<f64>) {
    let result = || -> Result<(f64, f64)> {
        let law = response.law.as_deref().context("missing symbolic law")?;
        ensure!(law.len() <= 2048, "symbolic law too long");
        let law = Expr::parse(law)?;
        let mut errors = Vec::new();
        for (point, expected) in task
            .held_out
            .iter()
            .chain(&task.law_probe)
            .zip(truth.held_out.iter().chain(truth.law))
        {
            let inputs: Inputs = serde_json::from_value(point.action.clone())?;
            let value = law.eval(&inputs, &|_, _| {
                anyhow::bail!("external calls are unavailable")
            })?;
            ensure!(value.abs() <= 1e12, "unbounded symbolic prediction");
            errors.push(((value - expected).powi(2), 1e-4 * (1. + expected.abs())));
        }
        let recovered = errors
            .iter()
            .all(|&(square, tolerance)| square.sqrt() <= tolerance);
        let rmse = (errors
            .iter()
            .take(truth.held_out.len())
            .map(|error| error.0)
            .sum::<f64>()
            / truth.held_out.len() as f64)
            .sqrt();
        Ok((f64::from(recovered), rmse))
    };
    result().map_or((0., None), |(score, rmse)| (score, Some(rmse)))
}
