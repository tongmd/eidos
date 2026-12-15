use crate::{
    core::{
        expr::Expr,
        ir::{ContentHash, Inputs, NoiseModel, Value, input},
        stats::{self, FamilyMember, Prediction},
    },
    ledger::Ledger,
    oracle::Measurement,
};
use anyhow::{Context, Result, ensure};
use eidos_sandbox::{Compiled, Language, Sandbox};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::Arc};

pub const VERSION: u32 = 1;
pub const MILLIS: f64 = 1000.0;

pub fn hash(domain: &str, value: &impl Serialize) -> Result<ContentHash> {
    let mut hasher =
        blake3::Hasher::new_derive_key(&format!("Eidos v0.2 canonical {domain} v{VERSION}"));
    hasher.update(&serde_json::to_vec(value)?);
    Ok(ContentHash(*hasher.finalize().as_bytes()))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Theory {
    pub version: u32,
    pub lang: Language,
    pub source_code: String,
    pub rationale: String,
    pub parent_id: Option<ContentHash>,
    pub wasm: Vec<u8>,
    pub canonical: Vec<u8>,
    pub code_bits: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Observation {
    pub trial_id: ContentHash,
    pub step: usize,
    pub intervention: Inputs,
    pub measurement: Measurement,
    pub cost_units: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub action: Inputs,
    pub cost_units: u64,
    pub observation: Option<ContentHash>,
    pub error: Option<String>,
}
impl Trial {
    pub fn pending(&self) -> bool {
        self.observation.is_none() && self.error.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Regression {
    pub prediction: Option<Prediction>,
    pub log_likelihood: Option<f64>,
    pub hard: bool,
    pub error: Option<String>,
}

impl Regression {
    fn scientific_ll(&self) -> f64 {
        if self.hard {
            f64::NEG_INFINITY
        } else if self.error.is_some() {
            0.0
        } else {
            self.log_likelihood.unwrap_or(0.0)
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Evaluation {
    pub probes: Vec<Option<Prediction>>,
    pub rows: Vec<(ContentHash, Regression)>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub theory_id: ContentHash,
    pub code_bits: f64,
    pub total_log_likelihood: Option<f64>,
    pub mdl_score: Option<f64>,
    pub log_posterior: Option<f64>,
    pub hard_counterexamples: Vec<ContentHash>,
    pub worst_residuals: Vec<(ContentHash, Option<f64>)>,
    pub execution_errors: usize,
}

#[derive(Clone)]
pub struct ActiveTheory {
    pub theory: Arc<Theory>,
    pub compiled: Arc<Compiled>,
    pub evaluation: Arc<Evaluation>,
}

#[derive(Clone)]
pub struct LabSnapshot {
    pub budget_units: u64,
    pub spent_units: u64,
    pub observations: Vec<(ContentHash, Arc<Observation>)>,
    pub trials: BTreeMap<ContentHash, Trial>,
    pub theories: BTreeMap<ContentHash, ActiveTheory>,
    pub baseline_ll: f64,
    weights: Arc<[(ContentHash, f64)]>,
    reports: Arc<[EvalReport]>,
    baseline_log_posterior: f64,
}
impl LabSnapshot {
    pub fn new(budget_units: u64) -> Self {
        Self {
            budget_units,
            spent_units: 0,
            observations: vec![],
            trials: BTreeMap::new(),
            theories: BTreeMap::new(),
            baseline_ll: 0.0,
            weights: Arc::default(),
            reports: Arc::default(),
            baseline_log_posterior: 0.0,
        }
    }

    pub fn remaining(&self) -> f64 {
        (self.budget_units - self.spent_units) as f64 / MILLIS
    }

    fn family_weights(&self) -> (Vec<(ContentHash, f64)>, f64) {
        let members: Vec<_> = self
            .theories
            .par_iter()
            .map(|(&id, active)| {
                let eval = &active.evaluation;
                let behavior = if eval.probes.iter().all(Option::is_none)
                    && eval.rows.iter().all(|(_, r)| r.prediction.is_none())
                {
                    // With no overlapping evaluable inputs only byte identity is evidence of equivalence.
                    serde_json::to_vec(&(0_u8, &active.theory.canonical))
                        .expect("serializable canonical theory")
                } else {
                    serde_json::to_vec(&(
                        1_u8,
                        &eval.probes,
                        eval.rows
                            .iter()
                            .filter(|(_, r)| r.error.is_none() || r.hard)
                            .map(|(_, r)| &r.prediction)
                            .collect::<Vec<_>>(),
                    ))
                    .expect("validated predictive laws")
                };
                let likelihood = eval.rows.iter().map(|(_, r)| r.scientific_ll()).sum();
                FamilyMember {
                    id,
                    behavior,
                    code_bits: active.theory.code_bits,
                    likelihood,
                }
            })
            .collect();
        // When every theory failed to execute, even the escape model must stay
        // neutral. Otherwise a row of failures silently reweights all families.
        let baseline = if self
            .theories
            .values()
            .any(|a| a.evaluation.rows.iter().any(|(_, r)| r.error.is_some()))
        {
            self.observations
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    self.theories.values().any(|a| {
                        a.evaluation
                            .rows
                            .get(*i)
                            .is_some_and(|(_, r)| r.error.is_none() || r.hard)
                    })
                })
                .map(|(_, (_, obs))| {
                    stats::baseline_log_prob(&obs.measurement.noise_model, &obs.measurement.outcome)
                        .expect("validated measurement")
                })
                .sum()
        } else {
            self.baseline_ll
        };
        stats::family_posterior(&members, baseline)
    }

    pub fn reports(&self) -> (&[EvalReport], f64) {
        (&self.reports, self.baseline_log_posterior.exp())
    }

    pub fn model_set_failure(&self) -> bool {
        !self.reports.is_empty()
            && self
                .reports
                .iter()
                .all(|r| r.total_log_likelihood.is_none())
    }

    pub(crate) fn refresh_reports(&mut self) {
        let (weights, baseline) = self.family_weights();
        let posterior: BTreeMap<_, _> = weights.iter().copied().collect();
        let mut reports: Vec<_> = self
            .theories
            .par_iter()
            .map(|(&id, a)| {
                let ll: f64 = a
                    .evaluation
                    .rows
                    .iter()
                    .map(|(_, r)| r.scientific_ll())
                    .sum();
                let ll = ll.is_finite().then_some(ll);
                let mut worst = a
                    .evaluation
                    .rows
                    .iter()
                    .filter(|(_, row)| row.error.is_none() || row.hard)
                    .map(|(id, row)| (*id, row.log_likelihood))
                    .collect::<Vec<_>>();
                worst.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                worst.truncate(8);
                EvalReport {
                    theory_id: id,
                    code_bits: a.theory.code_bits,
                    total_log_likelihood: ll,
                    mdl_score: ll.map(|l| a.theory.code_bits - l / std::f64::consts::LN_2),
                    log_posterior: posterior.get(&id).copied().filter(|p| p.is_finite()),
                    hard_counterexamples: a
                        .evaluation
                        .rows
                        .iter()
                        .filter(|(_, r)| r.hard)
                        .map(|(id, _)| *id)
                        .collect(),
                    worst_residuals: worst,
                    execution_errors: a
                        .evaluation
                        .rows
                        .iter()
                        .filter(|(_, r)| r.error.is_some())
                        .count(),
                }
            })
            .collect();
        reports.sort_by(|a, b| {
            b.log_posterior
                .partial_cmp(&a.log_posterior)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.theory_id.cmp(&b.theory_id))
        });
        self.weights = weights.into();
        self.reports = reports.into();
        self.baseline_log_posterior = baseline;
    }
}

fn probes() -> Vec<Inputs> {
    let xs = [-8.0, -2.0, -1.0, -0.25, 0.0, 0.25, 1.0, 2.0, 8.0];
    std::iter::once(Inputs::new())
        .chain(xs.into_iter().map(input))
        .chain(xs.into_iter().map(|x| {
            ["x", "y", "z", "t", "n", "a", "b", "u", "v"]
                .into_iter()
                .enumerate()
                .map(|(i, key)| (key.into(), Value::Float(x + i as f64 / 8.0)))
                .collect()
        }))
        .collect()
}

fn regress(compiled: &Compiled, obs: &Observation) -> Regression {
    let prediction = match compiled.predict(&obs.intervention) {
        Ok(prediction) => prediction,
        Err(err) => {
            return Regression {
                prediction: None,
                log_likelihood: None,
                hard: false,
                error: Some(format!("{err:#}")),
            };
        }
    };
    let measurement = &obs.measurement;
    match prediction.log_prob(&measurement.noise_model, &measurement.outcome) {
        Ok(log) => {
            let outlier = match (&measurement.noise_model, &prediction) {
                (NoiseModel::Gaussian { sigma }, Prediction::Point(v)) => v
                    .number()
                    .zip(measurement.outcome.number())
                    .is_some_and(|(mean, y)| ((y - mean) / sigma).abs() > 5.0),
                (
                    NoiseModel::Gaussian { sigma },
                    Prediction::Gaussian {
                        mean,
                        sigma: predicted,
                    },
                ) => measurement
                    .outcome
                    .number()
                    .is_some_and(|y| ((y - mean) / sigma.hypot(*predicted)).abs() > 5.0),
                _ => false,
            };
            Regression {
                prediction: Some(prediction),
                log_likelihood: log.is_finite().then_some(log),
                hard: log == f64::NEG_INFINITY || outlier,
                error: None,
            }
        }
        Err(err) => Regression {
            prediction: Some(prediction),
            log_likelihood: None,
            hard: false,
            error: Some(format!("{err:#}")),
        },
    }
}

#[derive(Clone)]
pub struct Kernel {
    pub ledger: Ledger,
    sandbox: Sandbox,
}

#[derive(Debug, Deserialize)]
pub struct Submit {
    pub source_code: String,
    #[serde(default)]
    pub lang: Language,
    #[serde(default)]
    pub parent_id: Option<ContentHash>,
    #[serde(default)]
    pub rationale: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Candidate {
    pub action: Inputs,
    #[serde(default = "unit_cost")]
    pub estimated_cost: f64,
    #[serde(default = "exact")]
    pub noise_model: NoiseModel,
}
fn unit_cost() -> f64 {
    1.0
}
fn exact() -> NoiseModel {
    NoiseModel::Exact
}

#[derive(Debug, Serialize)]
pub struct Ranked {
    pub action: Inputs,
    pub estimated_cost: f64,
    pub expected_info_gain: f64,
    pub info_gain_per_cost: f64,
    pub predicted_disagreement: usize,
}

pub fn units(cost: f64) -> Result<u64> {
    let scaled = cost * MILLIS;
    ensure!(
        scaled.is_finite()
            && scaled >= 1.0
            && scaled <= (1_u64 << 52) as f64
            && (scaled - scaled.round()).abs() <= 1e-8,
        "cost must be positive with at most three decimal places"
    );
    Ok(scaled.round() as u64)
}

impl Kernel {
    pub fn new(ledger: Ledger) -> Self {
        let sandbox = ledger.sandbox().clone();
        Self { ledger, sandbox }
    }

    pub async fn submit(&self, request: Submit) -> Result<ContentHash> {
        let kernel = self.clone();
        let (theory, compiled, predictions) = tokio::task::spawn_blocking(move || {
            ensure!(request.rationale.len() <= 32768, "rationale exceeds 32 KiB");
            let (wasm, canonical, compiled) =
                kernel.sandbox.author(request.lang, &request.source_code)?;
            let mut literals = 0;
            if request.lang == Language::Expr {
                Expr::parse(&request.source_code)?.visit(&mut |e| {
                    if matches!(e, Expr::Atom(x) if x.parse::<f64>().is_ok()) {
                        literals += 8;
                    }
                });
            } else {
                literals = eidos_sandbox::literal_bytes(&wasm)?;
            }
            let code_bits = stats::code_bits(&canonical, literals)?;
            let theory = Theory {
                version: VERSION,
                lang: request.lang,
                source_code: request.source_code,
                rationale: request.rationale,
                parent_id: request.parent_id,
                wasm,
                canonical,
                code_bits,
            };
            let predictions: Vec<_> = probes()
                .par_iter()
                .map(|query| compiled.predict(query))
                .collect();
            let successes = predictions.iter().any(Result::is_ok);
            let probes: Vec<_> = predictions.into_iter().map(Result::ok).collect();
            Ok::<_, anyhow::Error>((Arc::new(theory), Arc::new(compiled), (successes, probes)))
        })
        .await??;
        let id = hash("theory", &theory.as_ref())?;
        loop {
            let snapshot = self.ledger.view();
            if snapshot.lab.theories.contains_key(&id) {
                return Ok(id);
            }
            let program = compiled.clone();
            let observations = snapshot.lab.observations.clone();
            let rows: Vec<_> = tokio::task::spawn_blocking(move || {
                observations
                    .par_iter()
                    .map(|(id, obs)| (*id, regress(&program, obs)))
                    .collect()
            })
            .await?;
            ensure!(
                rows.iter().all(|(_, r)| r.error.is_none()),
                "ExecutionError on historical observation: {}",
                rows.iter()
                    .find_map(|(_, r)| r.error.as_deref())
                    .unwrap_or_default()
            );
            ensure!(
                predictions.0 || !rows.is_empty(),
                "ExecutionError on every validation probe; use shared inputs (x, y, z, t, n, a, b, u, v) or seed observations first"
            );
            let evaluation = Arc::new(Evaluation {
                probes: predictions.1.clone(),
                rows,
            });
            let mutation = crate::ledger::Mutation::Submit {
                id,
                active: ActiveTheory {
                    theory: theory.clone(),
                    compiled: compiled.clone(),
                    evaluation,
                },
            };
            match self.ledger.mutate(mutation).await {
                Err(e) if e.is::<crate::ledger::Stale>() => continue,
                result => {
                    result?;
                    return Ok(id);
                }
            }
        }
    }

    pub async fn reserve(
        &self,
        action: Inputs,
        cost_units: u64,
        key: Option<&str>,
    ) -> Result<ContentHash> {
        action.values().try_for_each(stats::validate_value)?;
        ensure!(
            serde_json::to_vec(&action)?.len() <= 32768,
            "experiment action exceeds 32 KiB"
        );
        let id = if let Some(key) = key {
            ensure!(
                !key.is_empty() && key.len() <= 256,
                "invalid idempotency key"
            );
            hash("trial-key", &key)?
        } else {
            // The writer assigns a cursor-based identifier to unkeyed requests.
            ContentHash::default()
        };
        self.ledger
            .mutate(crate::ledger::Mutation::Reserve {
                id,
                trial: Trial {
                    action,
                    cost_units,
                    observation: None,
                    error: None,
                },
            })
            .await?
            .id
            .context("missing trial id")
    }

    pub async fn settle(
        &self,
        id: ContentHash,
        measurement: std::result::Result<Measurement, String>,
    ) -> Result<()> {
        let measurement = measurement.and_then(|measurement| {
            stats::baseline_log_prob(&measurement.noise_model, &measurement.outcome)
                .map(|_| measurement)
                .map_err(|e| e.to_string())
        });
        loop {
            let snapshot = self.ledger.view();
            let trial = snapshot.lab.trials.get(&id).context("unknown trial")?;
            if !trial.pending() {
                return Ok(());
            }
            let mutation = match &measurement {
                Ok(m) => {
                    let obs = Observation {
                        trial_id: id,
                        step: snapshot.lab.observations.len() + 1,
                        intervention: trial.action.clone(),
                        measurement: m.clone(),
                        cost_units: trial.cost_units,
                    };
                    let rows = tokio::task::spawn_blocking(move || {
                        let rows = snapshot
                            .lab
                            .theories
                            .par_iter()
                            .map(|(id, a)| (*id, regress(&a.compiled, &obs)))
                            .collect();
                        (obs, rows)
                    })
                    .await?;
                    crate::ledger::Mutation::Settle {
                        id,
                        obs: Box::new(rows.0),
                        rows: rows.1,
                    }
                }
                Err(error) => crate::ledger::Mutation::Fail {
                    id,
                    error: error.clone(),
                },
            };
            match self.ledger.mutate(mutation).await {
                Err(e) if e.is::<crate::ledger::Stale>() => continue,
                result => {
                    result?;
                    return Ok(());
                }
            }
        }
    }

    pub fn rank(&self, candidates: Vec<Candidate>) -> Result<Vec<Ranked>> {
        ensure!(candidates.len() <= 256, "too many candidates");
        let snapshot = self.ledger.view();
        let posterior = &snapshot.lab.weights;
        let baseline = snapshot.lab.baseline_log_posterior;
        let mut ranked = candidates
            .into_par_iter()
            .map(|candidate| {
                units(candidate.estimated_cost)?;
                let mut residual = baseline.exp();
                let mut available = Vec::new();
                let mut alternatives = std::collections::BTreeSet::new();
                for (id, weight) in posterior.iter() {
                    let p = weight.exp();
                    if p == 0.0 {
                        continue;
                    }
                    if let Ok(prediction) = snapshot.lab.theories[id]
                        .compiled
                        .predict(&candidate.action)
                    {
                        alternatives.insert(serde_json::to_vec(&prediction)?);
                        available.push((p, prediction));
                    } else {
                        residual += p;
                    }
                }
                let models = available
                    .iter()
                    .map(|(p, prediction)| (*p, prediction))
                    .collect::<Vec<_>>();
                let seed =
                    u64::from_le_bytes(hash("eig-seed", &candidate.action)?.0[..8].try_into()?);
                let eig = stats::eig(&models, residual, &candidate.noise_model, seed)?;
                Ok(Ranked {
                    action: candidate.action,
                    estimated_cost: candidate.estimated_cost,
                    expected_info_gain: eig,
                    info_gain_per_cost: eig / candidate.estimated_cost,
                    predicted_disagreement: alternatives.len(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        ranked.sort_by(|a, b| b.info_gain_per_cost.total_cmp(&a.info_gain_per_cost));
        Ok(ranked)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn failed_prediction_is_scientifically_neutral() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let k = Kernel::new(Ledger::open(dir.path().join("neutral.redb"))?);
        for source in ["x", "(* 2 x)"] {
            k.submit(serde_json::from_value(
                serde_json::json!({"source_code":source}),
            )?)
            .await?;
        }
        let mut lab = k.ledger.view().lab.clone();
        let before = lab.weights.clone();
        let active = lab.theories.values_mut().next().unwrap();
        Arc::make_mut(&mut active.evaluation).rows.push((
            ContentHash::default(),
            Regression {
                prediction: None,
                log_likelihood: None,
                hard: false,
                error: Some("timeout".into()),
            },
        ));
        lab.refresh_reports();
        assert_eq!(before, lab.weights);
        assert!(
            lab.reports
                .iter()
                .any(|r| r.execution_errors == 1 && r.total_log_likelihood == Some(0.0))
        );
        Ok(())
    }

    #[tokio::test]
    async fn all_predictions_fail_without_moving_escape_mass() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let k = Kernel::new(Ledger::open(dir.path().join("infra.redb"))?);
        for source in ["x", "(* 2 x)"] {
            k.submit(serde_json::from_value(
                serde_json::json!({"source_code":source}),
            )?)
            .await?;
        }
        let old = k.ledger.view();
        let run = k.reserve(Inputs::new(), 1, None).await?;
        k.settle(
            run,
            Ok(Measurement {
                outcome: Value::Float(42.),
                noise_model: NoiseModel::Exact,
            }),
        )
        .await?;
        let new = k.ledger.view();
        assert!(new.lab.reports.iter().all(|r| r.execution_errors == 1));
        assert_eq!(new.lab.weights, old.lab.weights);
        assert_eq!(
            new.lab.baseline_log_posterior,
            old.lab.baseline_log_posterior
        );
        Ok(())
    }

    #[tokio::test]
    async fn interrupted_reservation_replays_and_settles_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("episode.redb");
        let kernel = Kernel::new(Ledger::open_with_budget(&path, 1000)?);
        let trial = kernel.reserve(input(1.0), 1000, Some("request")).await?;
        assert!(kernel.ledger.view().lab.trials[&trial].pending());
        drop(kernel);

        let kernel = Kernel::new(Ledger::open(&path)?);
        assert_eq!(
            kernel.reserve(input(1.0), 1000, Some("request")).await?,
            trial
        );
        assert!(
            kernel
                .reserve(input(2.0), 1000, Some("request"))
                .await
                .is_err()
        );
        assert_eq!(
            kernel
                .reserve(input(2.0), 1000, None)
                .await
                .unwrap_err()
                .to_string(),
            "BudgetExhausted"
        );
        let result = Measurement {
            outcome: Value::Float(2.0),
            noise_model: NoiseModel::Exact,
        };
        let (first, repeated) = tokio::join!(
            kernel.settle(trial, Ok(result.clone())),
            kernel.settle(trial, Ok(result))
        );
        first?;
        repeated?;
        let state = kernel.ledger.view();
        assert_eq!(state.lab.spent_units, 1000);
        assert_eq!(state.lab.observations.len(), 1);
        assert_eq!(state.mutations, 2);
        Ok(())
    }
}
