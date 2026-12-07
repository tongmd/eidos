use crate::{graph::AbstractionGraph, ir::*};
use anyhow::{Context, Result, bail, ensure};
use std::collections::BTreeMap;

pub fn agrees(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * a.abs().max(b.abs()).max(1.0)
}

pub fn log_likelihood(model: &NoiseModel, mean: f64, outcome: f64) -> Result<f64> {
    ensure!(
        mean.is_finite() && outcome.is_finite(),
        "nonfinite measurement"
    );
    Ok(match model {
        NoiseModel::Exact => {
            if agrees(mean, outcome) {
                0.0
            } else {
                f64::NEG_INFINITY
            }
        }
        NoiseModel::Gaussian { sigma } => {
            ensure!(
                sigma.is_finite() && *sigma > 0.0,
                "Gaussian sigma must be positive"
            );
            -0.5 * ((outcome - mean) / sigma).powi(2)
                - sigma.ln()
                - 0.5 * std::f64::consts::TAU.ln()
        }
        NoiseModel::Bernoulli { flip_prob } => {
            ensure!(
                (0.0..=1.0).contains(flip_prob)
                    && matches!(mean, 0.0 | 1.0)
                    && matches!(outcome, 0.0 | 1.0),
                "Bernoulli requires binary values and a valid flip probability"
            );
            if mean == outcome {
                (-flip_prob).ln_1p()
            } else {
                flip_prob.ln()
            }
        }
        NoiseModel::Poisson => {
            ensure!(
                mean >= 0.0 && outcome >= 0.0 && outcome.fract() == 0.0,
                "invalid Poisson rate or count"
            );
            if mean == 0.0 {
                if outcome == 0.0 {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            } else {
                outcome * mean.ln() - mean - libm::lgamma(outcome + 1.0)
            }
        }
        NoiseModel::Custom(_) => bail!("custom noise needs an evaluator adapter"),
    })
}

/// Broad residual model. Continuous measurements use a Cauchy density,
/// counts use a geometric distribution, and binary outcomes are uniform.
pub fn residual_log_likelihood(model: &NoiseModel, outcome: f64, scale: f64) -> f64 {
    match model {
        NoiseModel::Gaussian { .. } => {
            -(std::f64::consts::PI * scale).ln() - 2.0 * (outcome / scale).hypot(1.0).ln()
        }
        NoiseModel::Bernoulli { .. } => -std::f64::consts::LN_2,
        NoiseModel::Poisson => -(1.0 + scale).ln() - outcome * scale.recip().ln_1p(),
        _ => 0.0,
    }
}

#[derive(Clone, Copy)]
pub struct Evaluator {
    pub residual_scale: f64,
}
impl Default for Evaluator {
    fn default() -> Self {
        Self {
            residual_scale: 10.0,
        }
    }
}
impl Evaluator {
    pub fn evaluate(
        &self,
        graph: &AbstractionGraph,
        question: &Question,
        obs: &Observation,
        artifacts: &[ContentHash],
    ) -> Vec<Feedback> {
        let make = |verdict| Feedback {
            question_id: question.id,
            observation: Some(obs.clone()),
            verdict,
            artifacts: artifacts.to_vec(),
        };
        let Some(y) = obs.outcome.number() else {
            return vec![make(Verdict::ExecutionError(
                "outcome is not numeric".into(),
            ))];
        };
        let mut feedback = Vec::new();
        let mut likelihoods = BTreeMap::new();
        for &id in &question.target_abstractions {
            let prediction = graph.predict(id, &obs.intervention).and_then(|p| {
                p.map(|mean| log_likelihood(&obs.noise_model, mean, y))
                    .transpose()
                    .context("prediction failed")
            });
            match prediction {
                Ok(Some(ll)) if obs.noise_model == NoiseModel::Exact => {
                    feedback.push(make(if ll.is_finite() {
                        Verdict::Verified { abstraction_id: id }
                    } else {
                        Verdict::Falsified {
                            abstraction_id: id,
                            counterexample: obs.intervention.clone(),
                            reason: "observed result disagrees with in-scope prediction".into(),
                        }
                    }));
                }
                Ok(Some(ll)) => {
                    likelihoods.insert(id, ll.is_finite().then_some(ll));
                }
                Ok(None) => {}
                Err(e) => feedback.push(make(Verdict::ExecutionError(format!("{id}: {e:#}")))),
            }
        }
        if !likelihoods.is_empty() {
            let residual = residual_log_likelihood(&obs.noise_model, y, self.residual_scale);
            if residual.is_finite() {
                feedback.push(make(Verdict::Probabilistic {
                    log_likelihoods: likelihoods,
                    residual_log_likelihood: residual,
                }));
            } else {
                feedback.push(make(Verdict::ExecutionError(
                    "invalid residual likelihood".into(),
                )));
            }
        }
        feedback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn likelihoods_cover_all_builtin_models() {
        assert_eq!(
            log_likelihood(&NoiseModel::Exact, 1., 2.).unwrap(),
            f64::NEG_INFINITY
        );
        assert!(
            (log_likelihood(&NoiseModel::Gaussian { sigma: 1. }, 0., 0.).unwrap()
                + 0.9189385332046727)
                .abs()
                < 1e-12
        );
        assert_eq!(
            log_likelihood(&NoiseModel::Bernoulli { flip_prob: 0.25 }, 0., 1.)
                .unwrap()
                .exp(),
            0.25
        );
        assert_eq!(log_likelihood(&NoiseModel::Poisson, 0., 0.).unwrap(), 0.);
        assert!(
            (log_likelihood(&NoiseModel::Poisson, 2., 1.).unwrap() - (2f64.ln() - 2.)).abs()
                < 1e-12
        );
    }
}
