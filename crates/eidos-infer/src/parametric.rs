use crate::Prediction;
use anyhow::{Result, ensure};
use eidos_core::stats::log_sum_exp;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Normal};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BetaBernoulli {
    pub alpha: f64,
    pub beta: f64,
}

impl BetaBernoulli {
    pub fn update(self, outcomes: &[bool]) -> Result<(Self, f64)> {
        ensure!(
            positive(self.alpha) && positive(self.beta),
            "invalid beta prior"
        );
        let mut posterior = self;
        let mut evidence = 0.0;
        for &outcome in outcomes {
            let count = if outcome {
                posterior.alpha
            } else {
                posterior.beta
            };
            evidence += count.ln() - log_sum_exp(&[posterior.alpha.ln(), posterior.beta.ln()]);
            if outcome {
                posterior.alpha += 1.0;
            } else {
                posterior.beta += 1.0;
            }
        }
        Ok((posterior, evidence))
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormalInverseGamma {
    pub mean: f64,
    pub precision: f64,
    pub shape: f64,
    pub scale: f64,
}

impl NormalInverseGamma {
    pub fn update(self, observations: &[f64]) -> Result<(Self, f64)> {
        ensure!(
            self.mean.is_finite()
                && positive(self.precision)
                && positive(self.shape)
                && positive(self.scale),
            "invalid normal-inverse-gamma prior"
        );
        let mut posterior = self;
        let mut evidence = 0.0;
        for &value in observations {
            ensure!(value.is_finite(), "nonfinite observation");
            let delta = value - posterior.mean;
            let precision = posterior.precision + 1.0;
            let shape = posterior.shape + 0.5;
            let scale = posterior.scale + 0.5 * (posterior.precision / precision) * delta.powi(2);
            let mean = posterior.mean + delta / precision;
            evidence += libm::lgamma(shape)
                - libm::lgamma(posterior.shape)
                - posterior.shape * ((scale - posterior.scale) / posterior.scale).ln_1p()
                - 0.5
                    * (scale.ln()
                        + posterior.precision.recip().ln_1p()
                        + std::f64::consts::TAU.ln());
            ensure!(
                evidence.is_finite() && mean.is_finite(),
                "normal-inverse-gamma update overflow"
            );
            posterior = Self {
                mean,
                precision,
                shape,
                scale,
            };
        }
        Ok((posterior, evidence))
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GaussianPrior {
    pub mean: f64,
    pub sigma: f64,
}

#[derive(Debug, Clone)]
pub struct GaussianObservation {
    pub inputs: Vec<f64>,
    pub outcome: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Particle {
    pub parameters: Vec<f64>,
    pub weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ImportancePosterior {
    pub particles: Vec<Particle>,
    pub log_evidence: f64,
    pub effective_sample_size: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ImportanceOutcome {
    Updated(ImportancePosterior),
    EstimatorCollapse { effective_sample_size: f64 },
}

#[derive(Debug, Clone, Copy)]
pub struct ImportanceConfig {
    pub particles: usize,
    pub min_ess: f64,
    pub seed: u64,
}

impl ImportancePosterior {
    /// Moment-matched latent prediction; measurement noise is handled by `NoiseModel`.
    pub fn predict(
        &self,
        inputs: &[f64],
        model: impl Fn(&[f64], &[f64]) -> f64,
    ) -> Result<Prediction> {
        let predictions: Vec<_> = self
            .particles
            .iter()
            .map(|particle| (particle.weight, model(&particle.parameters, inputs)))
            .collect();
        ensure!(
            predictions.iter().all(|(_, value)| value.is_finite()),
            "nonfinite model prediction"
        );
        let mean: f64 = predictions
            .iter()
            .map(|(weight, value)| weight * value)
            .sum();
        let variance: f64 = predictions
            .iter()
            .map(|(weight, value)| weight * (value - mean).powi(2))
            .sum();
        if variance == 0.0 {
            Prediction::Point(crate::Value::Float(mean)).canonical()
        } else {
            Prediction::Gaussian {
                mean,
                sigma: variance.sqrt(),
            }
            .canonical()
        }
    }
}

pub fn gaussian_linear(
    priors: &[GaussianPrior],
    observations: &[GaussianObservation],
    sigma: f64,
    config: ImportanceConfig,
) -> Result<ImportanceOutcome> {
    ensure!(
        observations
            .iter()
            .all(|row| row.inputs.len() == priors.len()),
        "linear input dimension mismatch"
    );
    gaussian_parametric(priors, observations, sigma, config, |parameters, inputs| {
        parameters
            .iter()
            .zip(inputs)
            .map(|(parameter, input)| parameter * input)
            .sum()
    })
}

/// Uses the prior as the importance proposal; collapsed estimates carry no likelihood.
pub fn gaussian_parametric(
    priors: &[GaussianPrior],
    observations: &[GaussianObservation],
    sigma: f64,
    config: ImportanceConfig,
    model: impl Fn(&[f64], &[f64]) -> f64 + Sync,
) -> Result<ImportanceOutcome> {
    ensure!(
        positive(sigma)
            && !priors.is_empty()
            && config.particles >= 2
            && (2.0..=config.particles as f64).contains(&config.min_ess),
        "invalid importance configuration"
    );
    ensure!(
        observations
            .iter()
            .all(|row| row.outcome.is_finite() && row.inputs.iter().all(|value| value.is_finite())),
        "nonfinite observation"
    );
    let priors = priors
        .iter()
        .map(|prior| {
            ensure!(
                prior.mean.is_finite() && positive(prior.sigma),
                "invalid Gaussian prior"
            );
            Ok(Normal::new(prior.mean, prior.sigma)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let normalizer = sigma.ln() + 0.5 * std::f64::consts::TAU.ln();
    let samples = (0..config.particles)
        .into_par_iter()
        .map(|index| {
            let mut rng = ChaCha8Rng::seed_from_u64(config.seed);
            rng.set_stream(index as u64);
            let parameters: Vec<_> = priors.iter().map(|prior| prior.sample(&mut rng)).collect();
            let score = observations
                .iter()
                .map(|row| {
                    let prediction = model(&parameters, &row.inputs);
                    ensure!(prediction.is_finite(), "nonfinite model output");
                    Ok(-0.5 * ((row.outcome - prediction) / sigma).powi(2) - normalizer)
                })
                .sum::<Result<f64>>()?;
            ensure!(
                score.is_finite() || score == f64::NEG_INFINITY,
                "invalid particle score"
            );
            Ok((parameters, score))
        })
        .collect::<Result<Vec<_>>>()?;
    let max = samples
        .iter()
        .map(|(_, score)| *score)
        .fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return Ok(ImportanceOutcome::EstimatorCollapse {
            effective_sample_size: 0.0,
        });
    }
    let sum: f64 = samples.iter().map(|(_, score)| (score - max).exp()).sum();
    let particles: Vec<_> = samples
        .into_iter()
        .map(|(parameters, score)| Particle {
            parameters,
            weight: (score - max).exp() / sum,
        })
        .collect();
    let effective_sample_size = particles
        .iter()
        .map(|particle| particle.weight.powi(2))
        .sum::<f64>()
        .recip()
        .min(config.particles as f64);
    if effective_sample_size + 1e-9 < config.min_ess {
        return Ok(ImportanceOutcome::EstimatorCollapse {
            effective_sample_size,
        });
    }
    let log_evidence = max + (sum / config.particles as f64).ln();
    ensure!(log_evidence.is_finite(), "marginal likelihood overflow");
    Ok(ImportanceOutcome::Updated(ImportancePosterior {
        particles,
        log_evidence,
        effective_sample_size,
    }))
}

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}
