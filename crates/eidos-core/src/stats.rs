use crate::{
    evaluator::{log_likelihood, residual_log_likelihood},
    ir::{ContentHash, NoiseModel, Value},
};
use anyhow::{Context, Result, bail, ensure};
use rand::{Rng, SeedableRng, distributions::WeightedIndex, prelude::Distribution};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Cauchy, Normal, Poisson};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Prediction {
    Point(Value),
    Gaussian { mean: f64, sigma: f64 },
    Categorical { probs: Vec<(Value, f64)> },
}

pub fn validate_value(value: &Value) -> Result<()> {
    match value {
        Value::Float(x) => ensure!(x.is_finite(), "nonfinite value"),
        Value::Vec(items) => items.iter().try_for_each(validate_value)?,
        Value::Map(items) => items.values().try_for_each(validate_value)?,
        _ => {}
    }
    Ok(())
}

fn canonical_value(value: &mut Value) {
    match value {
        Value::Float(x) if *x == 0.0 => *x = 0.0,
        Value::Vec(items) => items.iter_mut().for_each(canonical_value),
        Value::Map(items) => items.values_mut().for_each(canonical_value),
        _ => {}
    }
}

impl Prediction {
    pub fn canonical(self) -> Result<Self> {
        match self {
            Self::Point(mut value) => {
                validate_value(&value)?;
                canonical_value(&mut value);
                Ok(Self::Point(value))
            }
            Self::Gaussian { mean, sigma } => {
                ensure!(
                    mean.is_finite() && sigma.is_finite() && sigma > 0.0,
                    "invalid Gaussian prediction"
                );
                Ok(Self::Gaussian {
                    mean: if mean == 0.0 { 0.0 } else { mean },
                    sigma,
                })
            }
            Self::Categorical { probs } => {
                let mut ordered = BTreeMap::new();
                for (mut value, p) in probs {
                    validate_value(&value)?;
                    canonical_value(&mut value);
                    ensure!(
                        p.is_finite() && (0.0..=1.0).contains(&p),
                        "invalid categorical probability"
                    );
                    ensure!(
                        ordered
                            .insert(serde_json::to_vec(&value)?, (value, p))
                            .is_none(),
                        "duplicate category"
                    );
                }
                let total = ordered.values().map(|(_, p)| p).sum::<f64>();
                ensure!(
                    (total - 1.0).abs() <= 1e-12,
                    "categorical probabilities must sum to one"
                );
                let probs: Vec<_> = ordered
                    .into_values()
                    .filter(|(_, p)| *p > 0.0)
                    .map(|(v, p)| (v, p / total))
                    .collect();
                if let [(value, _)] = probs.as_slice() {
                    return Ok(Self::Point(value.clone()));
                }
                Ok(Self::Categorical { probs })
            }
        }
    }

    pub fn log_prob(&self, noise: &NoiseModel, outcome: &Value) -> Result<f64> {
        match self {
            Self::Point(value) => point_log_prob(value, noise, outcome),
            Self::Gaussian { mean, sigma } => {
                let NoiseModel::Gaussian { sigma: measurement } = noise else {
                    bail!("Gaussian prediction requires a continuous Gaussian measurement")
                };
                log_likelihood(
                    &NoiseModel::Gaussian {
                        sigma: sigma.hypot(*measurement),
                    },
                    *mean,
                    numeric(outcome)?,
                )
            }
            Self::Categorical { probs } => Ok(log_sum_exp(
                &probs
                    .iter()
                    .map(|(value, p)| Ok(p.ln() + point_log_prob(value, noise, outcome)?))
                    .collect::<Result<Vec<_>>>()?,
            )),
        }
    }

    fn sample(&self, noise: &NoiseModel, rng: &mut ChaCha8Rng) -> Result<Value> {
        match self {
            Self::Point(value) => sample_point(value, noise, rng),
            Self::Gaussian { mean, sigma } => {
                let NoiseModel::Gaussian { sigma: measurement } = noise else {
                    bail!("Gaussian prediction requires continuous measurement")
                };
                Ok(Value::Float(
                    Normal::new(*mean, sigma.hypot(*measurement))?.sample(rng),
                ))
            }
            Self::Categorical { probs } => {
                let index = WeightedIndex::new(probs.iter().map(|(_, p)| p))?.sample(rng);
                sample_point(&probs[index].0, noise, rng)
            }
        }
    }
}

fn numeric(value: &Value) -> Result<f64> {
    match value {
        Value::Int(x) => Ok(*x as f64),
        Value::Float(x) if x.is_finite() => Ok(*x),
        _ => bail!("expected numeric measurement"),
    }
}

fn binary(value: &Value) -> Result<f64> {
    match value {
        Value::Bool(x) => Ok(u8::from(*x).into()),
        _ => bail!("expected Boolean measurement"),
    }
}

fn count(value: &Value) -> Result<f64> {
    match value {
        Value::Int(x) if *x >= 0 => Ok(*x as f64),
        _ => bail!("expected nonnegative integer count"),
    }
}

fn point_log_prob(value: &Value, noise: &NoiseModel, outcome: &Value) -> Result<f64> {
    match noise {
        NoiseModel::Exact => Ok(if value == outcome {
            0.0
        } else {
            f64::NEG_INFINITY
        }),
        NoiseModel::Bernoulli { .. } => log_likelihood(noise, binary(value)?, binary(outcome)?),
        NoiseModel::Poisson => log_likelihood(noise, numeric(value)?, count(outcome)?),
        _ => log_likelihood(noise, numeric(value)?, numeric(outcome)?),
    }
}

fn sample_point(value: &Value, noise: &NoiseModel, rng: &mut ChaCha8Rng) -> Result<Value> {
    Ok(match noise {
        NoiseModel::Exact => value.clone(),
        NoiseModel::Gaussian { sigma } => {
            Value::Float(Normal::new(numeric(value)?, *sigma)?.sample(rng))
        }
        NoiseModel::Bernoulli { flip_prob } => {
            Value::Bool((binary(value)? == 1.0) ^ rng.gen_bool(*flip_prob))
        }
        NoiseModel::Poisson if numeric(value)? == 0.0 => Value::Int(0),
        NoiseModel::Poisson => Value::Int(Poisson::new(numeric(value)?)?.sample(rng) as i64),
        NoiseModel::Custom(_) => bail!("unsupported noise model"),
    })
}

pub fn validate_noise(noise: &NoiseModel) -> Result<()> {
    match noise {
        NoiseModel::Gaussian { sigma } => ensure!(
            sigma.is_finite() && *sigma > 0.0,
            "invalid Gaussian measurement sigma"
        ),
        NoiseModel::Bernoulli { flip_prob } => ensure!(
            (0.0..=1.0).contains(flip_prob),
            "invalid Bernoulli flip probability"
        ),
        NoiseModel::Custom(_) => bail!("unsupported noise model"),
        _ => {}
    }
    Ok(())
}

// The exact residual model draws a variant uniformly, then uses geometric
// lengths, uniform Unicode scalar values, and uniform finite float encodings.
// Map keys are drawn in shortlex order, conditioned on exceeding the last key.
fn exact_residual_bits(value: &Value) -> f64 {
    const SCALARS: f64 = (0x110000 - 0x800) as f64;
    let text = |n: usize| 1.0 + n as f64 * (1.0 + SCALARS.log2());
    6.0_f64.log2()
        + match value {
            Value::Bool(_) => 1.0,
            Value::Int(_) => 64.0,
            Value::Float(x) => (2.0 * 2047.0 * 2.0_f64.powi(52)).log2() - f64::from(*x == 0.0),
            Value::Str(s) => text(s.chars().count()),
            Value::Vec(items) => {
                1.0 + items
                    .iter()
                    .map(|v| 1.0 + exact_residual_bits(v))
                    .sum::<f64>()
            }
            Value::Map(items) => {
                let mut keys = items
                    .iter()
                    .map(|(k, v)| (k.chars().count(), k, v))
                    .collect::<Vec<_>>();
                keys.sort_unstable_by_key(|(len, k, _)| (*len, *k));
                let mut bits = 1.0 + keys.len() as f64;
                let mut log_tail = 0.0;
                for (len, key, value) in keys {
                    bits += text(len) + log_tail + exact_residual_bits(value);
                    let quantile = key.chars().rev().fold(1.0, |tail, c| {
                        let ordinal = u32::from(c) - if c >= '\u{e000}' { 0x800 } else { 0 };
                        (f64::from(ordinal) + tail) / SCALARS
                    });
                    log_tail = -(len as f64 + 1.0) + (2.0 - quantile).log2();
                }
                bits
            }
        }
}

pub fn baseline_log_prob(noise: &NoiseModel, value: &Value) -> Result<f64> {
    validate_noise(noise)?;
    validate_value(value)?;
    Ok(match noise {
        NoiseModel::Exact => -std::f64::consts::LN_2 * exact_residual_bits(value),
        NoiseModel::Gaussian { .. } => residual_log_likelihood(noise, numeric(value)?, 10.0),
        NoiseModel::Bernoulli { .. } => residual_log_likelihood(noise, binary(value)?, 10.0),
        _ => residual_log_likelihood(noise, count(value)?, 10.0),
    })
}

pub fn log_sum_exp(xs: &[f64]) -> f64 {
    let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if !max.is_finite() {
        return max;
    }
    max + xs.iter().map(|x| (x - max).exp()).sum::<f64>().ln()
}

pub struct FamilyMember {
    pub id: ContentHash,
    pub behavior: Vec<u8>,
    pub code_bits: f64,
    pub likelihood: f64,
}

pub fn family_posterior(
    members: &[FamilyMember],
    baseline_ll: f64,
) -> (Vec<(ContentHash, f64)>, f64) {
    let mut families: BTreeMap<&[u8], &FamilyMember> = BTreeMap::new();
    for member in members {
        let representative = families.entry(&member.behavior).or_insert(member);
        if (member.code_bits, member.id) < (representative.code_bits, representative.id) {
            *representative = member;
        }
    }
    let prior = |m: &FamilyMember| -0.005 * m.code_bits * std::f64::consts::LN_2;
    let prior_z = log_sum_exp(&families.values().map(|m| prior(m)).collect::<Vec<_>>());
    let baseline = if families.is_empty() {
        baseline_ll
    } else {
        0.1_f64.ln() + baseline_ll
    };
    let scores: Vec<_> = families
        .values()
        .map(|m| (m.id, 0.9_f64.ln() + prior(m) - prior_z + m.likelihood))
        .collect();
    let normalizer = log_sum_exp(
        &scores
            .iter()
            .map(|(_, s)| *s)
            .chain([baseline])
            .collect::<Vec<_>>(),
    );
    (
        scores
            .into_iter()
            .map(|(id, s)| (id, s - normalizer))
            .collect(),
        baseline - normalizer,
    )
}

pub fn eig(
    models: &[(f64, &Prediction)],
    baseline: f64,
    noise: &NoiseModel,
    seed: u64,
) -> Result<f64> {
    validate_noise(noise)?;
    let contribution = |y: &Value| -> Result<(Vec<f64>, f64, f64)> {
        let logs = models
            .iter()
            .map(|(_, p)| p.log_prob(noise, y))
            .collect::<Result<Vec<_>>>()?;
        let residual = baseline_log_prob(noise, y)?;
        let mixture = log_sum_exp(
            &logs
                .iter()
                .zip(models)
                .map(|(l, (w, _))| l + w.ln())
                .chain([residual + baseline.ln()])
                .collect::<Vec<_>>(),
        );
        Ok((logs, residual, mixture))
    };
    if matches!(noise, NoiseModel::Exact | NoiseModel::Bernoulli { .. }) {
        let mut support = BTreeMap::new();
        let mut insert = |v: &Value| -> Result<()> {
            support.insert(serde_json::to_vec(v)?, v.clone());
            Ok(())
        };
        if matches!(noise, NoiseModel::Bernoulli { .. }) {
            insert(&Value::Bool(false))?;
            insert(&Value::Bool(true))?;
        } else {
            for (_, prediction) in models {
                match prediction {
                    Prediction::Point(v) => insert(v)?,
                    Prediction::Categorical { probs } => {
                        probs.iter().try_for_each(|(v, _)| insert(v))?
                    }
                    _ => bail!("Gaussian prediction requires continuous measurement"),
                }
            }
        }
        let mut bits = 0.0;
        let mut remainder = 1.0;
        for value in support.values() {
            let (logs, residual, mixture) = contribution(value)?;
            remainder -= residual.exp();
            if mixture.is_finite() {
                bits += baseline * residual.exp() * (residual - mixture);
                bits += logs
                    .iter()
                    .zip(models)
                    .filter(|(l, (w, _))| l.is_finite() && *w > 0.0)
                    .map(|(l, (w, _))| w * l.exp() * (l - mixture))
                    .sum::<f64>();
            }
        }
        if baseline > 0.0 && matches!(noise, NoiseModel::Exact) {
            bits -= baseline * remainder.max(0.0) * baseline.ln();
        }
        return Ok((bits / std::f64::consts::LN_2).max(0.0));
    }
    let weights = WeightedIndex::new(models.iter().map(|(w, _)| *w).chain([baseline]))?;
    let samples = (0..256_u64)
        .into_par_iter()
        .map(|i| -> Result<f64> {
            let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(i));
            let index = weights.sample(&mut rng);
            let y = if let Some((_, p)) = models.get(index) {
                p.sample(noise, &mut rng)?
            } else if matches!(noise, NoiseModel::Gaussian { .. }) {
                Value::Float(Cauchy::new(0.0, 10.0)?.sample(&mut rng))
            } else {
                Value::Int(
                    (rng.gen_range(f64::MIN_POSITIVE..1.0_f64).ln() / (10.0_f64 / 11.0).ln())
                        as i64,
                )
            };
            let (logs, residual, mixture) = contribution(&y)?;
            Ok(logs.get(index).copied().unwrap_or(residual) - mixture)
        })
        .collect::<Result<Vec<_>>>()
        .context("EIG sampling")?;
    Ok((samples.iter().sum::<f64>() / (256.0 * std::f64::consts::LN_2)).max(0.0))
}

pub fn code_bits(canonical: &[u8], literal_bytes: usize) -> Result<f64> {
    use std::io::Write;
    let mut gzip = flate2::GzBuilder::new()
        .mtime(0)
        .operating_system(255)
        .write(Vec::new(), flate2::Compression::best());
    gzip.write_all(canonical)?;
    Ok(8.0 * (gzip.finish()?.len() + literal_bytes) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fifteen_exact_and_behavioral_duplicates_preserve_mass_and_gain() -> Result<()> {
        let member = |id: u8, law: &str, bits| FamilyMember {
            id: ContentHash([id; 32]),
            behavior: law.as_bytes().into(),
            code_bits: bits,
            likelihood: -2.0,
        };
        let mut theories = vec![member(0, "A", 100.0), member(1, "B", 140.0)];
        let calculate = |models: &[FamilyMember]| -> Result<_> {
            let (ordered, baseline) = family_posterior(models, -4.0);
            let posterior: BTreeMap<_, _> = ordered.into_iter().collect();
            let a = Prediction::Point(Value::Int(0));
            let b = Prediction::Point(Value::Int(1));
            let gain = eig(
                &[
                    (posterior[&ContentHash([0; 32])].exp(), &a),
                    (posterior[&ContentHash([1; 32])].exp(), &b),
                ],
                baseline.exp(),
                &NoiseModel::Exact,
                7,
            )?;
            Ok((posterior, baseline, gain))
        };
        let original = calculate(&theories)?;
        for i in 2..17 {
            theories.push(member(i, "A", if i % 2 == 0 { 100.0 } else { 120.0 }));
        }
        assert_eq!(calculate(&theories)?, original);
        assert!(original.2 > 0.0);
        Ok(())
    }

    #[test]
    fn exact_law_is_typed_and_baseline_survives_falsification() -> Result<()> {
        let p = Prediction::Point(Value::Float(1.0));
        assert_eq!(
            p.log_prob(&NoiseModel::Exact, &Value::Int(1))?,
            f64::NEG_INFINITY
        );
        assert_eq!(
            p.log_prob(&NoiseModel::Exact, &Value::Float(1.0 + 1e-10))?,
            f64::NEG_INFINITY
        );
        assert_eq!(p.log_prob(&NoiseModel::Exact, &Value::Float(1.0))?, 0.0);
        let outcome = Value::Str("counterexample".into());
        let (_, baseline) = family_posterior(
            &[FamilyMember {
                id: ContentHash::default(),
                behavior: vec![],
                code_bits: 10.0,
                likelihood: p.log_prob(&NoiseModel::Exact, &outcome)?,
            }],
            baseline_log_prob(&NoiseModel::Exact, &outcome)?,
        );
        assert_eq!(baseline.exp(), 1.0);
        Ok(())
    }

    #[test]
    fn continuous_and_count_eig_are_replayable() -> Result<()> {
        let a = Prediction::Point(Value::Float(1.0));
        let b = Prediction::Point(Value::Float(4.0));
        for noise in [NoiseModel::Gaussian { sigma: 0.5 }, NoiseModel::Poisson] {
            let models = [(0.45, &a), (0.45, &b)];
            let first = eig(&models, 0.1, &noise, 11)?;
            assert!(first.is_finite() && first > 0.0);
            assert_eq!(first, eig(&models, 0.1, &noise, 11)?);
        }
        Ok(())
    }
}
