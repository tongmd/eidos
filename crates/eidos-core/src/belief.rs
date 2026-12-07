use crate::ir::*;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

pub fn log_sum_exp(values: impl IntoIterator<Item = f64>) -> f64 {
    values.into_iter().fold(f64::NEG_INFINITY, |a, b| {
        let max = a.max(b);
        if max == f64::NEG_INFINITY {
            max
        } else {
            max + (-(a - b).abs()).exp().ln_1p()
        }
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrameBelief {
    pub name: String,
    pub log_posteriors: BTreeMap<AbstractionId, f64>,
    pub unexplained_log_mass: f64,
    pub unexplained_mass: f64,
    pub entropy_bits: f64,
    pub supporting_obs: BTreeMap<AbstractionId, Vec<ObservationId>>,
    pub counterexamples: BTreeMap<AbstractionId, Vec<ObservationId>>,
    pub falsified: BTreeSet<AbstractionId>,
    pub low_mass_streak: BTreeMap<AbstractionId, u32>,
}
impl FrameBelief {
    pub fn new(name: &str, nodes: &[Abstraction], alpha: f64, residual: f64) -> Result<Self> {
        ensure!(
            alpha.is_finite() && alpha >= 0.0 && residual > 0.0 && residual < 1.0,
            "invalid frame prior"
        );
        let z = log_sum_exp(nodes.iter().map(|n| -alpha * n.complexity));
        let mut frame = Self {
            name: name.into(),
            log_posteriors: nodes
                .iter()
                .map(|n| (n.id, -alpha * n.complexity - z + (-residual).ln_1p()))
                .collect(),
            unexplained_log_mass: residual.ln(),
            unexplained_mass: residual,
            entropy_bits: 0.0,
            supporting_obs: BTreeMap::new(),
            counterexamples: BTreeMap::new(),
            falsified: BTreeSet::new(),
            low_mass_streak: BTreeMap::new(),
        };
        frame.normalize();
        Ok(frame)
    }
    pub fn normalize(&mut self) {
        let z = log_sum_exp(
            self.log_posteriors
                .values()
                .copied()
                .chain([self.unexplained_log_mass]),
        );
        if !z.is_finite() {
            self.log_posteriors.clear();
            self.unexplained_log_mass = 0.0;
        } else {
            self.unexplained_log_mass -= z;
            for p in self.log_posteriors.values_mut() {
                *p -= z;
            }
        }
        self.unexplained_mass = self.unexplained_log_mass.exp();
        self.entropy_bits = self
            .log_posteriors
            .values()
            .copied()
            .chain([self.unexplained_log_mass])
            .filter(|p| p.is_finite())
            .map(|p| -p.exp() * p / std::f64::consts::LN_2)
            .sum();
    }
    pub fn apply(&mut self, feedback: &Feedback) {
        let observation = feedback.observation.as_ref().map(|o| o.id);
        match &feedback.verdict {
            Verdict::ExecutionError(_) => return,
            Verdict::Verified { abstraction_id } => {
                if self.log_posteriors.contains_key(abstraction_id)
                    && let Some(obs) = observation
                {
                    self.supporting_obs
                        .entry(*abstraction_id)
                        .or_default()
                        .push(obs);
                }
                return;
            }
            Verdict::Falsified { abstraction_id, .. } => {
                self.falsified.insert(*abstraction_id);
                self.log_posteriors.remove(abstraction_id);
                if let Some(obs) = observation {
                    self.counterexamples
                        .entry(*abstraction_id)
                        .or_default()
                        .push(obs);
                }
            }
            Verdict::Probabilistic {
                log_likelihoods,
                residual_log_likelihood,
            } => {
                for (id, likelihood) in log_likelihoods {
                    if let Some(p) = self.log_posteriors.get_mut(id) {
                        if let Some(ll) = likelihood {
                            *p += ll;
                            if *ll >= *residual_log_likelihood
                                && let Some(obs) = observation
                            {
                                self.supporting_obs.entry(*id).or_default().push(obs);
                            }
                        } else {
                            self.log_posteriors.remove(id);
                        }
                    }
                }
                self.unexplained_log_mass += residual_log_likelihood;
            }
        }
        self.normalize();
    }
    pub fn record_step(&mut self, epsilon: f64) {
        for (id, p) in &self.log_posteriors {
            let streak = self.low_mass_streak.entry(*id).or_default();
            *streak = if p.exp() < epsilon {
                streak.saturating_add(1)
            } else {
                0
            };
        }
    }
    pub fn migrate(&mut self, delta: &LibraryDelta) {
        for old in &delta.removed {
            if let Some(log_mass) = self.log_posteriors.remove(old) {
                if let Some(new) = delta.replaced_map.get(old) {
                    let entry = self.log_posteriors.entry(*new).or_insert(f64::NEG_INFINITY);
                    *entry = log_sum_exp([*entry, log_mass]);
                } else {
                    self.unexplained_log_mass = log_sum_exp([self.unexplained_log_mass, log_mass]);
                }
            }
            if let Some(new) = delta.replaced_map.get(old) {
                if let Some(obs) = self.supporting_obs.get(old).cloned() {
                    let support = self.supporting_obs.entry(*new).or_default();
                    for id in obs {
                        if !support.contains(&id) {
                            support.push(id);
                        }
                    }
                }
                if self.falsified.contains(old) && !matches!(delta.op, DeltaOp::SplitScope { .. }) {
                    self.falsified.insert(*new);
                    self.log_posteriors.remove(new);
                    if let Some(obs) = self.counterexamples.get(old).cloned() {
                        self.counterexamples.entry(*new).or_default().extend(obs);
                    }
                }
            }
        }
        self.normalize();
    }
}

#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefState {
    pub frames: BTreeMap<FrameId, FrameBelief>,
}
impl BeliefState {
    pub fn insert(&mut self, key: &str, frame: FrameBelief) -> FrameId {
        let id = ContentHash::digest(key.as_bytes());
        self.frames.insert(id, frame);
        id
    }
    pub fn apply(&mut self, id: FrameId, feedback: &Feedback) -> Result<()> {
        self.frames
            .get_mut(&id)
            .context("unknown belief frame")?
            .apply(feedback);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stable_updates_stay_local_and_errors_are_inert() {
        let n = Abstraction::symbolic("a", "x", ScopePredicate::default()).unwrap();
        let mut belief = BeliefState::default();
        let frame = FrameBelief::new("a", &[n], 0.1, 0.1).unwrap();
        let a = belief.insert("a", frame.clone());
        let b = belief.insert("b", frame.clone());
        let id = *frame.log_posteriors.keys().next().unwrap();
        let mut feedback = Feedback {
            question_id: ContentHash::default(),
            observation: None,
            artifacts: vec![],
            verdict: Verdict::Probabilistic {
                log_likelihoods: BTreeMap::from([(id, Some(-12001.0))]),
                residual_log_likelihood: -12000.0,
            },
        };
        belief.apply(a, &feedback).unwrap();
        assert_eq!(belief.frames[&b], frame);
        assert!(belief.frames[&a].unexplained_mass > 0.2);
        let before = belief.clone();
        feedback.verdict = Verdict::ExecutionError("timeout".into());
        belief.apply(a, &feedback).unwrap();
        assert_eq!(before, belief);
    }
}
