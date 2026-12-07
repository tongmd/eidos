use crate::{
    belief::{FrameBelief, log_sum_exp},
    evaluator::{agrees, log_likelihood, residual_log_likelihood},
    graph::AbstractionGraph,
    ir::*,
};
use anyhow::{Result, ensure};
use rand::{
    Rng, SeedableRng,
    distributions::{Distribution, WeightedIndex},
};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Cauchy, Normal, Poisson};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Intervention {
    pub action: Inputs,
    pub cost: f64,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StopReason {
    BudgetExhausted,
    BelowThreshold,
    NoCandidate,
    Equivalent(AbstractionId, AbstractionId),
}
#[derive(Debug, Clone)]
pub struct Selection {
    pub ranking: Vec<Question>,
    pub stop: Option<StopReason>,
}
#[derive(Debug, Clone, Copy)]
pub struct Questioner {
    pub outer: usize,
    pub inner: usize,
    pub threshold: f64,
    pub residual_scale: f64,
}
impl Default for Questioner {
    fn default() -> Self {
        Self {
            outer: 48,
            inner: 64,
            threshold: 0.02,
            residual_scale: 10.0,
        }
    }
}

pub struct Design<'a> {
    pub candidates: &'a [Intervention],
    pub noise: &'a NoiseModel,
    pub budget: f64,
    pub seed: u64,
    /// True only if candidates enumerate the full declared discrete domain.
    pub exhaustive: bool,
}

impl Questioner {
    pub fn select(
        &self,
        graph: &AbstractionGraph,
        frame: &FrameBelief,
        design: Design<'_>,
    ) -> Result<Selection> {
        ensure!(
            self.outer > 0
                && self.inner > 0
                && self.residual_scale.is_finite()
                && self.residual_scale > 0.0,
            "invalid Monte Carlo configuration"
        );
        let mut ids: Vec<_> = frame.log_posteriors.keys().copied().collect();
        ids.sort_by(|a, b| {
            frame.log_posteriors[b]
                .total_cmp(&frame.log_posteriors[a])
                .then(a.cmp(b))
        });
        if design.budget <= 0.0
            || (!design.candidates.is_empty()
                && design.candidates.iter().all(|q| q.cost > design.budget))
        {
            return Ok(Selection {
                ranking: vec![],
                stop: Some(StopReason::BudgetExhausted),
            });
        }
        if design.noise == &NoiseModel::Exact {
            return self.discriminate(graph, frame, &ids, design);
        }
        let mut ranking: Vec<_> = design
            .candidates
            .par_iter()
            .enumerate()
            .filter(|(_, q)| affordable(q, design.budget))
            .map(|(i, q)| {
                self.score(
                    graph,
                    frame,
                    &ids,
                    q,
                    design.noise,
                    design.seed.wrapping_add(i as u64),
                )
            })
            .collect::<Result<_>>()?;
        sort(&mut ranking);
        let stop = match ranking.first() {
            None => Some(StopReason::NoCandidate),
            Some(q) if q.expected_info_gain / q.cost < self.threshold => {
                Some(StopReason::BelowThreshold)
            }
            _ => None,
        };
        Ok(Selection { ranking, stop })
    }
    fn discriminate(
        &self,
        graph: &AbstractionGraph,
        frame: &FrameBelief,
        ids: &[AbstractionId],
        design: Design<'_>,
    ) -> Result<Selection> {
        let mut ranking = Vec::new();
        let mut shared = false;
        let mut proven = design.exhaustive;
        if let [a, b, ..] = ids {
            for c in design.candidates {
                match (graph.predict(*a, &c.action), graph.predict(*b, &c.action)) {
                    (Ok(Some(x)), Ok(Some(y))) => {
                        shared = true;
                        if !agrees(x, y) {
                            proven = false;
                            if affordable(c, design.budget) {
                                let mass =
                                    frame.log_posteriors[a].exp() + frame.log_posteriors[b].exp();
                                let p = frame.log_posteriors[a].exp() / mass;
                                let entropy = |p: f64| if p > 0.0 { -p * p.log2() } else { 0.0 };
                                ranking.push(Question::new(
                                    ids.to_vec(),
                                    c.action.clone(),
                                    mass * (entropy(p) + entropy(1.0 - p)),
                                    c.cost,
                                    "Discriminative counterexample",
                                )?);
                            }
                        }
                    }
                    (Err(_), _) | (_, Err(_)) => proven = false,
                    _ => {}
                }
            }
            if proven
                && shared
                && ids.len() == 2
                && graph.nodes()[a].scope == graph.nodes()[b].scope
            {
                return Ok(Selection {
                    ranking,
                    stop: Some(StopReason::Equivalent(*a, *b)),
                });
            }
        }
        sort(&mut ranking);
        let stop = ranking.is_empty().then_some(StopReason::NoCandidate);
        Ok(Selection { ranking, stop })
    }
    fn score(
        &self,
        graph: &AbstractionGraph,
        frame: &FrameBelief,
        ids: &[AbstractionId],
        q: &Intervention,
        noise: &NoiseModel,
        seed: u64,
    ) -> Result<Question> {
        let hypotheses: Vec<_> = ids
            .iter()
            .filter_map(|id| {
                graph
                    .predict(*id, &q.action)
                    .ok()
                    .flatten()
                    .map(|p| (Some(p), frame.log_posteriors[id].exp()))
            })
            .chain([(None, frame.unexplained_mass)])
            .collect();
        let bits = if hypotheses.len() <= 1 {
            0.0
        } else {
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            let weights = WeightedIndex::new(hypotheses.iter().map(|(_, w)| *w))?;
            let ll = |mean, y| match mean {
                Some(p) => log_likelihood(noise, p, y),
                None => Ok(residual_log_likelihood(noise, y, self.residual_scale)),
            };
            let mut sum = 0.0;
            for _ in 0..self.outer {
                let mean = hypotheses[weights.sample(&mut rng)].0;
                let y = sample(noise, mean, self.residual_scale, &mut rng)?;
                let numerator = ll(mean, y)?;
                // An independent inner estimate can give zero density for discrete outcomes.
                // Include the generating draw as one of the inner draws (NMC with reuse).
                let mut denominator = numerator;
                for _ in 1..self.inner {
                    denominator =
                        log_sum_exp([denominator, ll(hypotheses[weights.sample(&mut rng)].0, y)?]);
                }
                sum += numerator - denominator + (self.inner as f64).ln();
            }
            (sum / self.outer as f64 / std::f64::consts::LN_2)
                .max(0.0)
                .min(frame.entropy_bits)
        };
        Question::new(
            ids.to_vec(),
            q.action.clone(),
            bits,
            q.cost,
            "Nested Monte Carlo",
        )
    }
}
fn sort(ranking: &mut [Question]) {
    ranking.sort_by(|a, b| {
        (b.expected_info_gain / b.cost)
            .total_cmp(&(a.expected_info_gain / a.cost))
            .then(a.id.cmp(&b.id))
    });
}
fn affordable(q: &Intervention, budget: f64) -> bool {
    q.cost.is_finite() && q.cost > 0.0 && q.cost <= budget
}
fn sample(noise: &NoiseModel, mean: Option<f64>, scale: f64, rng: &mut impl Rng) -> Result<f64> {
    match (noise, mean) {
        (NoiseModel::Gaussian { sigma }, Some(p)) => Ok(Normal::new(p, *sigma)?.sample(rng)),
        (NoiseModel::Gaussian { .. }, None) => Ok(Cauchy::new(0.0, scale)?.sample(rng)),
        (NoiseModel::Bernoulli { flip_prob }, Some(p)) => {
            log_likelihood(noise, p, p)?;
            Ok(if rng.gen_bool(*flip_prob) { 1.0 - p } else { p })
        }
        (NoiseModel::Bernoulli { .. }, None) => Ok(u8::from(rng.gen_bool(0.5)).into()),
        (NoiseModel::Poisson, Some(0.0)) => Ok(0.0),
        (NoiseModel::Poisson, Some(p)) => Ok(Poisson::new(p)?.sample(rng)),
        (NoiseModel::Poisson, None) => {
            Ok((-rng.gen_range(f64::MIN_POSITIVE..1.0).ln() / scale.recip().ln_1p()).floor())
        }
        _ => anyhow::bail!("design noise model requires an adapter"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn deterministic_equivalence_requires_exhaustive_coverage() {
        let nodes = ["x", "(^ x 2)"]
            .map(|e| Abstraction::symbolic(e, e, ScopePredicate::default()).unwrap());
        let mut graph = AbstractionGraph::default();
        graph.apply(&LibraryDelta::compose(nodes.to_vec())).unwrap();
        let frame = FrameBelief::new("binary", &nodes, 0., 0.01).unwrap();
        let points = [0., 1.].map(|x| Intervention {
            action: input(x),
            cost: 1.,
        });
        let q = Questioner::default();
        let design = |exhaustive| Design {
            candidates: &points,
            noise: &NoiseModel::Exact,
            budget: 1.,
            seed: 42,
            exhaustive,
        };
        assert!(matches!(
            q.select(&graph, &frame, design(true)).unwrap().stop,
            Some(StopReason::Equivalent(..))
        ));
        assert_eq!(
            q.select(&graph, &frame, design(false)).unwrap().stop,
            Some(StopReason::NoCandidate)
        );
    }
    #[test]
    fn ranks_disagreement_and_stops() {
        let nodes =
            ["x", "(- x)"].map(|e| Abstraction::symbolic(e, e, ScopePredicate::default()).unwrap());
        let frame = FrameBelief::new("test", &nodes, 0.0, 0.00001).unwrap();
        let mut graph = AbstractionGraph::default();
        graph.apply(&LibraryDelta::compose(nodes.to_vec())).unwrap();
        let qs = [0., 4.].map(|x| Intervention {
            action: input(x),
            cost: 1.,
        });
        let design = |budget| Design {
            candidates: &qs,
            noise: &NoiseModel::Gaussian { sigma: 0.2 },
            budget,
            seed: 42,
            exhaustive: false,
        };
        let q = Questioner::default();
        let selection = q.select(&graph, &frame, design(2.)).unwrap();
        assert_eq!(selection.ranking[0].action, input(4.));
        assert!(selection.ranking[0].expected_info_gain > 0.5);
        assert_eq!(
            q.select(&graph, &frame, design(0.)).unwrap().stop,
            Some(StopReason::BudgetExhausted)
        );
        assert_eq!(
            Questioner { threshold: 2., ..q }
                .select(&graph, &frame, design(2.))
                .unwrap()
                .stop,
            Some(StopReason::BelowThreshold)
        );
    }
}
