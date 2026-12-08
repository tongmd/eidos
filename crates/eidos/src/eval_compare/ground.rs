use super::{Arm, mean};
use anyhow::{Result, ensure};
use eidos_graph::*;
use eidos_infer::{
    NoiseModel, Prediction,
    abstraction::{AbstractionAdvisor, CausalAbstractionVerifier},
    belief::{HypothesisModel, LikelihoodUpdate, infer},
    curiosity::{Question, QuestionKind, rank_questions},
};
use eidos_runtime::core::{ir::Value as Scalar, stats::baseline_log_prob};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct EvidenceGraph {
    pub graph: EpistemicGraph,
    observable: NodeId,
}

impl EvidenceGraph {
    pub fn new(schema: Value) -> Result<Self> {
        let mut graph = EpistemicGraph::default();
        let observable = graph.add_node(NodeKind::Observable { schema, unit: None })?;
        Ok(Self { graph, observable })
    }

    pub fn record(
        &mut self,
        step: usize,
        record: &Value,
        result: Result<f64, &str>,
    ) -> Result<NodeId> {
        let artifact_hash = ContentHash::of(record)?;
        let outcome = match result {
            Ok(value) => EvidenceOutcome::Measurement {
                value: json!(value),
            },
            Err(error) => EvidenceOutcome::InfraError {
                message: error.into(),
            },
        };
        let evidence = self.graph.add_node(NodeKind::Evidence {
            trial_id: ContentHash::of(&(step, record))?,
            outcome,
            artifact_hash,
            summary: record.to_string(),
        })?;
        if result.is_ok() {
            self.graph.add_edge(
                evidence,
                self.observable,
                EdgeKind::DependsOn {
                    grounding: EdgeGrounding::Statistical(evidence),
                },
            )?;
        }
        Ok(evidence)
    }

    pub fn state(&self) -> Result<Value> {
        Ok(serde_json::to_value(
            self.graph.project_view(usize::MAX, &BTreeSet::new()),
        )?)
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(super) struct Predictive {
    pub mean: f64,
    pub sigma: f64,
}

impl Predictive {
    pub fn interval(self) -> Value {
        json!({"mean":self.mean,"sigma":self.sigma,"ci90":[self.mean-1.645*self.sigma,self.mean+1.645*self.sigma]})
    }

    fn distribution(self) -> Prediction {
        Prediction::Gaussian {
            mean: self.mean,
            sigma: self.sigma,
        }
    }
}

#[derive(Clone, Copy)]
enum Basis {
    Constant,
    Linear,
    Quadratic,
    Log,
    Hinge(f64),
    Radial(usize),
}

impl Basis {
    fn label(self) -> String {
        match self {
            Self::Constant => "constant baseline".into(),
            Self::Linear => "linear response".into(),
            Self::Quadratic => "curved response".into(),
            Self::Log => "diminishing changes".into(),
            Self::Hinge(k) => format!("slope changes at normalized input {k}"),
            Self::Radial(index) => format!("localized response around anchor {index}"),
        }
    }

    fn evaluate(self, x: &[f64]) -> Vec<f64> {
        let t = x[0];
        let mut features = vec![1.0];
        match self {
            Self::Constant => {}
            Self::Linear => features.extend(x),
            Self::Quadratic => {
                features.extend(x);
                features.extend(x.iter().map(|v| v * v));
            }
            Self::Log => features.push((1.0 + (t + 1.0).max(0.0)).ln()),
            Self::Hinge(k) => features.extend([t, (t - k).max(0.0)]),
            Self::Radial(index) => {
                let anchors = [-0.75, 0.0, 0.75];
                let distance =
                    (t - anchors[index / 3]).powi(2) + (x[1] - anchors[index % 3]).powi(2);
                features.push((0.04 + distance).recip() / 10.0);
            }
        }
        features
    }
}

// Sequential Gaussian regression with diffuse independent coefficient priors.
// Covariance is kept in normalized output units.
struct Posterior {
    beta: Vec<f64>,
    covariance: Vec<Vec<f64>>,
    scale: f64,
    noise: f64,
}

impl Posterior {
    fn new(dimensions: usize, scale: f64, noise: f64) -> Self {
        let mut covariance = vec![vec![0.; dimensions]; dimensions];
        for (i, row) in covariance.iter_mut().enumerate() {
            row[i] = 4.;
        }
        Self {
            beta: vec![0.; dimensions],
            covariance,
            scale,
            noise: (noise / scale).powi(2),
        }
    }

    fn predict(&self, features: &[f64]) -> Predictive {
        let latent = self.cov_feature(features);
        Predictive {
            mean: dot(&self.beta, features) * self.scale,
            sigma: (dot(&latent, features) + self.noise).max(self.noise).sqrt() * self.scale,
        }
    }

    fn update(&mut self, features: &[f64], observed: f64) {
        let latent = self.cov_feature(features);
        let variance = (dot(&latent, features) + self.noise).max(self.noise);
        let error = observed / self.scale - dot(&self.beta, features);
        for (i, row) in self.covariance.iter_mut().enumerate() {
            self.beta[i] += latent[i] * error / variance;
            for (j, value) in row.iter_mut().enumerate() {
                *value -= latent[i] * latent[j] / variance;
            }
        }
    }

    fn cov_feature(&self, features: &[f64]) -> Vec<f64> {
        self.covariance
            .iter()
            .map(|row| dot(row, features))
            .collect()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(super) struct Observation {
    pub features: Vec<f64>,
    pub outcome: f64,
    pub evidence: NodeId,
}

pub(super) struct Proposals {
    pub state: Value,
    pub ranked: Vec<usize>,
    pub predictive: Vec<Predictive>,
}

pub(super) fn numeric(
    graph: &EpistemicGraph,
    observations: &[Observation],
    candidates: &[(usize, Vec<f64>)],
    held_out: &[Vec<f64>],
    scale: f64,
    noise: f64,
    seed: u64,
) -> Result<Proposals> {
    let mut graph = graph.clone();
    let mut bases = vec![Basis::Constant, Basis::Linear, Basis::Quadratic, Basis::Log];
    if held_out[0].len() == 2 {
        bases.extend((0..9).map(Basis::Radial));
    } else {
        bases.extend([-0.5, 0.0, 0.5].into_iter().map(Basis::Hinge));
    }
    let mut posteriors = BTreeMap::new();
    let mut models = Vec::new();
    for basis in bases {
        let label = basis.label();
        let id = graph.add_node(NodeKind::Hypothesis {
            statement: label.clone(),
            scope: ScopeSpec {
                condition: "Candidate input domain".into(),
            },
            grounder: GrounderSpec::ParametricModel(json!({"basis":label})),
        })?;
        let dimension = basis.evaluate(&held_out[0]).len();
        models.push(HypothesisModel {
            id,
            behavior: label.into_bytes(),
            code_bits: dimension as f64,
        });
        posteriors.insert(id, (basis, Posterior::new(dimension, scale, noise)));
    }
    let mut updates = Vec::new();
    let mut log_likelihood: BTreeMap<NodeId, f64> = BTreeMap::new();
    for observation in observations {
        let observed = Scalar::Float(observation.outcome);
        let baseline = baseline_log_prob(&NoiseModel::Gaussian { sigma: noise }, &observed)?;
        let mut scores = BTreeMap::new();
        for (&id, (basis, posterior)) in &mut posteriors {
            let features = basis.evaluate(&observation.features);
            let ll = posterior
                .predict(&features)
                .distribution()
                .log_prob(&NoiseModel::Gaussian { sigma: 1e-8 }, &observed)?;
            scores.insert(id, ll);
            *log_likelihood.entry(id).or_default() += ll;
            posterior.update(&features, observation.outcome);
        }
        updates.push(LikelihoodUpdate {
            evidence_id: observation.evidence,
            model_log_likelihoods: scores,
            baseline_log_likelihood: baseline,
        });
    }
    let beliefs = infer(&graph, &models, &updates)?;
    let predict = |x: &[f64]| -> BTreeMap<NodeId, Predictive> {
        beliefs
            .log_posteriors
            .keys()
            .map(|&id| {
                let (basis, posterior) = &posteriors[&id];
                (id, posterior.predict(&basis.evaluate(x)))
            })
            .collect()
    };
    let questions = candidates
        .iter()
        .map(|(index, features)| Question {
            prompt: format!("Measure candidate {index}"),
            cost: 1.,
            kind: QuestionKind::Quantitative {
                noise: NoiseModel::Gaussian { sigma: 1e-8 },
                predictions: predict(features)
                    .into_iter()
                    .map(|(id, p)| (id, p.distribution()))
                    .collect(),
            },
        })
        .collect::<Vec<_>>();
    let ranking = rank_questions(&graph, &beliefs, &questions, seed)?;
    let ranked = ranking
        .iter()
        .map(|rank| candidates[rank.index].0)
        .collect::<Vec<_>>();
    let escape_mean = if observations.is_empty() {
        0.
    } else {
        mean(&observations.iter().map(|o| o.outcome).collect::<Vec<_>>())
    };
    let escape = beliefs.open_world_mass;
    let predictive = held_out
        .iter()
        .map(|x| {
            let points = predict(x);
            let weight = |id| beliefs.log_posteriors[id].exp();
            let mean = escape * escape_mean
                + points
                    .iter()
                    .map(|(id, p)| weight(id) * p.mean)
                    .sum::<f64>();
            let variance = escape * ((2. * scale).powi(2) + (escape_mean - mean).powi(2))
                + points
                    .iter()
                    .map(|(id, p)| weight(id) * (p.sigma.powi(2) + (p.mean - mean).powi(2)))
                    .sum::<f64>();
            Predictive {
                mean,
                sigma: variance.sqrt().max(noise),
            }
        })
        .collect::<Vec<_>>();
    let best = |hinge: bool| {
        posteriors
            .iter()
            .filter(|(_, (basis, _))| matches!(basis, Basis::Hinge(_)) == hinge)
            .filter_map(|(id, (_, posterior))| {
                Some((*log_likelihood.get(id)?, posterior.beta.len()))
            })
            .max_by(|a, b| a.0.total_cmp(&b.0))
    };
    let gate = best(true)
        .zip(best(false))
        .map(|((before, size_before), (after, size_after))| {
            CausalAbstractionVerifier::certify(
                before,
                after,
                size_before as f64,
                size_after as f64,
                1.0,
            )
        });
    let certificate = gate.filter(AbstractionCertificate::passes_gate);
    let state = json!({
        "graph":graph.project_view(usize::MAX,&BTreeSet::new()),
        "open_world_mass":escape,
        "beliefs":beliefs.nodes,
        "abstraction_signal":AbstractionAdvisor::evaluate(&graph, &beliefs),
        "abstraction_gate":{"compression_passed":certificate.is_some(),"certificate":certificate},
        "ranking":ranking.iter().take(5).map(|rank|json!({"index":candidates[rank.index].0,"score":rank.score,"why_it_matters":rank.why_it_matters})).collect::<Vec<_>>(),
        "posterior_predictive":predictive.iter().map(|p|p.interval()).collect::<Vec<_>>(),
    });
    Ok(Proposals {
        state,
        ranked,
        predictive,
    })
}

pub(super) fn arm_state(arm: Arm, history: &[Value], graph: &EvidenceGraph) -> Result<Value> {
    if arm == Arm::Bare {
        Ok(json!({"history":history}))
    } else {
        Ok(json!({"epistemic_graph":graph.state()?}))
    }
}

pub(super) fn verify_predictions(predictions: &[Predictive], expected: usize) -> Result<()> {
    ensure!(
        predictions.len() == expected,
        "expected {expected} held-out predictions"
    );
    ensure!(
        predictions.iter().all(|p| p.mean.is_finite()
            && p.mean.abs() <= 1e12
            && (1e-9..=1e12).contains(&p.sigma)),
        "invalid predictive means or standard deviations"
    );
    Ok(())
}
