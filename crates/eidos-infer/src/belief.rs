use crate::{NoiseModel, Prediction, Value};
use anyhow::{Context, Result, ensure};
use eidos_core::{
    ir::ContentHash,
    stats::{FamilyMember, baseline_log_prob, family_posterior, validate_noise, validate_value},
};
use eidos_graph::{EdgeGrounding, EdgeKind, EpistemicGraph, EvidenceOutcome, NodeId, NodeKind};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone)]
pub struct HypothesisModel {
    pub id: NodeId,
    pub behavior: Vec<u8>,
    pub code_bits: f64,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LikelihoodUpdate {
    pub evidence_id: NodeId,
    pub model_log_likelihoods: BTreeMap<NodeId, f64>,
    pub baseline_log_likelihood: f64,
}

impl LikelihoodUpdate {
    pub fn from_predictions(
        graph: &EpistemicGraph,
        evidence_id: NodeId,
        noise: &NoiseModel,
        predictions: &BTreeMap<NodeId, Prediction>,
    ) -> Result<Self> {
        Self::from_predictions_with_history(graph, evidence_id, noise, predictions, &[])
    }

    /// The escape model mixes a full-support reference with an empirical predictive
    /// distribution. Supply only earlier comparable measurements (never the event being scored).
    pub fn from_predictions_with_history(
        graph: &EpistemicGraph,
        evidence_id: NodeId,
        noise: &NoiseModel,
        predictions: &BTreeMap<NodeId, Prediction>,
        history: &[NodeId],
    ) -> Result<Self> {
        let Some(NodeKind::Evidence { outcome, .. }) = graph.nodes().get(&evidence_id) else {
            anyhow::bail!("unknown evidence")
        };
        if !outcome.is_scientific() {
            return Ok(Self {
                evidence_id,
                model_log_likelihoods: BTreeMap::new(),
                baseline_log_likelihood: 0.0,
            });
        }
        let EvidenceOutcome::Measurement { value } = outcome else {
            anyhow::bail!("predictions require a measurement")
        };
        let value: Value = eidos_core_value(value)?;
        validate_value(&value)?;
        validate_noise(noise)?;
        let mut baseline = vec![baseline_log_prob(noise, &value)?];
        for previous in history.iter().copied().collect::<BTreeSet<_>>() {
            ensure!(
                previous != evidence_id,
                "escape history includes the current event"
            );
            match graph.nodes().get(&previous) {
                Some(NodeKind::Evidence {
                    outcome: EvidenceOutcome::Measurement { value: sample },
                    ..
                }) => {
                    let prediction = Prediction::Point(eidos_core_value(sample)?).canonical()?;
                    baseline.push(prediction.log_prob(noise, &value)?);
                }
                Some(NodeKind::Evidence { outcome, .. }) if !outcome.is_scientific() => {}
                _ => anyhow::bail!("escape history requires comparable measurements"),
            }
        }
        let baseline_log_likelihood =
            eidos_core::stats::log_sum_exp(&baseline) - (baseline.len() as f64).ln();
        Ok(Self {
            evidence_id,
            model_log_likelihoods: predictions
                .iter()
                .map(|(&id, prediction)| {
                    Ok((id, prediction.clone().canonical()?.log_prob(noise, &value)?))
                })
                .collect::<Result<_>>()?,
            baseline_log_likelihood,
        })
    }
}

fn eidos_core_value(value: &serde_json::Value) -> Result<Value> {
    Ok(serde_json::from_value(value.clone())?)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum EpistemicStatus {
    Verified,
    Leading,
    Contested,
    Falsified,
    Underdetermined,
    Anomaly,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct NodeBelief {
    pub probability: f64,
    pub entropy: f64,
    pub status: EpistemicStatus,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Beliefs {
    pub nodes: BTreeMap<NodeId, NodeBelief>,
    pub log_posteriors: BTreeMap<NodeId, f64>,
    pub log_likelihoods: BTreeMap<NodeId, f64>,
    pub open_world_mass: f64,
    pub anomalies: BTreeSet<NodeId>,
}

/// The node beliefs and model-set audit returned by graph inference.
pub type BeliefReport = Beliefs;

/// Each scored event compares all active hypotheses on the same observation.
/// If every model's event likelihood falls below the baseline, escape odds rise.
pub fn infer(
    graph: &EpistemicGraph,
    models: &[HypothesisModel],
    updates: &[LikelihoodUpdate],
) -> Result<Beliefs> {
    let mut likelihoods = BTreeMap::new();
    for model in models {
        ensure!(
            matches!(
                graph.nodes().get(&model.id),
                Some(NodeKind::Hypothesis { .. })
            ),
            "active model must be a hypothesis"
        );
        ensure!(
            !model.behavior.is_empty() && model.code_bits.is_finite() && model.code_bits >= 0.0,
            "model requires a behavior signature and finite complexity"
        );
        ensure!(
            likelihoods.insert(model.id, 0.0).is_none(),
            "duplicate active hypothesis"
        );
    }
    let mut baseline = 0.0;
    let mut anomalies = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut ordered: Vec<_> = updates.iter().collect();
    ordered.sort_by_key(|update| update.evidence_id);
    for update in ordered {
        let Some(NodeKind::Evidence { outcome, .. }) = graph.nodes().get(&update.evidence_id)
        else {
            anyhow::bail!("likelihood update has no evidence")
        };
        if !outcome.is_scientific() {
            continue;
        }
        ensure!(
            seen.insert(update.evidence_id),
            "evidence scored more than once"
        );
        ensure!(
            update.baseline_log_likelihood.is_finite()
                && update.model_log_likelihoods.keys().eq(likelihoods.keys()),
            "incomplete or invalid likelihood comparison"
        );
        let mut unexplained = !models.is_empty();
        for (id, total) in &mut likelihoods {
            let score = update.model_log_likelihoods[id];
            ensure!(
                score.is_finite() || score == f64::NEG_INFINITY,
                "invalid model likelihood"
            );
            let relative = score - update.baseline_log_likelihood;
            ensure!(
                relative != f64::INFINITY && (score == f64::NEG_INFINITY || relative.is_finite()),
                "likelihood ratio overflow"
            );
            unexplained &= relative < -1.0;
            let next = *total + relative;
            ensure!(
                next.is_finite() || *total == f64::NEG_INFINITY || relative == f64::NEG_INFINITY,
                "cumulative likelihood ratio overflow"
            );
            *total = next;
        }
        baseline += update.baseline_log_likelihood;
        ensure!(
            baseline.is_finite(),
            "cumulative baseline likelihood overflow"
        );
        if unexplained {
            anomalies.insert(update.evidence_id);
        }
    }
    let mut hard: BTreeSet<_> = graph
        .edges()
        .values()
        .filter_map(|edge| {
            matches!(
                edge.kind,
                EdgeKind::Refutes {
                    hard_falsification: true,
                    ..
                }
            )
            .then_some(edge.target)
        })
        .collect();
    let mut families = BTreeMap::<&[u8], f64>::new();
    for model in models {
        let likelihood = likelihoods[&model.id];
        if let Some(previous) = families.insert(&model.behavior, likelihood) {
            ensure!(
                previous == likelihood,
                "inconsistent scores within a behavioral family"
            );
        }
    }
    let rejected_behaviors: BTreeSet<_> = models
        .iter()
        .filter(|model| hard.contains(&model.id) || likelihoods[&model.id] == f64::NEG_INFINITY)
        .map(|model| model.behavior.as_slice())
        .collect();
    hard.extend(
        models
            .iter()
            .filter(|model| rejected_behaviors.contains(model.behavior.as_slice()))
            .map(|model| model.id),
    );
    for id in &hard {
        if let Some(total) = likelihoods.get_mut(id) {
            *total = f64::NEG_INFINITY;
        }
    }
    let members = models
        .iter()
        .map(|model| FamilyMember {
            id: ContentHash(model.id.0.0),
            behavior: model.behavior.clone(),
            code_bits: model.code_bits,
            likelihood: likelihoods[&model.id],
        })
        .collect::<Vec<_>>();
    let (posterior, open) = family_posterior(&members, 0.0);
    let log_posteriors: BTreeMap<_, _> = posterior
        .into_iter()
        .filter(|(_, score)| *score != f64::NEG_INFINITY)
        .map(|(id, score)| (NodeId(eidos_graph::ContentHash(id.0)), score))
        .collect();
    let log_likelihoods = likelihoods
        .into_iter()
        .map(|(id, score)| {
            let total = score + baseline;
            ensure!(
                total.is_finite() || score == f64::NEG_INFINITY,
                "cumulative model likelihood overflow"
            );
            Ok((id, total))
        })
        .collect::<Result<_>>()?;
    let family_posteriors = models
        .iter()
        .filter_map(|model| {
            log_posteriors
                .get(&model.id)
                .map(|&posterior| (&model.behavior, posterior))
        })
        .collect::<BTreeMap<_, _>>();
    let local_posteriors = models
        .iter()
        .filter_map(|model| {
            family_posteriors
                .get(&model.behavior)
                .map(|&posterior| (model.id, posterior))
        })
        .collect();
    let nodes = propagate(graph, &local_posteriors, &anomalies, &hard);
    Ok(Beliefs {
        nodes,
        log_posteriors,
        log_likelihoods,
        open_world_mass: open.exp(),
        anomalies,
    })
}

fn propagate(
    graph: &EpistemicGraph,
    posteriors: &BTreeMap<NodeId, f64>,
    anomalies: &BTreeSet<NodeId>,
    hard: &BTreeSet<NodeId>,
) -> BTreeMap<NodeId, NodeBelief> {
    let ids: Vec<_> = graph.nodes().iter().filter(|(_, node)| !matches!(node, NodeKind::Evidence { outcome, .. } if !outcome.is_scientific())).map(|(&id, _)| id).collect();
    let indices: BTreeMap<_, _> = ids
        .iter()
        .enumerate()
        .map(|(index, &id)| (id, index))
        .collect();
    let mut local = vec![0.0; ids.len()];
    let mut formal = BTreeSet::new();
    let mut conflict = BTreeSet::new();
    let mut factors = Vec::new();
    let mut incoming = vec![Vec::new(); ids.len()];
    for (index, &id) in ids.iter().enumerate() {
        let node = &graph.nodes()[&id];
        let mut supports = false;
        let mut refutes = false;
        if matches!(node, NodeKind::Evidence { .. }) {
            local[index] = 6.0;
        }
        if let Some(log_p) = posteriors.get(&id) {
            let probability = log_p.exp().clamp(1e-6, 1.0 - 1e-6);
            local[index] = probability.ln() - (-probability).ln_1p();
        }
        let mut seen_support = BTreeSet::new();
        let mut seen_refute = BTreeSet::new();
        for edge in graph.incoming(id) {
            match &edge.kind {
                EdgeKind::Supports { weight, .. } if seen_support.insert(edge.source) => {
                    supports = true;
                    if !posteriors.contains_key(&id) {
                        local[index] += weight.min(6.0);
                    }
                    if matches!(
                        graph.nodes()[&edge.source],
                        NodeKind::Evidence {
                            outcome: EvidenceOutcome::FormalResult { holds: true },
                            ..
                        }
                    ) {
                        formal.insert(id);
                    }
                }
                EdgeKind::Refutes { residual, .. } if seen_refute.insert(edge.source) => {
                    refutes = true;
                    if !posteriors.contains_key(&id) {
                        local[index] -= residual.unwrap_or(1.0).clamp(0.0, 6.0);
                    }
                }
                EdgeKind::Causal {
                    strength,
                    grounding,
                } if *grounding != EdgeGrounding::Proposed => {
                    incoming[index].push(factors.len());
                    factors.push((indices[&edge.source], index, strength.unwrap_or(0.5) * 0.95));
                }
                EdgeKind::DependsOn { grounding } if *grounding != EdgeGrounding::Proposed => {
                    incoming[index].push(factors.len());
                    factors.push((indices[&edge.source], index, 0.75));
                }
                _ => {}
            }
        }
        if supports && refutes {
            conflict.insert(id);
        }
        if hard.contains(&id) {
            local[index] = -16.0;
        }
    }
    let mut messages = vec![0.0; factors.len()];
    for _ in 0..100 {
        let next: Vec<_> = factors
            .par_iter()
            .enumerate()
            .map(|(index, &(source, target, coupling))| {
                let source_signal = if hard.contains(&ids[source]) {
                    -1.0
                } else {
                    let cavity = local[source]
                        + incoming[source]
                            .iter()
                            .filter(|&&factor| factors[factor].0 != target)
                            .map(|&factor| messages[factor])
                            .sum::<f64>();
                    (cavity / 2.0).tanh()
                };
                let message = 2.0 * (coupling * source_signal).atanh();
                0.5 * (messages[index] + message)
            })
            .collect();
        let converged = next
            .iter()
            .zip(&messages)
            .all(|(after, before)| (after - before).abs() < 1e-9);
        messages = next;
        if converged {
            break;
        }
    }
    ids.into_iter()
        .enumerate()
        .map(|(index, id)| {
            let odds = local[index]
                + incoming[index]
                    .iter()
                    .map(|&factor| messages[factor])
                    .sum::<f64>();
            let probability = if hard.contains(&id) {
                0.0
            } else {
                1.0 / (1.0 + (-odds).exp())
            };
            let status = if hard.contains(&id) {
                EpistemicStatus::Falsified
            } else if anomalies.contains(&id) {
                EpistemicStatus::Anomaly
            } else if conflict.contains(&id) {
                EpistemicStatus::Contested
            } else if formal.contains(&id)
                || matches!(graph.nodes()[&id], NodeKind::Evidence { .. })
            {
                EpistemicStatus::Verified
            } else if probability >= 0.75 {
                EpistemicStatus::Leading
            } else {
                EpistemicStatus::Underdetermined
            };
            (
                id,
                NodeBelief {
                    probability,
                    entropy: entropy(probability),
                    status,
                },
            )
        })
        .collect()
}

pub fn entropy(probability: f64) -> f64 {
    if probability <= 0.0 || probability >= 1.0 {
        0.0
    } else {
        -probability * probability.log2()
            - (1.0 - probability) * (-probability).ln_1p() / std::f64::consts::LN_2
    }
}

pub(crate) fn hypothesis_label(graph: &EpistemicGraph, id: NodeId) -> Result<&str> {
    match graph.nodes().get(&id).context("missing hypothesis")? {
        NodeKind::Hypothesis { statement, .. } => Ok(statement),
        _ => anyhow::bail!("not a hypothesis"),
    }
}
