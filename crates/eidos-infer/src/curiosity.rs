use crate::{
    NoiseModel, Prediction,
    belief::{Beliefs, hypothesis_label},
};
use anyhow::{Context, Result, ensure};
use eidos_core::stats::eig;
use eidos_graph::{EdgeKind, EpistemicGraph, NodeId};
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub enum QuestionKind {
    Quantitative {
        noise: NoiseModel,
        predictions: BTreeMap<NodeId, Prediction>,
    },
    Structural {
        target: NodeId,
    },
    Literature {
        target: NodeId,
    },
    Ablation {
        target: NodeId,
    },
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Question {
    pub prompt: String,
    pub cost: f64,
    pub kind: QuestionKind,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RankedQuestion {
    pub index: usize,
    pub score: f64,
    pub why_it_matters: String,
}

pub fn rank_questions(
    graph: &EpistemicGraph,
    beliefs: &Beliefs,
    questions: &[Question],
    seed: u64,
) -> Result<Vec<RankedQuestion>> {
    let mut ranked = questions.par_iter().enumerate().map(|(index, question)| {
        ensure!(question.cost.is_finite() && question.cost > 0.0 && !question.prompt.trim().is_empty(), "invalid question cost or prompt");
        let (value, why_it_matters) = match &question.kind {
            QuestionKind::Quantitative { noise, predictions } => {
                ensure!(predictions.keys().eq(beliefs.log_posteriors.keys()), "provide one predictive distribution per representative model");
                let models = predictions.iter().map(|(&id, prediction)| Ok((beliefs.log_posteriors[&id].exp(), prediction.clone().canonical()?))).collect::<Result<Vec<_>>>()?;
                let weighted: Vec<_> = models.iter().map(|(weight, prediction)| (*weight, prediction)).collect();
                let value = eig(&weighted, beliefs.open_world_mass, noise, seed).context("estimating predictive information gain")?;
                let mut pair = None;
                'compare: for (left_index, (&left, _)) in predictions.iter().enumerate() {
                    for (right_index, (&right, _)) in predictions.iter().enumerate().skip(left_index + 1) {
                        if models[left_index].0 > 0.0 && models[right_index].0 > 0.0 && models[left_index].1 != models[right_index].1 {
                            pair = Some((hypothesis_label(graph, left)?, hypothesis_label(graph, right)?));
                            break 'compare;
                        }
                    }
                }
                let why = match pair {
                    Some((left, right)) => format!("The two explanations ‘{left}’ and ‘{right}’ predict different outcomes here. This measurement can help tell them apart."),
                    None => "This measurement checks whether the current explanations can account for what we observe.".into(),
                };
                (value, why)
            }
            QuestionKind::Structural { target } | QuestionKind::Literature { target } | QuestionKind::Ablation { target } => {
                let belief = beliefs.nodes.get(target).context("question target has no scientific belief")?;
                ensure!(graph.nodes().contains_key(target), "question target is not in the graph");
                let mut downstream = BTreeSet::from([*target]);
                let mut pending = vec![*target];
                while let Some(node) = pending.pop() {
                    for edge in graph.outgoing(node).filter(|edge| matches!(edge.kind, EdgeKind::Causal { .. } | EdgeKind::DependsOn { .. })) {
                        if downstream.insert(edge.target) { pending.push(edge.target); }
                    }
                }
                let radius = downstream.len() - 1;
                let competition = graph.outgoing(*target).chain(graph.incoming(*target)).any(|edge| matches!(edge.kind, EdgeKind::CompetesWith { .. }));
                let action = match question.kind {
                    QuestionKind::Literature { .. } => "Checking the published evidence",
                    QuestionKind::Ablation { .. } => "Removing this part and checking what changes",
                    _ => "Checking this explanation",
                };
                let impact = if radius == 0 { "clarifies this point".into() } else { format!("could clarify this point and {radius} other parts of the explanation") };
                let rival = if competition { " It may also help distinguish competing explanations." } else { "" };
                (belief.entropy * (1.0 + radius as f64) + if competition { 0.5 } else { 0.0 }, format!("{action} {impact}.{rival}"))
            }
        };
        let score = value / question.cost;
        ensure!(score.is_finite(), "question score overflow");
        Ok(RankedQuestion { index, score, why_it_matters })
    }).collect::<Result<Vec<_>>>()?;
    ranked.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.index.cmp(&right.index))
    });
    Ok(ranked)
}
