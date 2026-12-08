use crate::belief::Beliefs;
use eidos_graph::{AbstractionCertificate, EdgeGrounding, EdgeKind, EpistemicGraph, NodeKind};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AbstractionReason {
    ExplanatoryBreakdown,
    ComprehensionBottleneck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum AbstractionSignal {
    NotNeeded,
    Needed(AbstractionReason),
}

pub struct AbstractionAdvisor;

impl AbstractionAdvisor {
    pub fn evaluate(graph: &EpistemicGraph, beliefs: &Beliefs) -> AbstractionSignal {
        if !beliefs.log_likelihoods.is_empty() && beliefs.open_world_mass >= 0.35 {
            return AbstractionSignal::Needed(AbstractionReason::ExplanatoryBreakdown);
        }
        let view = graph.project_view(0, &BTreeSet::new());
        let mut neighbors = std::collections::BTreeMap::<_, BTreeSet<_>>::new();
        for edge in view.edges {
            if matches!(
                edge.kind,
                EdgeKind::Causal { grounding, .. } | EdgeKind::DependsOn { grounding }
                    if *grounding != EdgeGrounding::Proposed
            ) || matches!(
                edge.kind,
                EdgeKind::Supports { .. } | EdgeKind::Refutes { .. }
            ) {
                neighbors
                    .entry(edge.source)
                    .or_default()
                    .insert(edge.target);
                neighbors
                    .entry(edge.target)
                    .or_default()
                    .insert(edge.source);
            }
        }
        let mut seen = BTreeSet::new();
        for &root in neighbors.keys() {
            let mut pending = vec![root];
            let mut size = 0;
            let mut degree = 0;
            let mut anomalies = 0;
            while let Some(id) = pending.pop() {
                if !seen.insert(id) {
                    continue;
                }
                anomalies += usize::from(beliefs.anomalies.contains(&id));
                if !matches!(
                    graph.nodes()[&id],
                    NodeKind::Evidence { .. } | NodeKind::Literature { .. }
                ) {
                    size += 1;
                    degree += neighbors[&id]
                        .iter()
                        .filter(|neighbor| {
                            !matches!(
                                graph.nodes()[neighbor],
                                NodeKind::Evidence { .. } | NodeKind::Literature { .. }
                            )
                        })
                        .count();
                }
                pending.extend(neighbors[&id].iter().copied());
            }
            if anomalies >= 3 {
                return AbstractionSignal::Needed(AbstractionReason::ExplanatoryBreakdown);
            }
            if size >= 6 && degree >= 3 * size && !beliefs.log_posteriors.is_empty() {
                return AbstractionSignal::Needed(AbstractionReason::ComprehensionBottleneck);
            }
        }
        AbstractionSignal::NotNeeded
    }
}

pub struct CausalAbstractionVerifier;

impl CausalAbstractionVerifier {
    pub fn certify(
        before_ll: f64,
        after_ll: f64,
        complexity_before: f64,
        complexity_after: f64,
        max_ll_drop: f64,
    ) -> AbstractionCertificate {
        AbstractionCertificate {
            fidelity_delta_ll: after_ll - before_ll,
            complexity_before,
            complexity_after,
            max_ll_drop,
        }
    }
}
