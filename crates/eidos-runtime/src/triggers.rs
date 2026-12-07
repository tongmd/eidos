use crate::core::{belief::FrameBelief, graph::AbstractionGraph, ir::*};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum TriggerKind {
    Anomaly,
    Stagnation,
    MdlBloat,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub kind: TriggerKind,
    pub measurement: f64,
    pub threshold: f64,
    pub metric: String,
}
#[derive(Clone, Copy)]
pub struct AnomalyTrigger {
    pub minimum_prior: f64,
    pub minimum_log_likelihood: f64,
    pub maximum_residual: f64,
}
#[derive(Clone, Copy)]
pub struct StagnationTrigger {
    pub minimum_entropy: f64,
    pub maximum_eig: f64,
}
#[derive(Clone, Copy)]
pub struct MdlBloatTrigger {
    pub maximum_bits: f64,
    pub maximum_nodes: usize,
}
#[derive(Clone, Copy)]
pub struct Triggers {
    pub anomaly: AnomalyTrigger,
    pub stagnation: StagnationTrigger,
    pub bloat: MdlBloatTrigger,
}
impl Default for Triggers {
    fn default() -> Self {
        Self {
            anomaly: AnomalyTrigger {
                minimum_prior: 0.2,
                minimum_log_likelihood: -6.0,
                maximum_residual: 0.75,
            },
            stagnation: StagnationTrigger {
                minimum_entropy: 0.65,
                maximum_eig: 0.05,
            },
            bloat: MdlBloatTrigger {
                maximum_bits: 160.0,
                maximum_nodes: 32,
            },
        }
    }
}
impl Triggers {
    pub fn detect(
        &self,
        before: &FrameBelief,
        after: &FrameBelief,
        graph: &AbstractionGraph,
        feedback: &[Feedback],
        eig: f64,
    ) -> Vec<Diagnostic> {
        let mut diagnostics = Vec::new();
        for f in feedback {
            match &f.verdict {
                Verdict::Falsified { abstraction_id, .. } => {
                    let prior = before
                        .log_posteriors
                        .get(abstraction_id)
                        .map_or(0., |p| p.exp());
                    if prior > self.anomaly.minimum_prior {
                        diagnostics.push(diagnostic(
                            TriggerKind::Anomaly,
                            prior,
                            self.anomaly.minimum_prior,
                            "falsified prior mass",
                        ));
                    }
                }
                Verdict::Probabilistic {
                    log_likelihoods, ..
                } => {
                    let best = log_likelihoods
                        .values()
                        .flatten()
                        .copied()
                        .fold(-f64::MAX, f64::max);
                    if best < self.anomaly.minimum_log_likelihood {
                        diagnostics.push(diagnostic(
                            TriggerKind::Anomaly,
                            best,
                            self.anomaly.minimum_log_likelihood,
                            "best log likelihood",
                        ));
                    }
                }
                _ => {}
            }
        }
        if after.unexplained_mass > self.anomaly.maximum_residual
            && feedback
                .iter()
                .any(|f| !matches!(f.verdict, Verdict::ExecutionError(_)))
        {
            diagnostics.push(diagnostic(
                TriggerKind::Anomaly,
                after.unexplained_mass,
                self.anomaly.maximum_residual,
                "unexplained probability",
            ));
        }
        if after.entropy_bits > self.stagnation.minimum_entropy && eig < self.stagnation.maximum_eig
        {
            diagnostics.push(diagnostic(
                TriggerKind::Stagnation,
                eig,
                self.stagnation.maximum_eig,
                "EIG with high frame entropy",
            ));
        }
        if graph.total_mdl() > self.bloat.maximum_bits {
            diagnostics.push(diagnostic(
                TriggerKind::MdlBloat,
                graph.total_mdl(),
                self.bloat.maximum_bits,
                "library bits",
            ));
        }
        if graph.nodes().len() > self.bloat.maximum_nodes {
            diagnostics.push(diagnostic(
                TriggerKind::MdlBloat,
                graph.nodes().len() as f64,
                self.bloat.maximum_nodes as f64,
                "library nodes",
            ));
        }
        diagnostics
    }
}
fn diagnostic(kind: TriggerKind, measurement: f64, threshold: f64, metric: &str) -> Diagnostic {
    Diagnostic {
        kind,
        measurement,
        threshold,
        metric: metric.into(),
    }
}
