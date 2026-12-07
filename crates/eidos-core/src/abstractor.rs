use crate::{
    evaluator::{agrees, log_likelihood},
    expr::Expr,
    graph::AbstractionGraph,
    ir::*,
};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub struct Abstractor {
    pub primitive_limit: usize,
    pub candidate_limit: usize,
}
impl Default for Abstractor {
    fn default() -> Self {
        Self {
            primitive_limit: 8,
            candidate_limit: 32,
        }
    }
}
impl Abstractor {
    pub fn propose(
        &self,
        graph: &AbstractionGraph,
        observations: &[Observation],
        scope: &ScopePredicate,
        external: &[String],
    ) -> Vec<Abstraction> {
        let mut grammar: BTreeSet<String> = external.iter().cloned().collect();
        let variables: BTreeSet<_> = observations
            .iter()
            .flat_map(|o| o.intervention.keys())
            .cloned()
            .collect();
        let mut primitives: Vec<_> = graph
            .nodes()
            .values()
            .filter(|n| n.scope == ScopePredicate::default() && n.parameters.len() <= 1)
            .collect();
        primitives.sort_by_key(|n| (std::cmp::Reverse(graph.dependents(n.id).len()), n.id));
        grammar.extend(["0".into(), "1".into()]);
        if let Some(y) = observations.first().and_then(|o| o.outcome.number()) {
            grammar.insert(y.to_string());
        }
        for x in variables {
            grammar.extend([
                x.clone(),
                format!("(^ {x} 2)"),
                format!("(sin {x})"),
                format!("(abs {x})"),
            ]);
            for k in [-3, -2, -1, 1, 2, 3] {
                grammar.insert(format!("(* {k} {x})"));
                for b in -3..=3 {
                    grammar.insert(format!("(+ (* {k} {x}) {b})"));
                }
            }
            let samples: Vec<_> = observations
                .iter()
                .filter_map(|o| Some((o.intervention.get(&x)?.number()?, o.outcome.number()?)))
                .collect();
            if let Some(&(x0, y0)) = samples.first()
                && let Some(&(x1, y1)) = samples.iter().find(|(x1, _)| *x1 != x0)
            {
                let slope = (y1 - y0) / (x1 - x0);
                grammar.insert(format!("(+ (* {slope} {x}) {})", y0 - slope * x0));
            }
            for n in primitives.iter().take(self.primitive_limit) {
                let call = if n.parameters.is_empty() {
                    format!("(call @{})", n.name)
                } else {
                    format!("(call @{} {x})", n.name)
                };
                grammar.extend([call.clone(), format!("(+ {call} {x})")]);
            }
        }
        let mut candidates = Vec::new();
        for source in grammar {
            let Ok(mut node) = Abstraction::symbolic("candidate", &source, scope.clone()) else {
                continue;
            };
            let Ok(expr) = node.expression() else {
                continue;
            };
            if !variables_bound(&expr, observations) {
                continue;
            }
            let Some(deps) = expr
                .calls()
                .iter()
                .map(|name| primitives.iter().find(|n| &n.name == name).map(|n| n.id))
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            node.dependencies = deps;
            if node.rehash().is_err() {
                continue;
            }
            let mut trial = graph.clone();
            if trial
                .apply(&LibraryDelta::compose(vec![node.clone()]))
                .is_err()
            {
                continue;
            }
            let mut loss = 0.0;
            for obs in observations {
                let pair = trial
                    .predict(node.id, &obs.intervention)
                    .ok()
                    .flatten()
                    .zip(obs.outcome.number());
                loss += match (pair, &obs.noise_model) {
                    (Some((p, y)), NoiseModel::Exact) => {
                        if agrees(p, y) {
                            0.0
                        } else {
                            1.0
                        }
                    }
                    (Some((p, y)), model) => {
                        -log_likelihood(model, p, y).unwrap_or(f64::NEG_INFINITY)
                    }
                    _ => f64::INFINITY,
                };
            }
            if loss.is_finite() {
                candidates.push((node, loss));
            }
        }
        candidates.sort_by(|(a, x), (b, y)| {
            x.total_cmp(y)
                .then(a.complexity.total_cmp(&b.complexity))
                .then(a.id.cmp(&b.id))
        });
        let mut best_bits = f64::INFINITY;
        let mut best_loss = f64::NEG_INFINITY;
        candidates
            .into_iter()
            .filter_map(|(node, loss)| {
                if node.complexity < best_bits
                    || (node.complexity == best_bits && loss == best_loss)
                {
                    best_bits = node.complexity;
                    best_loss = loss;
                    Some(node)
                } else {
                    None
                }
            })
            .take(self.candidate_limit)
            .collect()
    }
}
fn variables_bound(expr: &Expr, observations: &[Observation]) -> bool {
    let mut valid = true;
    expr.visit(&mut |e| {
        if let Expr::Atom(a) = e
            && !a.starts_with('@')
            && !matches!(a.as_str(), "true" | "false" | "pi" | "e")
            && a.parse::<f64>().is_err()
            && !observations.iter().all(|o| o.intervention.contains_key(a))
        {
            valid = false;
        }
    });
    valid
}
