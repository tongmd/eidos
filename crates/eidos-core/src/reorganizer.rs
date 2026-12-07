use crate::{
    abstractor::Abstractor,
    belief::BeliefState,
    evaluator::{agrees, log_likelihood},
    expr::{Expr, canonicalize},
    graph::AbstractionGraph,
    ir::*,
};
use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet};

pub struct Reorganizer;
impl Reorganizer {
    pub fn equiv_rewrite(graph: &AbstractionGraph) -> Result<Option<LibraryDelta>> {
        let order = graph.topological()?;
        let symbolic: Vec<_> = order
            .iter()
            .filter_map(|id| graph.nodes()[id].expression().ok().map(|e| (*id, e)))
            .collect();
        let canonical = canonicalize(&symbolic.iter().map(|(_, e)| e.clone()).collect::<Vec<_>>())?;
        let mut forms: BTreeMap<_, _> = symbolic
            .into_iter()
            .zip(canonical)
            .map(|((id, before), (class, after))| (id, (before, class, after)))
            .collect();
        let mut groups = BTreeMap::new();
        let mut delta = empty(DeltaOp::EquivRewrite);
        for id in order {
            let node = &graph.nodes()[&id];
            let mut dependencies: Vec<_> = node
                .dependencies
                .iter()
                .map(|dep| delta.replaced_map.get(dep).copied().unwrap_or(*dep))
                .collect();
            dependencies.sort_unstable();
            dependencies.dedup();
            let mut revise_with = None;
            let mut group = None;
            if let Some((before, class, after)) = forms.remove(&id) {
                // Names remain part of the ABI for referenced library functions.
                let name = (!graph.dependents(id).is_empty()).then(|| node.name.clone());
                let key = (
                    class,
                    node.scope.clone(),
                    node.parameters.clone(),
                    dependencies.clone(),
                    name,
                );
                if let Some(&representative) = groups.get(&key) {
                    replace(&mut delta, id, representative);
                    continue;
                }
                let change = after.bits() < before.bits()
                    || (after.bits() == before.bits() && after < before);
                if change {
                    revise_with = Some(after);
                }
                group = Some(key);
            }
            let next = if revise_with.is_some() || dependencies != node.dependencies {
                let mut updated = node.clone();
                if let Some(after) = revise_with {
                    updated.complexity = after.bits();
                    updated.payload = ReprPayload::SymbolicExpr(after.to_string());
                }
                updated.dependencies = dependencies;
                updated.version += 1;
                updated.parent_ids = vec![id];
                updated.rehash()?;
                let next = updated.id;
                delta.added.push(updated);
                replace(&mut delta, id, next);
                next
            } else {
                id
            };
            if let Some(key) = group {
                groups.insert(key, next);
            }
        }
        finalize(graph, delta)
    }

    pub fn merge_discrete(
        graph: &AbstractionGraph,
        a: AbstractionId,
        b: AbstractionId,
    ) -> Result<Option<LibraryDelta>> {
        if a == b
            || !graph.dependents(b).is_empty()
            || !matches!((graph.nodes().get(&a),graph.nodes().get(&b)),(Some(a),Some(b)) if a.scope==b.scope && a.parameters==b.parameters)
        {
            return Ok(None);
        }
        let mut delta = empty(DeltaOp::EquivRewrite);
        replace(&mut delta, b, a);
        finalize(graph, delta)
    }

    pub fn factorize(graph: &AbstractionGraph) -> Result<Option<LibraryDelta>> {
        let callers: Vec<_> = graph
            .nodes()
            .values()
            .filter(|n| graph.dependents(n.id).is_empty() && n.parameters.is_empty())
            .filter_map(|n| n.expression().ok().map(|e| (n, e)))
            .collect();
        let mut subtrees = BTreeSet::new();
        for (_, expr) in &callers {
            expr.visit(&mut |e| {
                if e.bits() >= 12.0 && e.calls().is_empty() {
                    subtrees.insert(e.clone());
                }
            });
        }
        let mut subtrees: Vec<_> = subtrees.into_iter().collect();
        subtrees.sort_by(|a, b| b.bits().total_cmp(&a.bits()).then(a.cmp(b)));
        subtrees.truncate(128);
        let mut patterns: BTreeSet<_> = subtrees.iter().cloned().collect();
        for (i, a) in subtrees.iter().enumerate() {
            for b in &subtrees[i + 1..] {
                let mut holes = BTreeMap::new();
                let p = generalize(a, b, &mut holes);
                if matches!(p, Expr::Apply(_, _))
                    && holes.len() <= 4
                    && p.bits() >= 12.0
                    && safe_holes(&p, false)
                {
                    patterns.insert(p);
                }
            }
        }
        let mut best: Option<LibraryDelta> = None;
        for pattern in patterns {
            let mut variables = BTreeSet::new();
            pattern.visit(&mut |e| {
                if let Expr::Atom(a) = e
                    && a.parse::<f64>().is_err()
                    && !matches!(a.as_str(), "true" | "false" | "pi" | "e")
                {
                    variables.insert(a.clone());
                }
            });
            let params: Vec<_> = variables.into_iter().collect();
            let source = pattern.to_string();
            let suffix = ContentHash::digest(source.as_bytes()).to_string();
            let name = format!("lib_{}", &suffix[..16]);
            if graph.nodes().values().any(|n| n.name == name) {
                continue;
            }
            let mut primitive = Abstraction::symbolic(&name, &source, ScopePredicate::default())?;
            primitive.parameters = params.clone();
            primitive.rehash()?;
            let mut delta = empty(DeltaOp::Factorize {
                primitive: primitive.id,
                pattern: source,
            });
            let mut gain = -primitive.complexity;
            let mut occurrences = 0;
            for (node, before) in &callers {
                let (after, count) = substitute(before, &pattern, &params, &name);
                if count == 0 {
                    continue;
                }
                occurrences += count;
                let mut revised = revise(node, &after)?;
                revised.dependencies.push(primitive.id);
                revised.rehash()?;
                gain += node.complexity - revised.complexity;
                replace(&mut delta, node.id, revised.id);
                delta.added.push(revised);
            }
            if occurrences >= 2 && gain > best.as_ref().map_or(0.0, |d| d.mdl_gain) {
                delta.added.push(primitive);
                delta.mdl_gain = gain;
                best = Some(delta);
            }
        }
        best.map_or(Ok(None), |d| finalize(graph, d))
    }

    pub fn split_scope(
        graph: &AbstractionGraph,
        original: AbstractionId,
        history: &[Observation],
    ) -> Result<Option<LibraryDelta>> {
        let Some(node) = graph.nodes().get(&original) else {
            return Ok(None);
        };
        if !graph.dependents(original).is_empty() {
            return Ok(None);
        }
        let mut positive = Vec::new();
        let mut negative = Vec::new();
        for obs in history {
            if obs.noise_model == NoiseModel::Exact
                && let (Ok(Some(y)), Some(z)) = (
                    graph.predict(original, &obs.intervention),
                    obs.outcome.number(),
                )
            {
                if agrees(y, z) {
                    positive.push(obs);
                } else {
                    negative.push(obs);
                }
            }
        }
        if positive.len() < 3 || negative.len() < 3 {
            return Ok(None);
        }
        // Hold out one independent intervention from each class before fitting.
        let hold_positive = positive.remove(1);
        let hold_negative = negative.remove(1);
        if positive
            .iter()
            .any(|o| o.intervention == hold_positive.intervention)
            || negative
                .iter()
                .any(|o| o.intervention == hold_negative.intervention)
        {
            return Ok(None);
        }
        for axis in positive[0].intervention.keys() {
            let Some((pmin, pmax)) = extrema(&positive, axis) else {
                continue;
            };
            let Some((nmin, nmax)) = extrema(&negative, axis) else {
                continue;
            };
            let formula = if pmax < nmin {
                format!("(< {axis} {})", pmax.midpoint(nmin))
            } else if nmax < pmin {
                format!("(>= {axis} {})", nmax.midpoint(pmin))
            } else {
                continue;
            };
            let boundary = ScopePredicate::parse(&formula)?;
            if !boundary.contains(&hold_positive.intervention)?
                || boundary.contains(&hold_negative.intervention)?
            {
                continue;
            }
            let mut restricted = node.clone();
            restricted.scope = node.scope.and(&boundary);
            restricted.version += 1;
            restricted.parent_ids = vec![original];
            restricted.rehash()?;
            let scope = node.scope.and(&boundary.complement());
            let training: Vec<_> = negative.iter().map(|o| (*o).clone()).collect();
            for mut branch in Abstractor::default().propose(graph, &training, &scope, &[]) {
                branch.name = format!("{} · complementary", node.name);
                branch.parent_ids = vec![original];
                branch.version = restricted.version;
                branch.rehash()?;
                let mut delta = empty(DeltaOp::SplitScope {
                    original,
                    boundary_predicate: boundary.clone(),
                    counterexamples: negative
                        .iter()
                        .chain([&hold_negative])
                        .map(|o| o.id)
                        .collect(),
                    held_out: vec![hold_positive.id, hold_negative.id],
                });
                delta.added = vec![restricted.clone(), branch.clone()];
                replace(&mut delta, original, restricted.id);
                let mut trial = graph.clone();
                trial.apply(&delta)?;
                let fits = negative.iter().chain([&hold_negative]).all(|o| {
                    trial
                        .predict(branch.id, &o.intervention)
                        .ok()
                        .flatten()
                        .zip(o.outcome.number())
                        .is_some_and(|(a, b)| agrees(a, b))
                });
                if fits && regression(graph, &trial, &delta, history) {
                    return finalize(graph, delta);
                }
            }
        }
        Ok(None)
    }

    pub fn prune(
        graph: &AbstractionGraph,
        beliefs: &BeliefState,
        streak: u32,
        protected: &BTreeSet<AbstractionId>,
    ) -> Result<Option<LibraryDelta>> {
        let mut delta = empty(DeltaOp::Prune);
        for &id in graph.nodes().keys() {
            if protected.contains(&id) || !graph.dependents(id).is_empty() {
                continue;
            }
            let mut frames = beliefs
                .frames
                .values()
                .filter(|f| f.falsified.contains(&id) || f.log_posteriors.contains_key(&id))
                .peekable();
            if frames.peek().is_some()
                && frames.all(|f| {
                    f.falsified.contains(&id)
                        || f.low_mass_streak.get(&id).is_some_and(|&n| n >= streak)
                })
            {
                delta.removed.push(id);
            }
        }
        finalize(graph, delta)
    }
}

fn extrema(rows: &[&Observation], key: &str) -> Option<(f64, f64)> {
    rows.iter()
        .try_fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), o| {
            let x = o.intervention.get(key)?.number()?;
            Some((lo.min(x), hi.max(x)))
        })
}
fn empty(op: DeltaOp) -> LibraryDelta {
    LibraryDelta {
        op,
        added: vec![],
        removed: vec![],
        replaced_map: BTreeMap::new(),
        mdl_gain: 0.0,
    }
}
fn replace(delta: &mut LibraryDelta, old: AbstractionId, new: AbstractionId) {
    delta.removed.push(old);
    delta.replaced_map.insert(old, new);
}
fn revise(n: &Abstraction, expr: &Expr) -> Result<Abstraction> {
    let mut node = n.clone();
    node.payload = ReprPayload::SymbolicExpr(expr.to_string());
    node.complexity = expr.bits();
    node.version += 1;
    node.parent_ids = vec![n.id];
    node.rehash()?;
    Ok(node)
}
fn finalize(graph: &AbstractionGraph, mut delta: LibraryDelta) -> Result<Option<LibraryDelta>> {
    if delta.added.is_empty() && delta.removed.is_empty() {
        return Ok(None);
    }
    let mut trial = graph.clone();
    trial.apply(&delta)?;
    delta.mdl_gain = graph.total_mdl() - trial.total_mdl();
    Ok(Some(delta))
}
fn generalize(a: &Expr, b: &Expr, holes: &mut BTreeMap<(Expr, Expr), String>) -> Expr {
    if a == b {
        return a.clone();
    }
    if let (Expr::Apply(op, x), Expr::Apply(other, y)) = (a, b)
        && op == other
        && x.len() == y.len()
    {
        return Expr::Apply(
            op.clone(),
            x.iter()
                .zip(y)
                .map(|(a, b)| generalize(a, b, holes))
                .collect(),
        );
    }
    let next = holes.len();
    Expr::Atom(
        holes
            .entry((a.clone(), b.clone()))
            .or_insert_with(|| format!("?{next}"))
            .clone(),
    )
}
fn safe_holes(pattern: &Expr, lazy: bool) -> bool {
    match pattern {
        Expr::Atom(s) => !lazy || !s.starts_with('?'),
        Expr::Apply(op, children) => children.iter().enumerate().all(|(i, c)| {
            safe_holes(
                c,
                lazy || (i > 0 && matches!(op.as_str(), "if" | "and" | "or")),
            )
        }),
    }
}
fn matches_pattern<'a>(
    expr: &'a Expr,
    pattern: &Expr,
    bindings: &mut BTreeMap<String, &'a Expr>,
) -> bool {
    match (expr, pattern) {
        (_, Expr::Atom(s)) if s.starts_with('?') => {
            *bindings.entry(s.clone()).or_insert(expr) == expr
        }
        (Expr::Apply(a, x), Expr::Apply(b, y)) => {
            a == b
                && x.len() == y.len()
                && x.iter()
                    .zip(y)
                    .all(|(e, p)| matches_pattern(e, p, bindings))
        }
        _ => expr == pattern,
    }
}
fn substitute(expr: &Expr, pattern: &Expr, params: &[String], name: &str) -> (Expr, usize) {
    let mut bindings = BTreeMap::new();
    if matches_pattern(expr, pattern, &mut bindings) {
        let call = Expr::Apply(
            "call".into(),
            std::iter::once(Expr::Atom(format!("@{name}")))
                .chain(params.iter().map(|p| {
                    bindings
                        .get(p)
                        .map_or_else(|| Expr::Atom(p.clone()), |e| (*e).clone())
                }))
                .collect(),
        );
        if call.bits() < expr.bits() {
            return (call, 1);
        }
    }
    if let Expr::Apply(op, args) = expr {
        let (children, counts): (Vec<_>, Vec<_>) = args
            .iter()
            .map(|e| substitute(e, pattern, params, name))
            .unzip();
        (Expr::Apply(op.clone(), children), counts.into_iter().sum())
    } else {
        (expr.clone(), 0)
    }
}

pub fn regression(
    before: &AbstractionGraph,
    after: &AbstractionGraph,
    delta: &LibraryDelta,
    history: &[Observation],
) -> bool {
    for (&old, &new) in &delta.replaced_map {
        for obs in history {
            let prior = match before.predict(old, &obs.intervention) {
                Ok(Some(y)) => y,
                Ok(None) => continue,
                Err(_) if after.predict(new, &obs.intervention).is_err() => continue,
                Err(_) => return false,
            };
            if let DeltaOp::SplitScope { original, .. } = delta.op
                && old == original
            {
                let Some(y) = obs.outcome.number() else {
                    continue;
                };
                let permitted = delta
                    .added
                    .iter()
                    .filter_map(|n| after.predict(n.id, &obs.intervention).ok().flatten())
                    .collect::<Vec<_>>();
                if permitted.len() != 1 {
                    return false;
                }
                let previous = log_likelihood(&obs.noise_model, prior, y);
                let revised = log_likelihood(&obs.noise_model, permitted[0], y);
                if !matches!((previous,revised),(Ok(a),Ok(b)) if b >= a - 1e-8) {
                    return false;
                }
            } else if !matches!(after.predict(new,&obs.intervention),Ok(Some(next)) if agrees(prior,next))
            {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn factorization_saves_bits_and_preserves_values() {
        let nodes: Vec<_> = (0..6)
            .map(|i| {
                Abstraction::symbolic(
                    &format!("task{i}"),
                    &format!("(+ (sin (exp (abs (+ x {i})))) (* x {i}))"),
                    ScopePredicate::default(),
                )
                .unwrap()
            })
            .collect();
        let mut graph = AbstractionGraph::default();
        graph.apply(&LibraryDelta::compose(nodes)).unwrap();
        let delta = Reorganizer::factorize(&graph).unwrap().unwrap();
        assert!(delta.mdl_gain > 0.0);
        let mut trial = graph.clone();
        trial.apply(&delta).unwrap();
        for (old, new) in delta.replaced_map {
            assert_eq!(
                graph.predict(old, &input(0.2)).unwrap(),
                trial.predict(new, &input(0.2)).unwrap()
            );
        }
    }
    #[test]
    fn split_uses_independent_validation() {
        let node = Abstraction::symbolic("law", "(* 2 x)", ScopePredicate::default()).unwrap();
        let mut graph = AbstractionGraph::default();
        graph
            .apply(&LibraryDelta::compose(vec![node.clone()]))
            .unwrap();
        let mut rows: Vec<_> = [0., 1., 2., 4., 5., 6.]
            .into_iter()
            .enumerate()
            .map(|(i, x)| {
                Observation::new(
                    input(x),
                    Value::Float(if x < 3. { 2. * x } else { 3. * x + 1. }),
                    NoiseModel::Exact,
                    i as u64,
                    None,
                )
                .unwrap()
            })
            .collect();
        let delta = Reorganizer::split_scope(&graph, node.id, &rows)
            .unwrap()
            .unwrap();
        assert!(matches!(delta.op,DeltaOp::SplitScope { ref held_out,.. } if held_out.len()==2));
        rows[4].outcome = Value::Float(99.);
        assert!(
            Reorganizer::split_scope(&graph, node.id, &rows)
                .unwrap()
                .is_none()
        );
    }
    #[test]
    fn equality_merge_preserves_frame_mass() {
        use crate::belief::FrameBelief;
        let nodes = ["(+ x 0)", "x"]
            .map(|e| Abstraction::symbolic(e, e, ScopePredicate::default()).unwrap());
        let mut graph = AbstractionGraph::default();
        graph.apply(&LibraryDelta::compose(nodes.to_vec())).unwrap();
        let mut frame = FrameBelief::new("law", &nodes, 0., 0.1).unwrap();
        let delta = Reorganizer::equiv_rewrite(&graph).unwrap().unwrap();
        frame.migrate(&delta);
        assert_eq!(frame.log_posteriors.len(), 1);
        assert!((frame.log_posteriors.values().next().unwrap().exp() - 0.9).abs() < 1e-12);
    }
}
