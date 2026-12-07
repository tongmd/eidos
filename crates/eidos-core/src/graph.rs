use crate::ir::*;
use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};

type ReverseIndex = HashMap<AbstractionId, Vec<AbstractionId>>;

#[derive(Debug, Default, Clone, Serialize, PartialEq)]
pub struct AbstractionGraph {
    nodes: BTreeMap<AbstractionId, Abstraction>,
    #[serde(skip)]
    reverse: ReverseIndex,
    version: u64,
}
impl<'de> Deserialize<'de> for AbstractionGraph {
    fn deserialize<D: serde::Deserializer<'de>>(
        deserializer: D,
    ) -> std::result::Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Stored {
            nodes: BTreeMap<AbstractionId, Abstraction>,
            version: u64,
        }
        let stored = Stored::deserialize(deserializer)?;
        let mut graph = Self {
            nodes: stored.nodes,
            version: stored.version,
            reverse: HashMap::new(),
        };
        graph.rebuild().map_err(serde::de::Error::custom)?;
        Ok(graph)
    }
}
impl AbstractionGraph {
    pub fn nodes(&self) -> &BTreeMap<AbstractionId, Abstraction> {
        &self.nodes
    }
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn dependents(&self, id: AbstractionId) -> &[AbstractionId] {
        self.reverse.get(&id).map_or(&[], Vec::as_slice)
    }
    pub fn total_mdl(&self) -> f64 {
        self.nodes.values().map(|n| n.complexity).sum()
    }
    fn index(&self) -> Result<(Vec<AbstractionId>, ReverseIndex)> {
        let mut degree = BTreeMap::new();
        let mut reverse: HashMap<_, Vec<_>> = HashMap::new();
        for (id, node) in &self.nodes {
            degree.insert(*id, node.dependencies.len());
            for dep in &node.dependencies {
                ensure!(self.nodes.contains_key(dep), "missing dependency {dep}");
                reverse.entry(*dep).or_default().push(*id);
            }
        }
        let mut ready: VecDeque<_> = degree
            .iter()
            .filter(|(_, d)| **d == 0)
            .map(|(id, _)| *id)
            .collect();
        let mut visited = Vec::with_capacity(degree.len());
        while let Some(id) = ready.pop_front() {
            visited.push(id);
            for child in reverse.get(&id).into_iter().flatten() {
                let degree = degree.get_mut(child).expect("indexed child");
                *degree -= 1;
                if *degree == 0 {
                    ready.push_back(*child);
                }
            }
        }
        ensure!(
            visited.len() == self.nodes.len(),
            "abstraction dependency cycle"
        );
        Ok((visited, reverse))
    }
    pub fn rebuild(&mut self) -> Result<()> {
        self.reverse = self.index()?.1;
        Ok(())
    }
    pub fn topological(&self) -> Result<Vec<AbstractionId>> {
        Ok(self.index()?.0)
    }
    pub fn apply(&mut self, delta: &LibraryDelta) -> Result<()> {
        let mut staged = self.clone();
        for id in &delta.removed {
            ensure!(
                staged.nodes.remove(id).is_some(),
                "unknown removed abstraction {id}"
            );
        }
        for node in &delta.added {
            ensure!(
                staged.nodes.insert(node.id, node.clone()).is_none(),
                "duplicate abstraction {}",
                node.id
            );
        }
        staged.rebuild()?;
        for node in &delta.added {
            ensure!(
                node.id == node.content_id()?,
                "abstraction content address mismatch"
            );
            ensure!(
                node.complexity.is_finite() && node.complexity >= 0.0,
                "invalid abstraction complexity"
            );
            ScopePredicate::parse(&node.scope.formula)?;
            if matches!(node.payload, ReprPayload::SymbolicExpr(_)) {
                let expr = node.expression()?;
                expr.validate()?;
                for name in expr.calls() {
                    ensure!(
                        node.dependencies
                            .iter()
                            .filter(|id| staged.nodes[id].name == name)
                            .count()
                            == 1,
                        "unresolved or ambiguous library call {name}"
                    );
                }
            }
        }
        for (from, to) in &delta.replaced_map {
            ensure!(
                delta.removed.contains(from) && staged.nodes.contains_key(to),
                "invalid replacement"
            );
        }
        staged.version += 1;
        *self = staged;
        Ok(())
    }
    pub fn predict(&self, id: AbstractionId, inputs: &Inputs) -> Result<Option<f64>> {
        let node = self.nodes.get(&id).context("unknown abstraction")?;
        if !node.scope.contains(inputs)? {
            return Ok(None);
        }
        self.eval(node, inputs, 0).map(Some)
    }
    fn eval(&self, node: &Abstraction, inputs: &Inputs, depth: usize) -> Result<f64> {
        ensure!(depth < 128, "library call depth limit");
        node.expression()?.eval(inputs, &|name, args| {
            let target = node
                .dependencies
                .iter()
                .filter_map(|id| self.nodes.get(id))
                .find(|n| n.name == name)
                .with_context(|| format!("unknown library call {name}"))?;
            if args.len() != target.parameters.len() {
                bail!("wrong arity for {name}");
            }
            let mut bindings = inputs.clone();
            bindings.extend(
                target
                    .parameters
                    .iter()
                    .cloned()
                    .zip(args.iter().copied().map(Value::Float)),
            );
            ensure!(
                target.scope.contains(&bindings)?,
                "call outside scope of {name}"
            );
            self.eval(target, &bindings, depth + 1)
        })
    }
    pub fn dot(&self) -> String {
        let mut lines = vec!["digraph abstractions {".into(), "  rankdir=LR;".into()];
        for (id, node) in &self.nodes {
            let label = serde_json::to_string(&format!("{}\n{}", node.name, node.scope.formula))
                .expect("string");
            lines.push(format!("  \"{id}\" [label={label}];"));
            for dep in &node.dependencies {
                lines.push(format!("  \"{dep}\" -> \"{id}\";"));
            }
        }
        lines.push("}".into());
        lines.join("\n") + "\n"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cycle_is_rejected_before_commit() {
        let mut graph = AbstractionGraph::default();
        let mut n = Abstraction::symbolic("x", "x", ScopePredicate::default()).unwrap();
        graph
            .apply(&LibraryDelta::compose(vec![n.clone()]))
            .unwrap();
        let before = graph.clone();
        n.dependencies.push(n.id);
        let mut delta = LibraryDelta::compose(vec![n.clone()]);
        delta.removed.push(n.id);
        assert!(
            graph
                .apply(&delta)
                .unwrap_err()
                .to_string()
                .contains("cycle")
        );
        assert_eq!(before, graph);
    }
}
