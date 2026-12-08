use crate::*;
use anyhow::{Context, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

static EDIT_IDS: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Default)]
pub struct EpistemicGraph {
    nodes: BTreeMap<NodeId, NodeKind>,
    edges: BTreeMap<EdgeId, Edge>,
    outgoing: BTreeMap<NodeId, BTreeSet<EdgeId>>,
    incoming: BTreeMap<NodeId, BTreeSet<EdgeId>>,
    tip: u64,
}

#[derive(Debug)]
pub struct Surgery<T> {
    pub result: T,
    pub undo: Undo,
}

#[derive(Debug)]
pub struct Undo {
    before: u64,
    after: u64,
    nodes: Vec<NodeId>,
    edges: Vec<EdgeId>,
}

#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum EvidenceLink {
    Supports {
        log_likelihood: Option<f64>,
        weight: f64,
    },
    Refutes {
        residual: Option<f64>,
        hard_falsification: bool,
    },
}

#[derive(Debug, PartialEq, serde::Serialize)]
pub struct GraphView<'graph> {
    pub nodes: BTreeMap<NodeId, &'graph NodeKind>,
    pub edges: Vec<ViewEdge<'graph>>,
}

#[derive(Debug, PartialEq, serde::Serialize)]
pub struct ViewEdge<'graph> {
    pub source: NodeId,
    pub target: NodeId,
    pub kind: &'graph EdgeKind,
    pub provenance: Vec<EdgeId>,
}

impl EpistemicGraph {
    pub fn nodes(&self) -> &BTreeMap<NodeId, NodeKind> {
        &self.nodes
    }
    pub fn edges(&self) -> &BTreeMap<EdgeId, Edge> {
        &self.edges
    }
    pub fn outgoing(&self, node: NodeId) -> impl Iterator<Item = &Edge> {
        self.outgoing
            .get(&node)
            .into_iter()
            .flatten()
            .map(|id| &self.edges[id])
    }
    pub fn incoming(&self, node: NodeId) -> impl Iterator<Item = &Edge> {
        self.incoming
            .get(&node)
            .into_iter()
            .flatten()
            .map(|id| &self.edges[id])
    }
    fn advance(&mut self) {
        self.tip = EDIT_IDS.fetch_add(1, Ordering::Relaxed);
    }

    pub fn add_node(&mut self, node: NodeKind) -> Result<NodeId> {
        ensure!(
            !matches!(node, NodeKind::Concept { .. }),
            "concepts require graph surgery"
        );
        self.insert_node(node)
    }

    fn insert_node(&mut self, node: NodeKind) -> Result<NodeId> {
        node.validate()?;
        let id = NodeId(ContentHash::canonical("eidos v0.3 graph node", &node)?);
        if let std::collections::btree_map::Entry::Vacant(entry) = self.nodes.entry(id) {
            entry.insert(node);
            self.advance();
        }
        Ok(id)
    }

    pub fn add_edge(&mut self, source: NodeId, target: NodeId, kind: EdgeKind) -> Result<EdgeId> {
        let source_node = self.nodes.get(&source).context("missing source")?;
        let target_node = self.nodes.get(&target).context("missing target")?;
        ensure!(source != target, "self edge");
        let scientific = |node: &NodeKind| matches!(node, NodeKind::Evidence { outcome, .. } if outcome.is_scientific());
        let failure = |node: &NodeKind| matches!(node, NodeKind::Evidence { outcome, .. } if !outcome.is_scientific());
        ensure!(
            !failure(source_node) && !failure(target_node),
            "operational failures are audit-only"
        );
        match &kind {
            EdgeKind::Supports {
                log_likelihood,
                weight,
                ..
            } => {
                ensure!(
                    log_likelihood.is_none_or(f64::is_finite)
                        && weight.is_finite()
                        && *weight > 0.0,
                    "invalid support weight or likelihood"
                );
            }
            EdgeKind::Refutes { residual, .. } => {
                ensure!(
                    residual.is_none_or(|value| value.is_finite() && value >= 0.0),
                    "invalid residual magnitude"
                );
            }
            EdgeKind::Causal { strength, .. } => {
                ensure!(
                    strength.is_none_or(|value| (-1.0..=1.0).contains(&value)),
                    "invalid causal strength"
                );
            }
            EdgeKind::Abstracts {
                fidelity_score,
                complexity_saved,
            } => {
                ensure!(
                    fidelity_score.is_finite()
                        && complexity_saved.is_finite()
                        && *complexity_saved > 0.0,
                    "invalid abstraction edge"
                );
            }
            EdgeKind::SplitsScope { condition } => {
                ensure!(
                    !condition.trim().is_empty()
                        && matches!(source_node, NodeKind::Hypothesis { .. })
                        && matches!(target_node, NodeKind::Hypothesis { .. }),
                    "invalid scope split edge"
                );
            }
            _ => {}
        }
        match &kind {
            EdgeKind::Supports { witness, .. } | EdgeKind::Refutes { witness, .. } => {
                ensure!(
                    matches!(source_node, NodeKind::Evidence { artifact_hash, .. } if artifact_hash == witness)
                        && scientific(source_node),
                    "support/refutation requires its scientific evidence witness"
                );
            }
            EdgeKind::Causal { grounding, .. } | EdgeKind::DependsOn { grounding } => {
                let valid = match grounding {
                    EdgeGrounding::Proposed => true,
                    EdgeGrounding::Literature(id) => {
                        matches!(self.nodes.get(id), Some(NodeKind::Literature { .. }))
                    }
                    EdgeGrounding::Statistical(id) => matches!(
                        self.nodes.get(id),
                        Some(NodeKind::Evidence {
                            outcome: EvidenceOutcome::StatTest { .. }
                                | EvidenceOutcome::Measurement { .. },
                            ..
                        })
                    ),
                    EdgeGrounding::Executable(id) => self.nodes.get(id).is_some_and(scientific),
                    EdgeGrounding::Formal(id) => matches!(
                        self.nodes.get(id),
                        Some(NodeKind::Evidence {
                            outcome: EvidenceOutcome::FormalResult { holds: true },
                            ..
                        })
                    ),
                };
                ensure!(valid, "invalid edge grounding");
            }
            _ => {}
        }
        let edge = Edge {
            source,
            target,
            kind,
        };
        let id = EdgeId(ContentHash::canonical("eidos v0.3 graph edge", &edge)?);
        if self.edges.contains_key(&id) {
            return Ok(id);
        }
        let acyclic = |kind: &EdgeKind| {
            matches!(
                kind,
                EdgeKind::Abstracts { .. } | EdgeKind::DependsOn { .. }
            )
        };
        if acyclic(&edge.kind) {
            let mut pending = vec![target];
            let mut seen = BTreeSet::new();
            while let Some(node) = pending.pop() {
                ensure!(node != source, "abstraction/dependency cycle");
                if seen.insert(node) {
                    pending.extend(
                        self.outgoing(node)
                            .filter(|edge| acyclic(&edge.kind))
                            .map(|edge| edge.target),
                    );
                }
            }
        }
        self.edges.insert(id, edge);
        self.outgoing.entry(source).or_default().insert(id);
        self.incoming.entry(target).or_default().insert(id);
        self.advance();
        Ok(id)
    }

    fn transaction<T>(&mut self, edit: impl FnOnce(&mut Self) -> Result<T>) -> Result<Surgery<T>> {
        let mut staged = self.clone();
        let result = edit(&mut staged)?;
        let undo = Undo {
            before: self.tip,
            after: staged.tip,
            nodes: staged
                .nodes
                .keys()
                .filter(|id| !self.nodes.contains_key(id))
                .copied()
                .collect(),
            edges: staged
                .edges
                .keys()
                .filter(|id| !self.edges.contains_key(id))
                .copied()
                .collect(),
        };
        *self = staged;
        Ok(Surgery { result, undo })
    }

    pub fn undo(&mut self, undo: Undo) -> Result<()> {
        ensure!(
            self.tip == undo.after,
            "undo requires the exact current graph revision"
        );
        for id in undo.edges {
            let edge = self
                .edges
                .remove(&id)
                .expect("validated revision contains edge");
            for (index, node) in [
                (&mut self.outgoing, edge.source),
                (&mut self.incoming, edge.target),
            ] {
                let edges = index.get_mut(&node).expect("edge indexed");
                edges.remove(&id);
                if edges.is_empty() {
                    index.remove(&node);
                }
            }
        }
        for id in undo.nodes {
            self.nodes.remove(&id);
        }
        self.tip = undo.before;
        Ok(())
    }

    pub fn record_evidence(
        &mut self,
        evidence: NodeKind,
        link: Option<(NodeId, EvidenceLink)>,
    ) -> Result<Surgery<NodeId>> {
        let NodeKind::Evidence {
            outcome,
            artifact_hash,
            ..
        } = &evidence
        else {
            bail!("expected evidence")
        };
        let scientific = outcome.is_scientific();
        let witness = *artifact_hash;
        self.transaction(|graph| {
            let id = graph.add_node(evidence)?;
            if scientific && let Some((target, link)) = link {
                let kind = match link {
                    EvidenceLink::Supports {
                        log_likelihood,
                        weight,
                    } => EdgeKind::Supports {
                        log_likelihood,
                        weight,
                        witness,
                    },
                    EvidenceLink::Refutes {
                        residual,
                        hard_falsification,
                    } => EdgeKind::Refutes {
                        residual,
                        hard_falsification,
                        witness,
                    },
                };
                graph.add_edge(id, target, kind)?;
            }
            Ok(id)
        })
    }

    fn scientific_ids(&self, ids: &[NodeId]) -> Result<Vec<NodeId>> {
        let sorted = unique(ids);
        ensure!(!sorted.is_empty() && sorted.iter().all(|id| matches!(self.nodes.get(id), Some(NodeKind::Evidence { outcome, .. }) if outcome.is_scientific())), "expected scientific evidence witnesses");
        Ok(sorted)
    }

    pub fn split_scope(
        &mut self,
        hypothesis_id: NodeId,
        condition: &str,
        branch_a: NodeKind,
        branch_b: NodeKind,
        counterexample_ids: &[NodeId],
    ) -> Result<Surgery<[NodeId; 2]>> {
        let Some(NodeKind::Hypothesis { scope: parent, .. }) = self.nodes.get(&hypothesis_id)
        else {
            bail!("expected parent hypothesis")
        };
        ensure!(!condition.trim().is_empty(), "empty split condition");
        let witnesses = self.scientific_ids(counterexample_ids)?;
        let mut branches = [branch_a, branch_b];
        let predicates = [
            format!("({}) and ({condition})", parent.condition),
            format!("({}) and not ({condition})", parent.condition),
        ];
        for (branch, predicate) in branches.iter_mut().zip(&predicates) {
            let NodeKind::Hypothesis { scope, .. } = branch else {
                bail!("expected hypothesis branch")
            };
            scope.condition.clone_from(predicate);
        }
        self.transaction(|graph| {
            let [branch_a, branch_b] = branches;
            let ids = [graph.add_node(branch_a)?, graph.add_node(branch_b)?];
            for (id, condition) in ids.into_iter().zip(predicates) {
                graph.add_edge(hypothesis_id, id, EdgeKind::SplitsScope { condition })?;
            }
            for id in witnesses {
                let NodeKind::Evidence { artifact_hash, .. } = graph.nodes[&id] else {
                    unreachable!()
                };
                graph.add_edge(
                    id,
                    hypothesis_id,
                    EdgeKind::Refutes {
                        residual: None,
                        hard_falsification: false,
                        witness: artifact_hash,
                    },
                )?;
            }
            Ok(ids)
        })
    }

    pub fn coarsen(
        &mut self,
        member_ids: &[NodeId],
        spec: ConceptSpec,
        certificate: AbstractionCertificate,
    ) -> Result<Surgery<NodeId>> {
        ensure!(
            certificate.passes_gate(),
            "abstraction fidelity/compression gate failed"
        );
        let members = unique(member_ids);
        ensure!(members.len() >= 2 && members.iter().all(|id| self.nodes.get(id).is_some_and(|node| !matches!(node, NodeKind::Evidence { outcome, .. } if !outcome.is_scientific()))), "expected at least two valid members");
        self.transaction(|graph| {
            let id = graph.insert_node(NodeKind::Concept {
                spec,
                members: members.clone(),
                abstraction_certificate: Some(certificate),
                anomaly_ids: vec![],
                affected_edges: vec![],
            })?;
            for member in members {
                graph.add_edge(
                    id,
                    member,
                    EdgeKind::Abstracts {
                        fidelity_score: certificate.fidelity_delta_ll,
                        complexity_saved: certificate.complexity_before
                            - certificate.complexity_after,
                    },
                )?;
            }
            Ok(id)
        })
    }

    pub fn invent_latent(
        &mut self,
        anomaly_ids: &[NodeId],
        spec: ConceptSpec,
        affected_edges: &[EdgeId],
    ) -> Result<Surgery<NodeId>> {
        let anomaly_ids = self.scientific_ids(anomaly_ids)?;
        let affected = unique(affected_edges)
            .into_iter()
            .map(|id| {
                let edge = self.edges.get(&id).context("unknown affected edge")?;
                ensure!(
                    matches!(
                        edge.kind,
                        EdgeKind::Causal { .. } | EdgeKind::DependsOn { .. }
                    ),
                    "expected affected causal/dependency edge"
                );
                Ok((id, edge.source, edge.target))
            })
            .collect::<Result<Vec<_>>>()?;
        self.transaction(|graph| {
            let id = graph.insert_node(NodeKind::Concept {
                spec,
                members: vec![],
                abstraction_certificate: None,
                anomaly_ids: anomaly_ids.clone(),
                affected_edges: affected.iter().map(|(id, _, _)| *id).collect(),
            })?;
            for anomaly in anomaly_ids {
                graph.add_edge(
                    anomaly,
                    id,
                    EdgeKind::DependsOn {
                        grounding: EdgeGrounding::Proposed,
                    },
                )?;
            }
            for (_, source, target) in affected {
                for (from, to) in [(source, id), (id, target)] {
                    graph.add_edge(
                        from,
                        to,
                        EdgeKind::Causal {
                            strength: None,
                            grounding: EdgeGrounding::Proposed,
                        },
                    )?;
                }
            }
            Ok(id)
        })
    }

    /// Zoom zero collapses all concepts. Each higher level reveals one more layer;
    /// explicit expansions reveal their path even when nested under collapsed concepts.
    pub fn project_view(
        &self,
        zoom_level: usize,
        expanded_concepts: &BTreeSet<NodeId>,
    ) -> GraphView<'_> {
        let mut parents = BTreeMap::<NodeId, Vec<NodeId>>::new();
        let mut remaining = BTreeMap::<NodeId, usize>::new();
        for (&id, node) in &self.nodes {
            if let NodeKind::Concept { members, .. } = node {
                for &member in members {
                    parents.entry(member).or_default().push(id);
                    *remaining.entry(member).or_default() += 1;
                }
            }
        }
        let mut expanded = expanded_concepts.clone();
        let mut pending: Vec<_> = expanded.iter().copied().collect();
        while let Some(id) = pending.pop() {
            for &parent in parents.get(&id).into_iter().flatten() {
                if expanded.insert(parent) {
                    pending.push(parent);
                }
            }
        }
        let mut queue: VecDeque<_> = self
            .nodes
            .keys()
            .filter(|id| !remaining.contains_key(id))
            .copied()
            .collect();
        let mut depth = BTreeMap::<NodeId, usize>::new();
        let mut owners = BTreeMap::<NodeId, NodeId>::new();
        while let Some(id) = queue.pop_front() {
            let level = depth.get(&id).copied().unwrap_or(0);
            if let NodeKind::Concept { members, .. } = &self.nodes[&id] {
                let owner = owners
                    .get(&id)
                    .copied()
                    .or_else(|| (level >= zoom_level && !expanded.contains(&id)).then_some(id));
                for &member in members {
                    depth
                        .entry(member)
                        .and_modify(|current| *current = (*current).min(level + 1))
                        .or_insert(level + 1);
                    if let Some(owner) = owner {
                        owners
                            .entry(member)
                            .and_modify(|current| *current = (*current).min(owner))
                            .or_insert(owner);
                    }
                    let count = remaining.get_mut(&member).expect("indexed concept member");
                    *count -= 1;
                    if *count == 0 {
                        queue.push_back(member);
                    }
                }
            }
        }
        let nodes = self
            .nodes
            .iter()
            .filter(|(id, _)| !owners.contains_key(id))
            .map(|(&id, node)| (id, node))
            .collect();
        let mut edges = BTreeMap::<_, ViewEdge<'_>>::new();
        for (&id, edge) in &self.edges {
            let source = *owners.get(&edge.source).unwrap_or(&edge.source);
            let target = *owners.get(&edge.target).unwrap_or(&edge.target);
            if source == target
                || (matches!(edge.kind, EdgeKind::Abstracts { .. })
                    && (source != edge.source || target != edge.target))
            {
                continue;
            }
            let key = (
                source,
                target,
                serde_json::to_string(&edge.kind).expect("validated edge"),
            );
            edges
                .entry(key)
                .or_insert_with(|| ViewEdge {
                    source,
                    target,
                    kind: &edge.kind,
                    provenance: vec![],
                })
                .provenance
                .push(id);
        }
        GraphView {
            nodes,
            edges: edges.into_values().collect(),
        }
    }
}

fn unique<T: Ord + Copy>(values: &[T]) -> Vec<T> {
    let mut values = values.to_vec();
    values.sort_unstable();
    values.dedup();
    values
}
