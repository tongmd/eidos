mod labs;
pub(crate) mod project;
mod repo;
mod research;
pub(crate) mod sessions;
pub use project::*;
pub use sessions::{BranchRequest, MessageRequest};
mod store;

use anyhow::{Result, ensure};
use eidos_graph::*;
use eidos_infer::{
    abstraction::AbstractionSignal,
    curiosity::{Question, RankedQuestion},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeSet, sync::Arc};

pub use crate::ledger::{Overloaded, Stale};
pub use store::WorkspaceEngine;

#[derive(Debug, thiserror::Error)]
#[error("unknown workspace")]
pub struct WorkspaceNotFound;

#[derive(Debug, thiserror::Error)]
#[error("workspace storage unavailable: {0}")]
pub struct WorkspaceStorageError(String);

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CreateWorkspaceReq {
    pub title: String,
    pub goal: String,
    pub domain: String,
    pub budget: u64,
    #[serde(default)]
    pub preset: Option<String>,
    #[serde(default)]
    pub origin: Option<ProjectOrigin>,
    #[serde(default)]
    pub repo_path: Option<String>,
    #[serde(default)]
    pub overleaf_url: Option<String>,
    #[serde(default)]
    pub provider: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub blind_mode: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceInfo {
    pub id: String,
    #[serde(flatten)]
    pub request: CreateWorkspaceReq,
    pub seq: u64,
    pub spent: u64,
    pub reserved: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum WorkspaceOp {
    AddNode {
        node: NodeKind,
    },
    AddEdge {
        source: NodeId,
        target: NodeId,
        edge: EdgeKind,
    },
    RecordEvidence {
        evidence: NodeKind,
        link: Option<(NodeId, EvidenceLink)>,
    },
    SplitScope {
        hypothesis_id: NodeId,
        condition: String,
        branches: [NodeKind; 2],
        counterexample_ids: Vec<NodeId>,
    },
    Coarsen {
        member_ids: Vec<NodeId>,
        spec: ConceptSpec,
        certificate: AbstractionCertificate,
    },
    InventLatent {
        anomaly_ids: Vec<NodeId>,
        spec: ConceptSpec,
        affected_edges: Vec<EdgeId>,
    },
    AttachVisual {
        visual: DynamicVizSpec,
    },
}

impl WorkspaceOp {
    fn apply(self, graph: &mut EpistemicGraph, visuals: &mut Vec<DynamicVizSpec>) -> Result<Value> {
        Ok(match self {
            Self::AddNode { node } => serde_json::to_value(graph.add_node(node)?)?,
            Self::AddEdge {
                source,
                target,
                edge,
            } => serde_json::to_value(graph.add_edge(source, target, edge)?)?,
            Self::RecordEvidence { evidence, link } => {
                serde_json::to_value(graph.record_evidence(evidence, link)?.result)?
            }
            Self::SplitScope {
                hypothesis_id,
                condition,
                branches: [a, b],
                counterexample_ids,
            } => serde_json::to_value(
                graph
                    .split_scope(hypothesis_id, &condition, a, b, &counterexample_ids)?
                    .result,
            )?,
            Self::Coarsen {
                member_ids,
                spec,
                certificate,
            } => serde_json::to_value(graph.coarsen(&member_ids, spec, certificate)?.result)?,
            Self::InventLatent {
                anomaly_ids,
                spec,
                affected_edges,
            } => serde_json::to_value(
                graph
                    .invent_latent(&anomaly_ids, spec, &affected_edges)?
                    .result,
            )?,
            Self::AttachVisual { visual } => {
                visual.verify_viz_grounded(graph)?;
                let hash = ContentHash::of(&visual)?;
                if !visuals.contains(&visual) {
                    visuals.push(visual);
                }
                serde_json::to_value(hash)?
            }
        })
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GraphEvent {
    pub seq: u64,
    pub kind: String,
    pub result: Value,
    pub chain_head: ContentHash,
}

#[derive(Debug, Serialize)]
pub struct WorkspaceView {
    pub workspace: WorkspaceInfo,
    pub graph: Value,
    pub beliefs: BeliefReport,
    pub summary_findings: Vec<String>,
    pub next_questions: Vec<NextQuestion>,
    pub abstraction_signal: AbstractionSignal,
    pub visuals: Vec<DynamicVizSpec>,
    pub literature: Vec<NodeKind>,
    pub recent_events: Vec<Arc<GraphEvent>>,
    pub math_audit: MathAudit,
    pub origin: ProjectOrigin,
    pub claims: Vec<ClaimItem>,
    pub playbook: Vec<StrategyItem>,
    pub protocol: Option<ProtocolState>,
    pub branches: Vec<SessionBranch>,
    pub stream: Vec<StreamItem>,
    pub lab_state: Option<Value>,
    pub compiled_playbook_prompt: String,
}

pub use eidos_infer::belief::BeliefReport;

#[derive(Debug, Serialize)]
pub struct NextQuestion {
    pub question: Question,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub experiment_id: Option<usize>,
    #[serde(flatten)]
    pub rank: RankedQuestion,
}

#[derive(Debug, Serialize)]
pub struct MathAudit {
    pub collapsed: bool,
    pub chain_head: ContentHash,
    pub open_world_mass: f64,
    pub entropy: f64,
    pub certificates: Vec<AbstractionCertificate>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ViewQuery {
    #[serde(default)]
    pub zoom_level: usize,
    #[serde(default, deserialize_with = "expanded_ids")]
    pub expanded_concepts: BTreeSet<NodeId>,
}

fn expanded_ids<'de, D: serde::Deserializer<'de>>(
    de: D,
) -> std::result::Result<BTreeSet<NodeId>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Input {
        List(BTreeSet<NodeId>),
        CommaSeparated(String),
    }
    match Input::deserialize(de)? {
        Input::List(ids) => Ok(ids),
        Input::CommaSeparated(ids) => ids
            .split(',')
            .filter(|id| !id.is_empty())
            .map(|id| {
                serde_json::from_value(Value::String(id.into())).map_err(serde::de::Error::custom)
            })
            .collect(),
    }
}

#[derive(Debug, Deserialize)]
pub struct MutationRequest {
    pub expected_seq: u64,
    pub idempotency_key: String,
    pub op: WorkspaceOp,
}

#[derive(Debug, Deserialize)]
pub struct VisualRequest {
    pub expected_seq: u64,
    pub idempotency_key: String,
    pub visual: DynamicVizSpec,
}

#[derive(Debug, Deserialize)]
pub struct LiteratureRequest {
    pub query: String,
    #[serde(default)]
    pub sources: Vec<eidos_lit::Provider>,
    #[serde(default = "literature_limit")]
    pub limit: usize,
    #[serde(default)]
    pub attach: bool,
}

fn literature_limit() -> usize {
    5
}

fn validate_creation(request: &CreateWorkspaceReq) -> Result<()> {
    ensure!(
        !request.title.trim().is_empty()
            && !request.goal.trim().is_empty()
            && !request.domain.trim().is_empty(),
        "title, goal and domain are required"
    );
    Ok(())
}
