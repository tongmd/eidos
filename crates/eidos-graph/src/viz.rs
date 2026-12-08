use crate::{EpistemicGraph, NodeId, NodeKind};
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChartType {
    CurveFit,
    UncertaintyBand,
    ScatterResiduals,
    DataCollapse,
    AblationBars,
    Heatmap,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DynamicVizSpec {
    pub chart_type: ChartType,
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    pub series: Vec<serde_json::Value>,
    pub evidence_ids: Vec<NodeId>,
}

impl DynamicVizSpec {
    pub fn verify_viz_grounded(&self, graph: &EpistemicGraph) -> Result<()> {
        ensure!(!self.evidence_ids.is_empty(), "chart has no evidence");
        for id in &self.evidence_ids {
            ensure!(
                matches!(graph.nodes().get(id), Some(NodeKind::Evidence { outcome, .. }) if outcome.is_scientific()),
                "chart reference is not scientific evidence: {id:?}"
            );
        }
        Ok(())
    }
}
