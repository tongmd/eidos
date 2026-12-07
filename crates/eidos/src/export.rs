use anyhow::Result;
use clap::ValueEnum;
use eidos_runtime::ledger::Snapshot;
use serde::Deserialize;
use std::fmt::Write;

#[derive(Clone, Copy, ValueEnum, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Markdown,
    Json,
    Dot,
}
impl Format {
    pub fn media(self) -> &'static str {
        match self {
            Self::Markdown => "text/markdown; charset=utf-8",
            Self::Json => "application/json",
            Self::Dot => "text/vnd.graphviz",
        }
    }
    pub fn extension(self) -> &'static str {
        match self {
            Self::Markdown => "md",
            Self::Json => "json",
            Self::Dot => "dot",
        }
    }
}
pub fn render(state: &Snapshot, format: Format) -> Result<String> {
    match format {
        Format::Json => Ok(serde_json::to_string_pretty(state)? + "\n"),
        Format::Dot => Ok(state.graph.dot()),
        Format::Markdown => {
            let mut out = format!(
                "# Eidos · 格物\n\nLedger cursor `{}` · Library `{} bits` · {} observations\n",
                state.seq,
                state.graph.total_mdl(),
                state.observations.len()
            );
            for node in state.graph.nodes().values() {
                write!(
                    out,
                    "\n## {}\n\n- ID `{}`\n- Scope `{}`\n- MDL `{} bits`\n- Dependencies {:?}\n- Lineage {:?}\n\n```json\n{}\n```\n",
                    node.name,
                    node.id,
                    node.scope.formula,
                    node.complexity,
                    node.dependencies
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                    node.parent_ids
                        .iter()
                        .map(ToString::to_string)
                        .collect::<Vec<_>>(),
                    serde_json::to_string(&node.payload)?
                )?;
            }
            for frame in state.beliefs.frames.values() {
                writeln!(
                    out,
                    "\n## {}\n\nEntropy `{:.6} bits` · Unexplained mass `{:.6}`",
                    frame.name, frame.entropy_bits, frame.unexplained_mass
                )?;
            }
            Ok(out)
        }
    }
}
