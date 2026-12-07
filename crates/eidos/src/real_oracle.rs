use crate::lab::Domain;
use anyhow::{Result, ensure};
use eidos_runtime::{
    core::ir::DeltaOp,
    ledger::{Event, Ledger},
    oracle::CommandRunnerOracle,
    scheduler::{Scheduler, WakeDesign},
};
use serde::Serialize;
use std::{path::Path, time::Duration};

const SIMULATOR: &str = r#"
import json
import sys

x = float(json.load(sys.stdin)["x"])
# Exact, dimensionless constitutive response across a phase transition.
response = 2.0 * x if x < 3.0 else 3.0 * x + 1.0
json.dump({"outcome": response, "noise_model": "Exact"}, sys.stdout)
"#;

#[derive(Serialize)]
pub struct RunReport {
    seq: u64,
    steps: u64,
    observations: usize,
    artifact_references: usize,
    operators: Vec<&'static str>,
    replay_verified: bool,
}
pub async fn run(ledger: Ledger, workdir: &Path) -> Result<RunReport> {
    std::fs::create_dir_all(workdir)?;
    let oracle = CommandRunnerOracle {
        program: "python3".into(),
        args: vec!["-c".into(), SIMULATOR.into()],
        cwd: workdir.into(),
        timeout: Duration::from_secs(5),
        artifacts: ledger.artifacts().clone(),
    };
    let mut scheduler = Scheduler::new(ledger.clone())?;
    // Defer compression in this experiment until the anomalous observation.
    scheduler.triggers.bloat.maximum_bits = 1_000.0;
    let domain = Domain::Phase;
    let (mut session, graph, beliefs) = domain.setup()?;
    session.budget = session.priority_actions.len() as f64;
    let mut state = scheduler.reset(session, graph, beliefs).await?;
    let start = state.seq;
    let candidates = domain.candidates();
    let noise = domain.noise();
    for _ in 0..12 {
        state = scheduler
            .step(
                &oracle,
                WakeDesign {
                    candidates: &candidates,
                    noise: &noise,
                    exhaustive: false,
                    seed: 42,
                },
            )
            .await?;
        if state.stop.is_some() {
            break;
        }
    }
    let mut operators = Vec::new();
    let mut artifact_references = 0;
    for record in ledger.records()?.into_iter().filter(|r| r.seq > start) {
        match record.event {
            Event::Delta { delta, .. } => operators.push(match delta.op {
                DeltaOp::SplitScope { .. } => "SplitScope",
                DeltaOp::Factorize { .. } => "Factorize",
                DeltaOp::EquivRewrite => "EquivRewrite",
                DeltaOp::Compose => "Compose",
                DeltaOp::Prune => "Prune",
            }),
            Event::Feedback { items, .. } => {
                let hashes: std::collections::BTreeSet<_> =
                    items.iter().flat_map(|i| i.artifacts.iter()).collect();
                for hash in hashes {
                    ledger.artifacts().get(*hash)?;
                    artifact_references += 1;
                }
            }
            _ => {}
        }
    }
    for op in ["SplitScope", "EquivRewrite", "Factorize"] {
        ensure!(operators.contains(&op), "run did not commit {op}");
    }
    ensure!(state.stop.is_some(), "run did not reach stopping condition");
    for cursor in start..=state.seq {
        ensure!(
            ledger.replay_at(cursor)?.seq == cursor,
            "replay cursor mismatch"
        );
    }
    ensure!(
        ledger.replay_at(state.seq)? == *state,
        "live and replayed state differ"
    );
    Ok(RunReport {
        seq: state.seq,
        steps: state.steps,
        observations: state.observations.len(),
        artifact_references,
        operators,
        replay_verified: true,
    })
}
