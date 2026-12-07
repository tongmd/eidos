use anyhow::{Context, Result, ensure};
use eidos_runtime::{
    core::ir::{ContentHash, Inputs},
    kernel::{Kernel, hash},
    oracle::EpisodeWorker,
};
use serde_json::{Value, json};
use std::{path::PathBuf, time::Duration};
use tokio::sync::Mutex;

pub struct Episode {
    program: PathBuf,
    args: Vec<String>,
    timeout: Duration,
    worker: Mutex<Option<(usize, EpisodeWorker)>>,
}
impl Episode {
    pub fn new(program: Option<PathBuf>, args: Vec<String>, timeout: Duration) -> Self {
        let (program, args) = program.map(|p| (p, args)).unwrap_or_else(|| {
            (
                "python3".into(),
                vec![
                    "-u".into(),
                    "-c".into(),
                    include_str!("../../../adapters/boxinggym_oracle.py").into(),
                    "--worker".into(),
                    "--env".into(),
                    "mock".into(),
                ],
            )
        });
        Self {
            program,
            args,
            timeout,
            worker: Mutex::new(None),
        }
    }

    pub async fn run(&self, kernel: &Kernel, action: Inputs, key: Option<&str>) -> Result<Value> {
        let mut cache = self.worker.lock().await;
        let expected = key.map(|key| hash("trial-key", &key)).transpose()?;
        let state = kernel.ledger.view();
        // Pending work belongs to this episode. Recover it before advancing
        // to a different trial so replay preserves intervention order.
        for (&id, trial) in &state.lab.trials {
            if trial.pending() && Some(id) != expected {
                self.settle(kernel, &mut cache, id).await?;
            }
        }
        let id = kernel.reserve(action, 1000, key).await?;
        self.settle(kernel, &mut cache, id).await?;
        let state = kernel.ledger.view();
        let trial = &state.lab.trials[&id];
        let obs = trial
            .observation
            .and_then(|id| state.lab.observations.iter().find(|(oid, _)| *oid == id));
        let (reports, baseline) = state.lab.reports();
        let reports = &reports[..reports.len().min(8)];
        Ok(
            json!({"trial_id": id, "observation": obs.map(|(id, o)| json!({"id": id, "record": o})),
            "error": trial.error, "remaining_budget": state.lab.remaining(), "top_theories": reports,
            "baseline_posterior": baseline, "model_set_failure": state.lab.model_set_failure()}),
        )
    }

    async fn settle(
        &self,
        kernel: &Kernel,
        cache: &mut Option<(usize, EpisodeWorker)>,
        id: ContentHash,
    ) -> Result<()> {
        let snapshot = kernel.ledger.view();
        let trial = snapshot.lab.trials.get(&id).context("unknown trial")?;
        if !trial.pending() {
            return Ok(());
        }
        let len = snapshot.lab.observations.len();
        // Remove the worker from the cache until the settlement commits.
        // Cancellation or an ambiguous response then forces a clean replay.
        let mut worker = match cache.take() {
            Some((cursor, worker)) if cursor == len => worker,
            _ => {
                let mut worker = EpisodeWorker::spawn(&self.program, &self.args, self.timeout)?;
                for (_, obs) in &snapshot.lab.observations {
                    let replay = worker.step(obs.trial_id, &obs.intervention).await?;
                    ensure!(
                        replay.outcome == obs.measurement.outcome
                            && replay.noise_model == obs.measurement.noise_model,
                        "oracle replay diverged at observation {}",
                        obs.step
                    );
                }
                worker
            }
        };
        let measurement = worker.step(id, &trial.action).await;
        kernel
            .settle(id, measurement.map_err(|error| format!("{error:#}")))
            .await?;
        if kernel.ledger.view().lab.trials[&id].observation.is_some() {
            *cache = Some((len + 1, worker));
        }
        Ok(())
    }
}
