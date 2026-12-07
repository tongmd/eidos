use crate::{
    core::{
        abstractor::Abstractor,
        belief::{BeliefState, FrameBelief},
        evaluator::Evaluator,
        ir::*,
        questioner::{Design, Intervention, Questioner, Selection, StopReason},
        reorganizer::{Reorganizer, regression},
    },
    ledger::{Event, Ledger, Session, Snapshot, apply_feedback},
    oracle::{Oracle, Proposer},
    triggers::{TriggerKind, Triggers},
};
use anyhow::{Context, Result};
use std::{collections::BTreeSet, sync::Arc};
use tokio::sync::{Mutex, oneshot};

pub struct WakeDesign<'a> {
    pub candidates: &'a [Intervention],
    pub noise: &'a NoiseModel,
    pub exhaustive: bool,
    pub seed: u64,
}

pub struct Scheduler {
    pub ledger: Ledger,
    pub questioner: Questioner,
    pub triggers: Triggers,
    pub proposer: Option<Arc<dyn Proposer>>,
    lock: Mutex<()>,
    sleep: rayon::ThreadPool,
}
impl Scheduler {
    pub fn new(ledger: Ledger) -> Result<Self> {
        Ok(Self {
            ledger,
            questioner: Questioner::default(),
            triggers: Triggers::default(),
            proposer: None,
            lock: Mutex::new(()),
            sleep: rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .thread_name(|i| format!("eidos-sleep-{i}"))
                .build()?,
        })
    }
    async fn recover_locked(&self, state: Arc<Snapshot>) -> Result<Arc<Snapshot>> {
        let Some((attempt, q)) = &state.open_attempt else {
            return Ok(state);
        };
        let item = Feedback {
            question_id: q.id,
            observation: None,
            verdict: Verdict::ExecutionError("interrupted before feedback was committed".into()),
            artifacts: vec![],
        };
        self.ledger
            .append(
                state.seq,
                Event::Feedback {
                    attempt: *attempt,
                    items: vec![item],
                    observation: None,
                    diagnostics: vec![],
                },
            )
            .await
    }
    pub async fn reset(
        &self,
        session: Session,
        graph: crate::core::graph::AbstractionGraph,
        beliefs: BeliefState,
    ) -> Result<Arc<Snapshot>> {
        let _guard = self.lock.lock().await;
        let state = self.recover_locked(self.ledger.snapshot()).await?;
        self.ledger
            .append(
                state.seq,
                Event::Reset {
                    session,
                    graph,
                    beliefs,
                },
            )
            .await
    }
    pub async fn step(&self, oracle: &dyn Oracle, design: WakeDesign<'_>) -> Result<Arc<Snapshot>> {
        let _guard = self.lock.lock().await;
        let mut state = self.recover_locked(self.ledger.snapshot()).await?;
        let session = state.session.clone().context("reset a lab first")?;
        if state.stop.is_some() {
            return Ok(state);
        }
        let budget = session.budget - state.spent;
        let frame = session.active_frame;
        let before = state.beliefs.frames[&frame].clone();
        let priority = session.priority_actions.get(state.steps as usize);
        let mut selected = if let Some(action) = priority.filter(|_| budget >= 1.0) {
            Selection {
                ranking: vec![Question::new(
                    targets(&state),
                    action.clone(),
                    0.,
                    1.,
                    "Initial design or independent validation",
                )?],
                stop: None,
            }
        } else {
            let q = self.questioner;
            let graph = state.clone();
            let candidates = design.candidates.to_vec();
            let noise = design.noise.clone();
            tokio::task::spawn_blocking(move || {
                q.select(
                    &graph.graph,
                    &graph.beliefs.frames[&frame],
                    Design {
                        candidates: &candidates,
                        noise: &noise,
                        budget,
                        seed: design.seed.wrapping_add(graph.steps),
                        exhaustive: design.exhaustive,
                    },
                )
            })
            .await??
        };
        if let Some(reason) = selected.stop.take() {
            if let StopReason::Equivalent(a, b) = reason
                && let Some(delta) = Reorganizer::merge_discrete(&state.graph, a, b)?
            {
                let mut beliefs = state.beliefs.clone();
                for f in beliefs.frames.values_mut() {
                    f.migrate(&delta);
                }
                state = self
                    .ledger
                    .append(state.seq, delta_event(&state, delta, beliefs))
                    .await?;
            }
            return self
                .ledger
                .append(state.seq, Event::Stopped { reason })
                .await;
        }

        let question = selected
            .ranking
            .first()
            .context("empty question selection")?
            .clone();
        state = self
            .ledger
            .append(
                state.seq,
                Event::Attempt {
                    question: question.clone(),
                    ranking: selected.ranking,
                },
            )
            .await?;
        let result = oracle.execute(&question).await;
        let (observation, items) = match result.measurement.and_then(|m| {
            Observation::new(
                question.action.clone(),
                m.outcome,
                m.noise_model,
                state.seq,
                result.artifacts.first().copied(),
            )
        }) {
            Ok(obs) => {
                let items =
                    Evaluator::default().evaluate(&state.graph, &question, &obs, &result.artifacts);
                (Some(obs), items)
            }
            Err(error) => (
                None,
                vec![Feedback {
                    question_id: question.id,
                    observation: None,
                    verdict: Verdict::ExecutionError(format!("{error:#}")),
                    artifacts: result.artifacts,
                }],
            ),
        };
        let mut updated = before.clone();
        apply_feedback(&mut updated, &items);
        let diagnostics = self.triggers.detect(
            &before,
            &updated,
            &state.graph,
            &items,
            question.expected_info_gain,
        );
        let attempt = state.seq;
        let previous_anomaly = state.feed.iter().any(|record| matches!(&record.event,Event::Feedback { diagnostics,.. } if diagnostics.iter().any(|d|d.kind==TriggerKind::Anomaly)));
        let pending_split = !updated.falsified.is_empty() && previous_anomaly;
        let sleep_needed = !diagnostics.is_empty() || pending_split;
        let expanded = diagnostics
            .iter()
            .any(|d| d.kind == TriggerKind::Stagnation);
        state = self
            .ledger
            .append(
                state.seq,
                Event::Feedback {
                    attempt,
                    items,
                    observation,
                    diagnostics,
                },
            )
            .await?;
        if !sleep_needed {
            return Ok(state);
        }
        let external = if expanded && let Some(proposer) = &self.proposer {
            proposer
                .propose(&state.graph, &state.observations)
                .await
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let work = state.clone();
        let (send, receive) = oneshot::channel();
        self.sleep.spawn(move || {
            let _ = send.send(reorganize(&work, frame, &external, expanded));
        });
        for (delta, beliefs) in receive
            .await
            .context("reorganization worker interrupted")??
        {
            state = self
                .ledger
                .append(state.seq, delta_event(&state, delta, beliefs))
                .await?;
        }
        Ok(state)
    }
}
fn targets(state: &Snapshot) -> Vec<AbstractionId> {
    state
        .beliefs
        .frames
        .values()
        .flat_map(|frame| frame.log_posteriors.keys().chain(frame.falsified.iter()))
        .copied()
        .filter(|id| state.graph.nodes().contains_key(id))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn reorganize(
    state: &Snapshot,
    frame: FrameId,
    external: &[String],
    expanded: bool,
) -> Result<Vec<(LibraryDelta, BeliefState)>> {
    let mut graph = state.graph.clone();
    let mut beliefs = state.beliefs.clone();
    let mut output = Vec::new();
    let mut commit = |graph: &mut crate::core::graph::AbstractionGraph,
                      beliefs: &mut BeliefState,
                      delta: LibraryDelta|
     -> Result<()> {
        let mut trial = graph.clone();
        trial.apply(&delta)?;
        if !regression(graph, &trial, &delta, &state.observations) {
            return Ok(());
        }
        for f in beliefs.frames.values_mut() {
            f.migrate(&delta);
        }
        if let DeltaOp::SplitScope { original, .. } = delta.op {
            // Recompute priors and evidence independently in each recovered regime.
            for (i, node) in delta.added.iter().enumerate() {
                let key = if i == 0 {
                    frame.to_string()
                } else {
                    node.id.to_string()
                };
                let mut f = FrameBelief::new(&node.name, std::slice::from_ref(node), 0.05, 0.05)?;
                let q = Question::new(
                    vec![node.id],
                    Inputs::new(),
                    0.,
                    1.,
                    "Historical regression",
                )?;
                for obs in &state.observations {
                    for feedback in Evaluator::default().evaluate(&trial, &q, obs, &[]) {
                        f.apply(&feedback);
                    }
                }
                let id = if i == 0
                    && beliefs.frames[&frame].falsified.contains(&original)
                    && beliefs.frames[&frame].log_posteriors.is_empty()
                {
                    frame
                } else {
                    ContentHash::digest(key.as_bytes())
                };
                beliefs.frames.insert(id, f);
            }
        }
        *graph = trial;
        output.push((delta, beliefs.clone()));
        Ok(())
    };
    let falsified: BTreeSet<_> = beliefs
        .frames
        .values()
        .flat_map(|f| f.falsified.iter().copied())
        .collect();
    for id in falsified {
        if graph.nodes().contains_key(&id)
            && let Some(delta) = Reorganizer::split_scope(&graph, id, &state.observations)?
        {
            commit(&mut graph, &mut beliefs, delta)?;
        }
    }
    if let Some(delta) = Reorganizer::equiv_rewrite(&graph)? {
        commit(&mut graph, &mut beliefs, delta)?;
    }
    if let Some(delta) = Reorganizer::factorize(&graph)? {
        commit(&mut graph, &mut beliefs, delta)?;
    }
    if expanded && !state.observations.is_empty() && beliefs.frames[&frame].unexplained_mass > 0.5 {
        let candidates = Abstractor {
            candidate_limit: 4,
            ..Abstractor::default()
        }
        .propose(
            &graph,
            &state.observations,
            &ScopePredicate::default(),
            external,
        );
        if !candidates.is_empty()
            && candidates
                .iter()
                .all(|n| !graph.nodes().contains_key(&n.id))
        {
            let delta = LibraryDelta::compose(candidates.clone());
            let mut trial = graph.clone();
            trial.apply(&delta)?;
            let mut f = FrameBelief::new("Expanded proposals", &candidates, 0.05, 0.1)?;
            let q = Question::new(
                candidates.iter().map(|n| n.id).collect(),
                Inputs::new(),
                0.,
                1.,
                "Historical evidence",
            )?;
            for obs in &state.observations {
                for feedback in Evaluator::default().evaluate(&trial, &q, obs, &[]) {
                    f.apply(&feedback);
                }
            }
            if f.unexplained_mass < beliefs.frames[&frame].unexplained_mass {
                beliefs.frames.insert(frame, f);
                commit(&mut graph, &mut beliefs, delta)?;
            }
        }
    }
    // A refuted law with historical support remains available for future scope recovery.
    let protected: BTreeSet<_> = beliefs
        .frames
        .values()
        .flat_map(|f| {
            f.falsified
                .iter()
                .filter(|id| f.supporting_obs.get(id).is_some_and(|o| !o.is_empty()))
        })
        .copied()
        .collect();
    if let Some(delta) = Reorganizer::prune(&graph, &beliefs, 4, &protected)? {
        commit(&mut graph, &mut beliefs, delta)?;
    }
    Ok(output)
}

fn delta_event(state: &Snapshot, delta: LibraryDelta, beliefs: BeliefState) -> Event {
    let before = delta
        .removed
        .iter()
        .filter_map(|id| state.graph.nodes().get(id).cloned())
        .collect();
    Event::Delta {
        delta,
        beliefs,
        before,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{core::graph::AbstractionGraph, oracle::OracleResult};

    struct Fails;
    #[async_trait::async_trait]
    impl Oracle for Fails {
        async fn execute(&self, _: &Question) -> OracleResult {
            OracleResult::error("simulator unavailable")
        }
    }

    #[tokio::test]
    async fn interrupted_attempt_is_closed_before_retry_without_evidence() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("recovery.db");
        let ledger = Ledger::open(&path).unwrap();
        let node = Abstraction::symbolic("law", "x", ScopePredicate::default()).unwrap();
        let mut graph = AbstractionGraph::default();
        graph
            .apply(&LibraryDelta::compose(vec![node.clone()]))
            .unwrap();
        let mut beliefs = BeliefState::default();
        let active_frame = beliefs.insert(
            "law",
            FrameBelief::new("law", std::slice::from_ref(&node), 0., 0.1).unwrap(),
        );
        let session = Session {
            domain: "local".into(),
            budget: 2.,
            initial_mdl: graph.total_mdl(),
            active_frame,
            priority_actions: vec![input(1.), input(2.)],
        };
        ledger
            .append(
                0,
                Event::Reset {
                    session,
                    graph,
                    beliefs: beliefs.clone(),
                },
            )
            .await
            .unwrap();
        let question = Question::new(vec![node.id], input(1.), 0., 1., "test").unwrap();
        ledger
            .append(
                1,
                Event::Attempt {
                    question,
                    ranking: vec![],
                },
            )
            .await
            .unwrap();
        drop(ledger);
        let ledger = Ledger::open(&path).unwrap();
        let scheduler = Scheduler::new(ledger.clone()).unwrap();
        let result = scheduler
            .step(
                &Fails,
                WakeDesign {
                    candidates: &[],
                    noise: &NoiseModel::Exact,
                    exhaustive: false,
                    seed: 42,
                },
            )
            .await
            .unwrap();
        assert_eq!(result.seq, 5);
        assert_eq!(result.steps, 2);
        assert_eq!(result.beliefs, beliefs);
        assert!(result.observations.is_empty() && result.open_attempt.is_none());
        assert_eq!(result.feed.len(), 2);
        assert!(
            matches!(result.feed[0].event,Event::Feedback { ref items, .. } if matches!(&items[0].verdict,Verdict::ExecutionError(e) if e.contains("interrupted")))
        );
        assert_eq!(ledger.replay_at(5).unwrap(), *result);
    }
}
