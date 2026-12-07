use crate::{
    core::{
        belief::{BeliefState, FrameBelief},
        graph::AbstractionGraph,
        ir::*,
        questioner::StopReason,
    },
    triggers::Diagnostic,
};
use anyhow::{Context, Result, ensure};
use arc_swap::ArcSwap;
use rusqlite::{Connection, params};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Write,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::sync::{mpsc, oneshot};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Session {
    pub domain: String,
    pub budget: f64,
    pub initial_mdl: f64,
    pub active_frame: FrameId,
    pub priority_actions: Vec<Inputs>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Reset {
        session: Session,
        graph: AbstractionGraph,
        beliefs: BeliefState,
    },
    Attempt {
        question: Question,
        ranking: Vec<Question>,
    },
    Feedback {
        attempt: u64,
        items: Vec<Feedback>,
        observation: Option<Observation>,
        diagnostics: Vec<Diagnostic>,
    },
    Delta {
        delta: LibraryDelta,
        beliefs: BeliefState,
        before: Vec<Abstraction>,
    },
    Stopped {
        reason: StopReason,
    },
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Record {
    pub seq: u64,
    pub event: Event,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Trend {
    pub seq: u64,
    pub mdl_bits: f64,
    pub entropy_bits: f64,
}
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Snapshot {
    pub seq: u64,
    pub graph: AbstractionGraph,
    pub beliefs: BeliefState,
    pub session: Option<Session>,
    pub observations: Vec<Observation>,
    pub ranking: Vec<Question>,
    pub feed: Vec<Record>,
    pub trends: Vec<Trend>,
    pub open_attempt: Option<(u64, Question)>,
    pub stop: Option<StopReason>,
    pub spent: f64,
    pub steps: u64,
}
impl Snapshot {
    pub fn apply(&mut self, record: &Record) -> Result<()> {
        ensure!(record.seq == self.seq + 1, "nonconsecutive ledger cursor");
        match &record.event {
            Event::Reset {
                session,
                graph,
                beliefs,
            } => {
                ensure!(self.open_attempt.is_none(), "finish the open attempt first");
                *self = Self {
                    seq: self.seq,
                    session: Some(session.clone()),
                    graph: graph.clone(),
                    beliefs: beliefs.clone(),
                    ..Self::default()
                };
                self.graph.rebuild()?;
            }
            Event::Attempt { question, ranking } => {
                ensure!(
                    self.open_attempt.is_none() && self.session.is_some() && self.stop.is_none(),
                    "invalid attempt transition"
                );
                self.open_attempt = Some((record.seq, question.clone()));
                self.ranking = ranking.clone();
                self.spent += question.cost;
                self.steps += 1;
            }
            Event::Feedback {
                attempt,
                items,
                observation,
                diagnostics,
            } => {
                ensure!(
                    self.open_attempt
                        .as_ref()
                        .is_some_and(|(seq, q)| seq == attempt
                            && items.iter().all(|item| item.question_id == q.id)),
                    "feedback does not match open attempt"
                );
                if let Some(obs) = observation {
                    self.observations.push(obs.clone());
                }
                for frame in self.beliefs.frames.values_mut() {
                    if apply_feedback(frame, items) {
                        frame.record_step(0.005);
                    }
                }
                self.open_attempt = None;
                if !diagnostics.is_empty()
                    || items.iter().any(|f| {
                        matches!(
                            f.verdict,
                            Verdict::ExecutionError(_) | Verdict::Falsified { .. }
                        )
                    })
                {
                    self.feed.push(record.clone());
                }
            }
            Event::Delta { delta, beliefs, .. } => {
                ensure!(
                    self.open_attempt.is_none(),
                    "cannot reorganize during execution"
                );
                self.graph.apply(delta)?;
                self.beliefs = beliefs.clone();
                self.feed.push(record.clone());
            }
            Event::Stopped { reason } => {
                ensure!(self.open_attempt.is_none(), "cannot stop during execution");
                self.stop = Some(reason.clone());
                self.feed.push(record.clone());
            }
        }
        self.seq = record.seq;
        if matches!(
            record.event,
            Event::Reset { .. } | Event::Feedback { .. } | Event::Delta { .. }
        ) {
            self.trends.push(Trend {
                seq: self.seq,
                mdl_bits: self.graph.total_mdl(),
                entropy_bits: self.beliefs.frames.values().map(|f| f.entropy_bits).sum(),
            });
        }
        Ok(())
    }
}
pub(crate) fn apply_feedback(frame: &mut FrameBelief, items: &[Feedback]) -> bool {
    let mut updated = false;
    for item in items {
        let member = |id: &AbstractionId| {
            frame.log_posteriors.contains_key(id) || frame.falsified.contains(id)
        };
        let applies = match &item.verdict {
            Verdict::Verified { abstraction_id } | Verdict::Falsified { abstraction_id, .. } => {
                member(abstraction_id)
            }
            Verdict::Probabilistic {
                log_likelihoods, ..
            } => log_likelihoods.keys().any(member),
            Verdict::ExecutionError(_) => false,
        };
        if applies {
            frame.apply(item);
            updated = true;
        }
    }
    updated
}

#[derive(Debug, Serialize)]
pub struct StateDiff {
    pub from: u64,
    pub to: u64,
    pub added: Vec<AbstractionId>,
    pub removed: Vec<AbstractionId>,
    pub posterior_changes: BTreeMap<FrameId, BTreeMap<AbstractionId, f64>>,
    pub residual_changes: BTreeMap<FrameId, f64>,
    pub mdl_bits_change: f64,
    pub observation_change: i64,
}
impl StateDiff {
    pub fn between(a: &Snapshot, b: &Snapshot) -> Self {
        let frames: BTreeSet<_> = a
            .beliefs
            .frames
            .keys()
            .chain(b.beliefs.frames.keys())
            .copied()
            .collect();
        let mut posterior_changes = BTreeMap::new();
        let mut residual_changes = BTreeMap::new();
        for frame in frames {
            let left = a.beliefs.frames.get(&frame);
            let right = b.beliefs.frames.get(&frame);
            let ids: BTreeSet<_> = left
                .into_iter()
                .chain(right)
                .flat_map(|f| f.log_posteriors.keys().copied())
                .collect();
            let prob = |f: Option<&crate::core::belief::FrameBelief>, id| {
                f.and_then(|f| f.log_posteriors.get(&id))
                    .map_or(0.0, |p| p.exp())
            };
            posterior_changes.insert(
                frame,
                ids.into_iter()
                    .filter_map(|id| {
                        let diff = prob(right, id) - prob(left, id);
                        (diff != 0.0).then_some((id, diff))
                    })
                    .collect(),
            );
            residual_changes.insert(
                frame,
                right.map_or(0.0, |f| f.unexplained_mass)
                    - left.map_or(0.0, |f| f.unexplained_mass),
            );
        }
        Self {
            from: a.seq,
            to: b.seq,
            added: b
                .graph
                .nodes()
                .keys()
                .filter(|id| !a.graph.nodes().contains_key(id))
                .copied()
                .collect(),
            removed: a
                .graph
                .nodes()
                .keys()
                .filter(|id| !b.graph.nodes().contains_key(id))
                .copied()
                .collect(),
            posterior_changes,
            residual_changes,
            mdl_bits_change: b.graph.total_mdl() - a.graph.total_mdl(),
            observation_change: b.observations.len() as i64 - a.observations.len() as i64,
        }
    }
}
struct Append {
    expected: u64,
    event: Event,
    reply: oneshot::Sender<Result<Arc<Snapshot>>>,
}
#[derive(Clone)]
pub struct Ledger {
    sender: mpsc::Sender<Append>,
    snapshot: Arc<ArcSwap<Snapshot>>,
    path: Arc<PathBuf>,
    artifacts: ArtifactStore,
}
impl Ledger {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_owned();
        if let Some(dir) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(dir)?;
        }
        let artifacts = ArtifactStore::new(path.with_extension("artifacts"))?;
        let mut conn = Connection::open(&path)?;
        conn.busy_timeout(Duration::from_secs(5))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=FULL;
            CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY, json TEXT NOT NULL);",
        )?;
        let mut state = rebuild_at(&conn, None)?;
        let snapshot = Arc::new(ArcSwap::from_pointee(state.clone()));
        let publish = snapshot.clone();
        let (sender, mut receiver) = mpsc::channel::<Append>(64);
        std::thread::Builder::new()
            .name("eidos-ledger".into())
            .spawn(move || {
                while let Some(Append {
                    expected,
                    event,
                    reply,
                }) = receiver.blocking_recv()
                {
                    let result = (|| {
                        ensure!(
                            expected == state.seq,
                            "stale cursor: expected {}, got {expected}",
                            state.seq
                        );
                        let record = Record {
                            seq: state.seq + 1,
                            event,
                        };
                        let mut next = state.clone();
                        next.apply(&record)?;
                        let tx = conn.transaction()?;
                        tx.execute(
                            "INSERT INTO events(seq,json) VALUES (?1,?2)",
                            params![record.seq, serde_json::to_string(&record.event)?],
                        )?;
                        tx.commit()?;
                        state = next;
                        let next = Arc::new(state.clone());
                        publish.store(next.clone());
                        Ok(next)
                    })();
                    let _ = reply.send(result);
                }
            })?;
        Ok(Self {
            sender,
            snapshot,
            path: Arc::new(path),
            artifacts,
        })
    }
    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.snapshot.load_full()
    }
    pub fn artifacts(&self) -> &ArtifactStore {
        &self.artifacts
    }
    pub async fn append(&self, expected: u64, event: Event) -> Result<Arc<Snapshot>> {
        let (reply, receive) = oneshot::channel();
        self.sender
            .send(Append {
                expected,
                event,
                reply,
            })
            .await
            .context("ledger writer closed")?;
        receive.await.context("ledger writer dropped response")?
    }
    pub fn replay_at(&self, seq: u64) -> Result<Snapshot> {
        let conn = Connection::open_with_flags(
            self.path.as_ref(),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        rebuild_at(&conn, Some(seq))
    }
    pub fn records(&self) -> Result<Vec<Record>> {
        let conn = Connection::open_with_flags(
            self.path.as_ref(),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )?;
        read_records(&conn, self.snapshot().seq)
    }
    pub fn diff(&self, a: u64, b: u64) -> Result<StateDiff> {
        Ok(StateDiff::between(&self.replay_at(a)?, &self.replay_at(b)?))
    }
}
fn read_records(conn: &Connection, seq: u64) -> Result<Vec<Record>> {
    let mut stmt = conn.prepare("SELECT seq,json FROM events WHERE seq <= ?1 ORDER BY seq")?;
    let mut rows = stmt.query([seq])?;
    let mut records = Vec::new();
    while let Some(row) = rows.next()? {
        records.push(Record {
            seq: row.get(0)?,
            event: serde_json::from_str(&row.get::<_, String>(1)?)?,
        });
    }
    Ok(records)
}
fn rebuild_at(conn: &Connection, seq: Option<u64>) -> Result<Snapshot> {
    let head: u64 = conn.query_row("SELECT coalesce(max(seq),0) FROM events", [], |row| {
        row.get(0)
    })?;
    let seq = seq.unwrap_or(head);
    ensure!(seq <= head, "cursor {seq} beyond ledger head {head}");
    let mut state = Snapshot::default();
    for record in read_records(conn, seq)? {
        state.apply(&record)?;
    }
    Ok(state)
}

#[derive(Clone)]
pub struct ArtifactStore {
    directory: Arc<PathBuf>,
}
impl ArtifactStore {
    pub fn new(path: impl AsRef<Path>) -> Result<Self> {
        fs::create_dir_all(path.as_ref())?;
        Ok(Self {
            directory: Arc::new(path.as_ref().to_owned()),
        })
    }
    pub fn put(&self, bytes: &[u8]) -> Result<ContentHash> {
        let hash = ContentHash::digest(bytes);
        let path = self.directory.join(hash.to_string());
        if !path.exists() {
            let mut tmp = tempfile::NamedTempFile::new_in(self.directory.as_ref())?;
            tmp.write_all(bytes)?;
            tmp.as_file().sync_all()?;
            tmp.persist(path)?;
            fs::File::open(self.directory.as_ref())?.sync_all()?;
        }
        Ok(hash)
    }
    pub fn get(&self, hash: ContentHash) -> Result<Vec<u8>> {
        let bytes = fs::read(self.directory.join(hash.to_string()))?;
        ensure!(
            ContentHash::digest(&bytes) == hash,
            "artifact hash mismatch"
        );
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::belief::FrameBelief;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn bounded_writer_rejects_stale_edits_and_replays_all_cursors() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("ledger.db");
        let ledger = Ledger::open(&path).unwrap();
        let mut beliefs = BeliefState::default();
        let node = Abstraction::symbolic("law", "x", ScopePredicate::default()).unwrap();
        let active_frame = beliefs.insert(
            "law",
            FrameBelief::new("law", std::slice::from_ref(&node), 0., 0.1).unwrap(),
        );
        let mut graph = AbstractionGraph::default();
        graph
            .apply(&LibraryDelta::compose(vec![node.clone()]))
            .unwrap();
        let session = Session {
            domain: "test".into(),
            budget: 4.,
            initial_mdl: graph.total_mdl(),
            active_frame,
            priority_actions: vec![],
        };
        let reset = Event::Reset {
            session,
            graph,
            beliefs,
        };
        let mut tasks = tokio::task::JoinSet::new();
        for _ in 0..80 {
            let (ledger, reset) = (ledger.clone(), reset.clone());
            tasks.spawn(async move { ledger.append(0, reset).await });
        }
        let mut accepted = 0;
        while let Some(result) = tasks.join_next().await {
            accepted += usize::from(result.unwrap().is_ok());
        }
        assert_eq!(accepted, 1);
        let question = Question::new(vec![node.id], input(2.), 0., 1., "test").unwrap();
        ledger
            .append(
                1,
                Event::Attempt {
                    question: question.clone(),
                    ranking: vec![question.clone()],
                },
            )
            .await
            .unwrap();
        let start = ledger.replay_at(1).unwrap();
        let mut staged = start.clone();
        let attempt = ledger.replay_at(2).unwrap();
        assert!(attempt.open_attempt.is_some());
        assert_eq!(start.steps, 0);
        let obs = Observation::new(
            question.action.clone(),
            Value::Int(2),
            NoiseModel::Exact,
            2,
            None,
        )
        .unwrap();
        let feedback = Feedback {
            question_id: question.id,
            observation: Some(obs.clone()),
            verdict: Verdict::Verified {
                abstraction_id: node.id,
            },
            artifacts: vec![],
        };
        let event = Event::Feedback {
            attempt: 2,
            items: vec![feedback],
            observation: Some(obs),
            diagnostics: vec![],
        };
        let live = ledger.append(2, event).await.unwrap();
        assert_eq!(*live, ledger.replay_at(3).unwrap());
        for record in ledger.records().unwrap().iter().skip(1) {
            staged.apply(record).unwrap();
        }
        assert_eq!(staged, *live);
        assert_eq!(ledger.diff(1, 3).unwrap().observation_change, 1);
        let mode: String = Connection::open(path)
            .unwrap()
            .query_row("PRAGMA journal_mode", [], |r| r.get(0))
            .unwrap();
        assert_eq!(mode, "wal");
    }
}
