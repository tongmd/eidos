use super::*;
use anyhow::bail;
use tokio::sync::{mpsc, oneshot};

type BlobTable = TableDefinition<'static, &'static [u8; 32], &'static [u8]>;
const CONSOLE: BlobTable = TableDefinition::new("console_events");
const OBSERVATIONS: BlobTable = TableDefinition::new("observations");
const THEORIES: BlobTable = TableDefinition::new("theories");
const EVALUATIONS: BlobTable = TableDefinition::new("evaluations");
const TRIALS: BlobTable = TableDefinition::new("trials");
const META: TableDefinition<&str, &[u8]> = TableDefinition::new("meta");
const JOURNAL: TableDefinition<u64, &[u8]> = TableDefinition::new("journal");

macro_rules! error_type {
    ($name:ident, $message:literal) => {
        #[derive(Debug)]
        pub struct $name;
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str($message)
            }
        }
        impl std::error::Error for $name {}
    };
}
error_type!(Overloaded, "Overloaded: ledger writer queue is full");
error_type!(Stale, "stale cursor or regression snapshot");

#[derive(Clone)]
pub struct LedgerSnapshot {
    pub console: Arc<Snapshot>,
    pub lab: LabSnapshot,
    pub chain_head: ContentHash,
    pub commits: u64,
    pub mutations: u64,
    records: Vec<Arc<Record>>,
}
impl LedgerSnapshot {
    fn new(budget: u64) -> Result<Self> {
        Ok(Self {
            console: Arc::default(),
            lab: LabSnapshot::new(budget),
            chain_head: kernel::hash("genesis", &budget)?,
            commits: 0,
            mutations: 0,
            records: vec![],
        })
    }
}

pub(crate) enum Mutation {
    Console {
        expected: u64,
        event: Box<Event>,
    },
    Submit {
        id: ContentHash,
        active: ActiveTheory,
    },
    Reserve {
        id: ContentHash,
        trial: Trial,
    },
    Settle {
        id: ContentHash,
        obs: Box<LabObservation>,
        rows: Vec<(ContentHash, Regression)>,
    },
    Fail {
        id: ContentHash,
        error: String,
    },
}

#[derive(Clone, Copy, Serialize, Deserialize)]
enum Kind {
    Console,
    Theory,
    Reserve,
    Settle,
    Fail,
}

impl Kind {
    fn table(self) -> BlobTable {
        match self {
            Self::Console => CONSOLE,
            Self::Theory => THEORIES,
            Self::Settle => OBSERVATIONS,
            Self::Reserve | Self::Fail => TRIALS,
        }
    }
    fn domain(self) -> &'static str {
        match self {
            Self::Console => "console",
            Self::Theory => "theory",
            Self::Reserve => "reservation",
            Self::Settle => "observation",
            Self::Fail => "trial-failure",
        }
    }
}

#[derive(Serialize, Deserialize)]
struct Link {
    version: u32,
    previous: ContentHash,
    kind: Kind,
    record: ContentHash,
    evaluations: ContentHash,
}

struct Change {
    kind: Kind,
    key: ContentHash,
    record: Vec<u8>,
    evaluation: Vec<u8>,
}
impl Change {
    fn new(kind: Kind, record: &impl Serialize, evaluation: &impl Serialize) -> Result<Self> {
        Ok(Self {
            kind,
            key: kernel::hash(kind.domain(), record)?,
            record: serde_json::to_vec(record)?,
            evaluation: serde_json::to_vec(evaluation)?,
        })
    }
    fn link(&self, previous: ContentHash) -> Result<Link> {
        Ok(Link {
            version: kernel::VERSION,
            previous,
            kind: self.kind,
            record: self.key,
            evaluations: kernel::hash("evaluation-bytes", &self.evaluation)?,
        })
    }
}

pub(crate) struct Outcome {
    pub id: Option<ContentHash>,
    console: Arc<Snapshot>,
}

struct Request {
    mutation: Mutation,
    reply: oneshot::Sender<Result<Outcome>>,
}

fn apply(state: &mut LedgerSnapshot, mutation: Mutation) -> Result<(Outcome, Option<Change>)> {
    let mut result = Outcome {
        id: None,
        console: state.console.clone(),
    };
    let lab = &mut state.lab;
    let change = match mutation {
        Mutation::Console { expected, event } => {
            if expected != state.console.seq {
                return Err(Stale.into());
            }
            let record = Record {
                seq: expected + 1,
                event: *event,
            };
            let mut console = (*state.console).clone();
            console.apply(&record)?;
            let change = Change::new(Kind::Console, &record, &())?;
            state.records.push(Arc::new(record));
            state.console = Arc::new(console);
            result.console = state.console.clone();
            change
        }
        Mutation::Submit { id, active } => {
            result.id = Some(id);
            if lab.theories.contains_key(&id) {
                return Ok((result, None));
            }
            if active.evaluation.rows.len() != lab.observations.len()
                || !active
                    .evaluation
                    .rows
                    .iter()
                    .zip(&lab.observations)
                    .all(|(a, b)| a.0 == b.0)
            {
                return Err(Stale.into());
            }
            ensure!(
                active
                    .theory
                    .parent_id
                    .is_none_or(|parent| lab.theories.contains_key(&parent)),
                "unknown parent theory"
            );
            let change = Change::new(
                Kind::Theory,
                active.theory.as_ref(),
                active.evaluation.as_ref(),
            )?;
            ensure!(id == change.key, "theory hash mismatch");
            lab.theories.insert(id, active);
            change
        }
        Mutation::Reserve { id, trial } => {
            let id = if id == ContentHash::default() {
                kernel::hash("trial-id", &(state.chain_head, state.mutations + 1))?
            } else {
                id
            };
            result.id = Some(id);
            if let Some(existing) = lab.trials.get(&id) {
                ensure!(
                    existing.action == trial.action && existing.cost_units == trial.cost_units,
                    "idempotency key already used with different parameters"
                );
                return Ok((result, None));
            }
            ensure!(
                trial.pending() && trial.cost_units > 0,
                "invalid reservation"
            );
            ensure!(
                trial.cost_units <= lab.budget_units - lab.spent_units,
                "BudgetExhausted"
            );
            let change = Change::new(Kind::Reserve, &(id, &trial), &())?;
            lab.spent_units += trial.cost_units;
            lab.trials.insert(id, trial);
            change
        }
        Mutation::Settle { id, mut obs, rows } => {
            let trial = lab.trials.get_mut(&id).context("unknown trial")?;
            if !trial.pending() {
                return Ok((result, None));
            }
            if !rows.iter().map(|(id, _)| id).eq(lab.theories.keys()) {
                return Err(Stale.into());
            }
            ensure!(
                obs.trial_id == id
                    && obs.intervention == trial.action
                    && obs.cost_units == trial.cost_units,
                "settlement differs from reservation"
            );
            let baseline = crate::core::stats::baseline_log_prob(
                &obs.measurement.noise_model,
                &obs.measurement.outcome,
            )?;
            obs.step = lab.observations.len() + 1;
            let change = Change::new(Kind::Settle, obs.as_ref(), &rows)?;
            trial.observation = Some(change.key);
            lab.observations.push((change.key, Arc::from(obs)));
            lab.baseline_ll += baseline;
            for (id, row) in rows {
                Arc::make_mut(
                    &mut lab
                        .theories
                        .get_mut(&id)
                        .expect("validated theory")
                        .evaluation,
                )
                .rows
                .push((change.key, row));
            }
            change
        }
        Mutation::Fail { id, error } => {
            let trial = lab.trials.get_mut(&id).context("unknown trial")?;
            if !trial.pending() {
                return Ok((result, None));
            }
            let change = Change::new(Kind::Fail, &(id, &error), &())?;
            trial.error = Some(error);
            change
        }
    };
    let link = change.link(state.chain_head)?;
    state.chain_head = kernel::hash("journal-link", &link)?;
    state.mutations += 1;
    Ok((result, Some(change)))
}

fn persist(
    db: &Database,
    previous: &LedgerSnapshot,
    next: &LedgerSnapshot,
    changes: &[Change],
) -> Result<()> {
    let tx = db.begin_write()?;
    let mut head = previous.chain_head;
    {
        let mut journal = tx.open_table(JOURNAL)?;
        let mut evaluations = tx.open_table(EVALUATIONS)?;
        for (offset, change) in changes.iter().enumerate() {
            let link = change.link(head)?;
            head = kernel::hash("journal-link", &link)?;
            let mut table = tx.open_table(change.kind.table())?;
            table.insert(&change.key.0, change.record.as_slice())?;
            evaluations.insert(&link.evaluations.0, change.evaluation.as_slice())?;
            journal.insert(
                previous.mutations + offset as u64 + 1,
                serde_json::to_vec(&(head, link))?.as_slice(),
            )?;
        }
        tx.open_table(META)?.insert(
            "head",
            serde_json::to_vec(&(next.chain_head, next.commits, next.mutations))?.as_slice(),
        )?;
    }
    tx.commit()?;
    Ok(())
}

fn replay(db: &Database, sandbox: &Sandbox) -> Result<LedgerSnapshot> {
    let tx = db.begin_read()?;
    let meta = tx.open_table(META)?;
    let (version, budget) = serde_json::from_slice::<(u32, u64)>(
        meta.get("genesis")?.context("missing genesis")?.value(),
    )?;
    ensure!(
        version == kernel::VERSION,
        "unsupported ledger version {version}"
    );
    let mut state = LedgerSnapshot::new(budget)?;
    let journal = tx.open_table(JOURNAL)?;
    let evals = tx.open_table(EVALUATIONS)?;
    for row in journal.iter()? {
        let (seq, value) = row?;
        let (head, link): (ContentHash, Link) = serde_json::from_slice(value.value())?;
        ensure!(
            seq.value() == state.mutations + 1
                && link.version == kernel::VERSION
                && link.previous == state.chain_head
                && head == kernel::hash("journal-link", &link)?,
            "invalid ledger chain at {}",
            seq.value()
        );
        let table = tx.open_table(link.kind.table())?;
        let stored = table
            .get(&link.record.0)?
            .context("missing ledger record")?;
        let data = stored.value();
        let eval = evals
            .get(&link.evaluations.0)?
            .context("missing evaluation")?;
        let evaluation = eval.value();
        let mutation = match link.kind {
            Kind::Console => {
                let record: Record = serde_json::from_slice(data)?;
                Mutation::Console {
                    expected: record
                        .seq
                        .checked_sub(1)
                        .context("invalid console record")?,
                    event: Box::new(record.event),
                }
            }
            Kind::Theory => {
                let theory: Theory = serde_json::from_slice(data)?;
                let compiled = sandbox.restore(theory.lang, &theory.source_code, &theory.wasm)?;
                Mutation::Submit {
                    id: link.record,
                    active: ActiveTheory {
                        theory: Arc::new(theory),
                        compiled: Arc::new(compiled),
                        evaluation: Arc::new(serde_json::from_slice(evaluation)?),
                    },
                }
            }
            Kind::Reserve => {
                let (id, trial) = serde_json::from_slice(data)?;
                Mutation::Reserve { id, trial }
            }
            Kind::Settle => {
                let obs: LabObservation = serde_json::from_slice(data)?;
                Mutation::Settle {
                    id: obs.trial_id,
                    obs: Box::new(obs),
                    rows: serde_json::from_slice(evaluation)?,
                }
            }
            Kind::Fail => {
                let (id, error) = serde_json::from_slice(data)?;
                Mutation::Fail { id, error }
            }
        };
        let (_, change) = apply(&mut state, mutation)?;
        let change = change.context("duplicate ledger mutation")?;
        ensure!(
            state.chain_head == head
                && change.key == link.record
                && change.record == data
                && change.evaluation == evaluation,
            "ledger record hash mismatch at {}",
            seq.value()
        );
    }
    if let Some(meta) = meta.get("head")? {
        let (head, commits, mutations) =
            serde_json::from_slice::<(ContentHash, u64, u64)>(meta.value())?;
        ensure!(
            head == state.chain_head && mutations == state.mutations && commits <= mutations,
            "ledger head mismatch"
        );
        state.commits = commits;
    } else {
        ensure!(state.mutations == 0, "missing ledger head");
    }
    state.lab.refresh_reports();
    Ok(state)
}

struct Writer {
    sender: Option<mpsc::Sender<Request>>,
    handle: Option<std::thread::JoinHandle<()>>,
}
impl Drop for Writer {
    fn drop(&mut self) {
        self.sender.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[derive(Clone)]
pub struct Ledger {
    db: Arc<Database>,
    writer: Arc<Writer>,
    snapshot: Arc<ArcSwap<LedgerSnapshot>>,
    sandbox: Sandbox,
    artifacts: ArtifactStore,
}

impl Ledger {
    pub fn db(&self) -> Arc<Database> {
        self.db.clone()
    }
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_budget(path, 32_000)
    }

    pub fn open_with_budget(path: impl AsRef<Path>, initial_budget: u64) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        if let Ok(file) = fs::File::open(path) {
            use std::io::Read;
            let mut header = [0_u8; 16];
            if (&file).read_exact(&mut header).is_ok() && &header == b"SQLite format 3\0" {
                bail!(
                    "legacy SQLite ledger at {}; open it with Eidos v0.1 or supply a new redb path",
                    path.display()
                );
            }
        }
        let artifacts = ArtifactStore::new(path.with_extension("artifacts"))?;
        let db = Arc::new(Database::create(path)?);
        let tx = db.begin_write()?;
        {
            let mut meta = tx.open_table(META)?;
            if meta.get("genesis")?.is_none() {
                ensure!(
                    initial_budget > 0 && initial_budget <= 1_u64 << 52,
                    "invalid initial budget"
                );
                meta.insert(
                    "genesis",
                    serde_json::to_vec(&(kernel::VERSION, initial_budget))?.as_slice(),
                )?;
            }
        }
        tx.open_table(JOURNAL)?;
        for table in [CONSOLE, OBSERVATIONS, THEORIES, EVALUATIONS, TRIALS] {
            tx.open_table(table)?;
        }
        tx.commit()?;
        let sandbox = Sandbox::new()?;
        let state = replay(&db, &sandbox)?;
        let snapshot = Arc::new(ArcSwap::from_pointee(state));
        let publish = snapshot.clone();
        let (sender, mut receiver) = mpsc::channel::<Request>(64);
        let shared = db.clone();
        let handle = std::thread::Builder::new()
            .name("eidos-ledger".into())
            .spawn(move || {
                while let Some(first) = receiver.blocking_recv() {
                    let mut batch = vec![first];
                    while batch.len() < 64 {
                        match receiver.try_recv() {
                            Ok(request) => batch.push(request),
                            Err(_) => break,
                        }
                    }
                    let previous = publish.load_full();
                    let mut next = (*previous).clone();
                    let mut changes = vec![];
                    let mut replies = vec![];
                    for Request { mutation, reply } in batch {
                        let result = apply(&mut next, mutation).map(|(result, change)| {
                            if let Some(change) = change {
                                changes.push(change);
                            }
                            result
                        });
                        replies.push((reply, result));
                    }
                    let failure = if changes.is_empty() {
                        None
                    } else {
                        if changes
                            .iter()
                            .any(|change| matches!(change.kind, Kind::Theory | Kind::Settle))
                        {
                            next.lab.refresh_reports();
                        }
                        next.commits += 1;
                        match persist(&db, &previous, &next, &changes) {
                            Ok(()) => {
                                publish.store(Arc::new(next));
                                None
                            }
                            Err(error) => Some(format!("redb transaction failed: {error:#}")),
                        }
                    };
                    let fatal = failure.is_some();
                    for (reply, result) in replies {
                        let _ = reply.send(result.and_then(|outcome| {
                            if let Some(error) = &failure {
                                bail!("{error}");
                            }
                            Ok(outcome)
                        }));
                    }
                    if fatal {
                        // Reopen and verify the journal after an ambiguous I/O failure.
                        break;
                    }
                }
            })?;
        Ok(Self {
            db: shared,
            writer: Arc::new(Writer {
                sender: Some(sender),
                handle: Some(handle),
            }),
            snapshot,
            sandbox,
            artifacts,
        })
    }

    pub fn with_view<T>(&self, read: impl FnOnce(&LedgerSnapshot) -> T) -> T {
        read(&self.snapshot.load())
    }
    pub fn view(&self) -> Arc<LedgerSnapshot> {
        self.snapshot.load_full()
    }
    pub fn snapshot(&self) -> Arc<Snapshot> {
        self.snapshot.load().console.clone()
    }
    pub fn artifacts(&self) -> &ArtifactStore {
        &self.artifacts
    }
    pub(crate) fn sandbox(&self) -> &Sandbox {
        &self.sandbox
    }

    pub(crate) async fn mutate(&self, mutation: Mutation) -> Result<Outcome> {
        let (reply, receive) = oneshot::channel();
        self.writer
            .sender
            .as_ref()
            .context("ledger writer closed")?
            .try_send(Request { mutation, reply })
            .map_err(|err| match err {
                mpsc::error::TrySendError::Full(_) => anyhow::Error::new(Overloaded),
                mpsc::error::TrySendError::Closed(_) => anyhow::anyhow!("ledger writer closed"),
            })?;
        receive.await.context("ledger writer dropped response")?
    }
    pub async fn append(&self, expected: u64, event: Event) -> Result<Arc<Snapshot>> {
        Ok(self
            .mutate(Mutation::Console {
                expected,
                event: Box::new(event),
            })
            .await?
            .console)
    }

    pub fn replay_at(&self, seq: u64) -> Result<Snapshot> {
        let state = self.view();
        ensure!(seq <= state.console.seq, "cursor {seq} beyond ledger head");
        let mut snapshot = Snapshot::default();
        for record in &state.records[..seq as usize] {
            snapshot.apply(record)?;
        }
        Ok(snapshot)
    }
    pub fn records(&self) -> Result<Vec<Record>> {
        Ok(self
            .view()
            .records
            .iter()
            .map(|r| r.as_ref().clone())
            .collect())
    }
    pub fn diff(&self, a: u64, b: u64) -> Result<StateDiff> {
        Ok(StateDiff::between(&self.replay_at(a)?, &self.replay_at(b)?))
    }
}
