use super::*;
use anyhow::Context;
use arc_swap::ArcSwap;
use eidos_lit::{LiteratureClient, Provider, SearchReport};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use serde_json::json;
use std::{collections::BTreeMap, path::Path, time::Duration};
use tokio::sync::{mpsc, oneshot, watch};

const WORKSPACES: TableDefinition<&str, &[u8]> = TableDefinition::new("workspaces");
const EVENTS: TableDefinition<(&str, u64), &[u8]> = TableDefinition::new("graph_events");
const VISUALS: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("viz_artifacts");
const RECEIPTS: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("workspace_receipts");
const WORK: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("workspace_work");
const BATCH: usize = 64;

#[derive(Clone)]
pub(super) struct Workspace {
    pub info: WorkspaceInfo,
    pub graph: Arc<EpistemicGraph>,
    pub visuals: Arc<Vec<DynamicVizSpec>>,
    pub events: Vec<Arc<GraphEvent>>,
    pub active_runs: BTreeMap<String, ActiveReservation>,
    pub project: Project,
    pub measured: BTreeSet<usize>,
    pub(super) receipts: BTreeMap<String, (ContentHash, Arc<GraphEvent>)>,
}

impl Workspace {
    fn new(id: String, request: CreateWorkspaceReq) -> Self {
        Self {
            project: Project::new(&request),
            info: WorkspaceInfo {
                id,
                request,
                seq: 0,
                spent: 0,
                reserved: 0,
            },
            graph: Arc::default(),
            visuals: Arc::default(),
            events: vec![],
            active_runs: BTreeMap::new(),
            measured: BTreeSet::new(),
            receipts: BTreeMap::new(),
        }
    }

    fn apply(&mut self, record: &Record) -> Result<Arc<GraphEvent>> {
        let seq = self.info.seq + 1;
        let (kind, result) = match record {
            Record::Create(ops) => {
                ensure!(seq == 1, "duplicate creation");
                self.apply_ops(ops)?;
                labs::initialize(self)?;
                ("create", Value::Null)
            }
            Record::Edit { kind, ops, .. } => {
                let mut results = self.apply_ops(ops)?;
                let result = if results.len() == 1 {
                    results.remove(0)
                } else {
                    Value::Array(results)
                };
                (kind.as_str(), result)
            }
            Record::Project { at, action } => self.project_event(seq, *at, action)?,
            Record::Reserve {
                run_id,
                candidate,
                cost_units,
                ..
            } => {
                ensure!(!self.active_runs.contains_key(run_id), "duplicate run");
                if let Some(index) = candidate {
                    ensure!(
                        !self.measured.contains(index)
                            && !self.active_runs.values().any(|a| a.candidate == *candidate),
                        "experiment already scheduled"
                    );
                }
                ensure!(
                    *cost_units > 0
                        && *cost_units
                            <= self.info.request.budget - self.info.spent - self.info.reserved,
                    "BudgetExhausted"
                );
                let active = ActiveReservation {
                    run_id: run_id.clone(),
                    candidate: *candidate,
                    cost_units: *cost_units,
                    fencing_token: seq,
                };
                self.info.reserved += cost_units;
                self.active_runs.insert(run_id.clone(), active.clone());
                ("reserve", json!(active))
            }
            Record::Settle {
                run_id,
                token,
                ops,
                charge,
                lab,
                at,
            } => {
                let active = self
                    .active_runs
                    .remove(run_id)
                    .context("missing reservation")?;
                ensure!(*token == active.fencing_token, "stale fencing token");
                self.info.reserved -= active.cost_units;
                if *charge {
                    if let Some(candidate) = active.candidate {
                        self.measured.insert(candidate);
                    }
                    self.info.spent += active.cost_units;
                }
                let result = if let Some(lab) = lab {
                    labs::admit(self, lab, seq, *at)?
                } else {
                    Value::Array(self.apply_ops(ops)?)
                };
                ("settle", result)
            }
            Record::FreeTrial { at, lab, .. } => ("trial", labs::admit(self, lab, seq, *at)?),
        };
        let chain_head = ContentHash::of(&(
            &self.info.id,
            seq,
            self.events.last().map(|event| event.chain_head),
            record,
            &result,
        ))?;
        let event = Arc::new(GraphEvent {
            seq,
            kind: kind.into(),
            result,
            chain_head,
        });
        if let Some((key, hash)) = record.receipt()? {
            ensure!(
                self.receipts.insert(key, (hash, event.clone())).is_none(),
                "duplicate journal key"
            );
        }
        self.info.seq = seq;
        self.events.push(event.clone());
        Ok(event)
    }

    fn apply_ops(&mut self, ops: &[WorkspaceOp]) -> Result<Vec<Value>> {
        ops.iter()
            .cloned()
            .map(|op| {
                op.apply(
                    Arc::make_mut(&mut self.graph),
                    Arc::make_mut(&mut self.visuals),
                )
            })
            .collect()
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(tag = "record", content = "payload", rename_all = "snake_case")]
pub(super) enum Record {
    Create(Vec<WorkspaceOp>),
    Edit {
        key: String,
        kind: String,
        ops: Vec<WorkspaceOp>,
    },
    Project {
        at: u64,
        action: Action,
    },
    Reserve {
        run_id: String,
        candidate: Option<usize>,
        cost_units: u64,
        request: ContentHash,
        verified: Option<labs::Outcome>,
    },
    Settle {
        run_id: String,
        token: u64,
        ops: Vec<WorkspaceOp>,
        charge: bool,
        lab: Option<labs::Outcome>,
        at: u64,
    },
    FreeTrial {
        run_id: String,
        request: ContentHash,
        at: u64,
        lab: labs::Outcome,
    },
}
impl Record {
    fn receipt(&self) -> Result<Option<(String, ContentHash)>> {
        let (prefix, key, hash) = match self {
            Self::Edit { key, ops, .. } => ("edit", key, ContentHash::of(ops)?),
            Self::Reserve {
                run_id,
                candidate,
                cost_units,
                request,
                ..
            } => (
                "reserve",
                run_id,
                ContentHash::of(&(candidate, cost_units, request))?,
            ),
            Self::Settle {
                run_id,
                token,
                charge,
                lab,
                ..
            } => ("settle", run_id, ContentHash::of(&(token, charge, lab))?),
            Self::FreeTrial {
                run_id, request, ..
            } => ("reserve", run_id, ContentHash::of(request)?),
            _ => return Ok(None),
        };
        ensure!(
            !key.trim().is_empty() && key.len() <= 256,
            "invalid idempotency key"
        );
        Ok(Some((format!("{prefix}/{key}"), hash)))
    }
}
#[derive(Default, Clone)]
struct Snapshot {
    workspaces: BTreeMap<String, Arc<Workspace>>,
    commits: u64,
}

enum Command {
    Create {
        request: CreateWorkspaceReq,
        seed: Vec<WorkspaceOp>,
    },
    Change {
        id: String,
        expected: u64,
        record: Box<Record>,
    },
}

struct Request {
    command: Command,
    reply: oneshot::Sender<Result<(WorkspaceInfo, Arc<GraphEvent>)>>,
}

struct Change {
    id: String,
    event: Arc<GraphEvent>,
    record: Record,
    header: Option<CreateWorkspaceReq>,
}

fn apply(state: &mut Snapshot, cmd: Command) -> Result<(Outcome, Option<Change>)> {
    let (mut workspace, record, header) = match cmd {
        Command::Create { request, seed } => {
            let id = ContentHash::of(&(&request, state.workspaces.len()))?;
            let id = serde_json::to_value(id)?
                .as_str()
                .context("workspace ID")?
                .to_owned();
            (
                Workspace::new(id, request.clone()),
                Record::Create(seed),
                Some(request),
            )
        }
        Command::Change {
            id,
            expected,
            record,
        } => {
            let record = *record;
            let workspace = state.workspaces.get(&id).ok_or(WorkspaceNotFound)?;
            if let Some((key, hash)) = record.receipt()?
                && let Some((previous, event)) = workspace.receipts.get(&key)
            {
                ensure!(
                    *previous == hash,
                    "idempotency key reused for different operations"
                );
                return Ok(((workspace.info.clone(), event.clone()), None));
            }
            if expected != 0 && workspace.info.seq != expected
                || expected == 0 && matches!(record, Record::Edit { .. })
            {
                return Err(Stale.into());
            }
            ((**workspace).clone(), record, None)
        }
    };
    let event = workspace.apply(&record)?;
    let id = workspace.info.id.clone();
    let info = workspace.info.clone();
    state.workspaces.insert(id.clone(), Arc::new(workspace));
    Ok((
        (info, event.clone()),
        Some(Change {
            id,
            event,
            record,
            header,
        }),
    ))
}

fn record_ops(record: &Record) -> &[WorkspaceOp] {
    match record {
        Record::Create(ops) | Record::Edit { ops, .. } | Record::Settle { ops, .. } => ops,
        _ => &[],
    }
}

fn persist(db: &Database, changes: &[Change]) -> Result<()> {
    let tx = db.begin_write()?;
    {
        let mut workspaces = tx.open_table(WORKSPACES)?;
        let mut events = tx.open_table(EVENTS)?;
        let mut visuals = tx.open_table(VISUALS)?;
        let mut receipts = tx.open_table(RECEIPTS)?;
        let mut work = tx.open_table(WORK)?;
        for change in changes {
            let id = change.id.as_str();
            if let Some((key, hash)) = change.record.receipt()? {
                ensure!(
                    receipts
                        .insert(
                            (id, key.as_str()),
                            serde_json::to_vec(&(hash, change.event.seq))?.as_slice()
                        )?
                        .is_none(),
                    "duplicate receipt"
                );
            }
            match &change.record {
                Record::Reserve { run_id, .. } => {
                    work.insert(
                        (id, run_id.as_str()),
                        serde_json::to_vec(&change.event.result)?.as_slice(),
                    )?;
                }
                Record::Settle { run_id, .. } => {
                    ensure!(
                        work.remove((id, run_id.as_str()))?.is_some(),
                        "missing active reservation"
                    );
                }
                _ => {}
            }
            if let Some(header) = &change.header {
                workspaces.insert(id, serde_json::to_vec(header)?.as_slice())?;
            }
            ensure!(
                events
                    .insert(
                        (id, change.event.seq),
                        serde_json::to_vec(&(&change.record, &change.event))?.as_slice(),
                    )?
                    .is_none(),
                "workspace sequence already committed"
            );
            for op in record_ops(&change.record) {
                if let WorkspaceOp::AttachVisual { visual } = op {
                    let hash = serde_json::to_value(ContentHash::of(visual)?)?;
                    visuals.insert(
                        (id, hash.as_str().context("visual hash")?),
                        serde_json::to_vec(visual)?.as_slice(),
                    )?;
                }
            }
        }
    }
    tx.commit()?;
    Ok(())
}

fn restore(db: &Database) -> Result<Snapshot> {
    let tx = db.begin_read()?;
    let events = tx.open_table(EVENTS)?;
    let visuals = tx.open_table(VISUALS)?;
    let mut state = Snapshot::default();
    for row in tx.open_table(WORKSPACES)?.iter()? {
        let (id, header) = row?;
        let id = id.value();
        let mut workspace = Workspace::new(id.to_owned(), serde_json::from_slice(header.value())?);
        for event in events.range((id, 1)..=(id, u64::MAX))? {
            let (key, bytes) = event?;
            let (record, stored): (Record, GraphEvent) = serde_json::from_slice(bytes.value())?;
            let rebuilt = workspace.apply(&record)?;
            ensure!(
                rebuilt.seq == key.value().1 && *rebuilt == stored,
                "workspace event chain mismatch"
            );
        }
        ensure!(workspace.info.seq > 0, "workspace missing creation event");
        let receipts = tx.open_table(RECEIPTS)?;
        for (key, (hash, event)) in &workspace.receipts {
            let row = receipts
                .get((id, key.as_str()))?
                .context("missing receipt")?;
            ensure!(
                (*hash, event.seq) == serde_json::from_slice(row.value())?,
                "invalid receipt"
            );
        }
        let work = tx.open_table(WORK)?;
        for (key, active) in &workspace.active_runs {
            let row = work.get((id, key.as_str()))?.context("missing work")?;
            ensure!(
                *active == serde_json::from_slice(row.value())?,
                "invalid work"
            );
        }
        for visual in workspace.visuals.iter() {
            let hash = serde_json::to_value(ContentHash::of(visual)?)?;
            let row = visuals
                .get((id, hash.as_str().context("visual hash")?))?
                .context("missing visual artifact")?;
            ensure!(
                *visual == serde_json::from_slice(row.value())?,
                "visual artifact mismatch"
            );
        }
        state.workspaces.insert(id.to_owned(), Arc::new(workspace));
    }
    Ok(state)
}

// A daemon restart cannot reconnect a subprocess pipe. Preserve the binding and
// partial transcript, close that turn, and never automatically repeat a paid prompt.
// Local lab computations have no external side effects. Their verified result is
// journaled with the reservation so it can be settled exactly once on restart.
fn recover(db: &Database, state: &mut Snapshot) -> Result<()> {
    let mut interrupted = vec![];
    {
        let tx = db.begin_read()?;
        let events = tx.open_table(EVENTS)?;
        for (id, w) in &state.workspaces {
            for item in w.project.stream.iter().filter(|i| i.status == "streaming") {
                interrupted.push((
                    id.clone(),
                    Record::Project {
                        at: now(),
                        action: Action::Output {
                            turn: item.id.clone(),
                            offset: item.text.len(),
                            text: String::new(),
                            tools: None,
                            status: "infra_error".into(),
                        },
                    },
                ));
            }
            for r in w.active_runs.values() {
                let row = events
                    .get((id.as_str(), r.fencing_token))?
                    .context("missing reservation event")?;
                let (record, _): (Record, GraphEvent) = serde_json::from_slice(row.value())?;
                if let Record::Reserve {
                    verified: Some(lab),
                    ..
                } = record
                {
                    interrupted.push((
                        id.clone(),
                        Record::Settle {
                            run_id: r.run_id.clone(),
                            token: r.fencing_token,
                            charge: true,
                            ops: vec![],
                            at: now(),
                            lab: Some(lab),
                        },
                    ));
                }
            }
        }
    }
    let mut changes = vec![];
    for (id, record) in interrupted {
        let (_, change) = apply(
            state,
            Command::Change {
                id,
                expected: 0,
                record: Box::new(record),
            },
        )?;
        changes.extend(change);
    }
    if !changes.is_empty() {
        persist(db, &changes)?
    }
    Ok(())
}

type Outcome = (WorkspaceInfo, Arc<GraphEvent>);
type Reply = Result<Outcome>;

fn commit_batch(
    db: &Database,
    snapshot: &ArcSwap<Snapshot>,
    batch: Vec<Request>,
) -> (bool, Vec<(oneshot::Sender<Reply>, Reply)>) {
    let mut next = (**snapshot.load()).clone();
    let mut replies = Vec::with_capacity(batch.len());
    let mut changes = vec![];
    for Request { command, reply } in batch {
        let result = apply(&mut next, command).map(|(outcome, change)| {
            changes.extend(change);
            outcome
        });
        replies.push((reply, result));
    }
    if changes.is_empty() {
        return (false, replies);
    }
    match persist(db, &changes) {
        Ok(()) => {
            next.commits += 1;
            snapshot.store(Arc::new(next));
            (true, replies)
        }
        Err(error) => {
            for (_, result) in &mut replies {
                *result = Err(WorkspaceStorageError(format!("commit failed: {error:#}")).into());
            }
            (false, replies)
        }
    }
}

#[derive(Clone)]
pub struct WorkspaceEngine {
    snapshot: Arc<ArcSwap<Snapshot>>,
    sender: mpsc::Sender<Request>,
    updates: watch::Receiver<u64>,
    literature: LiteratureClient,
    pub(super) sessions: Arc<sessions::Sessions>,
    pub(super) cli_db: Option<std::path::PathBuf>,
}

impl WorkspaceEngine {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_capacity(path, BATCH)
    }

    pub fn open_with_capacity(path: impl AsRef<Path>, capacity: usize) -> Result<Self> {
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        Self::shared(Arc::new(Database::create(path)?), capacity)
    }
    pub fn with_cli_db(mut self, path: impl AsRef<Path>) -> Result<Self> {
        self.cli_db = Some(path.as_ref().canonicalize()?);
        Ok(self)
    }
    pub fn open_shared(db: Arc<Database>) -> Result<Self> {
        Self::shared(db, BATCH)
    }
    fn shared(db: Arc<Database>, capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "workspace queue capacity must be positive");
        let runtime = tokio::runtime::Handle::try_current()
            .context("workspace engine requires a Tokio runtime")?;
        let literature = LiteratureClient::new(Duration::from_secs(8))?;
        persist(&db, &[])?;
        let mut state = restore(&db)?;
        recover(&db, &mut state)?;
        let snapshot = Arc::new(ArcSwap::from_pointee(state));
        let publish = snapshot.clone();
        let (sender, mut receiver) = mpsc::channel(capacity);
        let (notify, updates) = watch::channel(0_u64);
        runtime.spawn(async move {
            let mut batch = Vec::with_capacity(BATCH);
            while receiver.recv_many(&mut batch, BATCH).await > 0 {
                let db = db.clone();
                let snapshot = publish.clone();
                let submitted = std::mem::replace(&mut batch, Vec::with_capacity(BATCH));
                let Ok((committed, replies)) =
                    tokio::task::spawn_blocking(move || commit_batch(&db, &snapshot, submitted))
                        .await
                else {
                    break;
                };
                if committed {
                    notify.send_modify(|cursor| *cursor += 1);
                }
                let failed = replies.iter().any(|(_, result)| {
                    result
                        .as_ref()
                        .is_err_and(|error| error.is::<WorkspaceStorageError>())
                });
                for (reply, result) in replies {
                    let _ = reply.send(result);
                }
                if failed {
                    break;
                }
            }
            drop(db);
            drop(notify);
        });
        Ok(Self {
            snapshot,
            sender,
            updates,
            literature,
            sessions: Arc::default(),
            cli_db: None,
        })
    }

    async fn submit(&self, command: Command) -> Reply {
        let (reply, response) = oneshot::channel();
        match self.sender.try_send(Request { command, reply }) {
            Ok(()) => response
                .await
                .map_err(|_| WorkspaceStorageError("writer stopped".into()))?,
            Err(mpsc::error::TrySendError::Full(_)) => Err(Overloaded.into()),
            Err(mpsc::error::TrySendError::Closed(_)) => {
                Err(WorkspaceStorageError("writer stopped".into()).into())
            }
        }
    }

    pub(super) async fn change(
        &self,
        id: &str,
        expected: u64,
        record: Record,
    ) -> Result<Arc<GraphEvent>> {
        Ok(self
            .submit(Command::Change {
                id: id.into(),
                expected,
                record: Box::new(record),
            })
            .await?
            .1)
    }

    pub(super) async fn record(&self, id: &str, record: Record) -> Result<Arc<GraphEvent>> {
        loop {
            match self.change(id, 0, record.clone()).await {
                Err(e) if e.is::<Overloaded>() => {
                    tokio::time::sleep(Duration::from_millis(2)).await
                }
                other => return other,
            }
        }
    }
    pub async fn reserve_run(
        &self,
        id: &str,
        key: &str,
        cost_units: u64,
    ) -> Result<ActiveReservation> {
        let event = self
            .record(
                id,
                Record::Reserve {
                    verified: None,
                    run_id: key.into(),
                    candidate: None,
                    cost_units,
                    request: ContentHash::of(&"manual")?,
                },
            )
            .await?;
        Ok(serde_json::from_value(event.result.clone())?)
    }
    pub async fn settle_run(
        &self,
        id: &str,
        active: &ActiveReservation,
        success: bool,
    ) -> Result<Arc<GraphEvent>> {
        self.record(
            id,
            Record::Settle {
                run_id: active.run_id.clone(),
                token: active.fencing_token,
                charge: success,
                ops: vec![],
                lab: None,
                at: now(),
            },
        )
        .await
    }
    pub fn list_workspaces(&self) -> Vec<WorkspaceInfo> {
        self.snapshot
            .load()
            .workspaces
            .values()
            .map(|workspace| workspace.info.clone())
            .collect()
    }

    pub fn with_workspace<T>(
        &self,
        id: &str,
        read: impl FnOnce(&WorkspaceInfo, &EpistemicGraph) -> T,
    ) -> Result<T> {
        let snapshot = self.snapshot.load();
        let workspace = snapshot.workspaces.get(id).ok_or(WorkspaceNotFound)?;
        Ok(read(&workspace.info, &workspace.graph))
    }

    pub fn commits(&self) -> u64 {
        self.snapshot.load().commits
    }

    pub(super) fn workspace(&self, id: &str) -> Result<Arc<Workspace>> {
        self.snapshot
            .load()
            .workspaces
            .get(id)
            .cloned()
            .ok_or_else(|| WorkspaceNotFound.into())
    }

    pub async fn create_workspace(&self, mut request: CreateWorkspaceReq) -> Result<WorkspaceInfo> {
        validate_creation(&request)?;
        let provider = request.provider.get_or_insert_with(|| "codex".into());
        ensure!(
            matches!(provider.as_str(), "codex" | "claude" | "antigravity"),
            "unknown provider"
        );
        let special = labs::configure(&mut request)?;
        let seed = if special {
            vec![]
        } else {
            research::seed(request.preset.as_deref())?
        };
        let protocol = if let Some(path) = request.repo_path.clone() {
            let state = tokio::task::spawn_blocking(move || repo::scan(&path)).await??;
            request.repo_path = state.repo_path.clone();
            Some(state)
        } else {
            None
        };
        let info = self.submit(Command::Create { request, seed }).await?.0;
        if let Some(draft) = protocol {
            self.action(&info.id, Action::Protocol(draft)).await?;
            return Ok(self.workspace(&info.id)?.info.clone());
        }
        Ok(info)
    }

    pub fn get_workspace_view(
        &self,
        id: &str,
        zoom_level: usize,
        expanded_concepts: &BTreeSet<NodeId>,
    ) -> Result<WorkspaceView> {
        research::view(self.workspace(id)?.as_ref(), zoom_level, expanded_concepts)
    }

    pub async fn mutate_workspace(
        &self,
        id: &str,
        expected_seq: u64,
        idempotency_key: &str,
        op: WorkspaceOp,
    ) -> Result<Arc<GraphEvent>> {
        let kind = serde_json::to_value(&op)?["kind"]
            .as_str()
            .context("operation kind")?
            .to_owned();
        self.change(
            id,
            expected_seq,
            Record::Edit {
                key: idempotency_key.into(),
                kind,
                ops: vec![op],
            },
        )
        .await
    }

    pub fn rank_questions(&self, id: &str, candidates: &[Question]) -> Result<Vec<NextQuestion>> {
        ensure!(candidates.len() <= 256, "at most 256 candidate questions");
        research::rank(self.workspace(id)?.as_ref(), candidates)
    }

    pub fn events_after(
        &self,
        id: &str,
        cursor: u64,
        limit: usize,
    ) -> Result<Vec<Arc<GraphEvent>>> {
        let workspace = self.workspace(id)?;
        let start = usize::try_from(cursor)
            .unwrap_or(usize::MAX)
            .min(workspace.events.len());
        Ok(workspace.events[start..]
            .iter()
            .take(limit)
            .cloned()
            .collect())
    }

    pub fn subscribe(&self) -> watch::Receiver<u64> {
        self.updates.clone()
    }

    pub async fn search_literature(
        &self,
        id: &str,
        query: &str,
        sources: &[Provider],
        limit: usize,
        attach: bool,
    ) -> Result<SearchReport> {
        self.workspace(id)?;
        let report = self
            .literature
            .search_sources(query, sources, limit)
            .await?;
        if attach && !report.papers.is_empty() {
            let ops = report
                .papers
                .iter()
                .cloned()
                .map(|node| WorkspaceOp::AddNode { node })
                .collect::<Vec<_>>();
            self.apply_research_edit(id, "literature", ops).await?;
        }
        Ok(report)
    }

    async fn apply_research_edit(
        &self,
        id: &str,
        kind: &str,
        ops: Vec<WorkspaceOp>,
    ) -> Result<Arc<GraphEvent>> {
        let key = format!(
            "{kind}/{}",
            serde_json::to_value(ContentHash::of(&ops)?)?
                .as_str()
                .context("edit hash")?
        );
        for _ in 0..8 {
            let expected = self.workspace(id)?.info.seq;
            let outcome = self
                .change(
                    id,
                    expected,
                    Record::Edit {
                        key: key.clone(),
                        kind: kind.into(),
                        ops: ops.clone(),
                    },
                )
                .await;
            if !outcome.as_ref().is_err_and(|error| error.is::<Stale>()) {
                return outcome;
            }
        }
        Err(Stale.into())
    }

    pub async fn step_workspace(&self, id: &str) -> Result<Arc<GraphEvent>> {
        self.experiment(id, None).await
    }

    async fn experiment(&self, id: &str, selected: Option<usize>) -> Result<Arc<GraphEvent>> {
        let workspace = self.workspace(id)?;
        let active = workspace.active_runs.values().find(|r| {
            r.candidate.is_some()
                && (selected == r.candidate
                    || selected.is_none()
                        && workspace.info.reserved + workspace.info.spent
                            == workspace.info.request.budget)
        });
        let (token, candidate, run_id) = if let Some(active) = active {
            (
                active.fencing_token,
                active.candidate.unwrap(),
                active.run_id.clone(),
            )
        } else {
            if workspace.info.request.preset.is_some() {
                ensure!(
                    workspace.info.spent + workspace.info.reserved < workspace.info.request.budget,
                    "BudgetExhausted"
                );
            }
            let candidate = if let Some(c) = selected {
                c
            } else {
                let snapshot = workspace.clone();
                match tokio::task::spawn_blocking(move || research::top_experiment(&snapshot))
                    .await??
                {
                    Some(c) => c,
                    None => return self.step_literature(id, &workspace).await,
                }
            };
            research::experiment_ops(&workspace, candidate)?;
            let run_id = format!("preset/{candidate}/{}", workspace.info.seq);
            let event = self
                .change(
                    id,
                    workspace.info.seq,
                    Record::Reserve {
                        verified: None,
                        run_id: run_id.clone(),
                        candidate: Some(candidate),
                        cost_units: 1,
                        request: ContentHash::of(&candidate)?,
                    },
                )
                .await?;
            (event.seq, candidate, run_id)
        };
        let engine = self.clone();
        let id = id.to_owned();
        tokio::spawn(async move {
            loop {
                let workspace = engine.workspace(&id)?;
                if let Some((_, e)) = workspace.receipts.get(&format!("settle/{run_id}")) {
                    return Ok(e.clone());
                }
                let attempt = research::experiment_ops(&workspace, candidate);
                let record = Record::Settle {
                    run_id: run_id.clone(),
                    token,
                    charge: attempt.is_ok(),
                    ops: attempt.as_ref().cloned().unwrap_or_default(),
                    lab: None,
                    at: now(),
                };
                match engine.change(&id, workspace.info.seq, record).await {
                    Err(e) if e.is::<Stale>() || e.is::<Overloaded>() => {
                        tokio::task::yield_now().await
                    }
                    other => return attempt.and(other),
                }
            }
        })
        .await?
    }

    async fn step_literature(&self, id: &str, workspace: &Workspace) -> Result<Arc<GraphEvent>> {
        ensure!(
            workspace
                .graph
                .nodes()
                .values()
                .any(|node| matches!(node, NodeKind::Hypothesis { .. }))
                && !workspace
                    .graph
                    .nodes()
                    .values()
                    .any(|node| matches!(node, NodeKind::Literature { .. })),
            "no remaining executable question"
        );
        let query = &workspace.info.request.domain;
        let report = self.search_literature(id, query, &[], 5, false).await?;
        ensure!(
            !report.papers.is_empty(),
            "no papers found for {query}: {:?}",
            report.issues
        );
        let ops = report
            .papers
            .into_iter()
            .map(|node| WorkspaceOp::AddNode { node })
            .collect();
        self.apply_research_edit(id, "literature", ops).await
    }

    pub async fn steer_workspace(&self, id: &str, instruction: &str) -> Result<Value> {
        let instruction = instruction.trim();
        let lower = instruction.to_lowercase();
        if lower.contains("literature") || lower.starts_with("search ") {
            let query = instruction
                .split_once(':')
                .or_else(|| instruction.split_once(" about "))
                .or_else(|| instruction.split_once(" for "))
                .map(|(_, query)| query.trim())
                .unwrap_or(instruction);
            let report = self.search_literature(id, query, &[], 5, true).await?;
            return Ok(serde_json::to_value(report)?);
        }
        if lower.starts_with("split") {
            let workspace = self.workspace(id)?;
            let condition = instruction
                .split_once(':')
                .map(|(_, condition)| condition.trim())
                .or_else(|| {
                    instruction
                        .split_once(" at ")
                        .map(|(_, condition)| condition.trim())
                })
                .context("provide a split condition, for example: split scope: age >= 10")?;
            let ops = research::scope_split(&workspace, condition)?;
            return Ok(serde_json::to_value(
                self.apply_research_edit(id, "split_scope", ops).await?,
            )?);
        }
        ensure!(
            lower.contains("experiment") || lower == "step",
            "use a literature search, scope split or experiment directive"
        );
        let selected = instruction
            .split_once(':')
            .map(|(_, input)| input.trim().parse())
            .transpose()?;
        Ok(serde_json::to_value(self.experiment(id, selected).await?)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn create(budget: u64) -> CreateWorkspaceReq {
        CreateWorkspaceReq {
            title: "Growth test".into(),
            goal: "Compare growth curves".into(),
            domain: "Ecology".into(),
            budget,
            preset: Some("dugongs-growth".into()),
            ..Default::default()
        }
    }

    fn add(title: &str) -> WorkspaceOp {
        WorkspaceOp::AddNode {
            node: NodeKind::Observable {
                schema: json!({"title":title}),
                unit: None,
            },
        }
    }

    #[tokio::test]
    async fn compare_and_swap_idempotency_and_replay() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("data.redb");
        let engine = WorkspaceEngine::open(&path)?;
        let info = engine.create_workspace(create(2)).await?;
        let id = &info.id;
        assert_eq!(info.seq, 1);
        let (first, second) = tokio::join!(
            engine.mutate_workspace(id, 1, "a", add("A")),
            engine.mutate_workspace(id, 1, "b", add("B")),
        );
        let (key, title, receipt) = if let Ok(receipt) = first {
            assert!(second.unwrap_err().is::<Stale>());
            ("a", "A", receipt)
        } else {
            assert!(first.unwrap_err().is::<Stale>());
            ("b", "B", second?)
        };
        assert_eq!(
            receipt,
            engine.mutate_workspace(id, 1, key, add(title)).await?
        );
        assert!(
            engine
                .mutate_workspace(id, 2, key, add("changed payload"))
                .await
                .is_err()
        );
        let view = engine.get_workspace_view(id, 0, &BTreeSet::new())?;
        assert!(!view.next_questions.is_empty());
        assert!(view.math_audit.collapsed);
        assert_eq!(view.visuals.len(), 1);
        let event = engine.step_workspace(id).await?;
        assert_eq!(event.seq, 4);
        let mut updates = engine.subscribe();
        drop(engine);
        while updates.changed().await.is_ok() {}
        let engine = WorkspaceEngine::open(&path)?;
        let view = engine.get_workspace_view(id, 0, &BTreeSet::new())?;
        assert_eq!(view.workspace.spent, 1);
        assert_eq!(view.math_audit.chain_head, event.chain_head);
        assert_eq!(view.visuals.len(), 2);
        assert_eq!(
            engine.mutate_workspace(id, 1, key, add(title)).await?,
            receipt
        );
        Ok(())
    }

    #[tokio::test]
    async fn queue_backpressure_and_reservation_recovery() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("data.redb");
        let engine = WorkspaceEngine::open_with_capacity(&path, 1)?;
        let permit = engine.sender.try_reserve()?;
        assert!(
            engine
                .create_workspace(create(1))
                .await
                .unwrap_err()
                .is::<Overloaded>()
        );
        drop(permit);
        let info = engine.create_workspace(create(1)).await?;
        let id = &info.id;
        engine
            .change(
                id,
                info.seq,
                Record::Reserve {
                    verified: None,
                    run_id: "recovery".into(),
                    candidate: Some(3),
                    cost_units: 1,
                    request: ContentHash::of(&3)?,
                },
            )
            .await?;
        assert_eq!(engine.list_workspaces()[0].reserved, 1);
        let mut updates = engine.subscribe();
        drop(engine);
        while updates.changed().await.is_ok() {}
        let engine = WorkspaceEngine::open(&path)?;
        let (first, second) = tokio::join!(engine.step_workspace(id), engine.step_workspace(id));
        assert_eq!(first?, second?);
        let head = &engine.list_workspaces()[0];
        assert_eq!((head.seq, head.spent, head.reserved), (3, 1, 0));
        assert_eq!(
            engine.step_workspace(id).await.unwrap_err().to_string(),
            "BudgetExhausted"
        );
        Ok(())
    }

    #[tokio::test]
    async fn restarting_closes_interrupted_turn_and_replays_verified_lab_once() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("recover.redb");
        let e = WorkspaceEngine::open(&path)?;
        let mut req = create(5);
        req.preset = Some("cube-commutator".into());
        let id = e.create_workspace(req).await?.id;
        e.action(
            &id,
            Action::Start {
                turn: "t".into(),
                branch: "main".into(),
                text: "hello".into(),
                provider: "codex".into(),
                model: None,
            },
        )
        .await?;
        e.action(
            &id,
            Action::Bind {
                turn: "t".into(),
                session: "native".into(),
            },
        )
        .await?;
        let lab = labs::verified(e.workspace(&id)?.as_ref(), "commutator_ru", &Value::Null)?;
        e.record(
            &id,
            Record::Reserve {
                run_id: "lab/k".into(),
                candidate: None,
                cost_units: 1,
                request: ContentHash::of(&("commutator_ru", Value::Null))?,
                verified: Some(lab),
            },
        )
        .await?;
        let mut notify = e.subscribe();
        drop(e);
        while notify.changed().await.is_ok() {}
        let e = WorkspaceEngine::open(&path)?;
        let w = e.workspace(&id)?;
        assert_eq!(
            w.project.branches[0].native_session_id.as_deref(),
            Some("native")
        );
        assert_eq!(w.project.branches[0].status, "idle");
        assert_eq!(w.project.stream[1].status, "infra_error");
        assert_eq!((w.info.spent, w.info.reserved), (1, 0));
        assert_eq!(w.project.claims[0].posterior, 0.);
        e.run_trial(&id, "commutator_ru", Value::Null, Some("k".into()))
            .await?;
        assert_eq!(e.workspace(&id)?.info.seq, w.info.seq);
        Ok(())
    }
}
