use super::*;
use anyhow::Context;
use arc_swap::ArcSwap;
use eidos_lit::{LiteratureClient, Provider, SearchReport};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use std::{collections::BTreeMap, path::Path, time::Duration};
use tokio::sync::{mpsc, oneshot, watch};

const WORKSPACES: TableDefinition<&str, &[u8]> = TableDefinition::new("workspaces");
const EVENTS: TableDefinition<(&str, u64), &[u8]> = TableDefinition::new("graph_events");
const VISUALS: TableDefinition<(&str, &str), &[u8]> = TableDefinition::new("viz_artifacts");
const BATCH: usize = 64;

#[derive(Clone)]
pub(super) struct Workspace {
    pub info: WorkspaceInfo,
    pub graph: EpistemicGraph,
    pub visuals: Vec<DynamicVizSpec>,
    pub events: Vec<Arc<GraphEvent>>,
    pub pending: Option<(u64, usize)>,
    pub measured: BTreeSet<usize>,
    receipts: BTreeMap<String, (ContentHash, Arc<GraphEvent>)>,
}

impl Workspace {
    fn new(id: String, request: CreateWorkspaceReq) -> Self {
        Self {
            info: WorkspaceInfo {
                id,
                request,
                seq: 0,
                spent: 0,
                reserved: 0,
            },
            graph: EpistemicGraph::default(),
            visuals: vec![],
            events: vec![],
            pending: None,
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
            Record::Reserve { candidate } => {
                ensure!(self.pending.is_none(), "an experiment is already reserved");
                ensure!(
                    !self.measured.contains(candidate),
                    "experiment already completed"
                );
                ensure!(
                    self.info.spent < self.info.request.budget,
                    "BudgetExhausted"
                );
                self.pending = Some((seq, *candidate));
                self.info.reserved = 1;
                ("reserve", serde_json::json!({"candidate": candidate}))
            }
            Record::Settle { reservation, ops } => {
                let (active, candidate) = self.pending.context("missing reservation")?;
                ensure!(*reservation == active, "reservation mismatch");
                let results = self.apply_ops(ops)?;
                if !ops.is_empty() {
                    self.measured.insert(candidate);
                    self.info.spent += self.info.reserved;
                }
                self.pending = None;
                self.info.reserved = 0;
                ("settle", Value::Array(results))
            }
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
        if let Record::Edit { key, ops, .. } = record {
            ensure!(
                self.receipts
                    .insert(key.clone(), (ContentHash::of(ops)?, event.clone()))
                    .is_none(),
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
            .map(|op| op.apply(&mut self.graph, &mut self.visuals))
            .collect()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "record", content = "payload", rename_all = "snake_case")]
enum Record {
    Create(Vec<WorkspaceOp>),
    Edit {
        key: String,
        kind: String,
        ops: Vec<WorkspaceOp>,
    },
    Reserve {
        candidate: usize,
    },
    Settle {
        reservation: u64,
        ops: Vec<WorkspaceOp>,
    },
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
        record: Record,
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
            let workspace = state.workspaces.get(&id).ok_or(WorkspaceNotFound)?;
            if let Record::Edit { key, ops, .. } = &record {
                ensure!(
                    !key.trim().is_empty() && key.len() <= 256,
                    "invalid idempotency key"
                );
                if let Some((hash, event)) = workspace.receipts.get(key) {
                    ensure!(
                        *hash == ContentHash::of(ops)?,
                        "idempotency key reused for different operations"
                    );
                    return Ok(((workspace.info.clone(), event.clone()), None));
                }
            }
            if workspace.info.seq != expected {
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
        Record::Reserve { .. } => &[],
    }
}

fn persist(db: &Database, changes: &[Change]) -> Result<()> {
    let tx = db.begin_write()?;
    {
        let mut workspaces = tx.open_table(WORKSPACES)?;
        let mut events = tx.open_table(EVENTS)?;
        let mut visuals = tx.open_table(VISUALS)?;
        for change in changes {
            let id = change.id.as_str();
            if let Some(header) = &change.header {
                workspaces.insert(id, serde_json::to_vec(header)?.as_slice())?;
            }
            events.insert(
                (id, change.event.seq),
                serde_json::to_vec(&(&change.record, &change.event))?.as_slice(),
            )?;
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
        for visual in &workspace.visuals {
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
}

impl WorkspaceEngine {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_with_capacity(path, BATCH)
    }

    pub fn open_with_capacity(path: impl AsRef<Path>, capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "workspace queue capacity must be positive");
        let runtime = tokio::runtime::Handle::try_current()
            .context("workspace engine requires a Tokio runtime")?;
        let path = path.as_ref();
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let literature = LiteratureClient::new(Duration::from_secs(8))?;
        let db = Arc::new(Database::create(path)?);
        persist(&db, &[])?;
        let snapshot = Arc::new(ArcSwap::from_pointee(restore(&db)?));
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

    async fn change(&self, id: &str, expected: u64, record: Record) -> Result<Arc<GraphEvent>> {
        Ok(self
            .submit(Command::Change {
                id: id.into(),
                expected,
                record,
            })
            .await?
            .1)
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

    pub async fn create_workspace(&self, request: CreateWorkspaceReq) -> Result<WorkspaceInfo> {
        validate_creation(&request)?;
        let seed = research::seed(request.preset.as_deref())?;
        Ok(self.submit(Command::Create { request, seed }).await?.0)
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
        let (reservation, candidate) = if let Some(pending) = workspace.pending {
            ensure!(
                selected.is_none_or(|wanted| wanted == pending.1),
                "another experiment is reserved"
            );
            pending
        } else {
            if workspace.info.request.preset.is_some() {
                ensure!(
                    workspace.info.spent < workspace.info.request.budget,
                    "BudgetExhausted"
                );
            }
            let candidate = match selected {
                Some(candidate) => candidate,
                None => {
                    let snapshot = workspace.clone();
                    match tokio::task::spawn_blocking(move || research::top_experiment(&snapshot))
                        .await??
                    {
                        Some(candidate) => candidate,
                        None => return self.step_literature(id, &workspace).await,
                    }
                }
            };
            research::experiment_ops(&workspace, candidate)?;
            let event = self
                .change(id, workspace.info.seq, Record::Reserve { candidate })
                .await?;
            (event.seq, candidate)
        };
        // Own settlement independently of the requester's connection.
        let engine = self.clone();
        let id = id.to_owned();
        tokio::spawn(async move {
            loop {
                let workspace = engine.workspace(&id)?;
                if workspace.pending != Some((reservation, candidate)) {
                    return workspace
                        .events
                        .iter()
                        .skip(reservation as usize)
                        .find(|event| event.kind == "settle")
                        .cloned()
                        .context("reservation is no longer active");
                }
                let attempt = research::experiment_ops(&workspace, candidate);
                let ops = attempt.as_ref().cloned().unwrap_or_default();
                match engine
                    .change(&id, workspace.info.seq, Record::Settle { reservation, ops })
                    .await
                {
                    Err(error) if error.is::<Stale>() || error.is::<Overloaded>() => {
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
            .change(id, info.seq, Record::Reserve { candidate: 3 })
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
}
