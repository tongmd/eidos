use super::*;
use anyhow::Context;
use serde_json::json;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectOrigin {
    #[serde(alias = "Tutorial")]
    Tutorial,
    #[serde(alias = "ResearchRepository")]
    ResearchRepository,
    #[serde(alias = "ExternalSuite")]
    ExternalSuite,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ClaimItem {
    pub id: String,
    pub title: String,
    pub statement: String,
    pub scope: String,
    pub quantifier: String,
    pub prior: f64,
    pub posterior: f64,
    pub state: String,
    pub counterexample: Option<Value>,
    pub certificate_summary: Option<String>,
    pub trial_count: usize,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyItem {
    pub id: String,
    pub handle: String,
    pub tier: String,
    pub summary: String,
    pub preconditions: Vec<String>,
    pub effects: Vec<String>,
    pub preserves: Vec<String>,
    pub implementation: String,
    pub raw_steps: usize,
    pub compressed_steps: usize,
    pub mdl_gain_bits: f64,
    pub invocations: usize,
    pub status: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutationCheck {
    pub name: String,
    pub passed: bool,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProtocolState {
    pub status: String,
    pub repo_path: Option<String>,
    pub head_commit: Option<String>,
    pub eval_command: String,
    pub primary_metric: String,
    pub direction: String,
    pub paired_seeds: Vec<u64>,
    pub invariants: Vec<String>,
    pub mutation_checks: Vec<MutationCheck>,
    pub frozen_hash: Option<String>,
    pub harness_hash: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionBranch {
    pub id: String,
    pub title: String,
    pub provider: String,
    pub model: Option<String>,
    pub native_session_id: Option<String>,
    pub worktree_path: Option<String>,
    pub status: String,
    pub budget_allocated: u64,
    pub budget_spent: u64,
    pub summary: Option<String>,
    pub base_commit: Option<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct ToolTrace {
    pub id: String,
    pub name: String,
    pub status: String,
    pub output: String,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StreamItem {
    pub id: String,
    pub seq: u64,
    pub branch_id: String,
    pub role: String,
    pub author: String,
    pub provider: Option<String>,
    pub text: String,
    pub status: String,
    pub tools: Vec<ToolTrace>,
    pub card: Option<Value>,
    pub timestamp_ms: u64,
}
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ActiveReservation {
    pub run_id: String,
    pub candidate: Option<usize>,
    pub cost_units: u64,
    pub fencing_token: u64,
}
pub(super) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
pub(crate) fn uuid() -> String {
    let mut b = rand::random::<[u8; 16]>();
    b[6] = b[6] & 15 | 64;
    b[8] = b[8] & 63 | 128;
    let s = format!("{:032x}", u128::from_be_bytes(b));
    format!(
        "{}-{}-{}-{}-{}",
        &s[..8],
        &s[8..12],
        &s[12..16],
        &s[16..20],
        &s[20..]
    )
}
pub(super) fn digest(v: &impl Serialize) -> Result<String> {
    Ok(blake3::Hash::from_bytes(ContentHash::of(v)?.0)
        .to_hex()
        .to_string())
}
#[derive(Clone)]
pub(super) struct Project {
    pub origin: ProjectOrigin,
    pub claims: Vec<ClaimItem>,
    pub playbook: Vec<StrategyItem>,
    pub branches: Vec<SessionBranch>,
    pub protocol: Option<ProtocolState>,
    pub stream: Arc<Vec<Arc<StreamItem>>>,
    pub lab_state: Option<Value>,
}
#[derive(Clone, Serialize, Deserialize)]
pub(super) enum Action {
    Protocol(ProtocolState),
    Blind(bool),
    Branch(SessionBranch),
    Merge {
        branch: String,
        mode: String,
        summary: String,
    },
    Start {
        branch: String,
        turn: String,
        text: String,
        provider: String,
        model: Option<String>,
    },
    Bind {
        turn: String,
        session: String,
    },
    Output {
        turn: String,
        offset: usize,
        text: String,
        tools: Option<Vec<ToolTrace>>,
        status: String,
    },
}
impl Project {
    pub fn new(r: &CreateWorkspaceReq) -> Self {
        let main = SessionBranch {
            id: "main".into(),
            title: r.title.clone(),
            provider: r.provider.clone().unwrap_or_else(|| "codex".into()),
            model: r.model.clone(),
            native_session_id: None,
            worktree_path: r.repo_path.clone(),
            status: "idle".into(),
            budget_allocated: r.budget,
            budget_spent: 0,
            summary: None,
            base_commit: None,
        };
        Self {
            origin: r.origin.unwrap_or(ProjectOrigin::ResearchRepository),
            claims: vec![],
            playbook: vec![],
            branches: vec![main],
            protocol: None,
            stream: Arc::default(),
            lab_state: None,
        }
    }
    pub fn branch(&self, id: &str) -> Result<&SessionBranch> {
        self.branches
            .iter()
            .find(|b| b.id == id)
            .context("unknown branch")
    }
    pub fn post(
        &mut self,
        seq: u64,
        at: u64,
        role: &str,
        text: &str,
        card: Value,
    ) -> &mut StreamItem {
        let stream = Arc::make_mut(&mut self.stream);
        stream.push(Arc::new(StreamItem {
            id: format!("{seq}-{}", stream.len()),
            seq,
            branch_id: "main".into(),
            role: role.into(),
            author: "Eidos".into(),
            provider: None,
            text: text.into(),
            status: "complete".into(),
            tools: vec![],
            card: Some(card),
            timestamp_ms: at,
        }));
        Arc::make_mut(stream.last_mut().unwrap())
    }
    pub fn prompt(&self, info: &WorkspaceInfo) -> String {
        let mut s = format!(
            "Budget {} remaining.",
            info.request.budget - info.spent - info.reserved
        );
        if let Some(h) = self.protocol.as_ref().and_then(|p| p.frozen_hash.as_ref()) {
            s += &format!(" Protocol frozen {}.", &h[..12]);
        }
        for c in &self.claims {
            if matches!(c.state.as_str(), "established" | "refuted") {
                s += &format!(
                    "\n{} {}",
                    c.posterior,
                    if info.request.blind_mode {
                        &c.title
                    } else {
                        &c.statement
                    }
                );
            }
        }
        for a in &self.playbook {
            if a.status == "active" {
                s += &format!("\ninvoke_strategy {}", a.handle);
            }
        }
        s
    }
}
impl store::Workspace {
    pub fn project_event(
        &mut self,
        seq: u64,
        at: u64,
        action: &Action,
    ) -> Result<(&'static str, Value)> {
        let p = &mut self.project;
        match action {
            Action::Protocol(protocol) => {
                ensure!(
                    p.branches[0].status != "running",
                    "cannot switch repository during an active turn"
                );
                ensure!(
                    self.info.request.repo_path.is_none()
                        || self.info.request.repo_path == protocol.repo_path,
                    "repository pinned to this workspace"
                );
                self.info.request.repo_path = protocol.repo_path.clone();
                p.branches[0].worktree_path = protocol.repo_path.clone();
                p.protocol = Some(protocol.clone());
                let card = json!({"type":"protocol","protocol":protocol});
                p.post(
                    seq,
                    at,
                    "protocol",
                    &format!("Evaluation protocol {}", protocol.status),
                    card.clone(),
                );
                Ok(("protocol", card))
            }
            Action::Blind(blind) => {
                ensure!(
                    self.info.request.preset.as_deref() == Some("cube-commutator"),
                    "cube only"
                );
                self.info.request.blind_mode = *blind;
                labs::set_blind(p, &self.info)?;
                Ok(("blind_mode", json!({"blind_mode":blind})))
            }
            Action::Branch(b) => {
                ensure!(p.branch(&b.id).is_err(), "branch already exists");
                let main = &mut p.branches[0];
                ensure!(
                    b.budget_allocated <= main.budget_allocated - main.budget_spent,
                    "branch budget unavailable"
                );
                main.budget_allocated -= b.budget_allocated;
                p.branches.push(b.clone());
                p.post(seq, at, "delegation", &b.title, json!({"branch":b}));
                Ok(("branch", json!(b)))
            }
            Action::Merge {
                branch,
                mode,
                summary,
            } => {
                let b = p
                    .branches
                    .iter_mut()
                    .find(|b| &b.id == branch)
                    .context("unknown branch")?;
                ensure!(
                    branch != "main" && matches!(b.status.as_str(), "ready_to_merge" | "idle"),
                    "branch unavailable"
                );
                b.status = "merged".into();
                let remaining = b.budget_allocated - b.budget_spent;
                b.budget_allocated = b.budget_spent;
                p.branches[0].budget_allocated += remaining;
                let card = json!({"branch_id":branch,"mode":mode,"summary":summary});
                p.post(seq, at, "delegation", summary, card.clone());
                Ok(("merge", card))
            }
            Action::Start {
                branch,
                turn,
                text,
                provider,
                model,
            } => {
                let b = p
                    .branches
                    .iter_mut()
                    .find(|b| &b.id == branch)
                    .context("unknown branch")?;
                ensure!(
                    matches!(b.status.as_str(), "idle" | "ready_to_merge"),
                    "branch unavailable"
                );
                ensure!(
                    b.budget_spent < b.budget_allocated,
                    "branch turn budget exhausted"
                );
                b.provider = provider.clone();
                b.model = model.clone();
                b.status = "running".into();
                b.budget_spent += 1;
                let provider = b.provider.clone();
                let u = p.post(seq, at, "user", text, Value::Null);
                u.author = "user".into();
                u.branch_id = branch.clone();
                u.card = None;
                let item = p.post(seq, at, "assistant", "", Value::Null);
                item.id = turn.clone();
                item.status = "streaming".into();
                item.author = provider.clone();
                item.provider = Some(provider);
                item.branch_id = branch.clone();
                item.card = None;
                Ok(("message", json!(item)))
            }
            Action::Bind { turn, .. } | Action::Output { turn, .. } => {
                let item = Arc::make_mut(&mut p.stream)
                    .iter_mut()
                    .rev()
                    .find(|i| i.id == *turn && i.status == "streaming")
                    .context("inactive turn")?;
                let item = Arc::make_mut(item);
                if let Action::Bind { session, .. } = action {
                    ensure!(
                        !p.branches.iter().any(|b| b.id != item.branch_id
                            && Some(&b.provider) == item.provider.as_ref()
                            && b.native_session_id.as_ref() == Some(session)),
                        "session already bound to another branch"
                    );
                }
                let b = p
                    .branches
                    .iter_mut()
                    .find(|b| b.id == item.branch_id)
                    .context("missing branch")?;
                if let Action::Bind { session, .. } = action {
                    ensure!(
                        b.native_session_id.as_ref().is_none_or(|s| s == session),
                        "native session changed"
                    );
                    b.native_session_id = Some(session.clone());
                    return Ok(("session", json!({"branch_id":b.id,"session_id":session})));
                }
                if let Action::Output {
                    offset,
                    text,
                    tools,
                    status,
                    ..
                } = action
                {
                    ensure!(item.text.is_char_boundary(*offset), "invalid stream offset");
                    item.text.truncate(*offset);
                    item.text.push_str(text);
                    if let Some(t) = tools {
                        item.tools = t.clone();
                    }
                    item.status = status.clone();
                    if status != "streaming" {
                        b.status = if b.id != "main" && status == "complete" {
                            "ready_to_merge"
                        } else {
                            "idle"
                        }
                        .into();
                        if status == "complete" {
                            b.summary = Some(text.chars().take(6000).collect());
                        }
                    }
                    return Ok((
                        "assistant",
                        json!({"id":turn,"branch_id":item.branch_id,"status":status,"offset":offset,"delta":text,"tools":tools}),
                    ));
                }
                unreachable!()
            }
        }
    }
}
impl WorkspaceEngine {
    pub(super) async fn action(&self, id: &str, action: Action) -> Result<Arc<GraphEvent>> {
        self.record(id, store::Record::Project { at: now(), action })
            .await
    }
    pub async fn toggle_blind(&self, id: &str, blind: Option<bool>) -> Result<Arc<GraphEvent>> {
        self.action(
            id,
            Action::Blind(blind.unwrap_or(!self.workspace(id)?.info.request.blind_mode)),
        )
        .await
    }
}
