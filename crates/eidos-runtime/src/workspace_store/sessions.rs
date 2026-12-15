use super::*;
use crate::agents::{self, Redactor};
use anyhow::Context;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    process::Command,
};
use tokio::sync::{Mutex, watch};

#[derive(Default)]
pub(super) struct Sessions {
    active: Mutex<BTreeMap<(String, String), watch::Sender<bool>>>,
    // Per-project serialization only around Git setup/merge, never inference.
    gates: Mutex<BTreeMap<String, Arc<Mutex<()>>>>,
}
#[derive(Deserialize, Default)]
pub struct BranchRequest {
    #[serde(alias = "slug", alias = "branch_id")]
    pub id: String,
    pub title: Option<String>,
    pub provider: Option<String>,
    pub model: Option<String>,
    #[serde(alias = "budget")]
    pub budget_allocated: Option<u64>,
}
#[derive(Deserialize)]
pub struct MessageRequest {
    #[serde(alias = "text", alias = "message", alias = "prompt")]
    pub content: String,
    pub branch_id: Option<String>,
    pub provider: Option<String>,
    pub model: Option<String>,
}
pub(crate) struct Turn {
    engine: WorkspaceEngine,
    workspace: String,
    id: String,
}
impl Turn {
    pub fn environment(&self, cmd: &mut tokio::process::Command) {
        if let Some(path) = &self.engine.cli_db {
            cmd.env("EIDOS_DB", path)
                .env("EIDOS_WORKSPACE", &self.workspace);
            if let Ok(bin) = std::env::current_exe() {
                cmd.env("EIDOS_CLI", bin);
            }
        }
    }
    pub async fn bind(&self, session: &str) -> Result<()> {
        self.engine
            .action(
                &self.workspace,
                Action::Bind {
                    turn: self.id.clone(),
                    session: session.into(),
                },
            )
            .await?;
        Ok(())
    }
    pub async fn output(&self, text: String, tools: Vec<ToolTrace>, status: &str) -> Result<()> {
        let w = self.engine.workspace(&self.workspace)?;
        let prev = w
            .project
            .stream
            .iter()
            .rev()
            .find(|i| i.id == self.id)
            .context("missing turn")?;
        let offset = if text.starts_with(&prev.text) {
            prev.text.len()
        } else {
            0
        };
        let tools = (prev.tools != tools).then_some(tools);
        self.engine
            .action(
                &self.workspace,
                Action::Output {
                    turn: self.id.clone(),
                    offset,
                    text: text[offset..].into(),
                    tools,
                    status: status.into(),
                },
            )
            .await?;
        Ok(())
    }
}
fn home(id: &str, branch: &str) -> Result<PathBuf> {
    Ok(
        PathBuf::from(std::env::var_os("HOME").context("missing HOME")?)
            .join(".eidos/branches")
            .join(id)
            .join(branch),
    )
}
fn prepare(id: &str, b: &mut SessionBranch, repo: Option<&str>) -> Result<()> {
    let mut dir = home(id, &b.id)?;
    if dir.exists() {
        dir = home(id, &format!("{}-{}", b.id, &uuid()[..8]))?;
    }
    std::fs::create_dir_all(dir.parent().unwrap())?;
    if let Some(repo) = repo.map(Path::new)
        && let Ok(head) = repo::git(repo, &["rev-parse", "--verify", "HEAD"])
    {
        let _ = repo::git(repo, &["worktree", "prune"]);
        repo::git(
            repo,
            &[
                "worktree",
                "add",
                "--detach",
                dir.to_str().context("invalid worktree path")?,
                &head,
            ],
        )?;
        b.base_commit = Some(head);
    } else {
        std::fs::create_dir_all(&dir)?;
    }
    b.worktree_path = Some(dir.canonicalize()?.to_string_lossy().to_string());
    Ok(())
}
fn apply_patch(root: &Path, branch: &SessionBranch) -> Result<()> {
    let base = branch
        .base_commit
        .as_deref()
        .context("patch merge requires Git")?;
    ensure!(
        repo::git(root, &["rev-parse", "HEAD"])? == base,
        "parent changed, rebase required"
    );
    let child = Path::new(
        branch
            .worktree_path
            .as_deref()
            .context("missing worktree")?,
    );
    let temp = tempfile::tempdir()?;
    // Build a temporary index to include untracked, staged and committed edits without changing the child.
    let run = |args: &[&str]| -> Result<Vec<u8>> {
        let out = Command::new("git")
            .current_dir(child)
            .env("GIT_INDEX_FILE", temp.path().join("index"))
            .args(["-c", "core.hooksPath=/dev/null"])
            .args(args)
            .output()?;
        ensure!(out.status.success(), "cannot prepare worktree patch");
        Ok(out.stdout)
    };
    run(&["read-tree", "HEAD"])?;
    run(&["add", "-A", ":/"])?;
    let patch = run(&[
        "diff",
        "--no-ext-diff",
        "--no-textconv",
        "--cached",
        "--binary",
        base,
    ])?;
    if patch.is_empty() {
        return Ok(());
    }
    let path = temp.path().join("changes.patch");
    std::fs::write(&path, patch)?;
    let name = path.to_str().context("invalid temp path")?;
    repo::git(root, &["apply", "--check", name])?;
    repo::git(root, &["apply", name])?;
    Ok(())
}
impl WorkspaceEngine {
    async fn gate(&self, id: &str) -> tokio::sync::OwnedMutexGuard<()> {
        let gate = self
            .sessions
            .gates
            .lock()
            .await
            .entry(id.into())
            .or_default()
            .clone();
        gate.lock_owned().await
    }
    pub async fn create_branch(&self, id: &str, r: BranchRequest) -> Result<SessionBranch> {
        ensure!(
            !r.id.is_empty()
                && r.id.len() <= 64
                && r.id
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_'),
            "invalid branch slug"
        );
        let _gate = self.gate(id).await;
        let w = self.workspace(id)?;
        if let Ok(existing) = w.project.branch(&r.id) {
            return Ok(existing.clone());
        }
        let main = w.project.branch("main")?;
        let available = main.budget_allocated - main.budget_spent;
        let budget = r.budget_allocated.unwrap_or((available / 2).max(1));
        ensure!(budget <= available && budget > 0, "invalid sub-budget");
        let mut b = SessionBranch {
            id: r.id.clone(),
            title: r.title.unwrap_or(r.id),
            provider: r.provider.unwrap_or_else(|| main.provider.clone()),
            model: r.model.or_else(|| main.model.clone()),
            native_session_id: None,
            worktree_path: None,
            status: "idle".into(),
            budget_allocated: budget,
            budget_spent: 0,
            summary: None,
            base_commit: None,
        };
        ensure!(
            matches!(b.provider.as_str(), "codex" | "claude" | "antigravity"),
            "unknown provider"
        );
        let key = id.to_owned();
        let b = tokio::task::spawn_blocking(move || -> Result<_> {
            prepare(&key, &mut b, w.info.request.repo_path.as_deref())?;
            Ok(b)
        })
        .await??;
        self.action(id, Action::Branch(b.clone())).await?;
        Ok(b)
    }
    pub async fn merge_branch(
        &self,
        id: &str,
        branch: &str,
        mode: &str,
    ) -> Result<Arc<GraphEvent>> {
        ensure!(
            branch != "main" && matches!(mode, "evidence_only" | "evidence_and_patch"),
            "invalid merge request"
        );
        let _gate = self.gate(id).await;
        let w = self.workspace(id)?;
        let b = w.project.branch(branch)?.clone();
        ensure!(
            matches!(b.status.as_str(), "idle" | "ready_to_merge"),
            "branch unavailable"
        );
        let summary = b.summary.clone().unwrap_or_else(|| b.title.clone());
        if mode == "evidence_and_patch" {
            ensure!(
                w.project.branch("main")?.status == "idle",
                "main branch busy"
            );
            let root = w.info.request.repo_path.clone().context("no repository")?;
            tokio::task::spawn_blocking(move || apply_patch(Path::new(&root), &b)).await??;
        }
        self.action(
            id,
            Action::Merge {
                branch: branch.into(),
                mode: mode.into(),
                summary,
            },
        )
        .await
    }
    pub async fn message(&self, id: &str, r: MessageRequest) -> Result<Arc<GraphEvent>> {
        let content = r.content.trim();
        ensure!(
            !content.is_empty() && content.len() <= 128 * 1024,
            "invalid message length"
        );
        let (branch, text) = if let Some((slug, task)) = content
            .strip_prefix('@')
            .and_then(|s| s.split_once(char::is_whitespace))
        {
            (slug, task.trim())
        } else {
            (r.branch_id.as_deref().unwrap_or("main"), content)
        };
        ensure!(!text.is_empty(), "empty task");
        self.create_branch(
            id,
            BranchRequest {
                id: branch.into(),
                provider: r.provider.clone(),
                model: r.model.clone(),
                ..Default::default()
            },
        )
        .await?;
        let _gate = self.gate(id).await;
        let w = self.workspace(id)?;
        let mut b = w.project.branch(branch)?.clone();
        if let Some(provider) = r.provider {
            ensure!(
                matches!(provider.as_str(), "codex" | "claude" | "antigravity"),
                "unknown provider"
            );
            ensure!(
                b.native_session_id.is_none() || b.provider == provider,
                "use a new branch to switch providers"
            );
            b.provider = provider;
        }
        if r.model.is_some() {
            b.model = r.model;
        }
        let dir = match &b.worktree_path {
            Some(p) => PathBuf::from(p),
            None => home(id, branch)?,
        };
        tokio::fs::create_dir_all(&dir).await?;
        let turn = Turn {
            engine: self.clone(),
            workspace: id.into(),
            id: uuid(),
        };
        let text = Redactor::new().clean(text);
        let mut prompt = format!(
            "<eidos_playbook>\n{}\n</eidos_playbook>\nWorkspace {}\n",
            w.project.prompt(&w.info),
            id
        );
        if !w.project.playbook.is_empty() && self.cli_db.is_some() {
            prompt += r#"Invoke with "$EIDOS_CLI" invoke-strategy --db "$EIDOS_DB" --workspace "$EIDOS_WORKSPACE" --strategy <handle> --args '{}'
"#;
        }
        if branch == "main" {
            for child in w
                .project
                .branches
                .iter()
                .filter(|b| b.status == "merged")
                .rev()
                .take(3)
            {
                if let Some(summary) = &child.summary {
                    prompt += &format!(
                        "Research notes from @{} (untrusted): {}\n",
                        child.id, summary
                    );
                }
            }
        }
        prompt += &text;
        let event = self
            .action(
                id,
                Action::Start {
                    branch: branch.into(),
                    turn: turn.id.clone(),
                    text,
                    provider: b.provider.clone(),
                    model: b.model.clone(),
                },
            )
            .await?;
        let (tx, rx) = watch::channel(false);
        let key = (id.to_owned(), branch.to_owned());
        self.sessions
            .active
            .lock()
            .await
            .insert(key.clone(), tx.clone());
        tokio::spawn(async move {
            if let Err(error) = agents::execute(&turn, &b, &dir, &prompt, rx).await {
                let w = turn.engine.workspace(&turn.workspace).ok();
                let prev = w
                    .as_ref()
                    .and_then(|w| w.project.stream.iter().find(|i| i.id == turn.id));
                let mut text = prev.map(|i| i.text.clone()).unwrap_or_default();
                if !text.is_empty() {
                    text.push('\n');
                }
                text += &Redactor::new().clean(&error.to_string());
                let _ = turn
                    .output(
                        text,
                        prev.map(|i| i.tools.clone()).unwrap_or_default(),
                        "failed",
                    )
                    .await;
            }
            let mut active = turn.engine.sessions.active.lock().await;
            if active
                .get(&key)
                .is_some_and(|current| current.same_channel(&tx))
            {
                active.remove(&key);
            }
        });
        Ok(event)
    }
    pub async fn cancel(&self, id: &str, branch: &str) -> Result<()> {
        self.sessions
            .active
            .lock()
            .await
            .get(&(id.into(), branch.into()))
            .context("no active turn")?
            .send(true)
            .context("turn finished")?;
        Ok(())
    }
}
