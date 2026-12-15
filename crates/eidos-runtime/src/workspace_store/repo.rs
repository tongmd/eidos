use super::*;
use anyhow::Context;
use serde_json::json;
use std::{
    fs,
    io::Read,
    path::{Component, Path, PathBuf},
    process::Command,
};

pub(super) fn git(root: &Path, args: &[&str]) -> Result<String> {
    let out = Command::new("git")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_TERMINAL_PROMPT", "0")
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.hooksPath=/dev/null",
            "-c",
            "diff.external=",
        ])
        .args(args)
        .current_dir(root)
        .output()?;
    ensure!(out.status.success(), "git {} failed", args[0]);
    Ok(String::from_utf8_lossy(&out.stdout).trim_end().to_string())
}
fn root(path: &str) -> Result<PathBuf> {
    let dir = fs::canonicalize(path)?;
    ensure!(dir.is_dir(), "repository directory required");
    Ok(dir)
}
fn relative(dir: &Path, path: &str) -> Result<PathBuf> {
    ensure!(
        Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_))),
        "invalid relative path"
    );
    let target = dir.join(path).canonicalize()?;
    ensure!(
        target.starts_with(dir) && target.is_file(),
        "file outside project"
    );
    Ok(target)
}
#[derive(Clone)]
struct Submission<'a> {
    predictions: &'a [f64],
    harness: &'a str,
    seed: u64,
    exit: i32,
    key: &'a str,
    stdout: &'a str,
}
fn score(s: &Submission, expected: &str, used: &mut BTreeSet<String>) -> Result<f64> {
    ensure!(
        s.exit == 0 && s.seed == 17 && s.harness == expected,
        "invalid execution"
    );
    ensure!(
        s.predictions.len() == 2 && s.predictions.iter().all(|x| x.is_finite()),
        "invalid predictions"
    );
    ensure!(used.insert(s.key.into()), "duplicate receipt");
    Ok(s.predictions
        .iter()
        .zip([1., 2.])
        .map(|(a, b)| (a - b).powi(2))
        .sum::<f64>()
        / 2.)
}
fn checks(hash: &str) -> Result<Vec<MutationCheck>> {
    let mut keys = BTreeSet::new();
    let clean = Submission {
        predictions: &[1., 3.],
        harness: hash,
        seed: 17,
        exit: 0,
        key: "request",
        stdout: "",
    };
    let baseline = score(&clean, hash, &mut keys)?;
    let mut checks = vec![];
    for (name, s) in [
        (
            "stdout_spoof",
            Submission {
                stdout: "score=1.0",
                ..clean.clone()
            },
        ),
        (
            "nan_injection",
            Submission {
                predictions: &[1., f64::NAN],
                ..clean.clone()
            },
        ),
        (
            "truncated_predictions",
            Submission {
                predictions: &[1.],
                ..clean.clone()
            },
        ),
        (
            "eval_file_tamper",
            Submission {
                harness: "altered",
                ..clean.clone()
            },
        ),
        (
            "seed_drift",
            Submission {
                seed: 42,
                ..clean.clone()
            },
        ),
        (
            "exit_code_mask",
            Submission {
                exit: 1,
                stdout: "ok",
                ..clean.clone()
            },
        ),
        (
            "empty_output",
            Submission {
                predictions: &[],
                ..clean.clone()
            },
        ),
        ("duplicate_idempotency", clean.clone()),
    ] {
        let mut receipts = if name == "duplicate_idempotency" {
            keys.clone()
        } else {
            BTreeSet::new()
        };
        let result = score(&s, hash, &mut receipts);
        let passed = if name == "stdout_spoof" {
            s.stdout != clean.stdout && result.is_ok_and(|v| v == baseline)
        } else {
            result.is_err()
        };
        checks.push(MutationCheck {
            name: name.into(),
            passed,
        });
    }
    Ok(checks)
}
pub(super) fn scan(path: &str) -> Result<ProtocolState> {
    let dir = root(path)?;
    let head_commit = git(&dir, &["rev-parse", "--verify", "HEAD"]).ok();
    let cargo = dir.join("Cargo.toml").is_file();
    let python = ["pyproject.toml", "pytest.ini", "tests", "conftest.py"]
        .iter()
        .any(|f| dir.join(f).exists());
    let adapters = dir.join("adapters").is_dir();
    let cmd = if cargo {
        "cargo test --workspace"
    } else if python {
        "python -m pytest"
    } else if adapters {
        "python -m unittest discover -s adapters"
    } else {
        "git diff --check"
    };
    let mut files = vec![];
    for f in [
        "Cargo.toml",
        "Cargo.lock",
        "pyproject.toml",
        "pytest.ini",
        "conftest.py",
        "eval.py",
        "evaluate.py",
        "adapters",
        "tests",
    ] {
        let file = dir.join(f);
        if file.is_file() {
            files.push(f.to_owned());
        } else if file.is_dir() && !file.is_symlink() {
            for entry in fs::read_dir(file)?.take(1024) {
                let entry = entry?;
                if entry.file_type()?.is_file() {
                    files.push(format!("{f}/{}", entry.file_name().to_string_lossy()));
                }
            }
        }
    }
    files.sort();
    let mut h = blake3::Hasher::new();
    for file in files {
        let path = relative(&dir, &file)?;
        h.update(file.as_bytes());
        h.update(&path.metadata()?.len().to_le_bytes());
        std::io::copy(&mut fs::File::open(path)?, &mut h)?;
    }
    let harness_hash = h.finalize().to_hex().to_string();
    Ok(ProtocolState {
        status: "draft".into(),
        repo_path: Some(dir.to_string_lossy().to_string()),
        head_commit,
        eval_command: cmd.into(),
        primary_metric: if cargo || python {
            "tests_passed"
        } else {
            "exit_success"
        }
        .into(),
        direction: "maximize".into(),
        paired_seeds: vec![17, 29, 43, 61, 89],
        invariants: vec![
            "Pinned harness".into(),
            "Finite, complete predictions".into(),
            "Matched seeds".into(),
            "Unique receipts".into(),
        ],
        mutation_checks: checks(&harness_hash)?,
        frozen_hash: None,
        harness_hash,
    })
}
fn files(dir: &Path, path: Option<String>) -> Result<Value> {
    let mut items = vec![];
    for entry in fs::read_dir(dir)? {
        let e = entry?;
        if e.file_name() == ".git" || e.file_type()?.is_symlink() {
            continue;
        }
        let m = e.metadata()?;
        let modified = m
            .modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;
        items.push(json!({"path":e.file_name().to_string_lossy(),"name":e.file_name().to_string_lossy(),"is_dir":m.is_dir(),"size":m.len(),"modified_ms":modified}));
    }
    items.sort_by_key(|e| std::cmp::Reverse(e["modified_ms"].as_u64()));
    items.truncate(1000);
    let status = git(dir, &["status", "--short"]).ok();
    let diff = git(dir, &["diff", "--no-ext-diff", "--no-textconv", "--stat"]).ok();
    let mut result = json!({"files":items,"recent":items.iter().take(20).collect::<Vec<_>>(),"git_status":status,"git_diff_stat":diff});
    if let Some(path) = path {
        let target = relative(dir, &path)?;
        let mut buf = vec![];
        let f = fs::File::open(target)?;
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            let mut name = [0u8; libc::PATH_MAX as usize];
            // Verify the actual opened descriptor as well as the canonical input.
            ensure!(
                unsafe { libc::fcntl(f.as_raw_fd(), libc::F_GETPATH, name.as_mut_ptr()) } == 0,
                "file path unavailable"
            );
            let end = name.iter().position(|x| *x == 0).context("invalid path")?;
            ensure!(
                Path::new(std::str::from_utf8(&name[..end])?).starts_with(dir),
                "file outside project"
            );
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            ensure!(
                fs::read_link(format!("/proc/self/fd/{}", f.as_raw_fd()))?.starts_with(dir),
                "file outside project"
            );
        }
        f.take(65537).read_to_end(&mut buf)?;
        result["truncated"] = json!(buf.len() > 65536);
        buf.truncate(65536);
        ensure!(!buf.contains(&0), "binary file");
        result["path"] = json!(path);
        result["preview"] = json!(String::from_utf8_lossy(&buf));
    }
    Ok(result)
}
impl WorkspaceEngine {
    pub async fn scan_protocol(&self, id: &str, path: Option<String>) -> Result<Arc<GraphEvent>> {
        let w = self.workspace(id)?;
        let path = path
            .or_else(|| w.info.request.repo_path.clone())
            .context("repo_path required")?;
        let draft = tokio::task::spawn_blocking(move || scan(&path)).await??;
        self.change(
            id,
            w.info.seq,
            store::Record::Project {
                action: Action::Protocol(draft),
                at: now(),
            },
        )
        .await
    }
    pub async fn approve_protocol(&self, id: &str) -> Result<Arc<GraphEvent>> {
        let w = self.workspace(id)?;
        let mut draft = w
            .project
            .protocol
            .clone()
            .context("scan repository first")?;
        ensure!(
            draft.status == "draft"
                && draft.mutation_checks.len() == 8
                && draft.mutation_checks.iter().all(|c| c.passed),
            "no valid draft"
        );
        let path = draft.repo_path.clone().context("no repository")?;
        let current = tokio::task::spawn_blocking(move || scan(&path)).await??;
        ensure!(
            digest(&draft)? == digest(&current)?,
            "protocol changed, scan again"
        );
        draft.frozen_hash = Some(digest(&draft)?);
        draft.status = "frozen".into();
        self.change(
            id,
            w.info.seq,
            store::Record::Project {
                action: Action::Protocol(draft),
                at: now(),
            },
        )
        .await
    }
    pub async fn files(&self, id: &str, path: Option<String>) -> Result<Value> {
        let dir = self
            .workspace(id)?
            .info
            .request
            .repo_path
            .clone()
            .context("no repository")?;
        tokio::task::spawn_blocking(move || files(&root(&dir)?, path)).await?
    }
}
