use crate::{
    core::{graph::AbstractionGraph, ir::*},
    ledger::ArtifactStore,
};
use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use std::{path::PathBuf, process::Stdio, time::Duration};
use tokio::{
    io::{AsyncRead, AsyncReadExt, AsyncWriteExt},
    process::Command,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Measurement {
    pub outcome: Value,
    pub noise_model: NoiseModel,
}
#[derive(Debug)]
pub struct OracleResult {
    pub measurement: Result<Measurement>,
    pub artifacts: Vec<ContentHash>,
}
impl OracleResult {
    pub fn error(message: impl Into<String>) -> Self {
        Self {
            measurement: Err(anyhow::anyhow!(message.into())),
            artifacts: vec![],
        }
    }
}
#[async_trait]
pub trait Oracle: Send + Sync {
    async fn execute(&self, question: &Question) -> OracleResult;
}
#[async_trait]
pub trait Proposer: Send + Sync {
    async fn propose(
        &self,
        graph: &AbstractionGraph,
        observations: &[Observation],
    ) -> Result<Vec<String>>;
}

#[derive(Clone)]
pub struct CommandRunnerOracle {
    pub program: PathBuf,
    pub args: Vec<String>,
    pub cwd: PathBuf,
    pub timeout: Duration,
    pub artifacts: ArtifactStore,
}
struct Captured {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    error: Option<String>,
}
const OUTPUT_LIMIT: usize = 2 * 1024 * 1024;
async fn capture(mut pipe: impl AsyncRead + Unpin, bytes: &mut Vec<u8>) -> Result<()> {
    (&mut pipe)
        .take(OUTPUT_LIMIT as u64 + 1)
        .read_to_end(bytes)
        .await?;
    ensure!(bytes.len() <= OUTPUT_LIMIT, "oracle output limit exceeded");
    Ok(())
}
impl CommandRunnerOracle {
    async fn capture(&self, request: Vec<u8>) -> Result<Captured> {
        let mut child = Command::new(&self.program)
            .args(&self.args)
            .current_dir(self.cwd.canonicalize()?)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .with_context(|| format!("could not start {}", self.program.display()))?;
        let mut stdin = child.stdin.take().context("missing stdin")?;
        let stdout = child.stdout.take().context("missing stdout")?;
        let stderr = child.stderr.take().context("missing stderr")?;
        let mut captured = Captured {
            stdout: vec![],
            stderr: vec![],
            error: None,
        };
        let result = tokio::time::timeout(self.timeout, async {
            let (status, _, _, _) = tokio::try_join!(
                async { Ok::<_, anyhow::Error>(child.wait().await?) },
                async move {
                    stdin.write_all(&request).await?;
                    drop(stdin);
                    Ok::<_, anyhow::Error>(())
                },
                capture(stdout, &mut captured.stdout),
                capture(stderr, &mut captured.stderr),
            )?;
            ensure!(status.success(), "oracle exited with {status}");
            Ok(())
        })
        .await;
        match result {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                captured.error = Some(format!("{error:#}"));
                let _ = child.kill().await;
            }
            Err(_) => {
                captured.error = Some(format!(
                    "oracle timed out after {} ms",
                    self.timeout.as_millis()
                ));
                let _ = child.kill().await;
            }
        }
        Ok(captured)
    }
    async fn request(&self, request: Vec<u8>, versioned_id: Option<QuestionId>) -> OracleResult {
        let captured = match self.capture(request.clone()).await {
            Ok(value) => value,
            Err(error) => return OracleResult::error(format!("{error:#}")),
        };
        let store = self.artifacts.clone();
        let stdout = captured.stdout;
        let stderr = captured.stderr;
        let saved = tokio::task::spawn_blocking(move || {
            let hashes = vec![
                store.put(&stdout)?,
                store.put(&stderr)?,
                store.put(&request)?,
            ];
            Ok::<_, anyhow::Error>((hashes, stdout))
        })
        .await;
        let (artifacts, stdout) = match saved {
            Ok(Ok(value)) => value,
            Ok(Err(error)) => return OracleResult::error(format!("artifact capture: {error:#}")),
            Err(error) => return OracleResult::error(error.to_string()),
        };
        let measurement = if let Some(error) = captured.error {
            Err(anyhow::anyhow!("{error}"))
        } else if let Some(id) = versioned_id {
            parse_envelope(&stdout, id)
        } else {
            serde_json::from_slice(&stdout).context("invalid oracle JSON measurement")
        };
        OracleResult {
            measurement,
            artifacts,
        }
    }
}
#[async_trait]
impl Oracle for CommandRunnerOracle {
    async fn execute(&self, question: &Question) -> OracleResult {
        let Ok(mut request) = serde_json::to_vec(&question.action) else {
            return OracleResult::error("unable to serialize intervention");
        };
        request.push(b'\n');
        self.request(request, None).await
    }
}

#[derive(Clone)]
pub struct JsonlSubprocessOracle(pub CommandRunnerOracle);
#[derive(Deserialize)]
struct Response {
    version: u32,
    id: QuestionId,
    measurement: Option<Measurement>,
    error: Option<String>,
}
fn parse_envelope(bytes: &[u8], id: QuestionId) -> Result<Measurement> {
    let response: Response =
        serde_json::from_slice(bytes).context("invalid JSONL oracle response")?;
    ensure!(
        response.version == 1 && response.id == id,
        "oracle JSONL version or request id mismatch"
    );
    match (response.measurement, response.error) {
        (Some(m), None) => Ok(m),
        (None, Some(e)) => anyhow::bail!("{e}"),
        _ => anyhow::bail!("oracle must return exactly one measurement or error"),
    }
}
#[async_trait]
impl Oracle for JsonlSubprocessOracle {
    async fn execute(&self, question: &Question) -> OracleResult {
        let mut request =
            serde_json::json!({ "version":1,"id":question.id,"action":question.action })
                .to_string()
                .into_bytes();
        request.push(b'\n');
        self.0.request(request, Some(question.id)).await
    }
}

pub async fn read_line_bounded(
    reader: &mut (impl tokio::io::AsyncBufRead + Unpin),
    limit: usize,
) -> Result<Option<Vec<u8>>> {
    use tokio::io::AsyncBufReadExt;
    let mut bytes = Vec::new();
    loop {
        let pending = reader.fill_buf().await?;
        if pending.is_empty() {
            return Ok((!bytes.is_empty()).then_some(bytes));
        }
        let newline = pending.iter().position(|&b| b == b'\n');
        let consume = newline.map_or(pending.len(), |i| i + 1);
        ensure!(
            bytes.len() + consume <= limit,
            "JSONL message exceeds limit"
        );
        bytes.extend_from_slice(&pending[..consume]);
        reader.consume(consume);
        if newline.is_some() {
            return Ok(Some(bytes));
        }
    }
}

pub struct EpisodeWorker {
    _child: tokio::process::Child,
    stdin: tokio::process::ChildStdin,
    stdout: tokio::io::BufReader<tokio::process::ChildStdout>,
    timeout: Duration,
}
impl EpisodeWorker {
    pub fn spawn(program: &std::path::Path, args: &[String], timeout: Duration) -> Result<Self> {
        let mut child = Command::new(program)
            .args(args)
            .kill_on_drop(true)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("start episode worker {}", program.display()))?;
        Ok(Self {
            stdin: child.stdin.take().context("worker stdin unavailable")?,
            stdout: tokio::io::BufReader::new(
                child.stdout.take().context("worker stdout unavailable")?,
            ),
            _child: child,
            timeout,
        })
    }

    pub async fn step(&mut self, id: ContentHash, action: &Inputs) -> Result<Measurement> {
        let mut bytes =
            serde_json::to_vec(&serde_json::json!({"version": 1, "id": id, "action": action}))?;
        bytes.push(b'\n');
        tokio::time::timeout(self.timeout, async {
            self.stdin.write_all(&bytes).await?;
            let line = read_line_bounded(&mut self.stdout, 65536)
                .await?
                .context("worker closed stdout")?;
            parse_envelope(&line, id)
        })
        .await
        .context("oracle worker timed out")?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::ir::input;
    #[tokio::test]
    async fn real_subprocess_captures_result_and_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let mut oracle = CommandRunnerOracle { program:"python3".into(),args:vec!["-c".into(),"import json,sys; print(json.dumps(dict(outcome=json.load(sys.stdin)['x']*2, noise_model='Exact')))".into()],cwd:dir.path().into(),
            timeout:Duration::from_secs(4),artifacts:ArtifactStore::new(dir.path().join("artifacts")).unwrap() };
        let q = Question::new(vec![], input(2.), 0., 1., "test").unwrap();
        let success = oracle.execute(&q).await;
        assert_eq!(success.measurement.unwrap().outcome.number(), Some(4.));
        assert_eq!(success.artifacts.len(), 3);
        assert!(
            oracle
                .artifacts
                .get(success.artifacts[0])
                .unwrap()
                .starts_with(b"{")
        );
        for _ in 0..2 {
            assert!(oracle.execute(&q).await.measurement.is_ok());
        }
        let mut bridge = JsonlSubprocessOracle(oracle.clone());
        bridge.0.args[1] = "import json,sys; q=json.loads(sys.stdin.readline()); print(json.dumps(dict(version=q['version'], id=q['id'], measurement=dict(outcome=q['action']['x'], noise_model='Exact'))))".into();
        assert_eq!(
            bridge
                .execute(&q)
                .await
                .measurement
                .unwrap()
                .outcome
                .number(),
            Some(2.0)
        );
        bridge.0.args[1] = bridge.0.args[1].replace("version=q['version']", "version=2");
        assert!(
            bridge
                .execute(&q)
                .await
                .measurement
                .unwrap_err()
                .to_string()
                .contains("version")
        );
        oracle.args[1] = "import time; time.sleep(10)".into();
        oracle.timeout = Duration::from_millis(40);
        assert!(
            oracle
                .execute(&q)
                .await
                .measurement
                .unwrap_err()
                .to_string()
                .contains("timed out")
        );
    }
}
