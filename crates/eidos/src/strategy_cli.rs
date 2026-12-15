//! A live daemon owns the redb lock. Route CLI calls to its writer while it is running.
use anyhow::{Context, Result, ensure};
use eidos_runtime::{oracle::read_line_bounded, workspace_store::WorkspaceEngine};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    os::unix::fs::{FileTypeExt, PermissionsExt},
    path::{Path, PathBuf},
    time::Duration,
};
use tokio::{
    io::{AsyncWriteExt, BufReader},
    net::{UnixListener, UnixStream},
};

#[derive(Serialize, Deserialize)]
struct Request {
    workspace: String,
    strategy: String,
    args: Value,
}
fn socket(db: &Path) -> Result<PathBuf> {
    let dir = PathBuf::from(std::env::var_os("HOME").context("missing home")?).join(".eidos/run");
    std::fs::create_dir_all(&dir)?;
    ensure!(
        dir.symlink_metadata()?.is_dir(),
        "invalid runtime directory"
    );
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))?;
    let key = eidos_runtime::kernel::hash("strategy-socket", &db.canonicalize()?)?.to_string();
    Ok(dir.join(format!("{}.sock", &key[..32])))
}
async fn send(stream: &mut UnixStream, v: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec(v)?;
    bytes.push(b'\n');
    stream.write_all(&bytes).await?;
    Ok(())
}
async fn receive(stream: &mut UnixStream) -> Result<Vec<u8>> {
    tokio::time::timeout(
        Duration::from_secs(10),
        read_line_bounded(&mut BufReader::new(stream), 1024 * 1024),
    )
    .await??
    .context("incomplete strategy request")
}
async fn handle(mut stream: UnixStream, e: WorkspaceEngine) -> Result<()> {
    let r: Request = serde_json::from_slice(&receive(&mut stream).await?)?;
    let reply = match e
        .invoke_strategy(&r.workspace, &r.strategy, r.args, None)
        .await
    {
        Ok(event) => json!({"event":event}),
        Err(err) => json!({"error":err.to_string()}),
    };
    send(&mut stream, &reply).await
}
pub fn listen(db: &Path, e: WorkspaceEngine) -> Result<()> {
    let path = socket(db)?;
    // Called only after acquiring the exclusive database lock.
    if path
        .symlink_metadata()
        .is_ok_and(|m| m.file_type().is_socket())
    {
        std::fs::remove_file(&path)?;
    }
    let listener = UnixListener::bind(path)?;
    tokio::spawn(async move {
        let limit = std::sync::Arc::new(tokio::sync::Semaphore::new(32));
        while let Ok((stream, _)) = listener.accept().await {
            let Ok(permit) = limit.clone().try_acquire_owned() else {
                continue;
            };
            let e = e.clone();
            tokio::spawn(async move {
                let _permit = permit;
                let _ = handle(stream, e).await;
            });
        }
    });
    Ok(())
}
pub async fn invoke(
    db: PathBuf,
    workspace: String,
    strategy: String,
    args: Value,
) -> Result<Value> {
    if let Ok(mut stream) = UnixStream::connect(socket(&db)?).await {
        send(
            &mut stream,
            &Request {
                workspace,
                strategy,
                args,
            },
        )
        .await?;
        let reply: Value = serde_json::from_slice(&receive(&mut stream).await?)?;
        ensure!(reply["error"].is_null(), "{}", reply["error"]);
        return Ok(reply["event"].clone());
    }
    let engine = WorkspaceEngine::open(db)?;
    Ok(json!(
        engine
            .invoke_strategy(&workspace, &strategy, args, None)
            .await?
    ))
}
