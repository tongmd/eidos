//! Real daemon, disposable Git repository, deterministic native protocol peers.
//! No use of developer credentials or existing native sessions.
#![cfg(unix)]
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs,
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    os::unix::fs::PermissionsExt,
    path::Path,
    process::{Child, Command},
    time::Duration,
};

const PEER: &str = r#"#!/usr/bin/env python3
import json,os,sys,time
def emit(**data):
    print(json.dumps(data),flush=True)
def check(prompt):
    assert '<eidos_playbook>' in prompt and '</eidos_playbook>' in prompt
    assert os.environ['HTTP_PROXY']==os.environ['all_proxy']=='http://127.0.0.1:7890'
if '--print' in sys.argv:
    session=sys.argv[sys.argv.index('--resume' if '--resume' in sys.argv else '--session-id')+1]
    check(sys.stdin.read())
    emit(type='stream_event',session_id=session,event={'type':'content_block_delta','delta':{'type':'text_delta','text':'Claude'}})
    emit(type='result',session_id=session,result='Claude',is_error=False)
else:
    acp=sys.argv[-1]=='acp'
    for line in sys.stdin:
        req=json.loads(line)
        m=req['method']
        if m=='initialized': continue
        result={}
        if m=='initialize' and acp: result={'protocolVersion':1,'agentCapabilities':{'loadSession':True}}
        elif m in ('thread/start','thread/resume'):
            result={'thread':{'id':req['params'].get('threadId','T1'),'ephemeral':False}}
        elif m=='turn/start':
            prompt=req['params']['input'][0]['text']
            check(prompt)
            emit(id=req['id'],result={'turn':{'id':'turn1'}})
            for delta in ['Hello ','split-','credential',' Bearer abc sk-123 token:abc']:
                emit(method='item/agentMessage/delta',params={'delta':delta})
            emit(method='item/started',params={'item':{'id':'t1','type':'commandExecution','command':'pwd'}})
            emit(method='item/commandExecution/outputDelta',params={'itemId':'t1','delta':'ok'})
            emit(method='item/completed',params={'item':{'id':'t1','type':'commandExecution'}})
            if prompt.endswith('wait'):
                assert json.loads(sys.stdin.readline())['method']=='turn/interrupt'
                open('interrupted','w').close()
                time.sleep(30)
            emit(method='turn/completed',params={'turn':{'id':'turn1','status':'completed'}})
            continue
        elif m in ('session/new','session/load'):result={'sessionId':'A1'}
        elif m=='session/prompt':
            check(req['params']['prompt'][0]['text'])
            emit(method='session/update',params={'sessionId':'A1','update':{'sessionUpdate':'agent_message_chunk','content':{'type':'text','text':'Antigravity'}}})
            result={'stopReason':'end_turn'}
        emit(id=req['id'],result=result)
"#;
struct Daemon(Child);
impl Drop for Daemon {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
fn http(port: u16, path: &str, body: Value) -> Result<Value> {
    let mut stream = TcpStream::connect(("127.0.0.1", port))?;
    stream.set_read_timeout(Some(Duration::from_secs(8)))?;
    let (method, data) = if body.is_null() {
        ("GET", String::new())
    } else {
        ("POST", body.to_string())
    };
    write!(
        stream,
        "{method} {path} HTTP/1.0\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{data}",
        data.len()
    )?;
    let mut bytes = String::new();
    stream.read_to_string(&mut bytes)?;
    ensure!(
        bytes.starts_with("HTTP/1.0 2") || bytes.starts_with("HTTP/1.1 2"),
        "{bytes}"
    );
    Ok(serde_json::from_str(
        bytes.split_once("\r\n\r\n").context("no response")?.1,
    )?)
}
#[track_caller]
fn wait_for(mut check: impl FnMut() -> bool) {
    for _ in 0..3000 {
        if check() {
            return;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    panic!("timeout waiting for native test");
}
fn git(dir: &Path, args: &[&str]) -> Result<()> {
    ensure!(
        Command::new("git")
            .args([
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.org",
                "-c",
                "commit.gpgsign=false",
                "-c",
                "core.hooksPath=/dev/null"
            ])
            .args(args)
            .current_dir(dir)
            .status()?
            .success(),
        "git setup"
    );
    Ok(())
}
#[test]
fn persistent_transports_cancel_worktrees_and_live_strategy() -> Result<()> {
    let dir = tempfile::tempdir_in("/tmp")?;
    let peer = dir.path().join("peer");
    fs::write(&peer, PEER)?;
    fs::set_permissions(&peer, fs::Permissions::from_mode(0o700))?;
    let repo = dir.path().join("repo");
    fs::create_dir(&repo)?;
    git(&repo, &["init", "-q"])?;
    git(&repo, &["commit", "-q", "--allow-empty", "-m", "base"])?;
    let port = TcpListener::bind(("127.0.0.1", 0))?.local_addr()?.port();
    let db = dir.path().join("one.redb");
    let bin = env!("CARGO_BIN_EXE_eidos");
    let mut cmd = Command::new(bin);
    for provider in ["CODEX", "CLAUDE", "ANTIGRAVITY"] {
        cmd.env(format!("EIDOS_{provider}_BIN"), &peer);
    }
    let _daemon = Daemon(
        cmd.env("HOME", dir.path())
            .env("TEST_API_KEY", "split-credential")
            .env("EIDOS_PROXY_URL", "http://127.0.0.1:7890")
            .args(["serve", "--port", &port.to_string(), "--seed-demo", "--db"])
            .arg(&db)
            .spawn()?,
    );
    wait_for(|| http(port, "/health", Value::Null).is_ok());
    let providers = http(port, "/api/agents/providers", Value::Null)?;
    assert!(
        providers
            .as_array()
            .unwrap()
            .iter()
            .all(|p| p["available"] == true)
    );
    let list = http(port, "/api/workspaces", Value::Null)?;
    assert_eq!(list.as_array().unwrap().len(), 5);
    let cube = list
        .as_array()
        .unwrap()
        .iter()
        .find(|i| i["preset"] == "cube-commutator")
        .unwrap()["id"]
        .as_str()
        .unwrap();
    http(
        port,
        &format!("/api/workspaces/{cube}/trials/run"),
        json!({"trial":"commutator_rurd"}),
    )?;
    let call = Command::new(bin)
        .env("HOME", dir.path())
        .args(["invoke-strategy", "--db"])
        .arg(&db)
        .args(["--workspace", cube, "--strategy", "cycle_three_corners"])
        .output()?;
    ensure!(
        call.status.success(),
        "{}",
        String::from_utf8_lossy(&call.stderr)
    );
    assert_eq!(
        serde_json::from_slice::<Value>(&call.stdout)?["result"]["trajectory"][0],
        17
    );
    assert!(!db.with_extension("workspaces.redb").exists());
    let created = http(
        port,
        "/api/workspaces",
        json!({"title":"native","goal":"research","domain":"test","budget":30,"repo_path":repo}),
    )?;
    let base = format!("/api/workspaces/{}", created["id"].as_str().unwrap());
    let api = |path: &str, data: Value| http(port, &format!("{base}{path}"), data);
    let view = || api("", Value::Null).unwrap();
    for (provider, branch, expected) in [
        ("codex", "main", "Hello"),
        ("claude", "worker", "Claude"),
        ("antigravity", "other", "Antigravity"),
    ] {
        eprintln!("testing {provider}");
        let mut session = Value::Null;
        for _ in 0..2 {
            let msg = if branch == "main" {
                "test".into()
            } else {
                format!("@{branch} test")
            };
            api("/messages", json!({"content":msg,"provider":provider}))?;
            wait_for(|| {
                view()["stream"].as_array().unwrap().last().unwrap()["status"] != "streaming"
            });
            let v = view();
            let item = v["stream"].as_array().unwrap().last().unwrap();
            assert_eq!(item["status"], "complete", "{item}");
            assert!(item["text"].as_str().unwrap().contains(expected));
            assert!(!v.to_string().contains("credential"));
            if provider == "codex" {
                assert_eq!(item["tools"][0]["output"], "ok");
                assert!(!v.to_string().contains("sk-123"));
            }
            let b = v["branches"]
                .as_array()
                .unwrap()
                .iter()
                .find(|x| x["id"] == branch)
                .unwrap();
            if session.is_null() {
                session = b["native_session_id"].clone();
                assert!(session.is_string());
            } else {
                assert_eq!(session, b["native_session_id"]);
            }
        }
    }
    let worktree = view()["branches"][1]["worktree_path"]
        .as_str()
        .unwrap()
        .to_string();
    fs::write(Path::new(&worktree).join("work.txt"), "result")?;
    api(
        "/branches/worker/merge",
        json!({"mode":"evidence_and_patch"}),
    )?;
    assert_eq!(fs::read_to_string(repo.join("work.txt"))?, "result");
    api("/branches/other/merge", json!({"mode":"evidence_only"}))?;
    api("/messages", json!({"content":"wait"}))?;
    wait_for(|| {
        view()["stream"].as_array().unwrap().last().unwrap()["tools"]
            .as_array()
            .is_some_and(|a| !a.is_empty())
    });
    api("/messages/cancel", json!({}))?;
    wait_for(|| view()["stream"].as_array().unwrap().last().unwrap()["status"] == "cancelled");
    assert!(repo.join("interrupted").exists());
    let bytes = fs::read(&db)?;
    for secret in ["split-credential", "sk-123", "Bearer abc", "token:abc"] {
        assert!(
            !bytes.windows(secret.len()).any(|s| s == secret.as_bytes()),
            "secret in database"
        );
    }
    Ok(())
}
