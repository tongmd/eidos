//! Native CLI transports. Only sanitized projections cross the journal boundary.
use crate::workspace_store::sessions::Turn;
use crate::{
    oracle::read_line_bounded,
    workspace_store::{SessionBranch, ToolTrace},
};
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::{
    env,
    path::{Path, PathBuf},
    process::Stdio,
    time::Duration,
};
use tokio::{
    io::{AsyncWriteExt, BufReader},
    process::{ChildStdin, ChildStdout, Command},
    sync::watch,
};

fn binary(provider: &str) -> Option<PathBuf> {
    let name = match provider {
        "codex" => "codex",
        "claude" => "claude",
        "antigravity" => "agy",
        _ => return None,
    };
    let configured = env::var_os(format!("EIDOS_{}_BIN", provider.to_uppercase()))
        .unwrap_or_else(|| name.into());
    let paths = env::var_os("PATH").unwrap_or_default();
    env::split_paths(&paths)
        .map(|d| d.join(&configured))
        .find(|p| {
            use std::os::unix::fs::PermissionsExt;
            p.metadata()
                .is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
        })
        .and_then(|p| std::path::absolute(p).ok())
}
pub fn providers() -> Value {
    json!(["codex", "claude", "antigravity"].map(|p| {
        let path = binary(p);
        json!({"provider":p,"id":p,"name":p,"available":path.is_some(),"path":path})
    }))
}
async fn environment(cmd: &mut Command) {
    let proxy = ["EIDOS_PROXY_URL", "HTTP_PROXY", "HTTPS_PROXY"]
        .iter()
        .find_map(|k| env::var(k).ok().filter(|s| !s.trim().is_empty()));
    let proxy = if proxy.is_none()
        && matches!(
            tokio::time::timeout(
                Duration::from_millis(100),
                tokio::net::TcpStream::connect("127.0.0.1:7890")
            )
            .await,
            Ok(Ok(_))
        ) {
        Some("http://127.0.0.1:7890".into())
    } else {
        proxy
    };
    if let Some(url) = proxy {
        for key in [
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "http_proxy",
            "https_proxy",
            "all_proxy",
        ] {
            cmd.env(key, &url);
        }
    }
    for key in ["NO_PROXY", "no_proxy"] {
        cmd.env(key,"localhost,127.0.0.1,::1,*.local,fudan.edu.cn,.fudan.edu.cn,cfff.fudan.edu.cn,campus-talent.alibaba.com");
    }
}
pub(crate) struct Redactor(Vec<String>);
impl Redactor {
    pub fn new() -> Self {
        let mut secrets = env::vars_os()
            .filter_map(|(k, v)| {
                let k = k.to_string_lossy().to_uppercase();
                if ["TOKEN", "SECRET", "PASSWORD", "API_KEY", "AUTHORIZATION"]
                    .iter()
                    .any(|s| k.contains(s))
                {
                    v.into_string().ok().filter(|x| !x.is_empty())
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        secrets.sort_by_key(|s| std::cmp::Reverse(s.len()));
        Self(secrets)
    }
    pub fn clean(&self, text: &str) -> String {
        self.scrub(text, true)
    }
    fn scrub(&self, text: &str, finished: bool) -> String {
        let mut s = text.to_owned();
        for secret in &self.0 {
            if !finished && !s.ends_with(secret) {
                // Hold partial matches across arbitrary native JSON frame boundaries.
                for (i, _) in secret.char_indices().rev().filter(|(i, _)| *i > 0) {
                    if s.ends_with(&secret[..i]) {
                        s.truncate(s.len() - i);
                        break;
                    }
                }
            }
            s = s.replace(secret, "[redacted]");
        }
        let lower = s.to_ascii_lowercase();
        let mut out = String::new();
        let mut i = 0;
        while i < s.len() {
            let tail = &lower[i..];
            if let Some(prefix) = ["bearer ", "token:", "token=", "sk-"]
                .iter()
                .find(|p| tail.starts_with(**p))
            {
                let begin = i + prefix.len();
                let rest = s[begin..].trim_start();
                let end = rest
                    .find(|ch: char| {
                        ch.is_whitespace() || matches!(ch, '"' | '\'' | ',' | '}' | ']' | ';')
                    })
                    .unwrap_or(rest.len());
                i = s.len() - rest.len() + end;
                out.push_str("[redacted]");
            } else {
                let c = s[i..].chars().next().unwrap();
                out.push(c);
                i += c.len_utf8();
            }
        }
        out
    }
}

struct ProcessGroup(i32);
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        // setsid below makes this child the leader of a fresh process group.
        if self.0 > 0 {
            unsafe {
                libc::killpg(self.0, libc::SIGKILL);
            }
        }
    }
}
struct Run<'a> {
    turn: &'a Turn,
    branch: &'a SessionBranch,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    request: u64,
    session: String,
    turn_id: String,
    text: String,
    tools: Vec<ToolTrace>,
    redact: Redactor,
    streaming: bool,
    complete: bool,
    dirty: bool,
}
fn strval(v: &Value) -> &str {
    v.as_str().unwrap_or_default()
}
impl Run<'_> {
    async fn send(&mut self, msg: Value) -> Result<()> {
        let mut data = serde_json::to_vec(&msg)?;
        data.push(b'\n');
        let input = self.input.as_mut().context("closed input")?;
        input.write_all(&data).await?;
        input.flush().await?;
        Ok(())
    }
    async fn next(&mut self) -> Result<Value> {
        let bytes = read_line_bounded(&mut self.output, 4 * 1024 * 1024)
            .await?
            .context("native agent closed the stream before completion")?;
        Ok(serde_json::from_slice(&bytes)?)
    }
    async fn bind(&mut self, id: &str) -> Result<()> {
        ensure!(
            !id.is_empty()
                && id.len() <= 200
                && self
                    .branch
                    .native_session_id
                    .as_deref()
                    .is_none_or(|old| old == id),
            "native session mismatch"
        );
        ensure!(self.redact.clean(id) == id, "invalid session identifier");
        self.turn.bind(id).await?;
        self.session = id.into();
        Ok(())
    }
    fn append(&mut self, s: &str) {
        if !s.is_empty() {
            self.text.push_str(s);
            self.dirty = true;
        }
    }
    fn tool(&mut self, id: &str, name: &str, status: &str, output: &str) {
        if self.tools.len() >= 128 && !self.tools.iter().any(|t| t.id == id) {
            return;
        }
        let i = self
            .tools
            .iter()
            .position(|t| t.id == id)
            .unwrap_or_else(|| {
                self.tools.push(ToolTrace {
                    id: id.chars().take(200).collect(),
                    ..Default::default()
                });
                self.tools.len() - 1
            });
        let t = &mut self.tools[i];
        if !name.is_empty() {
            t.name = name.chars().take(200).collect();
        }
        t.status = status.into();
        t.output.push_str(output);
        if t.output.len() > 8192 {
            t.output.truncate(t.output.floor_char_boundary(8192));
        }
        self.dirty = true;
    }
    async fn publish(&mut self, status: &str) -> Result<()> {
        let end = status != "streaming";
        let mut tools = self.tools.clone();
        for t in &mut tools {
            t.id = self.redact.clean(&t.id);
            t.name = self.redact.clean(&t.name);
            t.status = self.redact.clean(&t.status);
            t.output = self.redact.scrub(&t.output, end);
        }
        ensure!(self.text.len() <= 2 * 1024 * 1024, "agent output limit");
        self.turn
            .output(self.redact.scrub(&self.text, end), tools, status)
            .await?;
        self.dirty = false;
        Ok(())
    }
    async fn rpc(&mut self, method: &str, params: Value) -> Result<Value> {
        self.request += 1;
        let mut msg = json!({"id":self.request,"method":method,"params":params});
        if self.branch.provider == "antigravity" {
            msg["jsonrpc"] = json!("2.0");
        }
        self.send(msg).await?;
        loop {
            let v = self.next().await?;
            if v.get("method").is_some() {
                ensure!(v.get("id").is_none(), "interactive request unsupported");
                if self.streaming {
                    self.notification(&v).await?;
                }
            } else if v["id"] == self.request {
                ensure!(
                    v.get("error").is_none() && v["result"].is_object(),
                    "native agent rejected {method}"
                );
                return Ok(v["result"].clone());
            }
        }
    }
    async fn notification(&mut self, v: &Value) -> Result<()> {
        let p = &v["params"];
        let method = strval(&v["method"]);
        ensure!(
            v.get("id").is_none() || v.get("method").is_none(),
            "interactive request unsupported"
        );
        if p["threadId"].as_str().is_some_and(|id| id != self.session) {
            return Ok(());
        }
        let tid = p["turnId"].as_str().or_else(|| p["turn"]["id"].as_str());
        if !self.turn_id.is_empty() && tid.is_some_and(|t| t != self.turn_id) {
            return Ok(());
        }
        match method {
            "turn/started" => self.turn_id = strval(&p["turn"]["id"]).into(),
            "item/agentMessage/delta" => self.append(strval(&p["delta"])),
            "item/commandExecution/outputDelta" | "item/fileChange/outputDelta" => self.tool(
                strval(&p["itemId"]),
                method.split('/').nth(1).unwrap(),
                "running",
                strval(&p["delta"]),
            ),
            "item/started" | "item/completed" => {
                let item = &p["item"];
                let name = strval(&item["type"]);
                if name == "agentMessage" {
                    let text = strval(&item["text"]);
                    if method == "item/completed" && !self.text.ends_with(text) {
                        self.append(text);
                    }
                } else if !matches!(name, "userMessage" | "reasoning" | "plan") {
                    let output = if method == "item/started"
                        || self
                            .tools
                            .iter()
                            .any(|t| t.id == strval(&item["id"]) && !t.output.is_empty())
                    {
                        ""
                    } else {
                        strval(&item["aggregatedOutput"])
                    };
                    self.tool(
                        strval(&item["id"]),
                        name,
                        if method == "item/started" {
                            "running"
                        } else {
                            "completed"
                        },
                        output,
                    );
                }
            }
            "turn/completed" => {
                ensure!(
                    p["turn"]["status"] == "completed",
                    "Codex turn did not complete"
                );
                if self.text.is_empty()
                    && let Some(items) = p["turn"]["items"].as_array()
                {
                    for item in items {
                        if item["type"] == "agentMessage" {
                            self.append(strval(&item["text"]));
                        }
                    }
                }
                self.complete = true;
            }
            "error" if p["willRetry"] != true => bail!("Codex reported a terminal error"),
            "session/update" => {
                ensure!(
                    p["sessionId"] == self.session,
                    "Antigravity session mismatch"
                );
                let u = &p["update"];
                match strval(&u["sessionUpdate"]) {
                    "agent_message_chunk" => self.append(strval(&u["content"]["text"])),
                    "tool_call" | "tool_call_update" => self.tool(
                        strval(&u["toolCallId"]),
                        strval(&u["title"]),
                        u["status"].as_str().unwrap_or("running"),
                        &u.get("content")
                            .or_else(|| u.get("rawInput"))
                            .unwrap_or(&Value::Null)
                            .to_string(),
                    ),
                    _ => {}
                }
            }
            _ => {}
        }
        if self.dirty {
            self.publish("streaming").await?;
        }
        Ok(())
    }
    async fn codex(&mut self, cwd: &Path, prompt: &str) -> Result<()> {
        self.rpc(
            "initialize",
            json!({"clientInfo":{"name":"eidos","version":env!("CARGO_PKG_VERSION")}}),
        )
        .await?;
        self.send(json!({"method":"initialized","params":{}}))
            .await?;
        let mut params = json!({"cwd":cwd,"approvalPolicy":"never","sandbox":"danger-full-access"});
        if let Some(m) = &self.branch.model {
            params["model"] = json!(m)
        }
        let method = if let Some(id) = &self.branch.native_session_id {
            params["threadId"] = json!(id);
            params["excludeTurns"] = json!(true);
            "thread/resume"
        } else {
            params["ephemeral"] = json!(false);
            "thread/start"
        };
        let v = self.rpc(method, params).await?;
        let thread = &v["thread"];
        ensure!(
            thread["ephemeral"] != true && thread["status"]["type"] != "active",
            "thread unavailable"
        );
        self.bind(strval(&thread["id"])).await?;
        self.streaming = true;
        let mut params = json!({"threadId":self.session,"cwd":cwd,"approvalPolicy":"never","sandboxPolicy":{"type":"dangerFullAccess"},"input":[{"type":"text","text":prompt}]});
        if let Some(m) = &self.branch.model {
            params["model"] = json!(m)
        }
        let start = self.rpc("turn/start", params).await?;
        let tid = start["turn"]["id"].as_str().context("missing turn id")?;
        ensure!(
            self.turn_id.is_empty() || self.turn_id == tid,
            "inconsistent turn id"
        );
        self.turn_id = tid.into();
        while !self.complete {
            let msg = self.next().await?;
            self.notification(&msg).await?;
        }
        Ok(())
    }
    async fn acp(&mut self, cwd: &Path, prompt: &str) -> Result<()> {
        let info=self.rpc("initialize",json!({"protocolVersion":1,"clientCapabilities":{},"clientInfo":{"name":"eidos","version":env!("CARGO_PKG_VERSION")}})).await?;
        ensure!(info["protocolVersion"] == 1, "unsupported ACP version");
        let mut params = json!({"cwd":cwd,"mcpServers":[]});
        if let Some(id) = &self.branch.native_session_id {
            ensure!(
                info["agentCapabilities"]["loadSession"] == true,
                "session resume unavailable"
            );
            params["sessionId"] = json!(id);
            let v = self.rpc("session/load", params).await?;
            self.bind(v["sessionId"].as_str().unwrap_or(id)).await?;
        } else {
            let v = self.rpc("session/new", params).await?;
            self.bind(strval(&v["sessionId"])).await?;
        }
        if let Some(model) = &self.branch.model {
            self.rpc(
                "session/set_model",
                json!({"sessionId":self.session,"modelId":model}),
            )
            .await?;
        }
        self.streaming = true;
        let v = self
            .rpc(
                "session/prompt",
                json!({"sessionId":self.session,"prompt":[{"type":"text","text":prompt}]}),
            )
            .await?;
        ensure!(v["stopReason"] == "end_turn", "Antigravity stopped early");
        Ok(())
    }
    async fn claude(&mut self, prompt: &str) -> Result<()> {
        let mut input = self.input.take().context("closed input")?;
        input.write_all(prompt.as_bytes()).await?;
        drop(input);
        let mut tool = String::new();
        loop {
            let v = self.next().await?;
            ensure!(
                v["session_id"].as_str().is_none_or(|id| id == self.session),
                "Claude session mismatch"
            );
            match strval(&v["type"]) {
                "stream_event" => {
                    let e = &v["event"];
                    let b = &e["content_block"];
                    if b["type"] == "tool_use" {
                        tool = strval(&b["id"]).into();
                        self.tool(&tool, strval(&b["name"]), "running", "");
                    }
                    if e["type"] == "content_block_delta" {
                        self.append(strval(&e["delta"]["text"]));
                        if let Some(part) = e["delta"]["partial_json"].as_str() {
                            self.tool(&tool, "", "running", part);
                        }
                    }
                }
                "assistant" | "user" => {
                    if let Some(blocks) = v["message"]["content"].as_array() {
                        for b in blocks {
                            match strval(&b["type"]) {
                                "text"
                                    if v["type"] == "assistant"
                                        && !self.text.ends_with(strval(&b["text"])) =>
                                {
                                    self.append(strval(&b["text"]))
                                }
                                "tool_use" => self.tool(
                                    strval(&b["id"]),
                                    strval(&b["name"]),
                                    "running",
                                    &b["input"].to_string(),
                                ),
                                "tool_result" => self.tool(
                                    strval(&b["tool_use_id"]),
                                    "",
                                    "completed",
                                    &b["content"].to_string(),
                                ),
                                _ => {}
                            }
                        }
                    }
                }
                "result" => {
                    ensure!(
                        v["is_error"] != true
                            && v["subtype"].as_str().is_none_or(|s| s == "success"),
                        "Claude turn failed"
                    );
                    if self.text.is_empty() {
                        self.append(strval(&v["result"]));
                    }
                    return Ok(());
                }
                _ => {}
            }
            if self.dirty {
                self.publish("streaming").await?;
            }
        }
    }
}
pub(crate) async fn execute(
    turn: &Turn,
    b: &SessionBranch,
    cwd: &Path,
    prompt: &str,
    mut cancel: watch::Receiver<bool>,
) -> Result<()> {
    let mut cmd = Command::new(binary(&b.provider).context("native executable unavailable")?);
    let mut session = String::new();
    match b.provider.as_str() {
        "codex" => {
            cmd.args([
                "app-server",
                "--listen",
                "stdio://",
                "-c",
                "approval_policy=\"never\"",
                "-c",
                "sandbox_mode=\"danger-full-access\"",
            ]);
        }
        "claude" => {
            session = b
                .native_session_id
                .clone()
                .unwrap_or_else(crate::workspace_store::project::uuid);
            turn.bind(&session).await?;
            cmd.args([
                "--print",
                "--output-format",
                "stream-json",
                "--verbose",
                "--include-partial-messages",
                "--permission-mode",
                "bypassPermissions",
                "--dangerously-skip-permissions",
                "--permission-prompts",
                "none",
                if b.native_session_id.is_some() {
                    "--resume"
                } else {
                    "--session-id"
                },
                &session,
            ]);
            if let Some(model) = &b.model {
                cmd.args(["--model", model]);
            }
        }
        "antigravity" => {
            cmd.args(["--sandbox", "--dangerously-skip-permissions", "acp"]);
        }
        _ => bail!("unsupported agent"),
    }
    environment(&mut cmd).await;
    turn.environment(&mut cmd);
    cmd.current_dir(cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    // No allocations or locks between fork and exec.
    unsafe {
        cmd.pre_exec(|| {
            if libc::setsid() == -1 {
                Err(std::io::Error::last_os_error())
            } else {
                Ok(())
            }
        });
    }
    let mut child = cmd.spawn()?;
    let group = ProcessGroup(child.id().context("no process id")? as i32);
    let mut r = Run {
        turn,
        branch: b,
        input: child.stdin.take(),
        output: BufReader::new(child.stdout.take().unwrap()),
        request: 0,
        session,
        turn_id: String::new(),
        text: String::new(),
        tools: vec![],
        redact: Redactor::new(),
        streaming: false,
        complete: false,
        dirty: false,
    };
    let outcome = tokio::select! {
        res=async{match b.provider.as_str(){"codex"=>r.codex(cwd,prompt).await,"claude"=>r.claude(prompt).await,_=>r.acp(cwd,prompt).await}}=>res,
        _=cancel.changed()=>Err(anyhow::anyhow!("cancelled")),
        _=tokio::time::sleep(Duration::from_secs(3600))=>Err(anyhow::anyhow!("native turn timeout")),
    };
    let cancelled = *cancel.borrow();
    if cancelled && b.provider == "codex" && !r.turn_id.is_empty() {
        let msg = json!({"id":999,"method":"turn/interrupt","params":{"threadId":r.session,"turnId":r.turn_id}});
        let _ = tokio::time::timeout(Duration::from_millis(300), r.send(msg)).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    drop(group);
    let _ = child.wait().await;
    if cancelled {
        return r.publish("cancelled").await;
    }
    outcome?;
    r.publish("complete").await
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sanitizes_across_partial_events() {
        let r = Redactor(vec!["secret-credential".into()]);
        assert_eq!(r.scrub("hello secret-cre", false), "hello ");
        assert_eq!(r.clean("hello secret-credential"), "hello [redacted]");
        for secret in ["sk-example", "token:example", "BEARER example"] {
            assert!(!r.clean(secret).contains("example"));
        }
    }
}
