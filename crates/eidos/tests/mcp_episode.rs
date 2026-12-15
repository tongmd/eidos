use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    io::{BufRead, BufReader, Write},
    path::Path,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

struct Mcp {
    child: Child,
    input: Option<ChildStdin>,
    output: BufReader<ChildStdout>,
    next: u64,
}
impl Mcp {
    fn start(db: &Path) -> Result<Self> {
        let mut child = Command::new(env!("CARGO_BIN_EXE_eidos"))
            .arg("mcp")
            .arg("--db")
            .arg(db)
            .args(["--budget", "3"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let input = child.stdin.take();
        let output = BufReader::new(child.stdout.take().context("no MCP stdout")?);
        let mut server = Self {
            child,
            input,
            output,
            next: 0,
        };
        let hello = server.request(
            "initialize",
            json!({"protocolVersion":"2025-06-18","capabilities":{},
            "clientInfo":{"name":"eidos-test","version":"1"}}),
        )?;
        assert_eq!(hello["protocolVersion"], "2025-06-18");
        writeln!(
            server.input.as_mut().context("missing stdin")?,
            "{}",
            json!({
                "jsonrpc":"2.0","method":"notifications/initialized"
            })
        )?;
        assert_eq!(
            server.request("tools/list", json!({}))?["tools"]
                .as_array()
                .unwrap()
                .len(),
            11
        );
        assert!(
            server.request("tools/list", json!({}))?["tools"]
                .as_array()
                .unwrap()
                .iter()
                .any(|t| t["name"] == "invoke_strategy")
        );
        Ok(server)
    }
    fn request(&mut self, method: &str, params: Value) -> Result<Value> {
        self.next += 1;
        let id = self.next;
        writeln!(
            self.input.as_mut().context("missing stdin")?,
            "{}",
            json!({
                "jsonrpc":"2.0","id":id,"method":method,"params":params
            })
        )?;
        let mut line = String::new();
        self.output.read_line(&mut line)?;
        let msg: Value = serde_json::from_str(&line).context("invalid MCP stdout")?;
        ensure!(
            msg["id"] == id && msg["jsonrpc"] == "2.0" && msg["error"].is_null(),
            "unexpected MCP reply {msg}"
        );
        Ok(msg["result"].clone())
    }
    fn tool(&mut self, method: &str, arguments: Value) -> Result<Value> {
        let result = self.request("tools/call", json!({"name":method,"arguments":arguments}))?;
        ensure!(result["isError"] != true, "tool error: {result}");
        Ok(result["structuredContent"].clone())
    }
    fn close(mut self) -> Result<()> {
        self.input.take();
        ensure!(self.child.wait()?.success(), "MCP exited unsuccessfully");
        Ok(())
    }
}
impl Drop for Mcp {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

#[test]
fn mcp_round_trip_and_stateful_episode_restart() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("mcp.redb");
    let mut server = Mcp::start(&db)?;
    let a = server.tool("submit_theory", json!({"source_code":"(* 2 x)"}))?;
    let id = a["evaluation"]["theory_id"].clone();
    assert_ne!(id, Value::Null);
    let b = server.tool(
        "submit_theory",
        json!({"source_code":"(+ 1 (* 2 x))","parent_id":id}),
    )?;
    let candidates = json!({"candidates":[{"x":2.0},{"action":{"x":3.0},"estimated_cost":2.0,
        "noise_model":{"Gaussian":{"sigma":0.25}}}]});
    let rank = server.tool("rank_experiments", candidates.clone())?;
    assert!(rank["ranking"][0]["info_gain_per_cost"].as_f64().unwrap() > 0.0);
    for i in 0..15 {
        let source = if i % 2 == 0 {
            "(* 2.0  x)"
        } else {
            "(+ 0 (* 2 x))"
        };
        server.tool(
            "submit_theory",
            json!({"source_code":source, "rationale":format!("duplicate {i}")}),
        )?;
    }
    assert_eq!(server.tool("rank_experiments", candidates)?, rank);
    let action = |key: &str| json!({"action":{"x":2.0},"idempotency_key":key});
    let first = server.tool("run_experiment", action("first"))?;
    assert_eq!(
        first["observation"]["record"]["measurement"]["outcome"],
        4.0
    );
    let second = server.tool("run_experiment", action("second"))?;
    assert_eq!(
        second["observation"]["record"]["measurement"]["outcome"],
        5.0
    );
    let state = server.tool("inspect_ledger", json!({"query":"raw_observations"}))?;
    assert_eq!(state["records"].as_array().unwrap().len(), 2);
    assert_eq!(state["baseline_posterior"], 1.0);
    assert_eq!(state["model_set_failure"], true);
    let egg = server.tool(
        "call_instrument",
        json!({"instrument":"egg_simplify","payload":{"expression":"(+ (* 1 x) 0)"}}),
    )?;
    assert_eq!(egg["expression"], "x");
    let command = if Path::new("/opt/homebrew/bin/z3").is_file() {
        "/opt/homebrew/bin/z3"
    } else {
        "z3"
    };
    if Command::new(command)
        .arg("-version")
        .output()
        .is_ok_and(|o| o.status.success())
    {
        let z3 = server.tool(
            "call_instrument",
            json!({"instrument":"z3_divergence",
            "payload":{"left":id,"right":b["evaluation"]["theory_id"],"min":-1,"max":1}}),
        )?;
        assert_eq!(z3["status"], "verified");
    }
    server.close()?;

    let mut server = Mcp::start(&db)?;
    let replay = server.tool("run_experiment", action("second"))?;
    assert_eq!(replay["trial_id"], second["trial_id"]);
    assert_eq!(replay["remaining_budget"], 1.0);
    let third = server.tool("run_experiment", action("third"))?;
    assert_eq!(
        third["observation"]["record"]["measurement"]["outcome"],
        6.0
    );
    assert_eq!(third["remaining_budget"], 0.0);
    server.close()
}

#[tokio::test]
async fn workspace_tools_share_the_durable_studio_store() -> Result<()> {
    use eidos_runtime::workspace_store::{CreateWorkspaceReq, WorkspaceEngine};
    let dir = tempfile::tempdir()?;
    let db = dir.path().join("mcp.redb");
    let engine = WorkspaceEngine::open(&db)?;
    let workspace = engine
        .create_workspace(CreateWorkspaceReq {
            title: "Dugongs".into(),
            goal: "Compare growth models".into(),
            domain: "Ecology".into(),
            budget: 4,
            preset: Some("dugongs-growth".into()),
            ..Default::default()
        })
        .await?;
    // The actor owns the database, so let the originating runtime close it before opening stdio MCP.
    let mut updates = engine.subscribe();
    drop(engine);
    while updates.changed().await.is_ok() {}
    tokio::task::spawn_blocking(move || -> Result<()> {
        let mut mcp = Mcp::start(&db)?;
        let id = &workspace.id;
        let overview = mcp.tool("graph_inspect",json!({"workspace_id":id}))?;
        assert_eq!(overview["workspace"]["seq"],1);
        let candidate = overview["next_questions"][0]["question"].clone();
        let ranked = mcp.tool("rank_questions",json!({"workspace_id":id,"candidates":[candidate]}))?;
        assert!(ranked["ranking"][0]["why_it_matters"].is_string());
        let edit = mcp.tool("graph_mutate",json!({"workspace_id":id,"expected_seq":1,"idempotency_key":"mcp-edit",
            "op":{"kind":"add_node","node":{"kind":"observable","schema":{"title":"time"}}}}))?;
        assert_eq!(edit["seq"],2);
        let published = mcp.tool("publish_visual",json!({"workspace_id":id,"expected_seq":2,"idempotency_key":"mcp-viz","visual":overview["visuals"][0]}))?;
        assert_eq!(published["seq"],3);
        let error = mcp.request("tools/call",json!({"name":"search_literature","arguments":{"workspace_id":id,"query":"","sources":["arxiv"]}}))?;
        assert_eq!(error["isError"],true);
        mcp.close()
    }).await?
}
