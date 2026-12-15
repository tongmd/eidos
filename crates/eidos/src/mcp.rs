use crate::{
    episode::Episode,
    instrument::{self, Instrument},
};
use anyhow::{Context, Result, ensure};
use eidos_runtime::{
    core::ir::{ContentHash, Inputs},
    kernel::{Candidate, Kernel, Submit},
    oracle::read_line_bounded,
    workspace_store::{
        LiteratureRequest, MutationRequest, ViewQuery, VisualRequest, WorkspaceEngine, WorkspaceOp,
    },
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::{
    io::{AsyncWriteExt, BufReader},
    task::JoinSet,
};

#[derive(Deserialize)]
#[serde(tag = "name", content = "arguments", rename_all = "snake_case")]
enum ToolCall {
    SubmitTheory(Submit),
    RankExperiments {
        candidates: Vec<RankInput>,
    },
    RunExperiment {
        action: Inputs,
        #[serde(default)]
        idempotency_key: Option<String>,
    },
    InspectLedger(Inspect),
    CallInstrument(Instrument),
    InvokeStrategy {
        #[serde(alias = "workspace")]
        workspace_id: String,
        #[serde(alias = "strategy", alias = "handle")]
        strategy_id: String,
        #[serde(default)]
        args: Value,
        idempotency_key: Option<String>,
    },
    GraphInspect {
        workspace_id: Option<String>,
        #[serde(flatten)]
        view: ViewQuery,
    },
    GraphMutate {
        workspace_id: String,
        #[serde(flatten)]
        request: Box<MutationRequest>,
    },
    SearchLiterature {
        workspace_id: String,
        #[serde(flatten)]
        request: LiteratureRequest,
    },
    RankQuestions {
        workspace_id: String,
        candidates: Vec<eidos_infer::curiosity::Question>,
    },
    PublishVisual {
        workspace_id: String,
        #[serde(flatten)]
        request: VisualRequest,
    },
}

#[derive(Deserialize)]
#[serde(untagged)]
enum RankInput {
    Described(Candidate),
    Action(Inputs),
}

#[derive(Deserialize)]
struct Inspect {
    #[serde(default)]
    query: Query,
    limit: Option<usize>,
    id: Option<ContentHash>,
    other_id: Option<ContentHash>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Query {
    #[default]
    TopTheories,
    HardestCounterexamples,
    TheoryDiff,
    RawObservations,
    Trials,
}

struct Dispatcher {
    kernel: Kernel,
    episode: Episode,
    workspaces: WorkspaceEngine,
}
impl Dispatcher {
    async fn dispatch(&self, call: ToolCall) -> Result<Value> {
        match call {
            ToolCall::SubmitTheory(request) => {
                let id = self.kernel.submit(request).await?;
                let state = self.kernel.ledger.view();
                let (reports, baseline) = state.lab.reports();
                let rank = reports
                    .iter()
                    .position(|r| r.theory_id == id)
                    .context("missing report")?;
                let parent = state.lab.theories[&id]
                    .theory
                    .parent_id
                    .and_then(|id| reports.iter().find(|r| r.theory_id == id));
                let delta = reports[rank]
                    .mdl_score
                    .zip(parent.and_then(|p| p.mdl_score))
                    .map(|(a, b)| a - b);
                Ok(
                    json!({"evaluation": reports[rank], "rank": rank + 1, "parent_mdl_delta": delta,
                    "baseline_posterior": baseline, "model_set_failure": state.lab.model_set_failure()}),
                )
            }
            ToolCall::RankExperiments { candidates } => {
                let candidates = candidates
                    .into_iter()
                    .map(|input| match input {
                        RankInput::Described(c) => c,
                        RankInput::Action(action) => Candidate {
                            action,
                            estimated_cost: 1.0,
                            noise_model: eidos_runtime::core::ir::NoiseModel::Exact,
                        },
                    })
                    .collect();
                let kernel = self.kernel.clone();
                let ranked = tokio::task::spawn_blocking(move || kernel.rank(candidates)).await??;
                Ok(json!({"ranking": ranked}))
            }
            ToolCall::RunExperiment {
                action,
                idempotency_key,
            } => {
                self.episode
                    .run(&self.kernel, action, idempotency_key.as_deref())
                    .await
            }
            ToolCall::InspectLedger(inspect) => {
                let state = self.kernel.ledger.view();
                let limit = inspect.limit.unwrap_or(10).min(100);
                let (reports, baseline) = state.lab.reports();
                let records = match inspect.query {
                    Query::TopTheories => json!(reports.iter().take(limit).collect::<Vec<_>>()),
                    Query::RawObservations => json!(
                        state
                            .lab
                            .observations
                            .iter()
                            .rev()
                            .take(limit)
                            .collect::<Vec<_>>()
                    ),
                    Query::Trials => json!(
                        state
                            .lab
                            .trials
                            .iter()
                            .filter(|(id, _)| inspect.id.is_none_or(|wanted| wanted == **id))
                            .take(limit)
                            .collect::<Vec<_>>()
                    ),
                    Query::HardestCounterexamples => {
                        let mut witnesses = std::collections::BTreeMap::new();
                        for report in reports
                            .iter()
                            .filter(|r| inspect.id.is_none_or(|id| r.theory_id == id))
                        {
                            for &id in &report.hard_counterexamples {
                                *witnesses.entry(id).or_insert(0) += 1;
                            }
                        }
                        let mut rows = state
                            .lab
                            .observations
                            .iter()
                            .filter_map(|(id, o)| witnesses.get(id).map(|&n| (n, id, o)))
                            .collect::<Vec<_>>();
                        rows.sort_by_key(|(n, id, _)| (std::cmp::Reverse(*n), **id));
                        json!(rows.into_iter().take(limit).collect::<Vec<_>>())
                    }
                    Query::TheoryDiff => {
                        let id = inspect.id.context("theory_diff requires id")?;
                        let a = state.lab.theories.get(&id).context("unknown theory")?;
                        let base = inspect
                            .other_id
                            .or(a.theory.parent_id)
                            .context("theory_diff requires other_id or a parent")?;
                        let b = state
                            .lab
                            .theories
                            .get(&base)
                            .context("unknown comparison theory")?;
                        let find = |id| reports.iter().find(|r| r.theory_id == id);
                        json!({"left": find(id), "right": find(base), "canonical_match": a.theory.canonical == b.theory.canonical,
                            "disagreements": a.evaluation.rows.iter().zip(&b.evaluation.rows)
                            .filter(|(left,right)| left.1.prediction != right.1.prediction).take(limit)
                            .map(|(left,right)| (left.0, &left.1.prediction, &right.1.prediction)).collect::<Vec<_>>()})
                    }
                };
                Ok(
                    json!({"records": records, "remaining_budget": state.lab.remaining(), "baseline_posterior": baseline,
                    "model_set_failure": state.lab.model_set_failure(), "chain_head": state.chain_head, "mutations": state.mutations}),
                )
            }
            ToolCall::CallInstrument(call) => instrument::call(&self.kernel, call).await,
            ToolCall::InvokeStrategy {
                workspace_id,
                strategy_id,
                args,
                idempotency_key,
            } => Ok(json!(
                self.workspaces
                    .invoke_strategy(&workspace_id, &strategy_id, args, idempotency_key)
                    .await?
            )),
            ToolCall::GraphInspect { workspace_id, view } => {
                let Some(id) = workspace_id else {
                    return Ok(json!({"workspaces":self.workspaces.list_workspaces()}));
                };
                let engine = self.workspaces.clone();
                Ok(serde_json::to_value(
                    tokio::task::spawn_blocking(move || {
                        engine.get_workspace_view(&id, view.zoom_level, &view.expanded_concepts)
                    })
                    .await??,
                )?)
            }
            ToolCall::GraphMutate {
                workspace_id,
                request,
            } => Ok(serde_json::to_value(
                self.workspaces
                    .mutate_workspace(
                        &workspace_id,
                        request.expected_seq,
                        &request.idempotency_key,
                        request.op,
                    )
                    .await?,
            )?),
            ToolCall::SearchLiterature {
                workspace_id,
                request,
            } => Ok(serde_json::to_value(
                self.workspaces
                    .search_literature(
                        &workspace_id,
                        &request.query,
                        &request.sources,
                        request.limit,
                        request.attach,
                    )
                    .await?,
            )?),
            ToolCall::RankQuestions {
                workspace_id,
                candidates,
            } => {
                let engine = self.workspaces.clone();
                let ranking = tokio::task::spawn_blocking(move || {
                    engine.rank_questions(&workspace_id, &candidates)
                })
                .await??;
                Ok(json!({"ranking":ranking}))
            }
            ToolCall::PublishVisual {
                workspace_id,
                request,
            } => Ok(serde_json::to_value(
                self.workspaces
                    .mutate_workspace(
                        &workspace_id,
                        request.expected_seq,
                        &request.idempotency_key,
                        WorkspaceOp::AttachVisual {
                            visual: request.visual,
                        },
                    )
                    .await?,
            )?),
        }
    }
}

fn tools() -> Value {
    let object = |properties, required| json!({"type":"object", "properties":properties,"required":required});
    json!({"tools": [
        {"name":"submit_theory","description":"Compile a bounded WASM theory and regress all observations",
            "inputSchema":object(json!({"source_code":{"type":"string"},"lang":{"enum":["expr","wat","rust"]},
                "parent_id":{"type":"string"},"rationale":{"type":"string"}}), json!(["source_code"]))},
        {"name":"rank_experiments","description":"Rank actions by expected information gain per unit cost",
            "inputSchema":object(json!({"candidates":{"type":"array","maxItems":256,"items":{"type":"object"}}}),json!(["candidates"]))},
        {"name":"run_experiment","description":"Reserve budget and advance the configured isolated oracle episode",
            "inputSchema":object(json!({"action":{"type":"object"},"idempotency_key":{"type":"string"}}),json!(["action"]))},
        {"name":"inspect_ledger","description":"Inspect bounded ledger evidence and posterior reports",
            "inputSchema":object(json!({"query":{"enum":["top_theories","hardest_counterexamples","theory_diff","raw_observations","trials"]},
                "limit":{"type":"integer","minimum":0,"maximum":100},"id":{"type":"string"},"other_id":{"type":"string"}}),json!([]))},
        {"name":"call_instrument","description":"Simplify with egg or verify a Z3 divergence witness",
            "inputSchema":object(json!({"instrument":{"enum":["egg_simplify","z3_divergence"]},"payload":{"type":"object"}}),json!(["instrument","payload"]))},
        {"name":"invoke_strategy","description":"Invoke a certified workspace strategy by ID or handle",
            "inputSchema":object(json!({"workspace_id":{"type":"string"},"strategy_id":{"type":"string"},"args":{"type":"object"},"idempotency_key":{"type":"string"}}),json!(["workspace_id","strategy_id"]))},
        {"name":"graph_inspect","description":"List workspaces or inspect a projected graph and its evidence",
            "inputSchema":object(json!({"workspace_id":{"type":"string"},"zoom_level":{"type":"integer","minimum":0},"expanded_concepts":{"type":"array","items":{"type":"string"}}}),json!([]))},
        {"name":"graph_mutate","description":"Apply an idempotent graph operation at the expected workspace sequence",
            "inputSchema":object(json!({"workspace_id":{"type":"string"},"expected_seq":{"type":"integer"},"idempotency_key":{"type":"string"},"op":{"type":"object"}}),json!(["workspace_id","expected_seq","idempotency_key","op"]))},
        {"name":"search_literature","description":"Search selected literature providers and optionally attach results",
            "inputSchema":object(json!({"workspace_id":{"type":"string"},"query":{"type":"string"},"sources":{"type":"array","items":{"enum":["arxiv","semantic_scholar","pubmed"]}},"limit":{"type":"integer","minimum":1,"maximum":25},"attach":{"type":"boolean"}}),json!(["workspace_id","query"]))},
        {"name":"rank_questions","description":"Rank questions by information gain or graph value per unit cost",
            "inputSchema":object(json!({"workspace_id":{"type":"string"},"candidates":{"type":"array","items":{"type":"object"}}}),json!(["workspace_id","candidates"]))},
        {"name":"publish_visual","description":"Attach a visualization with verified scientific evidence references",
            "inputSchema":object(json!({"workspace_id":{"type":"string"},"expected_seq":{"type":"integer"},"idempotency_key":{"type":"string"},"visual":{"type":"object"}}),json!(["workspace_id","expected_seq","idempotency_key","visual"]))}
    ]})
}

fn error(id: &Value, code: i32, message: &str) -> Value {
    json!({"jsonrpc":"2.0","id":id,"error":{"code":code,"message":message}})
}

async fn tool_response(dispatcher: Arc<Dispatcher>, id: Value, params: Value) -> Value {
    let result = match serde_json::from_value::<ToolCall>(params) {
        Ok(call) => dispatcher.dispatch(call).await,
        Err(e) => Err(e.into()),
    };
    let envelope = match result {
        Ok(value) => {
            json!({"structuredContent":value,"content":[{"type":"text","text":value.to_string()}]})
        }
        Err(e) => {
            let message = format!("{e:#}");
            json!({"isError":true,"content":[{"type":"text","text":message}]})
        }
    };
    json!({"jsonrpc":"2.0","id":id,"result":envelope})
}

pub async fn serve(kernel: Kernel, workspaces: WorkspaceEngine, episode: Episode) -> Result<()> {
    let dispatcher = Arc::new(Dispatcher {
        kernel,
        episode,
        workspaces,
    });
    let (input, mut reader) = tokio::sync::mpsc::channel(16);
    tokio::spawn(async move {
        let mut reader = BufReader::new(tokio::io::stdin());
        loop {
            let line = read_line_bounded(&mut reader, 512 * 1024).await;
            let done = !matches!(line, Ok(Some(_)));
            if input.send(line).await.is_err() || done {
                break;
            }
        }
    });
    let mut writer = tokio::io::stdout();
    let mut tasks = JoinSet::new();
    let mut initialized = false;
    let mut eof = false;
    loop {
        let response = tokio::select! {
            result = tasks.join_next(), if !tasks.is_empty() => Some(result.context("missing MCP task")??),
            bytes = reader.recv(), if !eof => {
                if let Some(bytes) = bytes.transpose()?.flatten() {
                    let message = serde_json::from_slice::<Value>(&bytes);
                    match message {
                        Err(_) => Some(error(&Value::Null, -32700, "Parse error")),
                        Ok(m) if m["jsonrpc"] != "2.0" || !m["method"].is_string() =>
                            Some(error(&Value::Null, -32600, "Invalid request")),
                        Ok(m) if m.get("id").is_none() => None,
                        Ok(m) => {
                            let id = m["id"].clone();
                            let result = match m["method"].as_str().unwrap_or_default() {
                                "initialize" => {
                                    let version = m["params"]["protocolVersion"].as_str().unwrap_or_default();
                                    initialized = true;
                                    let supported = ["2025-06-18", "2025-03-26", "2024-11-05"];
                                    let protocol = if supported.contains(&version) { version } else { supported[0] };
                                    Some(json!({"protocolVersion":protocol,"capabilities":{"tools":{}},
                                        "serverInfo":{"name":"Eidos","version":env!("CARGO_PKG_VERSION")}}))
                                }
                                "ping" => Some(json!({})),
                                "tools/list" if initialized => Some(tools()),
                                "tools/call" if initialized && tasks.len() < 64 => {
                                    tasks.spawn(tool_response(dispatcher.clone(), id.clone(), m["params"].clone()));
                                    None
                                }
                                "tools/call" if initialized => Some(json!({"isError":true,"content":[{"type":"text","text":"Overloaded"}]})),
                                _ => {
                                    send(&mut writer, error(&id, -32601, "Method not found or initialization required")).await?;
                                    continue;
                                }
                            };
                            result.map(|value| json!({"jsonrpc":"2.0","id":id,"result":value}))
                        }
                    }
                } else { eof = true; None }
            }
            else => break,
        };
        if let Some(response) = response {
            send(&mut writer, response).await?;
        }
    }
    Ok(())
}

async fn send(writer: &mut (impl tokio::io::AsyncWrite + Unpin), response: Value) -> Result<()> {
    ensure!(response.is_object(), "invalid MCP response");
    let mut bytes = serde_json::to_vec(&response)?;
    bytes.push(b'\n');
    writer.write_all(&bytes).await?;
    writer.flush().await?;
    Ok(())
}
