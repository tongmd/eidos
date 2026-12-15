use super::*;
use axum::http::HeaderMap;
use eidos_infer::curiosity::Question;
use eidos_runtime::workspace_store::{
    BranchRequest, CreateWorkspaceReq, LiteratureRequest, MessageRequest, MutationRequest,
    Overloaded, Stale, ViewQuery, VisualRequest, WorkspaceEngine, WorkspaceNotFound, WorkspaceOp,
    WorkspaceStorageError,
};
use serde::Serialize;

pub(super) fn routes(engine: WorkspaceEngine) -> Router {
    Router::new()
        .route(
            "/api/agents/providers",
            get(|| async { reply(eidos_runtime::agents::providers()) }),
        )
        .route("/api/workspaces/{id}/messages", post(message))
        .route("/api/workspaces/{id}/messages/cancel", post(cancel))
        .route("/api/workspaces/{id}/branches", post(branch))
        .route("/api/workspaces/{id}/branches/{branch}/merge", post(merge))
        .route("/api/workspaces/{id}/protocol/scan", post(scan))
        .route("/api/workspaces/{id}/protocol/approve", post(approve))
        .route("/api/workspaces/{id}/trials/run", post(trial))
        .route(
            "/api/workspaces/{id}/strategies/{strategy}/invoke",
            post(invoke),
        )
        .route("/api/workspaces/{id}/cube/toggle-blind", post(blind))
        .route("/api/workspaces/{id}/files", get(files))
        .route("/api/workspaces", get(list).post(create))
        .route("/api/workspaces/{id}", get(view))
        .route("/api/workspaces/{id}/graph", get(graph))
        .route("/api/workspaces/{id}/literature/search", post(literature))
        .route("/api/workspaces/{id}/mutate", post(mutate))
        .route("/api/workspaces/{id}/rank", post(rank))
        .route("/api/workspaces/{id}/step", post(step))
        .route("/api/workspaces/{id}/steer", post(steer))
        .route("/api/workspaces/{id}/visuals", post(visual))
        .route("/api/workspaces/{id}/events", get(events))
        .route("/api/eval/compare", get(compare))
        .layer(axum::middleware::from_fn(local_access))
        .with_state(engine)
}

// A local agent has the permissions of the user running Eidos. Do not expose it
// through a wildcard bind, cross-site form, or DNS rebinding.
async fn local_access(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    use axum::extract::ConnectInfo;
    let headers = req.headers();
    let host = headers.get(header::HOST).and_then(|h| h.to_str().ok());
    let local = host.is_none_or(|h| {
        h.parse::<axum::http::uri::Authority>().is_ok_and(|a| {
            let name = a.host().trim_matches(['[', ']']);
            name.eq_ignore_ascii_case("localhost")
                || name
                    .parse::<std::net::IpAddr>()
                    .is_ok_and(|ip| ip.is_loopback())
        })
    });
    let foreign = headers.get(header::ORIGIN).is_some_and(|v| {
        v.to_str()
            .ok()
            .and_then(|v| v.split_once("://"))
            .map(|v| v.1)
            != host
    });
    if !local
        || foreign
        || req
            .extensions()
            .get::<ConnectInfo<std::net::SocketAddr>>()
            .is_some_and(|c| !c.0.ip().is_loopback())
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    next.run(req).await
}
#[derive(Default, Deserialize)]
struct Options {
    branch_id: Option<String>,
    mode: Option<String>,
    repo_path: Option<String>,
    blind_mode: Option<bool>,
    #[serde(alias = "trial_id", alias = "action", alias = "kind", alias = "name")]
    trial: Option<String>,
    #[serde(alias = "client_id", alias = "run_id")]
    idempotency_key: Option<String>,
    #[serde(default)]
    args: serde_json::Value,
    #[serde(flatten)]
    extra: serde_json::Map<String, serde_json::Value>,
}
impl Options {
    fn arguments(&mut self) -> serde_json::Value {
        if self.args.is_null() {
            serde_json::Value::Object(std::mem::take(&mut self.extra))
        } else {
            self.args.take()
        }
    }
}
async fn message(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(r): Json<MessageRequest>,
) -> StudioResult {
    Ok(reply(e.message(&id, r).await?))
}
async fn branch(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(r): Json<BranchRequest>,
) -> StudioResult {
    Ok(reply(e.create_branch(&id, r).await?))
}
async fn cancel(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    r: Option<Json<Options>>,
) -> StudioResult {
    let r = r.unwrap_or_default().0;
    e.cancel(&id, r.branch_id.as_deref().unwrap_or("main"))
        .await?;
    Ok(reply(serde_json::json!({"cancelled":true})))
}
async fn merge(
    State(e): State<WorkspaceEngine>,
    Path((id, b)): Path<(String, String)>,
    r: Option<Json<Options>>,
) -> StudioResult {
    Ok(reply(
        e.merge_branch(
            &id,
            &b,
            r.unwrap_or_default()
                .mode
                .as_deref()
                .unwrap_or("evidence_only"),
        )
        .await?,
    ))
}
async fn scan(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    r: Option<Json<Options>>,
) -> StudioResult {
    Ok(reply(
        e.scan_protocol(&id, r.unwrap_or_default().0.repo_path)
            .await?,
    ))
}
async fn approve(State(e): State<WorkspaceEngine>, Path(id): Path<String>) -> StudioResult {
    Ok(reply(e.approve_protocol(&id).await?))
}
async fn trial(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(mut r): Json<Options>,
) -> StudioResult {
    let t = r
        .trial
        .take()
        .ok_or_else(|| anyhow::anyhow!("trial required"))?;
    Ok(reply(
        e.run_trial(&id, &t, r.arguments(), r.idempotency_key)
            .await?,
    ))
}
async fn invoke(
    State(e): State<WorkspaceEngine>,
    Path((id, s)): Path<(String, String)>,
    r: Option<Json<Options>>,
) -> StudioResult {
    let mut r = r.unwrap_or_default().0;
    Ok(reply(
        e.invoke_strategy(&id, &s, r.arguments(), r.idempotency_key)
            .await?,
    ))
}
async fn blind(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    r: Option<Json<Options>>,
) -> StudioResult {
    Ok(reply(
        e.toggle_blind(&id, r.unwrap_or_default().blind_mode)
            .await?,
    ))
}
#[derive(Deserialize)]
struct FilesQuery {
    path: Option<String>,
}
async fn files(
    State(e): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Query(q): Query<FilesQuery>,
) -> StudioResult {
    Ok(reply(e.files(&id, q.path).await?))
}

struct StudioError(anyhow::Error);

impl From<anyhow::Error> for StudioError {
    fn from(error: anyhow::Error) -> Self {
        Self(error)
    }
}

impl IntoResponse for StudioError {
    fn into_response(self) -> Response {
        let error = self.0;
        if error.is::<Overloaded>() || error.is::<Stale>() || error.is::<WorkspaceStorageError>() {
            api_error(error).into_response()
        } else if error.is::<WorkspaceNotFound>() {
            ApiError(StatusCode::NOT_FOUND, error.to_string()).into_response()
        } else {
            bad(error).into_response()
        }
    }
}

type StudioResult = std::result::Result<Response, StudioError>;

fn reply(value: impl Serialize) -> Response {
    Json(value).into_response()
}

async fn list(State(engine): State<WorkspaceEngine>) -> Response {
    reply(engine.list_workspaces())
}

async fn create(
    State(engine): State<WorkspaceEngine>,
    Json(request): Json<CreateWorkspaceReq>,
) -> StudioResult {
    Ok((
        StatusCode::CREATED,
        Json(engine.create_workspace(request).await?),
    )
        .into_response())
}

async fn view(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Query(query): Query<ViewQuery>,
) -> StudioResult {
    let view = tokio::task::spawn_blocking(move || {
        engine.get_workspace_view(&id, query.zoom_level, &query.expanded_concepts)
    })
    .await
    .map_err(anyhow::Error::from)??;
    Ok(reply(view))
}

async fn graph(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Query(query): Query<ViewQuery>,
) -> StudioResult {
    let graph = engine
        .with_workspace(&id, |_, graph| {
            serde_json::to_value(graph.project_view(query.zoom_level, &query.expanded_concepts))
        })?
        .map_err(anyhow::Error::from)?;
    Ok(reply(graph))
}

async fn mutate(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(request): Json<MutationRequest>,
) -> StudioResult {
    Ok(reply(
        engine
            .mutate_workspace(
                &id,
                request.expected_seq,
                &request.idempotency_key,
                request.op,
            )
            .await?,
    ))
}

async fn literature(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(request): Json<LiteratureRequest>,
) -> StudioResult {
    Ok(reply(
        engine
            .search_literature(
                &id,
                &request.query,
                &request.sources,
                request.limit,
                request.attach,
            )
            .await?,
    ))
}

#[derive(Deserialize)]
struct RankRequest {
    candidates: Vec<Question>,
}

async fn rank(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(request): Json<RankRequest>,
) -> StudioResult {
    let ranking =
        tokio::task::spawn_blocking(move || engine.rank_questions(&id, &request.candidates))
            .await
            .map_err(anyhow::Error::from)??;
    Ok(reply(serde_json::json!({"ranking":ranking})))
}

async fn step(State(engine): State<WorkspaceEngine>, Path(id): Path<String>) -> StudioResult {
    Ok(reply(engine.step_workspace(&id).await?))
}

#[derive(Deserialize)]
struct SteerRequest {
    instruction: String,
}

async fn steer(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(request): Json<SteerRequest>,
) -> StudioResult {
    Ok(reply(
        engine.steer_workspace(&id, &request.instruction).await?,
    ))
}

async fn visual(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Json(request): Json<VisualRequest>,
) -> StudioResult {
    Ok(reply(
        engine
            .mutate_workspace(
                &id,
                request.expected_seq,
                &request.idempotency_key,
                WorkspaceOp::AttachVisual {
                    visual: request.visual,
                },
            )
            .await?,
    ))
}

#[derive(Deserialize)]
struct EventQuery {
    cursor: Option<u64>,
}

async fn events(
    State(engine): State<WorkspaceEngine>,
    Path(id): Path<String>,
    Query(query): Query<EventQuery>,
    headers: HeaderMap,
) -> StudioResult {
    let mut cursor = match headers.get("last-event-id") {
        Some(value) => value
            .to_str()
            .map_err(anyhow::Error::from)?
            .parse()
            .map_err(anyhow::Error::from)?,
        None => query.cursor.unwrap_or_default(),
    };
    let mut updates = engine.subscribe();
    engine.with_workspace(&id, |_, _| ())?;
    Ok(Sse::new(async_stream::stream! {
        loop {
            let Ok(events) = engine.events_after(&id, cursor, 128) else { break; };
            if events.is_empty() {
                if updates.changed().await.is_err() { break; }
                continue;
            }
            for event in events {
                cursor = event.seq;
                yield SseEvent::default().event("cursor").id(cursor.to_string()).json_data(event);
            }
        }
    })
    .keep_alive(KeepAlive::default())
    .into_response())
}

const EMBEDDED_EVAL_COMPARE: &str = include_str!("../../web/eval-compare.json");

async fn compare() -> Response {
    if let Ok(bytes) = tokio::fs::read(crate::eval_compare::LATEST_REPORT).await
        && serde_json::from_slice::<serde_json::Value>(&bytes).is_ok()
    {
        return asset("application/json", bytes);
    }
    asset("application/json", EMBEDDED_EVAL_COMPARE)
}

pub(super) async fn seed(engine: &WorkspaceEngine) -> Result<()> {
    if engine.list_workspaces().is_empty() {
        for (preset, title, goal, domain) in [
            (
                "cube-commutator",
                "Corner cycles",
                "Find and reuse a three-corner cycle.",
                "Permutation groups",
            ),
            (
                "validation-leakage",
                "Validation leakage",
                "Test predictions on unseen buildings.",
                "Regression",
            ),
            (
                "zero-double-spend",
                "Concurrent reservations",
                "Verify retry and balance invariants.",
                "Concurrency",
            ),
            (
                "newtonbench",
                "NewtonBench",
                "Discover a law using upstream experiments.",
                "Physics",
            ),
            (
                "dugongs-growth",
                "Dugong growth",
                "Compare body length growth curves.",
                "Ecology",
            ),
        ] {
            engine
                .create_workspace(CreateWorkspaceReq {
                    preset: Some(preset.into()),
                    title: title.into(),
                    goal: goal.into(),
                    domain: domain.into(),
                    budget: 6,
                    ..Default::default()
                })
                .await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, to_bytes},
        http::Request,
    };
    use serde_json::{Value, json};
    use tower::ServiceExt;

    #[tokio::test]
    async fn workspace_http_and_sse() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let app = routes(WorkspaceEngine::open(dir.path().join("workspaces.redb"))?);
        let request = |method, path: String, body: Value| {
            app.clone().oneshot(
                Request::builder()
                    .method(method)
                    .uri(path)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
        };
        let list = request("GET", "/api/workspaces".into(), Value::Null).await?;
        assert_eq!(list.status(), StatusCode::OK);
        let created = request("POST","/api/workspaces".into(),json!({
            "title":"Dugongs","goal":"Compare length curves","domain":"Ecology","budget":2,"preset":"dugongs-growth"
        })).await?;
        assert_eq!(created.status(), StatusCode::CREATED);
        let created: Value = serde_json::from_slice(&to_bytes(created.into_body(), 65536).await?)?;
        let base = format!("/api/workspaces/{}", created["id"].as_str().unwrap());
        let detail = request("GET", base.clone(), Value::Null).await?;
        assert_eq!(detail.status(), StatusCode::OK);
        let detail: Value = serde_json::from_slice(&to_bytes(detail.into_body(), 65536).await?)?;
        assert!(detail["math_audit"]["collapsed"].as_bool().unwrap());
        assert_eq!(
            request("GET", format!("{base}/graph?zoom_level=2"), Value::Null)
                .await?
                .status(),
            StatusCode::OK
        );
        let edit = json!({"expected_seq":1,"idempotency_key":"edit","op":{"kind":"add_node","node":{"kind":"observable","schema":{"title":"time"}}}});
        assert_eq!(
            request("POST", format!("{base}/mutate"), edit.clone())
                .await?
                .status(),
            StatusCode::OK
        );
        let mut stale = edit;
        stale["idempotency_key"] = json!("stale");
        assert_eq!(
            request("POST", format!("{base}/mutate"), stale)
                .await?
                .status(),
            StatusCode::CONFLICT
        );
        assert_eq!(
            request("POST", format!("{base}/rank"), json!({"candidates":[]}))
                .await?
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            request("POST", format!("{base}/step"), Value::Null)
                .await?
                .status(),
            StatusCode::OK
        );
        assert_eq!(
            request(
                "POST",
                format!("{base}/steer"),
                json!({"instruction":"split scope: age >= 10"})
            )
            .await?
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            request(
                "POST",
                format!("{base}/visuals"),
                json!({
                    "expected_seq":5,"idempotency_key":"visual","visual":detail["visuals"][0]
                })
            )
            .await?
            .status(),
            StatusCode::OK
        );
        assert_eq!(
            request(
                "POST",
                format!("{base}/literature/search"),
                json!({"query":"","sources":["arxiv"]})
            )
            .await?
            .status(),
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            request("GET", "/api/eval/compare".into(), Value::Null)
                .await?
                .status(),
            StatusCode::OK
        );
        let mut stream = request("GET", format!("{base}/events?cursor=4"), Value::Null).await?;
        assert_eq!(stream.headers()[header::CONTENT_TYPE], "text/event-stream");
        let chunk = tokio::time::timeout(
            Duration::from_secs(1),
            std::future::poll_fn(|context| {
                use axum::body::HttpBody;
                std::pin::Pin::new(stream.body_mut()).poll_frame(context)
            }),
        )
        .await?
        .unwrap()?
        .into_data()
        .unwrap();
        let frame = std::str::from_utf8(&chunk)?;
        assert!(frame.lines().any(|line| line == "id: 5"));
        let overloaded = StudioError(Overloaded.into()).into_response();
        assert_eq!(overloaded.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(overloaded.headers()[header::RETRY_AFTER], "1");
        Ok(())
    }
}
