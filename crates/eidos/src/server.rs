mod studio;

use crate::{
    export,
    lab::{Domain, LabOracle},
};
use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Path, Query, State},
    http::{StatusCode, header},
    response::{
        IntoResponse, Response, Sse,
        sse::{Event as SseEvent, KeepAlive},
    },
    routing::{get, post},
};
use eidos_runtime::{
    ledger::{Ledger, Overloaded, Snapshot, Stale},
    scheduler::{Scheduler, WakeDesign},
    workspace_store::WorkspaceEngine,
};
use serde::Deserialize;
use std::{convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::Mutex;

#[derive(Clone)]
struct App {
    engine: Arc<Scheduler>,
    mutations: Arc<Mutex<()>>,
}
pub const BENCHMARK: &str = include_str!("../web/benchmark.json");

pub async fn serve(
    host: &str,
    port: u16,
    ledger: Ledger,
    workspaces: WorkspaceEngine,
    seed_demo: bool,
) -> Result<()> {
    let app = App {
        engine: Arc::new(Scheduler::new(ledger)?),
        mutations: Arc::new(Mutex::new(())),
    };
    if seed_demo && app.engine.ledger.snapshot().session.is_none() {
        reset_lab(&app, Domain::Phase).await?;
        step_lab(&app).await?;
    }
    if seed_demo {
        studio::seed(&workspaces).await?;
    }
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    eprintln!("Eidos listening on http://{}", listener.local_addr()?);
    axum::serve(
        listener,
        router(app)
            .merge(studio::routes(workspaces))
            .into_make_service_with_connect_info::<std::net::SocketAddr>(),
    )
    .await?;
    Ok(())
}
fn router(app: App) -> Router {
    Router::new()
        .route(
            "/",
            get(|| async { axum::response::Html(include_str!("../web/index.html")) }),
        )
        .route(
            "/health",
            get(|| async { Json(serde_json::json!({"status":"ok"})) }),
        )
        .route("/api/state", get(state))
        .route("/api/frames", get(frames))
        .route("/api/events", get(events))
        .route("/api/replay/{seq}", get(replay))
        .route("/api/diff/{a}/{b}", get(diff))
        .route(
            "/api/bench",
            get(|| async { asset("application/json", BENCHMARK) }),
        )
        .route("/api/lab/reset", post(reset))
        .route("/api/lab/step", post(step))
        .route("/api/lab/run", post(run))
        .route("/api/export", get(export_state))
        .route(
            "/benchmark.json",
            get(|| async { asset("application/json", BENCHMARK) }),
        )
        .route(
            "/favicon.svg",
            get(|| async { asset("image/svg+xml", include_str!("../../../assets/favicon.svg")) }),
        )
        .route(
            "/favicon.ico",
            get(|| async {
                asset(
                    "image/x-icon",
                    &include_bytes!("../../../assets/favicon.ico")[..],
                )
            }),
        )
        .route(
            "/favicon-96x96.png",
            get(|| async {
                asset(
                    "image/png",
                    &include_bytes!("../../../assets/favicon-96x96.png")[..],
                )
            }),
        )
        .route(
            "/eidos-banner.png",
            get(|| async {
                asset(
                    "image/png",
                    &include_bytes!("../../../assets/eidos-banner.png")[..],
                )
            }),
        )
        .route(
            "/eidos-logo.svg",
            get(|| async {
                asset(
                    "image/svg+xml",
                    include_str!("../../../assets/eidos-logo.svg"),
                )
            }),
        )
        .with_state(app)
}
fn asset(media: &'static str, body: impl IntoResponse) -> Response {
    ([(header::CONTENT_TYPE, media)], body).into_response()
}
type ApiResult = Result<Response, ApiError>;
struct ApiError(StatusCode, String);
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let mut response = (self.0, Json(serde_json::json!({"error":self.1}))).into_response();
        if self.0 == StatusCode::SERVICE_UNAVAILABLE {
            response.headers_mut().insert(
                header::RETRY_AFTER,
                axum::http::HeaderValue::from_static("1"),
            );
        }
        response
    }
}
fn api_error(error: impl Into<anyhow::Error>) -> ApiError {
    let error = error.into();
    let status = if error.is::<Overloaded>() {
        StatusCode::SERVICE_UNAVAILABLE
    } else if error.is::<Stale>() {
        StatusCode::CONFLICT
    } else {
        StatusCode::INTERNAL_SERVER_ERROR
    };
    ApiError(status, error.to_string())
}
fn bad(error: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::BAD_REQUEST, error.to_string())
}
fn snapshot(state: &Snapshot) -> Response {
    Json(state).into_response()
}
async fn state(State(app): State<App>) -> Response {
    snapshot(&app.engine.ledger.snapshot())
}
async fn frames(State(app): State<App>) -> Response {
    Json(&app.engine.ledger.snapshot().beliefs.frames).into_response()
}
async fn replay(State(app): State<App>, Path(seq): Path<u64>) -> ApiResult {
    if seq > app.engine.ledger.snapshot().seq {
        return Err(bad("cursor exceeds ledger head"));
    }
    let state = tokio::task::spawn_blocking(move || app.engine.ledger.replay_at(seq))
        .await
        .map_err(api_error)?
        .map_err(api_error)?;
    Ok(snapshot(&state))
}
async fn diff(State(app): State<App>, Path((a, b)): Path<(u64, u64)>) -> ApiResult {
    if a.max(b) > app.engine.ledger.snapshot().seq {
        return Err(bad("cursor exceeds ledger head"));
    }
    let diff = tokio::task::spawn_blocking(move || app.engine.ledger.diff(a, b))
        .await
        .map_err(api_error)?
        .map_err(api_error)?;
    Ok(Json(diff).into_response())
}
async fn events(State(app): State<App>) -> impl IntoResponse {
    Sse::new(async_stream::stream! {
        let mut last=None;
        let mut tick=tokio::time::interval(Duration::from_millis(150));
        loop {
            tick.tick().await;
            let seq=app.engine.ledger.snapshot().seq;
            if last!=Some(seq) {
                last=Some(seq);
                yield Ok::<_,Infallible>(SseEvent::default().event("cursor").id(seq.to_string()).data(seq.to_string()));
            }
        }
    }).keep_alive(KeepAlive::default())
}
#[derive(Deserialize)]
struct Reset {
    domain: String,
}
async fn reset(State(app): State<App>, Json(request): Json<Reset>) -> ApiResult {
    let domain = Domain::parse(&request.domain).map_err(bad)?;
    let _guard = app.mutations.lock().await;
    Ok(snapshot(
        reset_lab(&app, domain).await.map_err(api_error)?.as_ref(),
    ))
}
async fn reset_lab(app: &App, domain: Domain) -> Result<Arc<Snapshot>> {
    let (session, graph, beliefs) = domain.setup()?;
    app.engine.reset(session, graph, beliefs).await
}
async fn step_lab(app: &App) -> Result<Arc<Snapshot>> {
    let head = app.engine.ledger.snapshot();
    let session = head
        .session
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("select a lab domain first"))?;
    let domain = Domain::parse(&session.domain)?;
    let oracle = LabOracle {
        domain,
        step: head.steps,
    };
    app.engine
        .step(
            &oracle,
            WakeDesign {
                candidates: &domain.candidates(),
                noise: &domain.noise(),
                exhaustive: domain == Domain::Spec,
                seed: 42,
            },
        )
        .await
}
async fn step(State(app): State<App>) -> ApiResult {
    let _guard = app.mutations.lock().await;
    if app.engine.ledger.snapshot().session.is_none() {
        return Err(bad("select a lab domain first"));
    }
    Ok(snapshot(step_lab(&app).await.map_err(api_error)?.as_ref()))
}
#[derive(Deserialize)]
struct Run {
    steps: Option<usize>,
}
async fn run(State(app): State<App>, Json(request): Json<Run>) -> ApiResult {
    let _guard = app.mutations.lock().await;
    let mut state = app.engine.ledger.snapshot();
    if state.session.is_none() {
        return Err(bad("select a lab domain first"));
    }
    for _ in 0..request.steps.unwrap_or(16).min(64) {
        state = step_lab(&app).await.map_err(api_error)?;
        if state.stop.is_some() {
            break;
        }
    }
    Ok(snapshot(&state))
}
#[derive(Deserialize)]
struct Export {
    format: Option<export::Format>,
    seq: Option<u64>,
}
async fn export_state(State(app): State<App>, Query(query): Query<Export>) -> ApiResult {
    let format = query.format.unwrap_or(export::Format::Markdown);
    let state = if let Some(seq) = query.seq {
        if seq > app.engine.ledger.snapshot().seq {
            return Err(bad("cursor exceeds ledger head"));
        }
        tokio::task::spawn_blocking(move || app.engine.ledger.replay_at(seq))
            .await
            .map_err(api_error)?
            .map_err(api_error)?
    } else {
        (*app.engine.ledger.snapshot()).clone()
    };
    let body = export::render(&state, format).map_err(api_error)?;
    Ok((
        [(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=eidos.{}", format.extension()),
        )],
        asset(format.media(), body),
    )
        .into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        body::{Body, to_bytes},
        http::Request,
    };
    use tower::ServiceExt;
    #[tokio::test]
    async fn http_mutation_replay_diff_and_assets() {
        let dir = tempfile::tempdir().unwrap();
        let ledger = Ledger::open(dir.path().join("api.db")).unwrap();
        let app = router(App {
            engine: Arc::new(Scheduler::new(ledger).unwrap()),
            mutations: Arc::new(Mutex::new(())),
        });
        let request = |method, path, body| {
            Request::builder()
                .method(method)
                .uri(path)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap()
        };
        for (method, path, body) in [
            ("GET", "/health", ""),
            ("GET", "/favicon.ico", ""),
            ("POST", "/api/lab/reset", r#"{"domain":"SpecDisambig"}"#),
            ("POST", "/api/lab/step", ""),
            ("POST", "/api/lab/run", r#"{"steps":5}"#),
            ("GET", "/api/frames", ""),
            ("GET", "/api/diff/0/1", ""),
            ("GET", "/api/export?format=dot", ""),
        ] {
            assert_eq!(
                app.clone()
                    .oneshot(request(method, path, body))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::OK,
                "{path}"
            );
        }
        let response = app
            .oneshot(request("GET", "/api/replay/1", ""))
            .await
            .unwrap();
        let state: Snapshot =
            serde_json::from_slice(&to_bytes(response.into_body(), usize::MAX).await.unwrap())
                .unwrap();
        assert_eq!(state.seq, 1);
        assert_eq!(state.graph.nodes().len(), 3);
    }
}
