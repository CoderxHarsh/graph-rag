//! HTTP API.
//!
//! | Method | Path               | Purpose                                              |
//! |--------|--------------------|------------------------------------------------------|
//! | GET    | /                  | demo UI                                              |
//! | GET    | /health            | liveness                                             |
//! | GET    | /ready             | Neo4j + model server reachable                       |
//! | GET    | /metrics           | Prometheus metrics                                   |
//! | GET    | /stats             | node counts                                          |
//! | GET    | /documents         | list documents                                       |
//! | POST   | /documents         | ingest `{title, text}` (alias: POST /ingest)         |
//! | POST   | /documents/pdf     | ingest a PDF (multipart: `file`, optional `title`)   |
//! | DELETE | /documents/{id}    | delete a document and its graph                      |
//! | POST   | /query             | answer `{question, ...options}`                      |
//! | POST   | /query/stream      | same, as Server-Sent Events                          |
//! | POST   | /retrieve          | candidates with re-ranking features (debug, tuning)  |

use crate::{
    error::AppError,
    pdf,
    rag::{Answer, DebugCandidate, IngestResult, QueryOptions, Rag, StreamEvent},
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, MatchedPath, Multipart, Path, Request, State},
    http::{HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{Html, IntoResponse, Response, Sse, sse::Event},
    routing::{delete, get, post},
};
use metrics_exporter_prometheus::PrometheusHandle;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{convert::Infallible, sync::Arc, time::Duration};
use tokio::sync::{Semaphore, mpsc};
use tower_http::{cors::CorsLayer, trace::TraceLayer};

const UI: &str = include_str!("../static/index.html");

pub struct AppState {
    pub rag: Rag,
    pub metrics: Option<PrometheusHandle>,
    /// bounds concurrent LLM-backed queries; excess requests wait up to the query timeout
    pub query_slots: Semaphore,
}

type St = State<Arc<AppState>>;

#[derive(Deserialize)]
struct IngestReq {
    title: String,
    text: String,
}

#[derive(Deserialize)]
struct QueryReq {
    question: String,
    #[serde(flatten)]
    options: QueryOptions,
}

pub fn router(state: Arc<AppState>) -> Router {
    let cfg = &state.rag.cfg;
    let protected = Router::new()
        .route("/metrics", get(metrics_handler))
        .route("/stats", get(stats))
        .route("/documents", get(list_documents).post(ingest))
        .route("/ingest", post(ingest))
        .route("/documents/pdf", post(ingest_pdf).layer(DefaultBodyLimit::max(cfg.max_pdf_bytes)))
        .route("/documents/{id}", delete(delete_document))
        .route("/query", post(query))
        .route("/query/stream", post(query_stream))
        .route("/retrieve", post(retrieve))
        .route_layer(middleware::from_fn_with_state(state.clone(), auth));

    let mut app = Router::new()
        .route("/", get(|| async { Html(UI) }))
        .route("/health", get(|| async { Json(json!({ "status": "ok" })) }))
        .route("/ready", get(ready))
        .merge(protected)
        .layer(middleware::from_fn(track))
        .layer(DefaultBodyLimit::max(cfg.max_body_bytes))
        .layer(TraceLayer::new_for_http());
    if !cfg.cors_origins.is_empty() {
        let origins: Vec<HeaderValue> = cfg.cors_origins.iter().filter_map(|o| o.parse().ok()).collect();
        app = app.layer(
            CorsLayer::new()
                .allow_origin(origins)
                .allow_methods([Method::GET, Method::POST, Method::DELETE])
                .allow_headers([header::CONTENT_TYPE, header::AUTHORIZATION]),
        );
    }
    app.with_state(state)
}

/// Bearer-token check when `API_KEY` is set (constant-time comparison).
async fn auth(State(st): St, req: Request, next: Next) -> Response {
    let Some(key) = &st.rag.cfg.api_key else { return next.run(req).await };
    let given = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .unwrap_or_default();
    let ok = given.len() == key.len() && given.bytes().zip(key.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0;
    if ok { next.run(req).await } else { AppError::Unauthorized.into_response() }
}

/// Request count and latency per route.
async fn track(req: Request, next: Next) -> Response {
    let path =
        req.extensions().get::<MatchedPath>().map(|p| p.as_str().to_owned()).unwrap_or_else(|| "unmatched".into());
    let method = req.method().to_string();
    let start = std::time::Instant::now();
    let resp = next.run(req).await;
    let status = resp.status().as_u16().to_string();
    metrics::counter!("http_requests_total", "method" => method.clone(), "path" => path.clone(), "status" => status)
        .increment(1);
    metrics::histogram!("http_request_seconds", "method" => method, "path" => path)
        .record(start.elapsed().as_secs_f64());
    resp
}

async fn with_timeout<T>(secs: u64, fut: impl Future<Output = Result<T, AppError>>) -> Result<T, AppError> {
    tokio::time::timeout(Duration::from_secs(secs), fut).await.map_err(|_| AppError::Timeout)?
}

async fn ready(State(st): St) -> Response {
    let neo4j = st.rag.store.ping().await.map_err(|e| format!("{e:#}"));
    let llm = st.rag.llm.embed_one("ping").await.map(|_| ()).map_err(|e| format!("{e:#}"));
    let ok = neo4j.is_ok() && llm.is_ok();
    let body = json!({
        "ready": ok,
        "neo4j": neo4j.err().unwrap_or_else(|| "ok".into()),
        "llm": llm.err().unwrap_or_else(|| "ok".into()),
    });
    let code = if ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (code, Json(body)).into_response()
}

async fn metrics_handler(State(st): St) -> Response {
    match &st.metrics {
        Some(h) => ([(header::CONTENT_TYPE, "text/plain; version=0.0.4")], h.render()).into_response(),
        None => (StatusCode::NOT_FOUND, "metrics disabled").into_response(),
    }
}

async fn stats(State(st): St) -> Result<Json<Value>, AppError> {
    Ok(Json(st.rag.store.stats().await?))
}

async fn list_documents(State(st): St) -> Result<Json<Value>, AppError> {
    Ok(Json(json!({ "documents": st.rag.documents().await? })))
}

async fn ingest(State(st): St, Json(req): Json<IngestReq>) -> Result<Json<IngestResult>, AppError> {
    if req.title.trim().is_empty() || req.text.trim().is_empty() {
        return Err(AppError::BadRequest("title and text must not be empty".into()));
    }
    let secs = st.rag.cfg.ingest_timeout_secs;
    let r = with_timeout(secs, async { Ok(st.rag.ingest(req.title.trim(), &req.text).await?) }).await?;
    Ok(Json(r))
}

async fn ingest_pdf(State(st): St, mut form: Multipart) -> Result<Json<IngestResult>, AppError> {
    let bad = |m: &str| AppError::BadRequest(m.into());
    let (mut title, mut file_name, mut bytes) = (String::new(), String::new(), None);
    // body_text() keeps "too large" apart from a malformed form
    while let Some(field) = form.next_field().await.map_err(|e| AppError::BadRequest(e.body_text()))? {
        match field.name() {
            Some("title") => title = field.text().await.map_err(|e| AppError::BadRequest(e.body_text()))?,
            Some("file") => {
                file_name = field.file_name().unwrap_or_default().to_string();
                bytes = Some(field.bytes().await.map_err(|e| AppError::BadRequest(e.body_text()))?);
            }
            _ => {}
        }
    }
    let bytes = bytes.ok_or_else(|| bad("missing form field: file"))?;
    if title.trim().is_empty() {
        title = file_name.trim_end_matches(".pdf").trim_end_matches(".PDF").to_string();
    }
    if title.trim().is_empty() {
        return Err(bad("title must not be empty"));
    }
    let secs = st.rag.cfg.ingest_timeout_secs;
    let r = with_timeout(secs, async {
        // parsing is CPU-bound, and the parser can panic on malformed files (a JoinError here)
        let pages = match tokio::task::spawn_blocking(move || pdf::extract_pages(&bytes)).await {
            Ok(Ok(pages)) => pages,
            Ok(Err(e)) => {
                tracing::warn!("pdf extraction failed: {e:#}");
                return Err(bad("could not read the PDF (damaged, encrypted or not a PDF)"));
            }
            Err(e) => {
                tracing::warn!("pdf parser crashed: {e}");
                return Err(bad("could not read the PDF (damaged, encrypted or not a PDF)"));
            }
        };
        if pages.iter().all(|p| p.trim().is_empty()) {
            return Err(bad("the PDF has no text layer (scanned images need OCR first)"));
        }
        Ok(st.rag.ingest_pages(title.trim(), &pages).await?)
    })
    .await?;
    Ok(Json(r))
}

async fn delete_document(State(st): St, Path(id): Path<String>) -> Result<StatusCode, AppError> {
    if st.rag.store.delete_document(&id).await? { Ok(StatusCode::NO_CONTENT) } else { Err(AppError::NotFound) }
}

fn validate(req: &QueryReq) -> Result<(), AppError> {
    let q = req.question.trim();
    if q.is_empty() {
        return Err(AppError::BadRequest("question must not be empty".into()));
    }
    if q.chars().count() > 2000 {
        return Err(AppError::BadRequest("question is longer than 2000 characters".into()));
    }
    Ok(())
}

async fn query(State(st): St, Json(req): Json<QueryReq>) -> Result<Json<Answer>, AppError> {
    validate(&req)?;
    let secs = st.rag.cfg.query_timeout_secs;
    with_timeout(secs, async {
        let _slot = st.query_slots.acquire().await.map_err(|_| AppError::Timeout)?;
        Ok(Json(st.rag.answer(req.question.trim(), &req.options).await?))
    })
    .await
}

async fn retrieve(State(st): St, Json(req): Json<QueryReq>) -> Result<Json<Vec<DebugCandidate>>, AppError> {
    validate(&req)?;
    Ok(Json(st.rag.debug_retrieve(req.question.trim(), &req.options).await?))
}

/// Streams `sources`, then `token` events, then `done` with the verified answer.
/// The token stream is the raw model output; `done` is authoritative.
async fn query_stream(State(st): St, Json(req): Json<QueryReq>) -> Result<Response, AppError> {
    validate(&req)?;
    st.rag.plan(&req.options).map_err(|e| AppError::BadRequest(e.to_string()))?;
    let (tx, rx) = mpsc::channel::<StreamEvent>(128);
    let state = st.clone();
    tokio::spawn(async move {
        let secs = state.rag.cfg.query_timeout_secs;
        let work = async {
            let _slot = state.query_slots.acquire().await?;
            state.rag.answer_with(req.question.trim(), &req.options, Some(&tx)).await
        };
        let ev = match tokio::time::timeout(Duration::from_secs(secs), work).await {
            Ok(Ok(answer)) => StreamEvent::Done { answer: Box::new(answer) },
            Ok(Err(e)) => {
                tracing::error!("stream query failed: {e:#}");
                StreamEvent::Error { message: format!("{e:#}") }
            }
            Err(_) => StreamEvent::Error { message: "timed out".into() },
        };
        let _ = tx.send(ev).await;
    });
    let stream = futures::stream::unfold(rx, |mut rx| async move {
        let ev = rx.recv().await?;
        let name = match &ev {
            StreamEvent::Sources { .. } => "sources",
            StreamEvent::Token { .. } => "token",
            StreamEvent::Done { .. } => "done",
            StreamEvent::Error { .. } => "error",
        };
        let data = serde_json::to_string(&ev).unwrap_or_default();
        Some((Ok::<_, Infallible>(Event::default().event(name).data(data)), rx))
    });
    Ok(Sse::new(stream).keep_alive(axum::response::sse::KeepAlive::default()).into_response())
}
