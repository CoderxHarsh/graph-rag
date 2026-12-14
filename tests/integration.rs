//! End-to-end tests against a real Neo4j and a fake model server.
//!
//! The fake server speaks the Ollama API: deterministic bag-of-words embeddings,
//! capitalised-word entity extraction, and answers that quote passage [1].
//! No GPU or model download is needed, so this runs in CI.
//!
//! Needs a THROWAWAY Neo4j 5.x, which is wiped:
//!   NEO4J_TEST_URI=127.0.0.1:7687 [NEO4J_TEST_PASSWORD=password123] cargo test --test integration
//! Without NEO4J_TEST_URI the tests are skipped.

use axum::{Json, Router, routing::post};
use graph_rag::{
    api::{self, AppState},
    config::Config,
    graph::Store,
    rag::{QueryOptions, Rag, StreamEvent},
};
use serde_json::{Value, json};
use std::{collections::HashMap, sync::Arc};
use tokio::sync::{Mutex, Semaphore, mpsc};

const DIM: usize = 64;

fn embed_text(t: &str) -> Vec<f64> {
    let mut v = vec![0.0; DIM];
    for w in t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() > 2) {
        let h = w.bytes().fold(5381u64, |h, b| h.wrapping_mul(33) ^ b as u64);
        v[(h % DIM as u64) as usize] += 1.0;
    }
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if n > 0.0 { v.iter().map(|x| x / n).collect() } else { v }
}

async fn fake_embed(Json(b): Json<Value>) -> Json<Value> {
    let inputs: Vec<String> = b["input"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().to_string()).collect();
    Json(json!({ "embeddings": inputs.iter().map(|s| embed_text(s)).collect::<Vec<_>>() }))
}

fn fake_reply(system: &str, user: &str) -> String {
    if system.contains("Extract a knowledge graph") {
        let text = user.split_once("\n\n").map_or(user, |(_, t)| t);
        let mut ents: Vec<String> = Vec::new();
        for w in text.split(|c: char| !c.is_alphanumeric()) {
            if w.len() > 2 && w.chars().next().unwrap().is_uppercase() && !ents.contains(&w.to_string()) {
                ents.push(w.to_string());
            }
        }
        let rels: Vec<Value> = ents
            .windows(2)
            .take(1)
            .map(|p| json!({"source": p[0], "relation": "related to", "target": p[1]}))
            .collect();
        let ents: Vec<Value> = ents.iter().map(|e| json!({"name": e, "type": "PRODUCT"})).collect();
        return json!({ "entities": ents, "relations": rels }).to_string();
    }
    if system.contains("You answer questions") {
        if user.contains("Question: unknowable") {
            return "I don't know based on the provided documents.".into();
        }
        // quote the first sentence of passage [1]
        let p1 = user.lines().find(|l| l.starts_with("[1] ")).unwrap_or_default();
        let text = p1.split_once(") ").map_or(p1, |(_, t)| t);
        let first = text.split(". ").next().unwrap_or(text).trim_end_matches('.');
        return format!("{first} [1].");
    }
    "{}".into()
}

async fn fake_chat(Json(b): Json<Value>) -> axum::response::Response {
    use axum::response::IntoResponse;
    let system = b["messages"][0]["content"].as_str().unwrap_or_default();
    let user = b["messages"][1]["content"].as_str().unwrap_or_default();
    let reply = fake_reply(system, user);
    if b["stream"].as_bool() == Some(true) {
        let mut body = String::new();
        for w in reply.split_inclusive(' ') {
            body.push_str(&json!({"message": {"content": w}, "done": false}).to_string());
            body.push('\n');
        }
        body.push_str(&json!({"message": {"content": ""}, "done": true}).to_string());
        body.push('\n');
        return body.into_response();
    }
    Json(json!({ "message": { "role": "assistant", "content": reply } })).into_response()
}

async fn start(app: Router) -> String {
    let l = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = l.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(l, app).await.unwrap() });
    format!("http://{addr}")
}

fn config(neo4j: &str, llm: &str, extra: &[(&str, &str)]) -> Config {
    let pass = std::env::var("NEO4J_TEST_PASSWORD").unwrap_or_else(|_| "password123".into());
    let mut m: HashMap<String, String> = [
        ("NEO4J_URI", neo4j.to_string()),
        ("NEO4J_PASSWORD", pass),
        ("LLM_URL", llm.to_string()),
        ("EMBED_MODEL", "fake-embed".into()),
        ("CHAT_MODEL", "fake-chat".into()),
        ("MIN_SCORE", "0.2".into()),
        ("LLM_RETRIES", "0".into()),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v))
    .collect();
    for (k, v) in extra {
        m.insert(k.to_string(), v.to_string());
    }
    Config::from_lookup(|k| m.get(k).cloned()).unwrap()
}

// the tests share one database, so they run one at a time
static DB: Mutex<()> = Mutex::const_new(());

async fn setup(extra: &[(&str, &str)]) -> Option<Rag> {
    let Ok(uri) = std::env::var("NEO4J_TEST_URI") else {
        eprintln!("NEO4J_TEST_URI not set: skipping integration test");
        return None;
    };
    let llm = start(Router::new().route("/api/embed", post(fake_embed)).route("/api/chat", post(fake_chat))).await;
    let cfg = config(&uri, &llm, extra);
    let store = Store::connect(&cfg.neo4j_uri, &cfg.neo4j_user, &cfg.neo4j_password).await.unwrap();
    store.wipe().await.unwrap();
    store.drop_vector_indexes().await.unwrap();
    Some(Rag::new(cfg).await.unwrap())
}

const RUST: &str =
    "Ferris is the mascot of Rust. Rust was first released in 2015. Cargo is the package manager of Rust.";
const NEO: &str = "Neo4j is a graph database. Cypher is the query language of Neo4j.";

#[tokio::test]
async fn ingest_query_delete_roundtrip() {
    let _db = DB.lock().await;
    let Some(rag) = setup(&[]).await else { return };

    let a = rag.ingest("Rust Facts", RUST).await.unwrap();
    assert!(!a.duplicate);
    assert!(a.chunks >= 1 && a.entities >= 3, "entities: {}", a.entities);
    rag.ingest("Neo4j Facts", NEO).await.unwrap();

    // identical text (modulo whitespace) is not stored twice
    let dup = rag.ingest("Rust again", &RUST.replace(' ', "  ")).await.unwrap();
    assert!(dup.duplicate);
    assert_eq!(dup.document_id, a.document_id);
    let stats = rag.store.stats().await.unwrap();
    assert_eq!(stats["documents"], 2);

    // answerable: grounded, cited, right source first
    let ans = rag.answer("Who is the mascot of Rust?", &QueryOptions::default()).await.unwrap();
    assert!(!ans.refused, "{ans:?}");
    assert!(ans.answer.contains("Ferris") && ans.answer.contains("[1]"), "{}", ans.answer);
    assert_eq!(ans.sources[0].document, "Rust Facts");
    assert!(ans.timings_ms.0.iter().any(|t| t.stage == "generate"));

    // nothing relevant: the gate refuses before the model is called
    let ans = rag.answer("Photosynthesis chlorophyll leaves sunlight", &QueryOptions::default()).await.unwrap();
    assert!(ans.refused);
    assert_eq!(ans.refusal_reason, Some("low_relevance"));

    // the model declines
    let ans = rag.answer("unknowable Rust mascot", &QueryOptions::default()).await.unwrap();
    assert!(ans.refused);
    assert_eq!(ans.refusal_reason, Some("model_declined"));

    // features are exposed for tuning
    let cands = rag.debug_retrieve("Rust mascot", &QueryOptions::default()).await.unwrap();
    assert!(cands.iter().any(|c| c.features.cosine > 0.0));

    // delete removes the document, its chunks, and entities nobody else mentions
    assert!(rag.store.delete_document(&a.document_id).await.unwrap());
    assert!(!rag.store.delete_document(&a.document_id).await.unwrap());
    let stats = rag.store.stats().await.unwrap();
    assert_eq!(stats["documents"], 1);
    let docs = rag.documents().await.unwrap();
    assert_eq!(docs[0].title, "Neo4j Facts");
    let ans = rag.answer("Who is the mascot of Rust?", &QueryOptions::default()).await.unwrap();
    assert!(ans.sources.iter().all(|s| s.document != "Rust Facts"));
}

#[tokio::test]
async fn streaming_sends_sources_tokens_and_final_answer() {
    let _db = DB.lock().await;
    let Some(rag) = setup(&[]).await else { return };
    rag.ingest("Rust Facts", RUST).await.unwrap();

    let (tx, mut rx) = mpsc::channel(256);
    let ans = rag.answer_with("Who is the mascot of Rust?", &QueryOptions::default(), Some(&tx)).await.unwrap();
    drop(tx);
    let mut kinds = Vec::new();
    let mut streamed = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            StreamEvent::Sources { .. } => kinds.push("sources"),
            StreamEvent::Token { text } => {
                kinds.push("token");
                streamed.push_str(&text);
            }
            _ => kinds.push("other"),
        }
    }
    assert_eq!(kinds.first(), Some(&"sources"));
    assert!(kinds.iter().filter(|k| **k == "token").count() > 2);
    assert_eq!(streamed.trim(), ans.answer);
}

#[tokio::test]
async fn graph_expansion_reaches_chunks_through_shared_entities() {
    let _db = DB.lock().await;
    // tiny chunks so the facts land in different chunks
    let Some(rag) =
        setup(&[("CHUNK_SIZE", "60"), ("CHUNK_OVERLAP", "0"), ("VECTOR_K", "1"), ("FULLTEXT_K", "1")]).await
    else {
        return;
    };
    let text = "Brightmart operates a warehouse in Gdansk city. \n\nThe warehouse uses Atlas robots for picking. \n\nAtlas robots carry a payload of 25 kg.";
    let r = rag.ingest("Case", text).await.unwrap();
    assert!(r.chunks >= 3, "chunks: {}", r.chunks);
    let opts = QueryOptions { graph: Some(true), ..Default::default() };
    let cands = rag.debug_retrieve("Brightmart Gdansk", &opts).await.unwrap();
    assert!(cands.iter().any(|c| c.via_graph), "no graph-expanded candidate: {cands:?}");
}

#[tokio::test]
async fn pdf_upload_answers_with_page_numbers() {
    let _db = DB.lock().await;
    let Some(rag) = setup(&[("CHUNK_SIZE", "60"), ("CHUNK_OVERLAP", "0")]).await else { return };
    let state = Arc::new(AppState { rag, metrics: None, query_slots: Semaphore::new(2) });
    let base = start(api::router(state)).await;
    let http = reqwest::Client::new();
    let upload = async |file: &[u8]| {
        let mut body =
            b"--XX\r\ncontent-disposition: form-data; name=\"file\"; filename=\"Drone.pdf\"\r\n\r\n".to_vec();
        body.extend_from_slice(file);
        body.extend_from_slice(b"\r\n--XX--\r\n");
        let req = http.post(format!("{base}/documents/pdf")).header("content-type", "multipart/form-data; boundary=XX");
        req.body(body).send().await.unwrap()
    };

    let r = upload(include_bytes!("fixtures/manual.pdf")).await;
    assert_eq!(r.status(), 200);
    let r: Value = r.json().await.unwrap();
    assert_eq!(r["title"], "Drone");
    assert_eq!(r["pages"], json!({"total": 3, "without_text": 0}));

    let q = json!({"question": "How often does the Zephyr drone need maintenance?"});
    let a: Value = http.post(format!("{base}/query")).json(&q).send().await.unwrap().json().await.unwrap();
    let s = a["sources"].as_array().unwrap().iter().find(|s| s["text"].as_str().unwrap().contains("90 days")).unwrap();
    assert_eq!(s["pages"], json!([2, 2]), "{a}");

    assert_eq!(upload(b"not a pdf").await.status(), 400);
}

#[tokio::test]
async fn api_requires_key_when_configured() {
    let _db = DB.lock().await;
    let Some(rag) = setup(&[("API_KEY", "s3cret")]).await else { return };
    let state = Arc::new(AppState { rag, metrics: None, query_slots: Semaphore::new(2) });
    let base = start(api::router(state)).await;
    let http = reqwest::Client::new();

    assert_eq!(http.get(format!("{base}/health")).send().await.unwrap().status(), 200);
    assert_eq!(http.get(format!("{base}/stats")).send().await.unwrap().status(), 401);
    let wrong = http.get(format!("{base}/stats")).bearer_auth("nope").send().await.unwrap();
    assert_eq!(wrong.status(), 401);
    let ok = http.get(format!("{base}/stats")).bearer_auth("s3cret").send().await.unwrap();
    assert_eq!(ok.status(), 200);

    let bad =
        http.post(format!("{base}/query")).bearer_auth("s3cret").json(&json!({"question": "  "})).send().await.unwrap();
    assert_eq!(bad.status(), 400);
    let missing = http.delete(format!("{base}/documents/does-not-exist")).bearer_auth("s3cret").send().await.unwrap();
    assert_eq!(missing.status(), 404);
}
