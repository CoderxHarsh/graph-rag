//! Ingestion and grounded question answering.

use crate::{
    chunker::{self, Chunk},
    config::{Config, RerankMode, VerifyMode, Weights},
    entity::{self, Extraction, LocalEntity},
    graph::{Candidate, DocumentInfo, Fact, NewChunk, NewDocument, NewEntity, Store},
    llm::LlmClient,
    rerank::{self, Features, Scored},
    verify::{self, REFUSAL, Verification},
};
use anyhow::{Result, bail};
use futures::{StreamExt, TryStreamExt, stream};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::time::Instant;
use tokio::sync::mpsc;

pub struct Rag {
    pub cfg: Config,
    pub store: Store,
    pub llm: LlmClient,
    http: reqwest::Client,
}

/// Wall-clock time per pipeline stage, also exported as the `rag_stage_seconds` histogram.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Timings(pub Vec<StageTiming>);

#[derive(Debug, Clone, Serialize)]
pub struct StageTiming {
    pub stage: &'static str,
    pub ms: f64,
}

impl Timings {
    fn record(&mut self, stage: &'static str, start: Instant) {
        let secs = start.elapsed().as_secs_f64();
        metrics::histogram!("rag_stage_seconds", "stage" => stage).record(secs);
        self.0.push(StageTiming { stage, ms: (secs * 10_000.0).round() / 10.0 });
    }
}

#[derive(Serialize)]
pub struct IngestResult {
    pub document_id: String,
    pub title: String,
    /// true when identical text was already ingested; nothing was written
    pub duplicate: bool,
    pub chunks: usize,
    pub entities: usize,
    pub relations: usize,
    /// surface forms merged into another entity (within the document or with existing ones)
    pub merged_entities: usize,
    /// PDFs only: total pages, and how many had no text layer (scanned images)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<PageCount>,
    pub timings_ms: Timings,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct PageCount {
    pub total: usize,
    pub without_text: usize,
}

/// Per-request overrides of the retrieval/answer configuration (used by the ablation eval).
#[derive(Debug, Clone, Default, Deserialize)]
pub struct QueryOptions {
    pub top_k: Option<usize>,
    pub fulltext: Option<bool>,
    pub graph: Option<bool>,
    pub rerank: Option<RerankMode>,
    pub min_score: Option<f64>,
    pub verify: Option<VerifyMode>,
    pub weights: Option<Weights>,
}

/// The effective configuration of one query.
#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub top_k: usize,
    pub fulltext: bool,
    pub graph: bool,
    pub rerank: RerankMode,
    pub min_score: f64,
    pub verify: VerifyMode,
    pub weights: Weights,
}

#[derive(Debug, Clone, Serialize)]
pub struct Source {
    pub n: usize,
    pub document: String,
    pub chunk_id: String,
    pub chunk_index: i64,
    /// first and last page (1-based), for PDFs
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pages: Option<(i64, i64)>,
    pub score: f64,
    pub via_graph: bool,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Answer {
    pub answer: String,
    pub refused: bool,
    /// true only when the answer was generated from retrieved context and every kept sentence is supported
    pub grounded: bool,
    /// why the answer is a refusal: `low_relevance` (gate), `model_declined`, `unsupported` (verification)
    pub refusal_reason: Option<&'static str>,
    pub sources: Vec<Source>,
    pub graph_facts: Vec<Fact>,
    /// sentences removed by verification
    pub unsupported_claims: Vec<String>,
    /// sentences whose citation was added or corrected by verification
    pub citations_repaired: usize,
    pub timings_ms: Timings,
    pub plan: Plan,
}

/// Events of `/query/stream`.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum StreamEvent {
    Sources {
        sources: Vec<Source>,
        graph_facts: Vec<Fact>,
    },
    Token {
        text: String,
    },
    /// the verified answer; replaces the streamed text (which is unverified)
    Done {
        answer: Box<Answer>,
    },
    Error {
        message: String,
    },
}

/// A candidate with its features, for `/retrieve` (weight tuning and debugging).
#[derive(Debug, Clone, Serialize)]
pub struct DebugCandidate {
    pub id: String,
    pub document: String,
    pub text: String,
    pub fusion_rank: usize,
    pub vector_rank: Option<usize>,
    pub fulltext_rank: Option<usize>,
    pub via_graph: bool,
    pub features: Features,
    pub score: f64,
}

// The type list is kept out of the JSON example: with it inline ("PERSON|ORGANIZATION|...")
// llama3.2 sometimes looped on the enumeration until it hit the token limit (decisions.md 3.9).
pub const EXTRACT_SYSTEM: &str = "Extract a knowledge graph from the text. Reply with JSON only, in this shape: \
    {\"entities\": [{\"name\": \"Ada Lovelace\", \"type\": \"PERSON\"}, {\"name\": \"Analytical Engine\", \"type\": \"PRODUCT\"}], \
    \"relations\": [{\"source\": \"Ada Lovelace\", \"relation\": \"wrote programs for\", \"target\": \"Analytical Engine\"}]}. \
    The type of an entity is one word from: PERSON, ORGANIZATION, PRODUCT, PLACE, TECHNOLOGY, EVENT, CONCEPT, OTHER. \
    Entities are specific named people, organizations, products, places, technologies, events or concepts, \
    written exactly as they appear in the text; list each entity once. Relations are short verb phrases that \
    only state what the text says; source and target are entities or values from the text. Make every relation \
    self-contained by naming its specific subject (\"Pixie\" -[has warranty of]-> \"12 months\", not \
    \"warranty\" -[is]-> \"12 months\"). Do not invent anything. If nothing applies return empty lists.";

const ANSWER_SYSTEM: &str = "You answer questions using ONLY the numbered context passages and graph facts below.\n\
    Rules:\n\
    1. Never use outside knowledge.\n\
    2. After every sentence put the number of the passage that supports it, like [1] or [2][3]. \
    Example: \"The device weighs 2 kg [3].\"\n\
    3. A question may need facts from several passages: connect them (an entity described in one passage \
    can be the subject of another) and cite all of them.\n\
    4. If passages disagree, say so and cite each side.\n\
    5. If the passages do not contain the answer, reply exactly: I don't know based on the provided documents.\n\
    6. If they only partly answer, answer the supported part and say what is missing.\n\
    Answer directly in one to three sentences.";

const VERIFY_SYSTEM: &str = "You check whether claims are supported by source passages. For each numbered claim \
    answer true only if the passages state it (paraphrase is fine, combining two passages is fine), false if \
    the passages do not say it or contradict it. Reply with JSON only: {\"supported\": [true, false, ...]} \
    with exactly one value per claim, in order.";

fn content_hash(text: &str) -> String {
    let canonical = text.split_whitespace().collect::<Vec<_>>().join(" ");
    Sha256::digest(canonical.as_bytes()).iter().map(|b| format!("{b:02x}")).collect()
}

impl Rag {
    /// Connect to Neo4j, probe the embedding dimension and make sure the schema exists.
    pub async fn new(cfg: Config) -> Result<Self> {
        let llm = LlmClient::new(&cfg)?;
        let store = Store::connect(&cfg.neo4j_uri, &cfg.neo4j_user, &cfg.neo4j_password).await?;
        let dim = llm.embed_one("dimension probe").await?.len();
        store.init_schema(dim).await?;
        tracing::info!(dim, model = %cfg.embed_model, "schema ready");
        let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(cfg.llm_timeout_secs)).build()?;
        Ok(Self { cfg, store, llm, http })
    }

    async fn embed_all(&self, inputs: Vec<String>) -> Result<Vec<Vec<f64>>> {
        let batches: Vec<Vec<String>> = inputs.chunks(32).map(<[String]>::to_vec).collect();
        let out: Vec<Vec<Vec<f64>>> =
            stream::iter(batches).map(|b| async move { self.llm.embed(&b).await }).buffered(2).try_collect().await?;
        Ok(out.into_iter().flatten().collect())
    }

    pub async fn ingest(&self, title: &str, text: &str) -> Result<IngestResult> {
        let chunk = || chunker::chunk_text(text, self.cfg.chunk_size, self.cfg.chunk_overlap);
        self.ingest_chunks(title, content_hash(text), chunk).await
    }

    /// Ingest a paged document (a PDF); its chunks remember the pages they come from.
    pub async fn ingest_pages(&self, title: &str, pages: &[String]) -> Result<IngestResult> {
        let chunk = || chunker::chunk_pages(pages, self.cfg.chunk_size, self.cfg.chunk_overlap);
        let mut r = self.ingest_chunks(title, content_hash(&pages.join(" ")), chunk).await?;
        let without_text = pages.iter().filter(|p| p.trim().is_empty()).count();
        r.pages = Some(PageCount { total: pages.len(), without_text });
        Ok(r)
    }

    async fn ingest_chunks(
        &self,
        title: &str,
        hash: String,
        chunk: impl FnOnce() -> Vec<Chunk>,
    ) -> Result<IngestResult> {
        let total = Instant::now();
        let mut t = Timings::default();
        if let Some(doc) = self.store.find_by_hash(&hash).await? {
            return Ok(IngestResult {
                document_id: doc.id,
                title: doc.title,
                duplicate: true,
                chunks: doc.chunks as usize,
                entities: 0,
                relations: 0,
                merged_entities: 0,
                pages: None,
                timings_ms: t,
            });
        }

        let s = Instant::now();
        let (chunks, pages): (Vec<String>, Vec<_>) = chunk().into_iter().map(|c| (c.text, c.pages)).unzip();
        t.record("chunk", s);

        // embeddings carry the document title as context ("Pixie Drone Handbook\nIt weighs 1.2 kg.")
        let s = Instant::now();
        let inputs = chunks.iter().map(|c| format!("{}{title}\n{c}", self.cfg.embed_doc_prefix)).collect();
        let embeddings = self.embed_all(inputs).await?;
        t.record("embed", s);

        let s = Instant::now();
        let extractions: Vec<Extraction> = if self.cfg.extract_entities {
            stream::iter(chunks.clone())
                .map(|c| async move { self.extract(title, &c).await })
                .buffered(self.cfg.extract_concurrency)
                .collect()
                .await
        } else {
            vec![Extraction::default(); chunks.len()]
        };
        t.record("extract", s);

        let s = Instant::now();
        let resolved = self.resolve(&extractions).await?;
        t.record("resolve", s);

        let doc_id = uuid::Uuid::new_v4().to_string();
        let new_chunks: Vec<NewChunk> = chunks
            .into_iter()
            .zip(pages)
            .zip(embeddings)
            .map(|((text, pages), embedding)| NewChunk { id: uuid::Uuid::new_v4().to_string(), text, pages, embedding })
            .collect();
        let canon = |name: &str| {
            let k = entity::norm_entity(name);
            resolved.map.get(&k).cloned().unwrap_or(k)
        };
        let mut mentions = Vec::new();
        let mut relations = Vec::new();
        for (chunk, ex) in new_chunks.iter().zip(&extractions) {
            let mut seen = HashSet::new();
            for e in &ex.entities {
                let k = canon(&e.name);
                if !k.is_empty() && seen.insert(k.clone()) {
                    mentions.push((chunk.id.clone(), k));
                }
            }
            for (a, r, b) in &ex.relations {
                let (a, b) = (canon(a), canon(b));
                if a != b && !a.is_empty() && !b.is_empty() {
                    relations.push((chunk.id.clone(), a, r.clone(), b));
                }
            }
        }
        let (n_chunks, n_ent, n_rel) = (new_chunks.len(), resolved.entities.len(), relations.len());
        let s = Instant::now();
        self.store
            .save_document(&NewDocument {
                id: doc_id.clone(),
                title: title.to_string(),
                hash,
                chunks: new_chunks,
                entities: resolved.entities,
                mentions,
                relations,
            })
            .await?;
        t.record("store", s);
        t.record("total", total);
        metrics::counter!("rag_ingested_chunks_total").increment(n_chunks as u64);
        metrics::counter!("rag_ingested_documents_total").increment(1);
        Ok(IngestResult {
            document_id: doc_id,
            title: title.to_string(),
            duplicate: false,
            chunks: n_chunks,
            entities: n_ent,
            relations: n_rel,
            merged_entities: resolved.merged,
            pages: None,
            timings_ms: t,
        })
    }

    /// LLM entity/relation extraction. Failures degrade to "no graph data" for the
    /// chunk rather than failing the whole ingest.
    async fn extract(&self, title: &str, text: &str) -> Extraction {
        let input = format!("Document: {title}\n\n{text}");
        match self.llm.chat_schema(EXTRACT_SYSTEM, &input, entity::extraction_schema()).await {
            Ok(raw) => entity::parse_extraction(&raw, &input),
            Err(e) => {
                metrics::counter!("rag_extraction_failures_total").increment(1);
                tracing::warn!("entity extraction failed: {e:#}");
                Extraction::default()
            }
        }
    }

    /// Entity resolution for one document: merge surface forms within the document,
    /// then map onto existing entities (exact key, alias, or similar embedding + name rule).
    async fn resolve(&self, extractions: &[Extraction]) -> Result<Resolved> {
        let mut local: Vec<LocalEntity> = Vec::new();
        let mut index: HashMap<String, usize> = HashMap::new();
        for e in extractions.iter().flat_map(|x| &x.entities) {
            let key = entity::norm_entity(&e.name);
            if key.is_empty() {
                continue;
            }
            match index.get(&key) {
                Some(&i) if local[i].kind == "OTHER" => local[i].kind = e.kind.clone(),
                Some(_) => {}
                None => {
                    index.insert(key.clone(), local.len());
                    local.push(LocalEntity { key, label: e.name.clone(), kind: e.kind.clone(), embedding: vec![] });
                }
            }
        }
        if local.is_empty() {
            return Ok(Resolved::default());
        }
        let inputs = local.iter().map(|e| format!("{}{}", self.cfg.embed_doc_prefix, e.label)).collect();
        for (e, emb) in local.iter_mut().zip(self.embed_all(inputs).await?) {
            e.embedding = emb;
        }

        let threshold = self.cfg.entity_merge_threshold;
        let mut map = entity::resolve_local(&local, threshold);
        let canonical_local: Vec<&LocalEntity> = local.iter().filter(|e| !map.contains_key(&e.key)).collect();

        // match against the graph
        let keys: Vec<String> = canonical_local.iter().map(|e| e.key.clone()).collect();
        let existing = self.store.existing_keys(&keys).await?;
        let to_search: Vec<(String, Vec<f64>)> = canonical_local
            .iter()
            .filter(|e| !existing.contains_key(&e.key))
            .map(|e| (e.key.clone(), e.embedding.clone()))
            .collect();
        let similar = self.store.similar_entities(&to_search, 3).await?;
        let mut global: HashMap<String, String> = existing.into_iter().filter(|(k, v)| k != v).collect();
        for e in &canonical_local {
            let mut targets: Vec<&str> = similar
                .iter()
                .filter(|m| {
                    m.query_key == e.key
                        && m.score >= threshold
                        && entity::names_compatible(&e.key, &m.key, &e.kind, false)
                        && entity::types_compatible(&e.kind, &m.kind)
                })
                .map(|m| m.key.as_str())
                .collect();
            targets.dedup();
            if let [only] = targets[..] {
                global.insert(e.key.clone(), only.to_string());
            }
        }
        // compose: local merge first, then global
        for v in map.values_mut() {
            if let Some(g) = global.get(v) {
                *v = g.clone();
            }
        }
        for (k, v) in global {
            map.entry(k).or_insert(v);
        }

        let mut entities: Vec<NewEntity> = Vec::new();
        let mut pos: HashMap<String, usize> = HashMap::new();
        for e in &local {
            let canon = map.get(&e.key).cloned().unwrap_or_else(|| e.key.clone());
            let i = *pos.entry(canon.clone()).or_insert_with(|| {
                // canonical entry: prefer the local entity that *is* the canonical key
                let src = local.iter().find(|l| l.key == canon).unwrap_or(e);
                entities.push(NewEntity {
                    key: canon.clone(),
                    label: src.label.clone(),
                    kind: src.kind.clone(),
                    embedding: src.embedding.clone(),
                    aliases: vec![],
                });
                entities.len() - 1
            });
            if e.key != canon && !entities[i].aliases.contains(&e.key) {
                entities[i].aliases.push(e.key.clone());
            }
        }
        let merged = map.len();
        if merged > 0 {
            tracing::debug!(?map, "entity resolution");
        }
        Ok(Resolved { map, entities, merged })
    }

    pub fn plan(&self, o: &QueryOptions) -> Result<Plan> {
        let p = Plan {
            top_k: o.top_k.unwrap_or(self.cfg.rerank_top_n).clamp(1, 20),
            fulltext: o.fulltext.unwrap_or(self.cfg.use_fulltext),
            graph: o.graph.unwrap_or(self.cfg.use_graph),
            rerank: o.rerank.unwrap_or(self.cfg.rerank_mode),
            min_score: o.min_score.unwrap_or(self.cfg.min_score),
            verify: o.verify.unwrap_or(self.cfg.verify_mode),
            weights: o.weights.unwrap_or(self.cfg.weights),
        };
        if p.rerank == RerankMode::Cross && self.cfg.rerank_url.is_none() {
            bail!("rerank=cross needs RERANK_URL to be configured");
        }
        if !(0.0..=1.0).contains(&p.min_score) {
            bail!("min_score must be in [0, 1]");
        }
        Ok(p)
    }

    /// First-stage retrieval, graph expansion and scoring of every candidate (ordered by the plan).
    async fn candidates(&self, question: &str, plan: &Plan, t: &mut Timings) -> Result<Vec<Scored>> {
        let s = Instant::now();
        let q_emb = self.llm.embed_one(&format!("{}{question}", self.cfg.embed_query_prefix)).await?;
        t.record("embed_query", s);

        let s = Instant::now();
        let ft = async {
            if plan.fulltext { self.store.fulltext_search(question, self.cfg.fulltext_k).await } else { Ok(vec![]) }
        };
        let (vector, fulltext) = tokio::try_join!(self.store.vector_search(&q_emb, self.cfg.vector_k), ft)?;
        let mut candidates = rerank::fuse(vector, fulltext);
        candidates.truncate(self.cfg.vector_k.max(self.cfg.fulltext_k));
        t.record("retrieve", s);

        if plan.graph {
            let s = Instant::now();
            let seeds: Vec<String> = candidates.iter().take(plan.top_k.max(3)).map(|c| c.id.clone()).collect();
            let known: HashSet<String> = candidates.iter().map(|c| c.id.clone()).collect();
            let expanded = self.store.expand(&seeds, self.cfg.graph_expand_limit, self.cfg.graph_max_degree).await?;
            candidates.extend(expanded.into_iter().filter(|c: &Candidate| !known.contains(&c.id)));
            t.record("graph_expand", s);
        }

        let s = Instant::now();
        let scored = rerank::score(question, &q_emb, candidates, &plan.weights, plan.rerank != RerankMode::None);
        t.record("score", s);
        Ok(scored)
    }

    async fn select(&self, question: &str, plan: &Plan, t: &mut Timings) -> Result<Vec<Scored>> {
        let mut ranked = self.candidates(question, plan, t).await?;
        match plan.rerank {
            RerankMode::Llm => {
                let s = Instant::now();
                ranked.truncate(plan.top_k * 2);
                ranked = rerank::llm_rerank(&self.llm, question, ranked).await?;
                t.record("rerank_llm", s);
            }
            RerankMode::Cross => {
                let s = Instant::now();
                ranked.truncate(plan.top_k * 3);
                let url = self.cfg.rerank_url.as_deref().unwrap_or_default();
                ranked = rerank::cross_rerank(&self.http, url, question, ranked).await?;
                t.record("rerank_cross", s);
            }
            RerankMode::None | RerankMode::Hybrid => {}
        }
        // drop clearly irrelevant passages so they don't distract the model
        ranked.retain(|s| s.score >= plan.min_score * 0.5);
        ranked.truncate(plan.top_k);
        Ok(ranked)
    }

    pub async fn answer(&self, question: &str, opts: &QueryOptions) -> Result<Answer> {
        self.answer_with(question, opts, None).await
    }

    /// Answer, optionally streaming retrieval results and generated tokens to `events`.
    pub async fn answer_with(
        &self,
        question: &str,
        opts: &QueryOptions,
        events: Option<&mpsc::Sender<StreamEvent>>,
    ) -> Result<Answer> {
        let total = Instant::now();
        let plan = self.plan(opts)?;
        let mut t = Timings::default();
        let ranked = self.select(question, &plan, &mut t).await?;

        // gate: refuse rather than guess when nothing relevant was found
        let best = ranked.iter().map(|s| s.score).fold(0.0, f64::max);
        if best < plan.min_score {
            tracing::info!(best, min = plan.min_score, "below relevance threshold, refusing");
            t.record("total", total);
            return Ok(self.finish(refusal("low_relevance", vec![], vec![], t, plan)));
        }

        let sources: Vec<Source> = ranked
            .iter()
            .enumerate()
            .map(|(i, s)| Source {
                n: i + 1,
                document: s.chunk.doc.clone(),
                chunk_id: s.chunk.id.clone(),
                chunk_index: s.chunk.index,
                pages: s.chunk.pages,
                score: (s.score * 1000.0).round() / 1000.0,
                via_graph: s.chunk.via_graph,
                text: s.chunk.text.clone(),
            })
            .collect();
        let s = Instant::now();
        let ids: Vec<String> = sources.iter().map(|s| s.chunk_id.clone()).collect();
        let mut facts = self.store.facts_for(&ids, 30).await?;
        for f in &mut facts {
            f.passage = sources.iter().find(|s| s.chunk_id == f.chunk_id).map(|s| s.n);
        }
        t.record("facts", s);
        if let Some(tx) = events {
            let _ = tx.send(StreamEvent::Sources { sources: sources.clone(), graph_facts: facts.clone() }).await;
        }

        // generate from numbered context only
        let mut prompt = String::from("Context passages:\n");
        for s in &sources {
            prompt.push_str(&format!("[{}] ({}) {}\n\n", s.n, s.document, s.text));
        }
        if !facts.is_empty() {
            prompt.push_str("Graph facts (extracted from the passages above; cite the passage, not the fact):\n");
            for f in &facts {
                let from = f.passage.map(|n| format!(" (from [{n}])")).unwrap_or_default();
                prompt.push_str(&format!("- {} -[{}]-> {}{from}\n", f.source, f.relation, f.target));
            }
        }
        prompt.push_str(&format!("\nQuestion: {question}"));

        let s = Instant::now();
        let raw = match events {
            None => self.llm.chat(ANSWER_SYSTEM, &prompt, false).await?,
            Some(tx) => {
                let (tok_tx, mut tok_rx) = mpsc::channel::<String>(64);
                let out = tx.clone();
                let fwd = tokio::spawn(async move {
                    while let Some(text) = tok_rx.recv().await {
                        let _ = out.send(StreamEvent::Token { text }).await;
                    }
                });
                let raw = self.llm.chat_stream(ANSWER_SYSTEM, &prompt, &tok_tx).await;
                drop(tok_tx);
                let _ = fwd.await;
                raw?
            }
        };
        t.record("generate", s);

        // verify every sentence against the passages it cites
        let s = Instant::now();
        let passages: Vec<String> = sources.iter().map(|s| format!("{} {}", s.document, s.text)).collect();
        let mut v = verify::verify(question, &raw, &passages, plan.verify != VerifyMode::Off);
        if plan.verify == VerifyMode::Llm && !v.refused {
            v = self.llm_verify(question, v, &passages).await;
        }
        t.record("verify", s);
        t.record("total", total);

        if v.refused {
            let reason = if verify::is_refusal(&raw) { "model_declined" } else { "unsupported" };
            return Ok(self.finish(refusal(reason, sources, facts, t, plan).with_unsupported(v.unsupported)));
        }
        Ok(self.finish(Answer {
            answer: v.answer,
            refused: false,
            grounded: true,
            refusal_reason: None,
            sources,
            graph_facts: facts,
            unsupported_claims: v.unsupported,
            citations_repaired: v.repaired,
            timings_ms: t,
            plan,
        }))
    }

    fn finish(&self, a: Answer) -> Answer {
        let outcome = a.refusal_reason.unwrap_or("answered");
        metrics::counter!("rag_queries_total", "outcome" => outcome).increment(1);
        metrics::counter!("rag_unsupported_claims_total").increment(a.unsupported_claims.len() as u64);
        a
    }

    /// Second opinion on the sentences that survived lexical verification.
    async fn llm_verify(&self, question: &str, v: Verification, passages: &[String]) -> Verification {
        let claims = verify::claims(&v.answer);
        if claims.is_empty() {
            return v;
        }
        let ctx: String = passages.iter().enumerate().map(|(i, p)| format!("[{}] {p}\n", i + 1)).collect();
        let list: String = claims.iter().enumerate().map(|(i, c)| format!("{}. {}\n", i + 1, c.text)).collect();
        let user = format!("Passages:\n{ctx}\nClaims:\n{list}");
        let verdicts: Option<Vec<bool>> = match self.llm.chat(VERIFY_SYSTEM, &user, true).await {
            Ok(raw) => serde_json::from_str::<serde_json::Value>(&raw).ok().and_then(|j| {
                j["supported"].as_array().map(|a| a.iter().map(|b| b.as_bool().unwrap_or(true)).collect())
            }),
            Err(e) => {
                tracing::warn!("llm verification failed, keeping lexical result: {e:#}");
                None
            }
        };
        let Some(verdicts) = verdicts.filter(|x| x.len() == claims.len()) else { return v };
        let mut unsupported = v.unsupported.clone();
        let mut kept = Vec::new();
        for (c, ok) in claims.iter().zip(verdicts) {
            if ok || c.absence {
                let marks: String = c.cites.iter().map(|k| format!("[{k}]")).collect();
                kept.push(if marks.is_empty() { c.text.clone() } else { format!("{} {marks}", c.text) });
            } else {
                unsupported.push(c.text.clone());
            }
        }
        // re-run the lexical pass on what is left to rebuild citations/refusal consistently
        let mut out = verify::verify(question, &kept.join(" "), passages, true);
        out.unsupported = unsupported;
        out.repaired = v.repaired;
        out
    }

    /// All candidates with their features, before truncation (for tuning and debugging).
    pub async fn debug_retrieve(&self, question: &str, opts: &QueryOptions) -> Result<Vec<DebugCandidate>> {
        let plan = self.plan(opts)?;
        let scored = self.candidates(question, &plan, &mut Timings::default()).await?;
        Ok(scored
            .into_iter()
            .map(|s| DebugCandidate {
                id: s.chunk.id,
                document: s.chunk.doc,
                text: s.chunk.text,
                fusion_rank: s.fusion_rank,
                vector_rank: s.chunk.vector_rank,
                fulltext_rank: s.chunk.fulltext_rank,
                via_graph: s.chunk.via_graph,
                features: s.features,
                score: s.score,
            })
            .collect())
    }

    pub async fn documents(&self) -> Result<Vec<DocumentInfo>> {
        self.store.list_documents().await
    }
}

#[derive(Default)]
struct Resolved {
    /// surface key -> canonical key, for merged keys only
    map: HashMap<String, String>,
    entities: Vec<NewEntity>,
    merged: usize,
}

fn refusal(reason: &'static str, sources: Vec<Source>, facts: Vec<Fact>, t: Timings, plan: Plan) -> Answer {
    Answer {
        answer: REFUSAL.into(),
        refused: true,
        grounded: false,
        refusal_reason: Some(reason),
        sources,
        graph_facts: facts,
        unsupported_claims: vec![],
        citations_repaired: 0,
        timings_ms: t,
        plan,
    }
}

impl Answer {
    fn with_unsupported(mut self, u: Vec<String>) -> Self {
        self.unsupported_claims = u;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_ignores_whitespace_differences() {
        assert_eq!(content_hash("a  b\n\nc"), content_hash("a b c"));
        assert_ne!(content_hash("a b c"), content_hash("a b d"));
    }
}
