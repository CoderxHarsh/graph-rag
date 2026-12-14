//! Candidate fusion and re-ranking.
//!
//! Stage 1 (`fuse`): Reciprocal Rank Fusion of the vector and fulltext lists, so a
//!   chunk found by both ranks above one found by only one.
//! Stage 2 (`score`): rescore every candidate against the query with signals the
//!   first-stage retrievers don't combine:
//!     - cosine:   cosine(query, chunk) from the stored embedding
//!     - bm25:     BM25 over the candidate set, normalised by the best candidate
//!     - coverage: share of distinct query terms present in the chunk
//!     - graph:    1 when the chunk was reached through the graph
//!   `score = w · features`, clipped to [0,1]; it is what the refusal gate uses in
//!   every rerank mode, so ablation rows differ only in what is retrieved and how
//!   it is ordered. Weights come from `RERANK_WEIGHTS` (tuned with `eval --tune`).
//! Stage 3 (optional): an LLM judge (`llm_rerank`) or a cross-encoder
//!   (`cross_rerank`) is blended 50/50 with the hybrid score.

use crate::config::Weights;
use crate::graph::Candidate;
use crate::llm::LlmClient;
use anyhow::{Context, Result};
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Features {
    pub cosine: f64,
    pub bm25: f64,
    pub coverage: f64,
    pub graph: f64,
}

impl Features {
    pub fn score(&self, w: &Weights) -> f64 {
        (w.cosine * self.cosine + w.bm25 * self.bm25 + w.coverage * self.coverage + w.graph * self.graph)
            .clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone)]
pub struct Scored {
    pub chunk: Candidate,
    pub features: Features,
    /// position after fusion (graph-expanded chunks come after all retrieved ones)
    pub fusion_rank: usize,
    pub score: f64,
}

const RRF_K: f64 = 60.0;

pub fn fuse(vector: Vec<Candidate>, fulltext: Vec<Candidate>) -> Vec<Candidate> {
    let mut by_id: HashMap<String, Candidate> = HashMap::new();
    for c in vector.into_iter().chain(fulltext) {
        by_id
            .entry(c.id.clone())
            .and_modify(|e| {
                e.vector_rank = e.vector_rank.or(c.vector_rank);
                e.fulltext_rank = e.fulltext_rank.or(c.fulltext_rank);
            })
            .or_insert(c);
    }
    let rrf = |c: &Candidate| {
        c.vector_rank.map_or(0.0, |r| 1.0 / (RRF_K + r as f64 + 1.0))
            + c.fulltext_rank.map_or(0.0, |r| 1.0 / (RRF_K + r as f64 + 1.0))
    };
    let mut v: Vec<Candidate> = by_id.into_values().collect();
    // tie-break on id so runs are reproducible
    v.sort_by(|a, b| rrf(b).total_cmp(&rrf(a)).then_with(|| a.id.cmp(&b.id)));
    v
}

pub fn tokenize(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .map(str::to_lowercase)
        .filter(|w| w.chars().count() > 2 && !STOPWORDS.contains(&w.as_str()))
        .collect()
}

const STOPWORDS: &[&str] = &[
    "the", "and", "for", "are", "was", "were", "with", "that", "this", "from", "what", "which", "who", "how", "does",
    "did", "has", "have", "had", "not", "but", "you", "your", "can", "will", "its", "into", "than", "then", "them",
    "they", "their", "about", "when", "where", "why", "there", "these", "those", "been", "being", "also", "any", "all",
    "our", "his", "her", "she", "him", "whose", "whom", "much", "many", "both",
];

pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let (mut dot, mut na, mut nb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 { 0.0 } else { dot / (na.sqrt() * nb.sqrt()) }
}

/// Compute features for every candidate (input order = fusion order).
pub fn features(query: &str, query_emb: &[f64], candidates: &[Candidate]) -> Vec<Features> {
    if candidates.is_empty() {
        return vec![];
    }
    let q_terms: Vec<String> = {
        let mut seen = HashSet::new();
        tokenize(query).into_iter().filter(|t| seen.insert(t.clone())).collect()
    };
    // the document title is part of what a chunk is about ("Pixie Drone Handbook")
    let docs: Vec<Vec<String>> = candidates.iter().map(|c| tokenize(&format!("{} {}", c.doc, c.text))).collect();
    let n = docs.len() as f64;
    let avg_len = (docs.iter().map(Vec::len).sum::<usize>() as f64 / n).max(1.0);
    let df: HashMap<&str, f64> =
        q_terms.iter().map(|t| (t.as_str(), docs.iter().filter(|d| d.contains(t)).count() as f64)).collect();

    let (k1, b) = (1.5, 0.75);
    let bm25: Vec<f64> = docs
        .iter()
        .map(|d| {
            q_terms
                .iter()
                .map(|t| {
                    let tf = d.iter().filter(|w| *w == t).count() as f64;
                    if tf == 0.0 {
                        return 0.0;
                    }
                    let df = df[t.as_str()];
                    let idf = ((n - df + 0.5) / (df + 0.5) + 1.0).ln();
                    idf * tf * (k1 + 1.0) / (tf + k1 * (1.0 - b + b * d.len() as f64 / avg_len))
                })
                .sum()
        })
        .collect();
    let bm25_max = bm25.iter().cloned().fold(0.0, f64::max);

    candidates
        .iter()
        .zip(docs.iter().zip(bm25))
        .map(|(c, (d, bm))| Features {
            cosine: cosine(query_emb, &c.embedding).max(0.0),
            bm25: if bm25_max > 0.0 { bm / bm25_max } else { 0.0 },
            coverage: if q_terms.is_empty() {
                0.0
            } else {
                q_terms.iter().filter(|t| d.contains(t)).count() as f64 / q_terms.len() as f64
            },
            graph: if c.via_graph { 1.0 } else { 0.0 },
        })
        .collect()
}

/// Score candidates. With `reorder` false the fusion order is kept (rerank "none").
pub fn score(query: &str, query_emb: &[f64], candidates: Vec<Candidate>, w: &Weights, reorder: bool) -> Vec<Scored> {
    let feats = features(query, query_emb, &candidates);
    let mut out: Vec<Scored> = candidates
        .into_iter()
        .zip(feats)
        .enumerate()
        .map(|(i, (chunk, f))| Scored { chunk, score: f.score(w), features: f, fusion_rank: i })
        .collect();
    if reorder {
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.fusion_rank.cmp(&b.fusion_rank)));
    }
    out
}

fn blend_and_sort(items: &mut [Scored], judged: &[f64]) {
    for (s, j) in items.iter_mut().zip(judged) {
        s.score = 0.5 * s.score + 0.5 * j.clamp(0.0, 1.0);
    }
    items.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.fusion_rank.cmp(&b.fusion_rank)));
}

/// Pointwise LLM relevance judging over the shortlist, in one call. Falls back to
/// the hybrid scores if the output can't be parsed.
pub async fn llm_rerank(llm: &LlmClient, query: &str, mut items: Vec<Scored>) -> Result<Vec<Scored>> {
    if items.is_empty() {
        return Ok(items);
    }
    let passages: String = items
        .iter()
        .enumerate()
        .map(|(i, s)| format!("[{i}] ({}) {}\n", s.chunk.doc, s.chunk.text.replace('\n', " ")))
        .collect();
    let system = "You judge search relevance. For each numbered passage, give an integer 0-10 for how \
        directly it contains information that answers the question (0 = irrelevant, 10 = fully answers). \
        Reply with JSON only: {\"scores\": [<int>, ...]} with exactly one score per passage, in order.";
    let user = format!("Question: {query}\n\nPassages:\n{passages}");
    let raw = llm.chat(system, &user, true).await?;
    let parsed: Option<Vec<f64>> = serde_json::from_str::<Value>(&raw)
        .ok()
        .and_then(|v| v["scores"].as_array().map(|a| a.iter().map(|j| j.as_f64().unwrap_or(0.0) / 10.0).collect()));
    match parsed {
        Some(j) if j.len() == items.len() => blend_and_sort(&mut items, &j),
        _ => tracing::warn!("llm rerank output unusable, keeping hybrid scores"),
    }
    Ok(items)
}

/// Cross-encoder re-ranking through a text-embeddings-inference server
/// (`POST {url}/rerank {query, texts}` -> `[{index, score}]`, scores in [0,1]).
pub async fn cross_rerank(
    http: &reqwest::Client,
    url: &str,
    query: &str,
    mut items: Vec<Scored>,
) -> Result<Vec<Scored>> {
    if items.is_empty() {
        return Ok(items);
    }
    let texts: Vec<String> = items.iter().map(|s| format!("{}\n{}", s.chunk.doc, s.chunk.text)).collect();
    let resp: Value = http
        .post(format!("{}/rerank", url.trim_end_matches('/')))
        .json(&json!({ "query": query, "texts": texts, "truncate": true }))
        .send()
        .await
        .context("cross-encoder request")?
        .error_for_status()
        .context("cross-encoder status")?
        .json()
        .await?;
    let mut judged = vec![0.0; items.len()];
    for r in resp.as_array().context("cross-encoder: expected a JSON array")? {
        if let (Some(i), Some(s)) = (r["index"].as_u64(), r["score"].as_f64())
            && let Some(slot) = judged.get_mut(i as usize)
        {
            *slot = s;
        }
    }
    blend_and_sort(&mut items, &judged);
    Ok(items)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(id: &str, text: &str, emb: Vec<f64>) -> Candidate {
        Candidate {
            id: id.into(),
            doc: "d".into(),
            index: 0,
            pages: None,
            text: text.into(),
            embedding: emb,
            vector_rank: None,
            fulltext_rank: None,
            via_graph: false,
        }
    }

    #[test]
    fn fuse_prefers_chunks_found_by_both() {
        let mut a = cand("a", "x", vec![]);
        a.vector_rank = Some(1);
        let mut b = cand("b", "x", vec![]);
        b.vector_rank = Some(0);
        let mut a2 = cand("a", "x", vec![]);
        a2.fulltext_rank = Some(0);
        let fused = fuse(vec![b, a], vec![a2]);
        assert_eq!(fused[0].id, "a");
        assert_eq!(fused.len(), 2);
    }

    #[test]
    fn rerank_orders_by_relevance() {
        let q = [1.0, 0.0];
        let good = cand("good", "Rust ownership rules prevent data races", vec![0.9, 0.1]);
        let bad = cand("bad", "Bananas are yellow fruit", vec![0.0, 1.0]);
        let r = score("Rust ownership data races", &q, vec![bad, good], &Weights::default(), true);
        assert_eq!(r[0].chunk.id, "good");
        assert!(r[0].score > 0.5 && r[1].score < 0.2);
        assert_eq!(r[0].fusion_rank, 1);
    }

    #[test]
    fn no_reorder_keeps_fusion_order_but_scores() {
        let q = [1.0, 0.0];
        let bad = cand("bad", "Bananas", vec![0.0, 1.0]);
        let good = cand("good", "Rust ownership", vec![1.0, 0.0]);
        let r = score("Rust ownership", &q, vec![bad, good], &Weights::default(), false);
        assert_eq!(r[0].chunk.id, "bad");
        assert!(r[1].score > r[0].score);
    }

    #[test]
    fn weights_change_the_ranking() {
        let q = [1.0, 0.0];
        // semantically close but lexically unrelated vs. lexical match with weak embedding
        let sem = cand("sem", "memory safety guarantees", vec![1.0, 0.0]);
        let lex = cand("lex", "rust ownership", vec![0.3, 1.0]);
        let cos_only = Weights { cosine: 1.0, bm25: 0.0, coverage: 0.0, graph: 0.0 };
        let lex_only = Weights { cosine: 0.0, bm25: 0.5, coverage: 0.5, graph: 0.0 };
        assert_eq!(score("rust ownership", &q, vec![sem.clone(), lex.clone()], &cos_only, true)[0].chunk.id, "sem");
        assert_eq!(score("rust ownership", &q, vec![sem, lex], &lex_only, true)[0].chunk.id, "lex");
    }

    #[test]
    fn title_counts_for_lexical_match() {
        let mut c = cand("c", "It weighs 1.2 kg.", vec![]);
        c.doc = "Pixie Drone Handbook".into();
        let f = features("pixie weight", &[], &[c]);
        assert!(f[0].coverage > 0.0);
    }

    #[test]
    fn cosine_basics() {
        assert!((cosine(&[1.0, 0.0], &[1.0, 0.0]) - 1.0).abs() < 1e-9);
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 1.0]), 0.0);
        assert_eq!(cosine(&[], &[]), 0.0);
    }
}
