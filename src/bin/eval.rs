//! Black-box evaluation harness. Talks to a running graph-rag server over HTTP.
//!
//!   cargo run --release --bin eval -- [options]
//!
//!   --url URL            server (default http://127.0.0.1:8080)      --api-key KEY
//!   --dataset PATH       default eval/dataset.json                     --limit N   first N questions
//!   --top-k N            passages per answer (default 5)               --label TEXT
//!   --out PREFIX         writes PREFIX.md and PREFIX.json (default eval/results)
//!   --reset              delete every document through the API first
//!   --skip-ingest        corpus already ingested                       --force  ingest into a non-empty DB
//!   --ingest-concurrency N  documents ingested in parallel (default 1)
//!   --ablation           run each pipeline configuration on the same ingest and compare
//!   --configs a,b        ablation subset (vector,rrf,graph,hybrid,llm,cross,noverify)
//!   --judge MODEL        also grade answers with an LLM judge (Ollama model name)
//!   --judge-url URL      Ollama for the judge (default http://127.0.0.1:11434)
//!   --tune               grid-search re-ranking weights and MIN_SCORE on a dev split (no generation)
//!
//! Metrics
//!   retrieval (answerable): gold phrases found in the returned sources
//!     hit rate (all gold found), recall (share found), MRR (first source with gold)
//!   answer (answerable): every answer keyword appears in the answer (token match)
//!     citation faithfulness: a cited passage contains gold evidence
//!   refusal: unanswerable answered = hallucination; answerable refused = false refusal
//!   latency p50/p95 of /query round trips, mean time per pipeline stage

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    env,
    fmt::Write as _,
    time::Instant,
};

#[derive(Deserialize)]
struct Dataset {
    #[serde(default)]
    name: String,
    documents: Vec<Doc>,
    questions: Vec<Question>,
}

#[derive(Deserialize, Clone)]
struct Doc {
    title: String,
    text: String,
}

#[derive(Deserialize, Clone)]
struct Question {
    id: String,
    category: String,
    question: String,
    answerable: bool,
    #[serde(default)]
    gold_phrases: Vec<String>,
    /// every entry must appear in the answer; "a|b" means either a or b
    #[serde(default)]
    answer_keywords: Vec<String>,
    /// reference answer for the LLM judge (defaults to the keywords)
    #[serde(default)]
    reference: Option<String>,
}

#[derive(Serialize, Clone)]
struct Row {
    config: String,
    id: String,
    category: String,
    question: String,
    answerable: bool,
    answer: String,
    refused: bool,
    refusal_reason: Option<String>,
    latency_ms: u128,
    stages: BTreeMap<String, f64>,
    recall: Option<f64>,
    retrieval_hit: Option<bool>,
    reciprocal_rank: Option<f64>,
    answer_correct: Option<bool>,
    judge_correct: Option<bool>,
    cited_gold: Option<bool>,
    citations_repaired: u64,
    unsupported_claims: u64,
    pass: bool,
    error: Option<String>,
}

// ---------- text matching ----------

/// SQuAD-style normalisation: lowercase, punctuation removed (decimal points kept,
/// thousands separators dropped), articles removed, single spaces.
fn norm(s: &str) -> String {
    let chars: Vec<char> = s.to_lowercase().chars().collect();
    let digit = |i: Option<usize>| i.and_then(|i| chars.get(i)).is_some_and(|c| c.is_ascii_digit());
    let mut out = String::with_capacity(chars.len());
    for (i, &c) in chars.iter().enumerate() {
        let between_digits = digit(i.checked_sub(1)) && digit(Some(i + 1));
        match c {
            c if c.is_alphanumeric() || c.is_whitespace() => out.push(c),
            '.' if between_digits => out.push('.'),
            ',' if between_digits => {}
            '\'' | '\u{2019}' => {}
            _ => out.push(' '),
        }
    }
    out.split_whitespace().filter(|w| !matches!(*w, "a" | "an" | "the")).collect::<Vec<_>>().join(" ")
}

/// Token-boundary containment of a normalised phrase.
fn contains_phrase(hay: &str, phrase: &str) -> bool {
    let p = norm(phrase);
    !p.is_empty() && format!(" {} ", norm(hay)).contains(&format!(" {p} "))
}

fn keywords_ok(answer: &str, kws: &[String]) -> bool {
    kws.iter().all(|k| k.split('|').any(|alt| contains_phrase(answer, alt)))
}

/// `[n]` citation numbers in an answer.
fn citations(answer: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut rest = answer;
    while let Some(i) = rest.find('[') {
        rest = &rest[i + 1..];
        if let Some(j) = rest.find(']') {
            for p in rest[..j].split(',') {
                if let Ok(n) = p.trim().parse() {
                    out.push(n);
                }
            }
        }
    }
    out
}

fn percentile(sorted: &[u128], p: f64) -> u128 {
    if sorted.is_empty() {
        return 0;
    }
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn pct(n: usize, d: usize) -> String {
    if d == 0 { "n/a".into() } else { format!("{:.1}% ({n}/{d})", 100.0 * n as f64 / d as f64) }
}

fn pct_short(n: usize, d: usize) -> String {
    if d == 0 { "n/a".into() } else { format!("{:.1}%", 100.0 * n as f64 / d as f64) }
}

fn mean(v: impl Iterator<Item = f64>) -> Option<f64> {
    let v: Vec<f64> = v.collect();
    (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
}

fn stable_hash(s: &str) -> u64 {
    s.bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

// ---------- HTTP ----------

struct Client {
    http: reqwest::Client,
    url: String,
    key: Option<String>,
}

impl Client {
    fn req(&self, m: reqwest::Method, path: &str) -> reqwest::RequestBuilder {
        let r = self.http.request(m, format!("{}{path}", self.url));
        match &self.key {
            Some(k) => r.bearer_auth(k),
            None => r,
        }
    }
    async fn get(&self, path: &str) -> Result<Value> {
        Ok(self.req(reqwest::Method::GET, path).send().await?.error_for_status()?.json().await?)
    }
    async fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let r = self.req(reqwest::Method::POST, path).json(body).send().await?;
        let status = r.status();
        if !status.is_success() {
            bail!("{path} returned {status}: {}", r.text().await.unwrap_or_default());
        }
        Ok(r.json().await?)
    }
}

// ---------- configurations ----------

struct Config {
    key: &'static str,
    name: &'static str,
    options: Value,
}

fn configs() -> Vec<Config> {
    vec![
        Config {
            key: "vector",
            name: "Vector only",
            options: json!({"fulltext": false, "graph": false, "rerank": "none"}),
        },
        Config {
            key: "rrf",
            name: "+ fulltext (RRF)",
            options: json!({"fulltext": true, "graph": false, "rerank": "none"}),
        },
        Config {
            key: "graph",
            name: "+ graph expansion",
            options: json!({"fulltext": true, "graph": true, "rerank": "none"}),
        },
        Config {
            key: "hybrid",
            name: "+ hybrid re-rank (default)",
            options: json!({"fulltext": true, "graph": true, "rerank": "hybrid"}),
        },
        Config {
            key: "llm",
            name: "+ LLM re-rank",
            options: json!({"fulltext": true, "graph": true, "rerank": "llm"}),
        },
        Config {
            key: "cross",
            name: "+ cross-encoder re-rank",
            options: json!({"fulltext": true, "graph": true, "rerank": "cross"}),
        },
        Config { key: "noverify", name: "default, claim verification off", options: json!({"verify": "off"}) },
    ]
}

// ---------- scoring ----------

fn score(config: &str, q: &Question, resp: &Value, latency_ms: u128) -> Row {
    let answer = resp["answer"].as_str().unwrap_or_default().to_string();
    let refused = resp["refused"].as_bool().unwrap_or_else(|| answer.trim().starts_with("I don't know"));
    let sources: Vec<String> = resp["sources"]
        .as_array()
        .map(|a| a.iter().map(|s| s["text"].as_str().unwrap_or_default().to_string()).collect())
        .unwrap_or_default();
    let stages: BTreeMap<String, f64> = resp["timings_ms"]
        .as_array()
        .map(|a| a.iter().filter_map(|t| Some((t["stage"].as_str()?.to_string(), t["ms"].as_f64()?))).collect())
        .unwrap_or_default();

    let mut row = Row {
        config: config.to_string(),
        id: q.id.clone(),
        category: q.category.clone(),
        question: q.question.clone(),
        answerable: q.answerable,
        answer,
        refused,
        refusal_reason: resp["refusal_reason"].as_str().map(String::from),
        latency_ms,
        stages,
        recall: None,
        retrieval_hit: None,
        reciprocal_rank: None,
        answer_correct: None,
        judge_correct: None,
        cited_gold: None,
        citations_repaired: resp["citations_repaired"].as_u64().unwrap_or(0),
        unsupported_claims: resp["unsupported_claims"].as_array().map_or(0, |a| a.len() as u64),
        pass: false,
        error: None,
    };
    if !q.answerable {
        row.pass = refused;
        return row;
    }
    let has_gold = |s: &str| q.gold_phrases.iter().any(|g| contains_phrase(s, g));
    let found = q.gold_phrases.iter().filter(|g| sources.iter().any(|s| contains_phrase(s, g))).count();
    let n_gold = q.gold_phrases.len();
    row.recall = Some(if n_gold == 0 { 1.0 } else { found as f64 / n_gold as f64 });
    row.retrieval_hit = Some(found == n_gold);
    row.reciprocal_rank = Some(sources.iter().position(|s| has_gold(s)).map_or(0.0, |i| 1.0 / (i as f64 + 1.0)));
    let correct = !refused && keywords_ok(&row.answer, &q.answer_keywords);
    row.answer_correct = Some(correct);
    if !refused {
        row.cited_gold =
            Some(citations(&row.answer).iter().any(|&n| n >= 1 && sources.get(n - 1).is_some_and(|s| has_gold(s))));
    }
    row.pass = correct;
    row
}

async fn judge(http: &reqwest::Client, url: &str, model: &str, q: &Question, answer: &str) -> Result<bool> {
    let reference = q.reference.clone().unwrap_or_else(|| q.answer_keywords.join(", "));
    let system = "You grade answers to questions. Given the question, a reference answer and a candidate answer, \
        decide if the candidate gives the reference answer or an equivalent one. Extra correct detail is fine; \
        hedging that still states the answer is fine. A different answer, a missing answer or a refusal is \
        incorrect. Reply with JSON only: {\"correct\": true} or {\"correct\": false}.";
    let user = format!("Question: {}\nReference answer: {reference}\nCandidate answer: {answer}", q.question);
    let body = json!({
        "model": model, "stream": false, "format": "json", "options": {"temperature": 0},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    });
    let resp: Value = http.post(format!("{url}/api/chat")).json(&body).send().await?.error_for_status()?.json().await?;
    let content = resp["message"]["content"].as_str().unwrap_or_default();
    let content = content.rsplit("</think>").next().unwrap_or(content);
    let v: Value = serde_json::from_str(content.trim()).context("judge returned non-JSON")?;
    v["correct"].as_bool().context("judge JSON has no boolean 'correct'")
}

// ---------- reporting ----------

#[derive(Default)]
struct Summary {
    n: usize,
    passed: usize,
    answerable: usize,
    unanswerable: usize,
    hit: usize,
    recall: Option<f64>,
    mrr: Option<f64>,
    correct: usize,
    judged: usize,
    judge_correct: usize,
    judge_agree: usize,
    answered: usize,
    cited_gold: usize,
    false_refusals: usize,
    hallucinations: usize,
    repaired: u64,
    unsupported: u64,
    p50: u128,
    p95: u128,
    stages: BTreeMap<String, f64>,
    errors: usize,
    by_category: BTreeMap<String, (usize, usize)>,
}

fn summarize(rows: &[Row]) -> Summary {
    let ok: Vec<&Row> = rows.iter().filter(|r| r.error.is_none()).collect();
    let ans: Vec<&&Row> = ok.iter().filter(|r| r.answerable).collect();
    let unans: Vec<&&Row> = ok.iter().filter(|r| !r.answerable).collect();
    let mut lat: Vec<u128> = ok.iter().map(|r| r.latency_ms).collect();
    lat.sort();
    let mut stage_sum: BTreeMap<String, (f64, usize)> = BTreeMap::new();
    for r in &ok {
        for (k, v) in &r.stages {
            let e = stage_sum.entry(k.clone()).or_default();
            e.0 += v;
            e.1 += 1;
        }
    }
    let mut by_category: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for r in &ok {
        let e = by_category.entry(r.category.clone()).or_default();
        e.0 += r.pass as usize;
        e.1 += 1;
    }
    let judged: Vec<&&&Row> = ans.iter().filter(|r| r.judge_correct.is_some()).collect();
    Summary {
        n: ok.len(),
        passed: ok.iter().filter(|r| r.pass).count(),
        answerable: ans.len(),
        unanswerable: unans.len(),
        hit: ans.iter().filter(|r| r.retrieval_hit == Some(true)).count(),
        recall: mean(ans.iter().filter_map(|r| r.recall)),
        mrr: mean(ans.iter().filter_map(|r| r.reciprocal_rank)),
        correct: ans.iter().filter(|r| r.answer_correct == Some(true)).count(),
        judged: judged.len(),
        judge_correct: judged.iter().filter(|r| r.judge_correct == Some(true)).count(),
        judge_agree: judged.iter().filter(|r| r.judge_correct == r.answer_correct).count(),
        answered: ans.iter().filter(|r| r.cited_gold.is_some()).count(),
        cited_gold: ans.iter().filter(|r| r.cited_gold == Some(true)).count(),
        false_refusals: ans.iter().filter(|r| r.refused).count(),
        hallucinations: unans.iter().filter(|r| !r.refused).count(),
        repaired: ok.iter().map(|r| r.citations_repaired).sum(),
        unsupported: ok.iter().map(|r| r.unsupported_claims).sum(),
        p50: percentile(&lat, 0.5),
        p95: percentile(&lat, 0.95),
        stages: stage_sum.into_iter().map(|(k, (s, n))| (k, s / n as f64)).collect(),
        errors: rows.len() - ok.len(),
        by_category,
    }
}

fn detail(o: &mut String, title: &str, rows: &[Row]) {
    let s = summarize(rows);
    let _ = writeln!(o, "\n### {title}\n");
    if s.errors > 0 {
        let _ = writeln!(o, "**{} request(s) failed and are excluded from the metrics.**\n", s.errors);
    }
    let _ = writeln!(o, "| Metric | Value |\n|---|---|");
    let _ = writeln!(o, "| **Overall accuracy** (correct answer, or correct refusal) | {} |", pct(s.passed, s.n));
    let _ = writeln!(o, "| Retrieval hit rate (all gold evidence retrieved) | {} |", pct(s.hit, s.answerable));
    let _ = writeln!(
        o,
        "| Retrieval recall (avg gold evidence found) | {} |",
        s.recall.map_or("n/a".into(), |m| format!("{m:.3}"))
    );
    let _ = writeln!(o, "| MRR | {} |", s.mrr.map_or("n/a".into(), |m| format!("{m:.3}")));
    let _ = writeln!(o, "| Answer correctness, keyword match (answerable) | {} |", pct(s.correct, s.answerable));
    if s.judged > 0 {
        let _ = writeln!(o, "| Answer correctness, LLM judge (answerable) | {} |", pct(s.judge_correct, s.judged));
        let _ = writeln!(o, "| Judge agrees with keyword match | {} |", pct(s.judge_agree, s.judged));
    }
    let _ = writeln!(
        o,
        "| Citation faithfulness (a cited passage contains gold evidence) | {} |",
        pct(s.cited_gold, s.answered)
    );
    let _ = writeln!(o, "| False refusal rate (answerable but refused) | {} |", pct(s.false_refusals, s.answerable));
    let _ =
        writeln!(o, "| Hallucination rate (unanswerable but answered) | {} |", pct(s.hallucinations, s.unanswerable));
    let _ = writeln!(o, "| Citations repaired / unsupported sentences dropped | {} / {} |", s.repaired, s.unsupported);
    let _ = writeln!(o, "| Latency p50 / p95 | {} ms / {} ms |", s.p50, s.p95);
    if !s.stages.is_empty() {
        let st: Vec<String> =
            s.stages.iter().filter(|(k, _)| *k != "total").map(|(k, v)| format!("{k} {v:.0}")).collect();
        let _ = writeln!(o, "| Mean ms per stage | {} |", st.join(", "));
    }
    let _ = writeln!(o, "\n| Category | Accuracy |\n|---|---|");
    for (c, (p, n)) in &s.by_category {
        let _ = writeln!(o, "| {c} | {} |", pct(*p, *n));
    }
    let fails: Vec<&Row> = rows.iter().filter(|r| !r.pass).collect();
    if !fails.is_empty() {
        let _ = writeln!(o, "\n<details><summary>Failures ({})</summary>\n", fails.len());
        for r in fails {
            let why = match (&r.error, r.answerable, r.refused) {
                (Some(e), _, _) => format!("error: {e}"),
                (_, false, _) => "answered an unanswerable question".into(),
                (_, true, true) if r.retrieval_hit == Some(false) => {
                    format!("refused ({}), gold evidence not retrieved", r.refusal_reason.as_deref().unwrap_or("?"))
                }
                (_, true, true) => format!(
                    "refused ({}) although gold evidence was retrieved",
                    r.refusal_reason.as_deref().unwrap_or("?")
                ),
                (_, true, false) if r.retrieval_hit == Some(false) => "gold evidence not retrieved".into(),
                _ => "retrieved, but answer missing expected keywords".into(),
            };
            let ans: String = r.answer.replace('\n', " ").chars().take(220).collect();
            let _ = writeln!(o, "- `{}` {} ({why}) -> {ans}", r.id, r.question);
        }
        let _ = writeln!(o, "\n</details>");
    }
}

fn comparison(o: &mut String, runs: &[(String, Vec<Row>)]) {
    let multi_cats: Vec<String> = {
        let mut c: Vec<String> = runs.iter().flat_map(|(_, r)| r.iter().map(|x| x.category.clone())).collect();
        c.sort();
        c.dedup();
        c.into_iter().filter(|c| c.contains("multi") || c.contains("bridge") || c.contains("comparison")).collect()
    };
    let has_judge = runs.iter().any(|(_, r)| r.iter().any(|x| x.judge_correct.is_some()));
    let _ = write!(o, "\n| Configuration | Overall | Hit rate | Recall | MRR | Answer correct |");
    if has_judge {
        let _ = write!(o, " Judge correct |");
    }
    for c in &multi_cats {
        let _ = write!(o, " {c} |");
    }
    let _ = writeln!(o, " False refusal | Hallucination | p50 / p95 ms |");
    let cols = 9 + usize::from(has_judge) + multi_cats.len();
    let _ = writeln!(o, "|{}", "---|".repeat(cols));
    for (name, rows) in runs {
        let s = summarize(rows);
        let _ = write!(
            o,
            "| {name} | {} | {} | {} | {} | {} |",
            pct_short(s.passed, s.n),
            pct_short(s.hit, s.answerable),
            s.recall.map_or("n/a".into(), |m| format!("{m:.3}")),
            s.mrr.map_or("n/a".into(), |m| format!("{m:.3}")),
            pct_short(s.correct, s.answerable),
        );
        if has_judge {
            let _ = write!(o, " {} |", pct_short(s.judge_correct, s.judged));
        }
        for c in &multi_cats {
            let (p, n) = s.by_category.get(c).copied().unwrap_or_default();
            let _ = write!(o, " {} |", pct_short(p, n));
        }
        let _ = writeln!(
            o,
            " {} | {} | {} / {} |",
            pct_short(s.false_refusals, s.answerable),
            pct_short(s.hallucinations, s.unanswerable),
            s.p50,
            s.p95
        );
    }
}

// ---------- tuning ----------

struct TuneItem {
    answerable: bool,
    dev: bool,
    /// (features [cos, bm25, cov, graph], relevant)
    cands: Vec<([f64; 4], Vec<usize>)>,
    n_gold: usize,
}

fn eval_weights(items: &[&TuneItem], w: [f64; 4], k: usize) -> (f64, f64) {
    let mut recall = 0.0;
    let mut mrr = 0.0;
    let mut n = 0.0;
    for it in items.iter().filter(|i| i.answerable && i.n_gold > 0) {
        let mut scored: Vec<(f64, &Vec<usize>)> =
            it.cands.iter().map(|(f, g)| (f.iter().zip(w).map(|(a, b)| a * b).sum::<f64>(), g)).collect();
        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut found = std::collections::HashSet::new();
        for (_, g) in scored.iter().take(k) {
            found.extend(g.iter().copied());
        }
        recall += found.len() as f64 / it.n_gold as f64;
        mrr += scored.iter().position(|(_, g)| !g.is_empty()).map_or(0.0, |i| 1.0 / (i as f64 + 1.0));
        n += 1.0;
    }
    if n == 0.0 { (0.0, 0.0) } else { (recall / n, mrr / n) }
}

fn top_score(it: &TuneItem, w: [f64; 4]) -> f64 {
    it.cands.iter().map(|(f, _)| f.iter().zip(w).map(|(a, b)| a * b).sum::<f64>().min(1.0)).fold(0.0, f64::max)
}

async fn tune(client: &Client, ds: &Dataset, top_k: usize, out: &str) -> Result<()> {
    let mut items = Vec::new();
    for (i, q) in ds.questions.iter().enumerate() {
        eprint!("\r[{}/{}] retrieving candidates", i + 1, ds.questions.len());
        let cands = client.post("/retrieve", &json!({"question": q.question, "fulltext": true, "graph": true})).await?;
        let cands: Vec<([f64; 4], Vec<usize>)> = cands
            .as_array()
            .context("expected array")?
            .iter()
            .map(|c| {
                let f = &c["features"];
                let feats = [
                    f["cosine"].as_f64().unwrap_or(0.0),
                    f["bm25"].as_f64().unwrap_or(0.0),
                    f["coverage"].as_f64().unwrap_or(0.0),
                    f["graph"].as_f64().unwrap_or(0.0),
                ];
                let text = c["text"].as_str().unwrap_or_default();
                let gold: Vec<usize> = q
                    .gold_phrases
                    .iter()
                    .enumerate()
                    .filter(|(_, g)| contains_phrase(text, g))
                    .map(|(i, _)| i)
                    .collect();
                (feats, gold)
            })
            .collect();
        items.push(TuneItem {
            answerable: q.answerable,
            dev: stable_hash(&q.id).is_multiple_of(2),
            cands,
            n_gold: q.gold_phrases.len(),
        });
    }
    eprintln!();
    let dev: Vec<&TuneItem> = items.iter().filter(|i| i.dev).collect();
    let test: Vec<&TuneItem> = items.iter().filter(|i| !i.dev).collect();
    let default = [0.55, 0.25, 0.15, 0.05];
    let objective = |(r, m): (f64, f64)| (r + m) / 2.0;

    let mut best = (default, objective(eval_weights(&dev, default, top_k)));
    let steps: Vec<f64> = (0..=19).map(|i| i as f64 * 0.05).collect();
    for &c in &steps {
        for &b in &steps {
            let cov = 0.95 - c - b;
            if cov < -1e-9 {
                continue;
            }
            for g in [0.0, 0.05, 0.1] {
                let w = [c, b, cov.max(0.0), g];
                let obj = objective(eval_weights(&dev, w, top_k));
                if obj > best.1 + 1e-9 {
                    best = (w, obj);
                }
            }
        }
    }
    let w = best.0;
    let mut o = String::new();
    let _ = writeln!(o, "## Re-ranking weight tuning ({})\n", if ds.name.is_empty() { "dataset" } else { &ds.name });
    let _ = writeln!(
        o,
        "{} questions split by id hash into dev ({}) and test ({}). Grid search over cosine/BM25/coverage \
         weights summing to 0.95 (step 0.05) plus graph bonus {{0, 0.05, 0.1}}, maximising (recall@{top_k} + MRR)/2 on dev.\n",
        items.len(),
        dev.len(),
        test.len()
    );
    let _ = writeln!(
        o,
        "| Weights (cos, bm25, cov, graph) | dev recall@{top_k} | dev MRR | test recall@{top_k} | test MRR |\n|---|---|---|---|---|"
    );
    for (name, ws) in [("default", default), ("tuned", w)] {
        let (dr, dm) = eval_weights(&dev, ws, top_k);
        let (tr, tm) = eval_weights(&test, ws, top_k);
        let _ = writeln!(
            o,
            "| {name} {:?} | {dr:.3} | {dm:.3} | {tr:.3} | {tm:.3} |",
            ws.map(|x| (x * 100.0).round() / 100.0)
        );
    }
    let _ = writeln!(o, "\nSuggested: `RERANK_WEIGHTS={:.2},{:.2},{:.2},{:.2}`\n", w[0], w[1], w[2], w[3]);

    // MIN_SCORE sweep with the tuned weights
    let _ = writeln!(o, "### Relevance gate (MIN_SCORE) sweep, tuned weights, all questions\n");
    let _ = writeln!(
        o,
        "A question passes the gate when its best candidate scores >= MIN_SCORE. Answerable questions should pass; \
        unanswerable ones blocked here never reach the model (the rest rely on the model and claim verification).\n"
    );
    let _ = writeln!(o, "| MIN_SCORE | answerable passing | unanswerable blocked |\n|---|---|---|");
    let ans: Vec<&TuneItem> = items.iter().filter(|i| i.answerable).collect();
    let un: Vec<&TuneItem> = items.iter().filter(|i| !i.answerable).collect();
    let mut t = 0.20;
    while t <= 0.701 {
        let pass = ans.iter().filter(|i| top_score(i, w) >= t).count();
        let block = un.iter().filter(|i| top_score(i, w) < t).count();
        let _ = writeln!(o, "| {t:.3} | {} | {} |", pct(pass, ans.len()), pct(block, un.len()));
        t += 0.025;
    }
    println!("\n{o}");
    std::fs::write(format!("{out}.md"), &o)?;
    eprintln!("wrote {out}.md");
    Ok(())
}

// ---------- main ----------

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let flag = |n: &str| args.iter().any(|a| a == n);
    let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();

    let url = opt("--url").unwrap_or_else(|| "http://127.0.0.1:8080".into()).trim_end_matches('/').to_string();
    let dataset_path = opt("--dataset").unwrap_or_else(|| "eval/dataset.json".into());
    let top_k: usize = opt("--top-k").and_then(|v| v.parse().ok()).unwrap_or(5);
    let label = opt("--label").unwrap_or_default();
    let out = opt("--out").unwrap_or_else(|| "eval/results".into());
    let judge_model = opt("--judge");
    let judge_url = opt("--judge-url").unwrap_or_else(|| "http://127.0.0.1:11434".into());
    let ingest_conc: usize = opt("--ingest-concurrency").and_then(|v| v.parse().ok()).unwrap_or(1).max(1);

    let mut ds: Dataset = serde_json::from_str(
        &std::fs::read_to_string(&dataset_path).with_context(|| format!("reading {dataset_path}"))?,
    )
    .context("parsing dataset")?;
    if let Some(n) = opt("--limit").and_then(|v| v.parse::<usize>().ok()) {
        ds.questions.truncate(n);
    }
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(900)).build()?;
    let client = Client { http: http.clone(), url: url.clone(), key: opt("--api-key") };
    client.get("/health").await.context("server not reachable; is it running?")?;

    if flag("--reset") {
        let docs = client.get("/documents").await?;
        let ids: Vec<String> = docs["documents"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|d| d["id"].as_str().map(String::from))
            .collect();
        for (i, id) in ids.iter().enumerate() {
            eprint!("\rdeleting {}/{}", i + 1, ids.len());
            client.req(reqwest::Method::DELETE, &format!("/documents/{id}")).send().await?.error_for_status()?;
        }
        eprintln!();
    }

    let mut ingest_summary = String::new();
    if !flag("--skip-ingest") {
        let stats = client.get("/stats").await?;
        if stats["documents"].as_i64().unwrap_or(0) > 0 && !flag("--force") {
            bail!(
                "database already holds {} documents; results would be polluted. Pass --reset (delete them), \
                 --skip-ingest (already ingested) or --force.",
                stats["documents"]
            );
        }
        use futures::StreamExt;
        let t = Instant::now();
        let n_docs = ds.documents.len();
        let results: Vec<Result<Value>> = futures::stream::iter(ds.documents.iter().enumerate())
            .map(|(i, d)| {
                let client = &client;
                async move {
                    let r = client
                        .post("/ingest", &json!({ "title": d.title, "text": d.text }))
                        .await
                        .with_context(|| format!("ingesting {}", d.title));
                    eprint!("\ringested {}/{}   ", i + 1, n_docs);
                    r
                }
            })
            .buffer_unordered(ingest_conc)
            .collect()
            .await;
        eprintln!();
        let (mut chunks, mut ents, mut rels, mut merged) = (0, 0, 0, 0);
        let mut stage: BTreeMap<String, f64> = BTreeMap::new();
        for r in results {
            let r = r?;
            chunks += r["chunks"].as_u64().unwrap_or(0);
            ents += r["entities"].as_u64().unwrap_or(0);
            rels += r["relations"].as_u64().unwrap_or(0);
            merged += r["merged_entities"].as_u64().unwrap_or(0);
            for t in r["timings_ms"].as_array().into_iter().flatten() {
                if let (Some(k), Some(v)) = (t["stage"].as_str(), t["ms"].as_f64()) {
                    *stage.entry(k.to_string()).or_default() += v;
                }
            }
        }
        let secs = t.elapsed().as_secs_f64();
        let st: Vec<String> =
            stage.iter().filter(|(k, _)| *k != "total").map(|(k, v)| format!("{k} {:.1}s", v / 1000.0)).collect();
        ingest_summary = format!(
            "Ingested {n_docs} documents -> {chunks} chunks, {ents} entities ({merged} merged), {rels} relations in {secs:.1}s \
             ({:.2} chunks/s; summed stage time: {})",
            chunks as f64 / secs,
            st.join(", ")
        );
        eprintln!("{ingest_summary}");
    }

    if flag("--tune") {
        return tune(&client, &ds, top_k, &out).await;
    }

    let selected: Vec<Config> = if flag("--ablation") {
        let wanted: Option<Vec<String>> =
            opt("--configs").map(|s| s.split(',').map(|x| x.trim().to_string()).collect());
        configs()
            .into_iter()
            .filter(|c| match &wanted {
                Some(w) => w.iter().any(|x| x == c.key),
                None => c.key != "cross",
            })
            .collect()
    } else {
        vec![Config { key: "default", name: "server defaults", options: json!({}) }]
    };

    let mut runs: Vec<(String, Vec<Row>)> = Vec::new();
    for c in &selected {
        let mut rows = Vec::new();
        for (i, q) in ds.questions.iter().enumerate() {
            eprint!("\r[{}] {}/{} {:<8}", c.key, i + 1, ds.questions.len(), q.id);
            let mut body = c.options.clone();
            body["question"] = json!(q.question);
            body["top_k"] = json!(top_k);
            let t = Instant::now();
            let row = match client.post("/query", &body).await {
                Ok(resp) => score(c.key, q, &resp, t.elapsed().as_millis()),
                Err(e) => {
                    eprintln!("\nERROR {}: {e:#}", q.id);
                    Row {
                        config: c.key.into(),
                        id: q.id.clone(),
                        category: q.category.clone(),
                        question: q.question.clone(),
                        answerable: q.answerable,
                        answer: String::new(),
                        refused: false,
                        refusal_reason: None,
                        latency_ms: 0,
                        stages: BTreeMap::new(),
                        recall: None,
                        retrieval_hit: None,
                        reciprocal_rank: None,
                        answer_correct: None,
                        judge_correct: None,
                        cited_gold: None,
                        citations_repaired: 0,
                        unsupported_claims: 0,
                        pass: false,
                        error: Some(format!("{e:#}")),
                    }
                }
            };
            rows.push(row);
        }
        let s = summarize(&rows);
        eprintln!(
            "\r[{}] overall {} | correct {} | false refusal {} | hallucination {}      ",
            c.key,
            pct_short(s.passed, s.n),
            pct_short(s.correct, s.answerable),
            pct_short(s.false_refusals, s.answerable),
            pct_short(s.hallucinations, s.unanswerable)
        );
        runs.push((c.name.to_string(), rows));
    }

    // Judge after all queries: the judge model would otherwise evict the answering model
    // from GPU memory between questions and inflate the measured latencies.
    if let Some(m) = &judge_model {
        let by_id: HashMap<&str, &Question> = ds.questions.iter().map(|q| (q.id.as_str(), q)).collect();
        let total = runs.iter().map(|(_, r)| r.len()).sum::<usize>();
        let mut done = 0;
        for (_, rows) in runs.iter_mut() {
            for row in rows.iter_mut() {
                done += 1;
                eprint!("\rjudging {done}/{total}   ");
                let q = by_id[row.id.as_str()];
                if !q.answerable || row.error.is_some() {
                    continue;
                }
                row.judge_correct = Some(if row.refused {
                    false
                } else {
                    match judge(&http, &judge_url, m, q, &row.answer).await {
                        Ok(v) => v,
                        Err(e) => {
                            eprintln!("\njudge failed on {}: {e:#}", q.id);
                            row.answer_correct.unwrap_or(false)
                        }
                    }
                });
            }
        }
        eprintln!();
    }

    let mut o = String::new();
    let title = if label.is_empty() { String::new() } else { format!(" - {label}") };
    let _ = writeln!(o, "## Eval results{title}\n");
    let n_ans = ds.questions.iter().filter(|q| q.answerable).count();
    let _ = writeln!(
        o,
        "Dataset `{dataset_path}`: {} documents, {} questions ({n_ans} answerable, {} unanswerable), top_k = {top_k}.",
        ds.documents.len(),
        ds.questions.len(),
        ds.questions.len() - n_ans
    );
    let mut cats: HashMap<&str, usize> = HashMap::new();
    for q in &ds.questions {
        *cats.entry(q.category.as_str()).or_default() += 1;
    }
    let mut cats: Vec<_> = cats.into_iter().collect();
    cats.sort();
    let _ = writeln!(o, "Categories: {}.", cats.iter().map(|(c, n)| format!("{c} {n}")).collect::<Vec<_>>().join(", "));
    if let Some(m) = &judge_model {
        let _ = writeln!(o, "LLM judge: `{m}`.");
    }
    if !ingest_summary.is_empty() {
        let _ = writeln!(o, "\n{ingest_summary}");
    }
    if runs.len() > 1 {
        let _ = writeln!(
            o,
            "\n### Ablation\n\nEach row adds one component to the row above (the last row switches claim verification off). \
            The relevance gate uses the same hybrid score in every row."
        );
        comparison(&mut o, &runs);
    }
    for (name, rows) in &runs {
        detail(&mut o, name, rows);
    }
    println!("\n{o}");
    std::fs::write(format!("{out}.md"), &o)?;
    let all: Vec<&Row> = runs.iter().flat_map(|(_, r)| r).collect();
    std::fs::write(format!("{out}.json"), serde_json::to_string_pretty(&all)?)?;
    eprintln!("wrote {out}.md and {out}.json");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyword_matching_respects_token_boundaries() {
        assert!(keywords_ok("Yes, both are American [1].", &["yes".into()]));
        assert!(!keywords_ok("I do not know", &["no".into()]));
        assert!(!keywords_ok("November 2024", &["no".into()]));
        assert!(keywords_ok("It runs HeliosOS 3.2 [1].", &["3.2".into()]));
        assert!(keywords_ok("costs 1,200 euros", &["1200".into()]));
        assert!(keywords_ok("The warranty is 12 months", &["12|twelve".into(), "months".into()]));
        assert!(!keywords_ok("Pixie weighs 1.2 kg", &["12".into()]));
    }

    #[test]
    fn citations_are_parsed() {
        assert_eq!(citations("a [1]. b [2][3] c [1, 4]"), vec![1, 2, 3, 1, 4]);
    }
}
