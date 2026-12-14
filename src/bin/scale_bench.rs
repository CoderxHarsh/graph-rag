//! Retrieval latency as the corpus grows, without any model calls.
//!
//!   cargo run --release --bin scale_bench -- --neo4j 127.0.0.1:7687 [--password password123]
//!       [--checkpoints 1000,10000,50000] [--dim 768] [--queries 100] [--out eval/scale_results]
//!       [--wipe]
//!
//! Writes synthetic documents (10 chunks each) with random unit embeddings, random text
//! from a 5,000-word vocabulary, and entities drawn from a Zipf distribution (so some
//! entities become hubs, like real corpora). At each checkpoint it times vector search,
//! full-text search and graph expansion (p50/p95 over `--queries` random queries).
//!
//! The database must be empty unless `--wipe` is given, and `--wipe` deletes EVERYTHING
//! in it: point this at a throwaway Neo4j only.

use anyhow::{Result, bail};
use graph_rag::graph::{NewChunk, NewDocument, NewEntity, Store};
use std::{env, fmt::Write as _, time::Instant};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn f(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn unit_vec(&mut self, dim: usize) -> Vec<f64> {
        // Box-Muller normals, normalised: uniform on the sphere
        let v: Vec<f64> = (0..dim)
            .map(|_| {
                let (u1, u2) = (self.f().max(1e-12), self.f());
                (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
            })
            .collect();
        let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        v.into_iter().map(|x| x / n).collect()
    }
    /// Zipf(s=1.1) over 1..=n by inverse CDF on a precomputed table.
    fn zipf(&mut self, cdf: &[f64]) -> usize {
        let u = self.f();
        cdf.partition_point(|&c| c < u).min(cdf.len() - 1)
    }
}

fn pctl(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let uri = opt("--neo4j").unwrap_or_else(|| "127.0.0.1:7687".into());
    let pass = opt("--password").unwrap_or_else(|| "password123".into());
    let dim: usize = opt("--dim").and_then(|v| v.parse().ok()).unwrap_or(768);
    let queries: usize = opt("--queries").and_then(|v| v.parse().ok()).unwrap_or(100);
    let out = opt("--out").unwrap_or_else(|| "eval/scale_results".into());
    let checkpoints: Vec<usize> = opt("--checkpoints")
        .unwrap_or_else(|| "1000,10000,50000".into())
        .split(',')
        .map(|s| s.trim().parse().expect("checkpoint"))
        .collect();

    let store = Store::connect(&uri, "neo4j", &pass).await?;
    if args.iter().any(|a| a == "--wipe") {
        store.wipe().await?;
        store.drop_vector_indexes().await?;
    } else if store.stats().await?["chunks"].as_i64().unwrap_or(0) > 0 {
        bail!("database is not empty; use a throwaway Neo4j and pass --wipe");
    }
    store.init_schema(dim).await?;

    let mut rng = Rng(42);
    let vocab: Vec<String> = (0..5000).map(|i| format!("w{i:04x}")).collect();
    let n_entities = 20_000;
    let cdf: Vec<f64> = {
        let w: Vec<f64> = (1..=n_entities).map(|k| 1.0 / (k as f64).powf(1.1)).collect();
        let total: f64 = w.iter().sum();
        w.iter()
            .scan(0.0, |acc, x| {
                *acc += x / total;
                Some(*acc)
            })
            .collect()
    };
    let ent_emb: Vec<Vec<f64>> = (0..64).map(|_| rng.unit_vec(dim)).collect();

    let mut report = String::new();
    let _ = writeln!(report, "## Retrieval latency vs corpus size\n");
    let _ = writeln!(
        report,
        "Synthetic corpus: {dim}-d random unit embeddings, 12-word chunks from a 5,000-word vocabulary, \
        3 entities per chunk drawn from Zipf(1.1) over {n_entities} entities. {queries} random queries per checkpoint; \
        expansion seeds = top 5 vector hits. Neo4j 5.26 community in Docker on the dev laptop.\n"
    );
    let _ = writeln!(
        report,
        "| Chunks | Write rate (chunks/s) | Vector top-20 p50 / p95 ms | Full-text top-20 p50 / p95 ms | Graph expand p50 / p95 ms |\n|---|---|---|---|---|"
    );

    let mut written = 0usize;
    let mut doc_no = 0usize;
    for &target in &checkpoints {
        let t = Instant::now();
        let start = written;
        while written < target {
            let mut chunks = Vec::new();
            let mut mentions = Vec::new();
            let mut entities = Vec::new();
            for _ in 0..10 {
                let id = uuid::Uuid::new_v4().to_string();
                let text: Vec<&str> = (0..12).map(|_| vocab[rng.below(vocab.len())].as_str()).collect();
                for _ in 0..3 {
                    let e = rng.zipf(&cdf);
                    let key = format!("entity {e}");
                    mentions.push((id.clone(), key.clone()));
                    if !entities.iter().any(|x: &NewEntity| x.key == key) {
                        entities.push(NewEntity {
                            key: key.clone(),
                            label: key,
                            kind: "CONCEPT".into(),
                            embedding: ent_emb[e % ent_emb.len()].clone(),
                            aliases: vec![],
                        });
                    }
                }
                chunks.push(NewChunk { id, text: text.join(" "), pages: None, embedding: rng.unit_vec(dim) });
            }
            written += chunks.len();
            doc_no += 1;
            store
                .save_document(&NewDocument {
                    id: uuid::Uuid::new_v4().to_string(),
                    title: format!("doc {doc_no}"),
                    hash: format!("bench-{doc_no}"),
                    chunks,
                    entities,
                    mentions,
                    relations: vec![],
                })
                .await?;
            if doc_no.is_multiple_of(100) {
                eprint!("\r{written} chunks");
            }
        }
        let rate = (written - start) as f64 / t.elapsed().as_secs_f64();
        // let the vector index catch up (it is updated asynchronously)
        tokio::time::sleep(std::time::Duration::from_secs(3)).await;

        let (mut vec_ms, mut ft_ms, mut ex_ms) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..queries {
            let q = rng.unit_vec(dim);
            let t = Instant::now();
            let hits = store.vector_search(&q, 20).await?;
            vec_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            let words: Vec<&str> = (0..4).map(|_| vocab[rng.below(vocab.len())].as_str()).collect();
            let t = Instant::now();
            store.fulltext_search(&words.join(" "), 20).await?;
            ft_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            let seeds: Vec<String> = hits.iter().take(5).map(|c| c.id.clone()).collect();
            let t = Instant::now();
            store.expand(&seeds, 10, 50).await?;
            ex_ms.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        let line = format!(
            "| {written} | {rate:.0} | {:.1} / {:.1} | {:.1} / {:.1} | {:.1} / {:.1} |",
            pctl(&mut vec_ms, 0.5),
            pctl(&mut vec_ms, 0.95),
            pctl(&mut ft_ms, 0.5),
            pctl(&mut ft_ms, 0.95),
            pctl(&mut ex_ms, 0.5),
            pctl(&mut ex_ms, 0.95)
        );
        eprintln!("\r{line}");
        let _ = writeln!(report, "{line}");
    }
    println!("\n{report}");
    std::fs::write(format!("{out}.md"), &report)?;
    eprintln!("wrote {out}.md");
    Ok(())
}
