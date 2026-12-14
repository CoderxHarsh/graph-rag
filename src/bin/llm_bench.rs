//! Inference benchmark: throughput and latency of an OpenAI-compatible server
//! (vLLM, Ollama's `/v1`, llama.cpp, ...) under increasing concurrency, using this
//! project's real workload: the entity-extraction prompt on HotpotQA paragraphs.
//!
//!   cargo run --release --bin llm_bench -- --url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-3B-Instruct-AWQ
//!       [--concurrency 1,2,4,8,16] [--requests 32] [--label vLLM] [--out eval/inference_vllm]
//!       [--dataset eval/hotpot_dataset.json] [--max-tokens 512]
//!
//! Per concurrency level it sends `--requests` prompts (at least 2x the concurrency),
//! keeping that many in flight, and reports:
//!   - TTFT: time to first streamed token (queueing + prefill)
//!   - latency: time to the last token
//!   - per-request decode speed: output tokens / (latency - TTFT)
//!   - aggregate throughput: all output tokens / wall time
//!
//! Output tokens come from the server's `usage` (requested with `stream_options`), falling
//! back to the number of streamed chunks.

use anyhow::{Context, Result, bail};
use futures::{StreamExt, stream};
use graph_rag::rag::EXTRACT_SYSTEM;
use serde_json::{Value, json};
use std::{env, fmt::Write as _, time::Instant};

struct Sample {
    ttft: f64,
    latency: f64,
    tokens: u64,
}

async fn one(
    http: &reqwest::Client,
    url: &str,
    key: Option<&str>,
    model: &str,
    text: &str,
    max_tokens: u32,
) -> Result<Sample> {
    let body = json!({
        "model": model,
        "stream": true,
        "stream_options": { "include_usage": true },
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": { "type": "json_object" },
        "messages": [
            { "role": "system", "content": EXTRACT_SYSTEM },
            { "role": "user", "content": text },
        ],
    });
    let start = Instant::now();
    let mut req = http.post(format!("{url}/chat/completions")).json(&body);
    if let Some(k) = key {
        req = req.bearer_auth(k);
    }
    let resp = req.send().await?;
    if !resp.status().is_success() {
        bail!("{}: {}", resp.status(), resp.text().await.unwrap_or_default());
    }
    let mut bytes = resp.bytes_stream();
    let (mut buf, mut ttft, mut chunks, mut usage) = (Vec::new(), None, 0u64, None);
    while let Some(piece) = bytes.next().await {
        buf.extend_from_slice(&piece?);
        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line);
            let Some(data) = line.trim().strip_prefix("data:").map(str::trim) else { continue };
            if data == "[DONE]" {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
            if let Some(t) = v["usage"]["completion_tokens"].as_u64() {
                usage = Some(t);
            }
            if v["choices"][0]["delta"]["content"].as_str().is_some_and(|c| !c.is_empty()) {
                chunks += 1;
                ttft.get_or_insert_with(|| start.elapsed().as_secs_f64());
            }
        }
    }
    let latency = start.elapsed().as_secs_f64();
    Ok(Sample { ttft: ttft.unwrap_or(latency), latency, tokens: usage.unwrap_or(chunks) })
}

fn pctl(v: &[f64], p: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = env::args().collect();
    let opt = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let url = opt("--url").unwrap_or_else(|| "http://127.0.0.1:8000/v1".into()).trim_end_matches('/').to_string();
    let model = opt("--model").context("--model is required")?;
    let key = opt("--api-key");
    let label = opt("--label").unwrap_or_else(|| model.clone());
    let out = opt("--out");
    let max_tokens: u32 = opt("--max-tokens").and_then(|v| v.parse().ok()).unwrap_or(512);
    let base_requests: usize = opt("--requests").and_then(|v| v.parse().ok()).unwrap_or(32);
    let levels: Vec<usize> = opt("--concurrency")
        .unwrap_or_else(|| "1,2,4,8,16".into())
        .split(',')
        .map(|s| s.trim().parse().context("bad --concurrency"))
        .collect::<Result<_>>()?;
    let dataset = opt("--dataset").unwrap_or_else(|| "eval/hotpot_dataset.json".into());
    let ds: Value = serde_json::from_str(&std::fs::read_to_string(&dataset)?)?;
    let prompts: Vec<String> = ds["documents"]
        .as_array()
        .context("dataset has no documents")?
        .iter()
        .map(|d| format!("Document: {}\n\n{}", d["title"].as_str().unwrap_or(""), d["text"].as_str().unwrap_or("")))
        .collect();

    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(600)).build()?;
    // warm-up: load the model, compile kernels
    one(&http, &url, key.as_deref(), &model, &prompts[0], max_tokens).await.context("warm-up request failed")?;

    let mut report = String::new();
    let _ = writeln!(report, "### {label}\n");
    let _ = writeln!(
        report,
        "`{model}` at `{url}`; extraction prompt on HotpotQA paragraphs, JSON mode, temperature 0, max {max_tokens} tokens.\n"
    );
    let _ = writeln!(
        report,
        "| Concurrency | Requests | Throughput (output tok/s) | Requests/s | TTFT p50 / p95 s | Latency p50 / p95 s | Per-request decode tok/s |\n|---|---|---|---|---|---|---|"
    );
    let mut offset = 1;
    for &c in &levels {
        let n = base_requests.max(2 * c);
        let batch: Vec<&String> = prompts.iter().cycle().skip(offset).take(n).collect();
        offset += n;
        let wall = Instant::now();
        let results: Vec<Result<Sample>> = stream::iter(batch)
            .map(|p| one(&http, &url, key.as_deref(), &model, p, max_tokens))
            .buffer_unordered(c)
            .collect()
            .await;
        let wall = wall.elapsed().as_secs_f64();
        let ok: Vec<Sample> =
            results.into_iter().filter_map(|r| r.map_err(|e| eprintln!("request failed: {e:#}")).ok()).collect();
        if ok.is_empty() {
            bail!("all requests failed at concurrency {c}");
        }
        let tokens: u64 = ok.iter().map(|s| s.tokens).sum();
        let ttft: Vec<f64> = ok.iter().map(|s| s.ttft).collect();
        let lat: Vec<f64> = ok.iter().map(|s| s.latency).collect();
        let decode: Vec<f64> =
            ok.iter().filter(|s| s.latency > s.ttft).map(|s| s.tokens as f64 / (s.latency - s.ttft)).collect();
        let line = format!(
            "| {c} | {} | {:.1} | {:.2} | {:.2} / {:.2} | {:.2} / {:.2} | {:.1} |",
            ok.len(),
            tokens as f64 / wall,
            ok.len() as f64 / wall,
            pctl(&ttft, 0.5),
            pctl(&ttft, 0.95),
            pctl(&lat, 0.5),
            pctl(&lat, 0.95),
            decode.iter().sum::<f64>() / decode.len().max(1) as f64,
        );
        eprintln!("{line}");
        let _ = writeln!(report, "{line}");
    }
    println!("\n{report}");
    if let Some(o) = out {
        std::fs::write(format!("{o}.md"), &report)?;
        eprintln!("wrote {o}.md");
    }
    Ok(())
}
