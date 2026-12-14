//! Model client: embeddings + chat, for Ollama's native API or any OpenAI-compatible
//! server (OpenAI, vLLM, llama.cpp server, Ollama's own `/v1`, ...).
//!
//! Requests are retried with exponential backoff on connection errors, timeouts,
//! 429 and 5xx. Chat runs at temperature 0. Reasoning models' `<think>` blocks are
//! removed from the output.

use crate::config::{Config, Provider};
use anyhow::{Context, Result, bail};
use futures::StreamExt;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::sync::mpsc;

/// One model server: its API flavour, base URL and key.
#[derive(Clone)]
struct Endpoint {
    provider: Provider,
    base: String,
    api_key: Option<String>,
}

impl Endpoint {
    fn url(&self, ollama: &str, openai: &str) -> String {
        match self.provider {
            Provider::Ollama => format!("{}{ollama}", self.base),
            Provider::OpenAi => format!("{}{openai}", self.base),
        }
    }
}

#[derive(Clone)]
pub struct LlmClient {
    http: reqwest::Client,
    /// chat endpoint
    chat_ep: Endpoint,
    /// embedding endpoint (may be a different server)
    embed_ep: Endpoint,
    embed_model: String,
    chat_model: String,
    retries: u32,
    max_tokens: u32,
}

impl LlmClient {
    pub fn new(cfg: &Config) -> Result<Self> {
        Ok(Self {
            http: reqwest::Client::builder()
                .timeout(Duration::from_secs(cfg.llm_timeout_secs))
                .connect_timeout(Duration::from_secs(10))
                .build()?,
            chat_ep: Endpoint {
                provider: cfg.provider,
                base: cfg.llm_url.trim_end_matches('/').to_string(),
                api_key: cfg.llm_api_key.clone(),
            },
            embed_ep: Endpoint {
                provider: cfg.embed_provider,
                base: cfg.embed_url.trim_end_matches('/').to_string(),
                api_key: cfg.embed_api_key.clone(),
            },
            embed_model: cfg.embed_model.clone(),
            chat_model: cfg.chat_model.clone(),
            retries: cfg.llm_retries,
            max_tokens: cfg.llm_max_tokens,
        })
    }

    pub fn chat_model(&self) -> &str {
        &self.chat_model
    }

    /// POST with retry/backoff. Retries transport errors, 429 and 5xx; other 4xx fail at once.
    async fn post(&self, ep: &Endpoint, url: &str, body: &Value) -> Result<reqwest::Response> {
        let mut attempt = 0;
        loop {
            let mut req = self.http.post(url).json(body);
            if let Some(k) = &ep.api_key {
                req = req.bearer_auth(k);
            }
            let err = match req.send().await {
                Ok(r) if r.status().is_success() => return Ok(r),
                Ok(r) => {
                    let status = r.status();
                    let text = r.text().await.unwrap_or_default();
                    let msg = format!("{url} returned {status}: {}", text.chars().take(300).collect::<String>());
                    if !(status.is_server_error() || status.as_u16() == 429) {
                        bail!(msg);
                    }
                    anyhow::anyhow!(msg)
                }
                Err(e) if e.is_connect() || e.is_timeout() || e.is_request() => anyhow::Error::new(e),
                Err(e) => return Err(e).context(format!("POST {url}")),
            };
            if attempt >= self.retries {
                return Err(err.context(format!("POST {url} failed after {} attempt(s)", attempt + 1)));
            }
            let wait = Duration::from_millis(250 * 2u64.pow(attempt));
            tracing::warn!(attempt, ?wait, "model request failed, retrying: {err:#}");
            tokio::time::sleep(wait).await;
            attempt += 1;
        }
    }

    pub async fn embed(&self, inputs: &[String]) -> Result<Vec<Vec<f64>>> {
        if inputs.is_empty() {
            return Ok(vec![]);
        }
        let body = json!({ "model": self.embed_model, "input": inputs });
        let resp: Value = self
            .post(&self.embed_ep, &self.embed_ep.url("/api/embed", "/embeddings"), &body)
            .await
            .context("embedding request (is the embedding model available?)")?
            .json()
            .await?;
        let to_vec = |v: &Value| -> Vec<f64> {
            v.as_array().map(|a| a.iter().filter_map(Value::as_f64).collect()).unwrap_or_default()
        };
        let out: Vec<Vec<f64>> = match self.embed_ep.provider {
            Provider::Ollama => {
                resp["embeddings"].as_array().context("no embeddings in response")?.iter().map(to_vec).collect()
            }
            Provider::OpenAi => {
                let mut data: Vec<(usize, Vec<f64>)> = resp["data"]
                    .as_array()
                    .context("no data in embeddings response")?
                    .iter()
                    .map(|d| (d["index"].as_u64().unwrap_or(0) as usize, to_vec(&d["embedding"])))
                    .collect();
                data.sort_by_key(|(i, _)| *i);
                data.into_iter().map(|(_, v)| v).collect()
            }
        };
        if out.len() != inputs.len() || out.iter().any(Vec::is_empty) {
            bail!("embedding count mismatch: sent {}, got {}", inputs.len(), out.len());
        }
        Ok(out)
    }

    pub async fn embed_one(&self, input: &str) -> Result<Vec<f64>> {
        Ok(self.embed(&[input.to_string()]).await?.remove(0))
    }

    fn chat_body(&self, system: &str, user: &str, json_mode: bool, stream: bool) -> Value {
        let messages = json!([
            { "role": "system", "content": system },
            { "role": "user", "content": user },
        ]);
        match self.chat_ep.provider {
            Provider::Ollama => {
                let mut b = json!({
                    "model": self.chat_model, "stream": stream,
                    "options": { "temperature": 0, "num_predict": self.max_tokens }, "messages": messages,
                });
                if json_mode {
                    b["format"] = json!("json");
                }
                b
            }
            Provider::OpenAi => {
                let mut b = json!({
                    "model": self.chat_model, "stream": stream, "temperature": 0, "messages": messages,
                    "max_tokens": self.max_tokens,
                });
                if json_mode {
                    b["response_format"] = json!({ "type": "json_object" });
                }
                b
            }
        }
    }

    /// Deterministic (temperature 0) chat. `json_mode` asks the server for valid JSON.
    pub async fn chat(&self, system: &str, user: &str, json_mode: bool) -> Result<String> {
        self.send_chat(self.chat_body(system, user, json_mode, false)).await
    }

    /// Chat whose reply should follow a JSON schema. Ollama enforces it while generating. Support in
    /// OpenAI-compatible servers varies, so they get plain JSON mode.
    pub async fn chat_schema(&self, system: &str, user: &str, schema: Value) -> Result<String> {
        let mut body = self.chat_body(system, user, true, false);
        if self.chat_ep.provider == Provider::Ollama {
            body["format"] = schema;
        }
        self.send_chat(body).await
    }

    async fn send_chat(&self, body: Value) -> Result<String> {
        let resp: Value = self
            .post(&self.chat_ep, &self.chat_ep.url("/api/chat", "/chat/completions"), &body)
            .await
            .context("chat request (is the chat model available?)")?
            .json()
            .await?;
        let (content, reason) = match self.chat_ep.provider {
            Provider::Ollama => (resp["message"]["content"].as_str(), resp["done_reason"].as_str()),
            Provider::OpenAi => {
                (resp["choices"][0]["message"]["content"].as_str(), resp["choices"][0]["finish_reason"].as_str())
            }
        };
        let content = content.context("no content in chat response")?;
        if reason == Some("length") {
            // usually a repetition loop; the caller gets the truncated text (cut-off JSON is handled there)
            metrics::counter!("rag_llm_truncated_total").increment(1);
            tracing::warn!(max_tokens = self.max_tokens, "model output hit the token limit");
        }
        Ok(strip_think(content).trim().to_string())
    }

    /// Streaming chat: forwards visible tokens to `tx` as they arrive and returns the
    /// full text. A closed receiver (client went away) does not abort generation.
    pub async fn chat_stream(&self, system: &str, user: &str, tx: &mpsc::Sender<String>) -> Result<String> {
        let body = self.chat_body(system, user, false, true);
        let resp = self
            .post(&self.chat_ep, &self.chat_ep.url("/api/chat", "/chat/completions"), &body)
            .await
            .context("chat stream request")?;
        let mut bytes = resp.bytes_stream();
        let mut buf: Vec<u8> = Vec::new();
        let mut full = String::new();
        let mut think = ThinkFilter::default();
        'read: while let Some(piece) = bytes.next().await {
            buf.extend_from_slice(&piece?);
            while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=pos).collect();
                let line = String::from_utf8_lossy(&line);
                let Some((token, done)) = self.parse_stream_line(line.trim()) else { continue };
                let visible = think.push(&token);
                if !visible.is_empty() {
                    full.push_str(&visible);
                    let _ = tx.send(visible).await;
                }
                if done {
                    break 'read;
                }
            }
        }
        let rest = think.finish();
        if !rest.is_empty() {
            full.push_str(&rest);
            let _ = tx.send(rest).await;
        }
        Ok(full.trim().to_string())
    }

    /// One line of a streaming response -> (token, done).
    fn parse_stream_line(&self, line: &str) -> Option<(String, bool)> {
        if line.is_empty() {
            return None;
        }
        match self.chat_ep.provider {
            Provider::Ollama => {
                let v: Value = serde_json::from_str(line).ok()?;
                let tok = v["message"]["content"].as_str().unwrap_or_default().to_string();
                Some((tok, v["done"].as_bool().unwrap_or(false)))
            }
            Provider::OpenAi => {
                let data = line.strip_prefix("data:")?.trim();
                if data == "[DONE]" {
                    return Some((String::new(), true));
                }
                let v: Value = serde_json::from_str(data).ok()?;
                Some((v["choices"][0]["delta"]["content"].as_str().unwrap_or_default().to_string(), false))
            }
        }
    }
}

/// Remove `<think>...</think>` blocks (qwen3, deepseek-r1 and similar).
pub fn strip_think(s: &str) -> String {
    let mut f = ThinkFilter::default();
    let mut out = f.push(s);
    out.push_str(&f.finish());
    out
}

/// Incremental `<think>` remover for streamed text; tags may be split across tokens.
#[derive(Default)]
struct ThinkFilter {
    inside: bool,
    pending: String,
}

impl ThinkFilter {
    fn push(&mut self, token: &str) -> String {
        self.pending.push_str(token);
        let mut out = String::new();
        loop {
            let tag = if self.inside { "</think>" } else { "<think>" };
            if let Some(i) = self.pending.find(tag) {
                if !self.inside {
                    out.push_str(&self.pending[..i]);
                }
                self.pending.drain(..i + tag.len());
                self.inside = !self.inside;
                continue;
            }
            // keep a possible partial tag at the end for the next token
            let keep = (1..tag.len()).rev().find(|&n| self.pending.ends_with(&tag[..n])).unwrap_or(0);
            let cut = self.pending.len() - keep;
            if !self.inside {
                out.push_str(&self.pending[..cut]);
            }
            self.pending.drain(..cut);
            return out;
        }
    }

    /// Flush text held back as a possible partial tag.
    fn finish(&mut self) -> String {
        if self.inside { String::new() } else { std::mem::take(&mut self.pending) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_think_blocks() {
        assert_eq!(strip_think("<think>hmm\nok</think>\nAnswer [1]."), "\nAnswer [1].");
        assert_eq!(strip_think("no tags"), "no tags");
    }

    #[test]
    fn think_filter_handles_split_tags() {
        let mut f = ThinkFilter::default();
        let mut out = String::new();
        for t in ["<th", "ink>secret", " stuff</thi", "nk>Visible", " text <", "b>"] {
            out.push_str(&f.push(t));
        }
        assert_eq!(out, "Visible text <b>");
    }
}
