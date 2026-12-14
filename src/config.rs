//! Configuration from environment variables.
//!
//! Every value has a default, but a value that is *set* and invalid is a startup
//! error: a typo such as `MIN_SCORE=0,35` must not silently fall back to 0.35.

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RerankMode {
    /// keep first-stage (fusion) order; scores are still computed for the refusal gate
    None,
    /// cosine + BM25 + query-term coverage + graph bonus
    Hybrid,
    /// hybrid, then an LLM relevance judge over the shortlist
    Llm,
    /// hybrid, then a cross-encoder served over HTTP (`RERANK_URL`, TEI `/rerank` API)
    Cross,
}

impl FromStr for RerankMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim().to_lowercase().as_str() {
            "none" => Self::None,
            "hybrid" => Self::Hybrid,
            "llm" => Self::Llm,
            "cross" => Self::Cross,
            other => bail!("unknown rerank mode {other:?} (none|hybrid|llm|cross)"),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VerifyMode {
    /// no claim-level check (citation numbers are still validated)
    Off,
    /// every sentence must cite a passage that contains its numbers and most of its content words
    Lexical,
    /// lexical, then an LLM judges each remaining sentence against its cited passages
    Llm,
}

impl FromStr for VerifyMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        Ok(match s.trim().to_lowercase().as_str() {
            "off" => Self::Off,
            "lexical" => Self::Lexical,
            "llm" => Self::Llm,
            other => bail!("unknown verify mode {other:?} (off|lexical|llm)"),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    /// Ollama native API (`/api/embed`, `/api/chat`)
    Ollama,
    /// any OpenAI-compatible server (`/embeddings`, `/chat/completions`); `LLM_URL` includes `/v1`
    OpenAi,
}

/// Weights of the hybrid re-ranking score. See `rerank.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Weights {
    pub cosine: f64,
    pub bm25: f64,
    pub coverage: f64,
    pub graph: f64,
}

impl Default for Weights {
    fn default() -> Self {
        Self { cosine: 0.55, bm25: 0.25, coverage: 0.15, graph: 0.05 }
    }
}

impl FromStr for Weights {
    type Err = anyhow::Error;
    /// `"cosine,bm25,coverage,graph"`, e.g. `0.55,0.25,0.15,0.05`
    fn from_str(s: &str) -> Result<Self> {
        let v: Vec<f64> = s
            .split(',')
            .map(|p| p.trim().parse::<f64>().with_context(|| format!("bad weight {p:?}")))
            .collect::<Result<_>>()?;
        ensure!(v.len() == 4, "expected 4 comma-separated weights (cosine,bm25,coverage,graph), got {}", v.len());
        ensure!(v.iter().all(|w| (0.0..=1.0).contains(w)), "weights must be in [0, 1]");
        Ok(Self { cosine: v[0], bm25: v[1], coverage: v[2], graph: v[3] })
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    // server
    pub bind_addr: String,
    /// if set, every endpoint except `/`, `/health` and `/ready` requires `Authorization: Bearer <key>`
    pub api_key: Option<String>,
    /// allowed CORS origins; empty = no CORS headers (the bundled UI is same-origin)
    pub cors_origins: Vec<String>,
    pub max_body_bytes: usize,
    /// separate, larger limit for `POST /documents/pdf`
    pub max_pdf_bytes: usize,
    pub max_concurrent_queries: usize,
    pub query_timeout_secs: u64,
    pub ingest_timeout_secs: u64,

    // neo4j
    pub neo4j_uri: String,
    pub neo4j_user: String,
    pub neo4j_password: String,

    // models
    pub provider: Provider,
    pub llm_url: String,
    pub llm_api_key: Option<String>,
    /// embeddings may come from another server than chat (e.g. chat on vLLM, embeddings on
    /// Ollama); each defaults to the chat setting
    pub embed_provider: Provider,
    pub embed_url: String,
    pub embed_api_key: Option<String>,
    pub embed_model: String,
    pub chat_model: String,
    /// task prefixes some embedding models are trained with (nomic-embed-text: `search_document: ` / `search_query: `)
    pub embed_doc_prefix: String,
    pub embed_query_prefix: String,
    pub llm_timeout_secs: u64,
    pub llm_retries: u32,
    /// cap on generated tokens per call; stops runaway generations (repetition loops)
    pub llm_max_tokens: u32,

    // ingestion
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub extract_entities: bool,
    pub extract_concurrency: usize,
    /// loose floor on entity-name embedding similarity for a merge; the name/type
    /// rules make the actual decision (see entity.rs for why)
    pub entity_merge_threshold: f64,

    // retrieval
    pub vector_k: usize,
    pub fulltext_k: usize,
    pub use_fulltext: bool,
    pub use_graph: bool,
    pub graph_expand_limit: usize,
    /// entities mentioned by more chunks than this are not used for graph expansion (hubs)
    pub graph_max_degree: usize,
    pub rerank_top_n: usize,
    pub rerank_mode: RerankMode,
    pub rerank_url: Option<String>,
    pub weights: Weights,

    // answering
    pub min_score: f64,
    pub verify_mode: VerifyMode,
}

/// Reads a value with a default; set-but-invalid is an error.
struct Env<F: Fn(&str) -> Option<String>>(F);

impl<F: Fn(&str) -> Option<String>> Env<F> {
    fn raw(&self, key: &str) -> Option<String> {
        (self.0)(key)
    }
    fn str(&self, key: &str, default: &str) -> String {
        self.raw(key).unwrap_or_else(|| default.to_string())
    }
    fn opt(&self, key: &str) -> Option<String> {
        self.raw(key).map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
    }
    fn parse<T: FromStr>(&self, key: &str, default: T) -> Result<T>
    where
        T::Err: std::fmt::Display,
    {
        match self.raw(key) {
            None => Ok(default),
            Some(v) => v.trim().parse::<T>().map_err(|e| anyhow::anyhow!("invalid {key}={v:?}: {e}")),
        }
    }
    fn flag(&self, key: &str, default: bool) -> Result<bool> {
        match self.raw(key).map(|v| v.trim().to_lowercase()) {
            None => Ok(default),
            Some(v) => match v.as_str() {
                "1" | "true" | "yes" | "on" => Ok(true),
                "0" | "false" | "no" | "off" => Ok(false),
                _ => bail!("invalid {key}={v:?}: expected true/false"),
            },
        }
    }
}

impl Config {
    pub fn from_env() -> Result<Self> {
        Self::from_lookup(|k| std::env::var(k).ok())
    }

    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self> {
        let e = Env(lookup);
        let parse_provider = |key: &str, default: &str| -> Result<Provider> {
            match e.str(key, default).to_lowercase().as_str() {
                "ollama" => Ok(Provider::Ollama),
                "openai" => Ok(Provider::OpenAi),
                other => bail!("invalid {key}={other:?}: expected ollama|openai"),
            }
        };
        let default_url = |p: Provider| match p {
            Provider::Ollama => "http://127.0.0.1:11434",
            Provider::OpenAi => "https://api.openai.com/v1",
        };
        let provider = parse_provider("LLM_PROVIDER", "ollama")?;
        // OLLAMA_URL is the pre-provider name of LLM_URL
        let llm_url = e.opt("LLM_URL").or_else(|| e.opt("OLLAMA_URL")).unwrap_or_else(|| default_url(provider).into());
        let llm_api_key = e.opt("LLM_API_KEY");
        let embed_provider = match e.opt("EMBED_PROVIDER") {
            Some(_) => parse_provider("EMBED_PROVIDER", "ollama")?,
            None => provider,
        };
        let embed_url = e.opt("EMBED_URL").unwrap_or_else(|| {
            if e.opt("EMBED_PROVIDER").is_some() { default_url(embed_provider).into() } else { llm_url.clone() }
        });
        let embed_api_key = e.opt("EMBED_API_KEY").or_else(|| llm_api_key.clone());
        let embed_model = e.str("EMBED_MODEL", "nomic-embed-text");
        let nomic = embed_model.contains("nomic");
        let cfg = Self {
            bind_addr: e.str("BIND_ADDR", "127.0.0.1:8080"),
            api_key: e.opt("API_KEY"),
            cors_origins: e
                .opt("CORS_ORIGINS")
                .map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
                .unwrap_or_default(),
            max_body_bytes: e.parse("MAX_BODY_BYTES", 5 * 1024 * 1024)?,
            max_pdf_bytes: e.parse("MAX_PDF_BYTES", 20 * 1024 * 1024)?,
            max_concurrent_queries: e.parse("MAX_CONCURRENT_QUERIES", 4)?,
            query_timeout_secs: e.parse("QUERY_TIMEOUT_SECS", 120)?,
            ingest_timeout_secs: e.parse("INGEST_TIMEOUT_SECS", 900)?,

            neo4j_uri: e.str("NEO4J_URI", "127.0.0.1:7687"),
            neo4j_user: e.str("NEO4J_USER", "neo4j"),
            neo4j_password: e.str("NEO4J_PASSWORD", "password123"),

            provider,
            llm_url,
            llm_api_key,
            embed_provider,
            embed_url,
            embed_api_key,
            chat_model: e.str("CHAT_MODEL", "llama3.2"),
            embed_doc_prefix: e
                .raw("EMBED_DOC_PREFIX")
                .unwrap_or_else(|| if nomic { "search_document: " } else { "" }.into()),
            embed_query_prefix: e
                .raw("EMBED_QUERY_PREFIX")
                .unwrap_or_else(|| if nomic { "search_query: " } else { "" }.into()),
            embed_model,
            llm_timeout_secs: e.parse("LLM_TIMEOUT_SECS", 300)?,
            llm_retries: e.parse("LLM_RETRIES", 2)?,
            llm_max_tokens: e.parse("LLM_MAX_TOKENS", 1024)?,

            chunk_size: e.parse("CHUNK_SIZE", 800)?,
            chunk_overlap: e.parse("CHUNK_OVERLAP", 150)?,
            extract_entities: e.flag("EXTRACT_ENTITIES", true)?,
            extract_concurrency: e.parse("EXTRACT_CONCURRENCY", 4)?,
            entity_merge_threshold: e.parse("ENTITY_MERGE_THRESHOLD", 0.60)?,

            vector_k: e.parse("VECTOR_K", 20)?,
            fulltext_k: e.parse("FULLTEXT_K", 20)?,
            use_fulltext: e.flag("USE_FULLTEXT", true)?,
            use_graph: e.flag("USE_GRAPH", true)?,
            graph_expand_limit: e.parse("GRAPH_EXPAND_LIMIT", 10)?,
            graph_max_degree: e.parse("GRAPH_MAX_DEGREE", 50)?,
            rerank_top_n: e.parse("RERANK_TOP_N", 5)?,
            rerank_mode: e.parse("RERANK_MODE", RerankMode::Hybrid)?,
            rerank_url: e.opt("RERANK_URL"),
            weights: e.parse("RERANK_WEIGHTS", Weights::default())?,

            min_score: e.parse("MIN_SCORE", 0.35)?,
            verify_mode: e.parse("VERIFY_MODE", VerifyMode::Lexical)?,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<()> {
        ensure!(self.chunk_size >= 50, "CHUNK_SIZE must be >= 50");
        ensure!(self.chunk_overlap < self.chunk_size, "CHUNK_OVERLAP must be smaller than CHUNK_SIZE");
        ensure!((0.0..=1.0).contains(&self.min_score), "MIN_SCORE must be in [0, 1]");
        ensure!((0.0..=1.0).contains(&self.entity_merge_threshold), "ENTITY_MERGE_THRESHOLD must be in [0, 1]");
        ensure!(self.vector_k > 0, "VECTOR_K must be > 0");
        ensure!((1..=50).contains(&self.rerank_top_n), "RERANK_TOP_N must be in 1..=50");
        ensure!(self.extract_concurrency > 0, "EXTRACT_CONCURRENCY must be > 0");
        ensure!(self.llm_max_tokens >= 64, "LLM_MAX_TOKENS must be >= 64");
        ensure!(self.max_concurrent_queries > 0, "MAX_CONCURRENT_QUERIES must be > 0");
        ensure!(
            self.rerank_mode != RerankMode::Cross || self.rerank_url.is_some(),
            "RERANK_MODE=cross needs RERANK_URL (a text-embeddings-inference reranker)"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn cfg(pairs: &[(&str, &str)]) -> Result<Config> {
        let m: HashMap<String, String> = pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect();
        Config::from_lookup(|k| m.get(k).cloned())
    }

    #[test]
    fn defaults_are_valid() {
        let c = cfg(&[]).unwrap();
        assert_eq!(c.rerank_mode, RerankMode::Hybrid);
        assert_eq!(c.embed_query_prefix, "search_query: ");
        assert_eq!(c.weights, Weights::default());
    }

    #[test]
    fn invalid_number_is_an_error_not_a_default() {
        let err = cfg(&[("MIN_SCORE", "0,35")]).unwrap_err().to_string();
        assert!(err.contains("MIN_SCORE"), "{err}");
        assert!(cfg(&[("EXTRACT_ENTITIES", "maybe")]).is_err());
        assert!(cfg(&[("RERANK_MODE", "fancy")]).is_err());
    }

    #[test]
    fn cross_rerank_needs_url() {
        assert!(cfg(&[("RERANK_MODE", "cross")]).is_err());
        assert!(cfg(&[("RERANK_MODE", "cross"), ("RERANK_URL", "http://x")]).is_ok());
    }

    #[test]
    fn weights_parse() {
        let w: Weights = "0.5, 0.3, 0.2, 0".parse().unwrap();
        assert_eq!(w.bm25, 0.3);
        assert!("0.5,0.3".parse::<Weights>().is_err());
        assert!("2,0,0,0".parse::<Weights>().is_err());
    }

    #[test]
    fn overlap_must_be_smaller_than_size() {
        assert!(cfg(&[("CHUNK_SIZE", "100"), ("CHUNK_OVERLAP", "100")]).is_err());
    }

    #[test]
    fn embeddings_can_use_a_separate_server() {
        let c = cfg(&[("LLM_PROVIDER", "openai"), ("LLM_URL", "http://vllm:8000/v1")]).unwrap();
        assert_eq!((c.embed_provider, c.embed_url.as_str()), (Provider::OpenAi, "http://vllm:8000/v1"));
        let c = cfg(&[("LLM_PROVIDER", "openai"), ("LLM_URL", "http://vllm:8000/v1"), ("EMBED_PROVIDER", "ollama")])
            .unwrap();
        assert_eq!((c.embed_provider, c.embed_url.as_str()), (Provider::Ollama, "http://127.0.0.1:11434"));
    }

    #[test]
    fn empty_prefix_can_be_forced() {
        let c = cfg(&[("EMBED_QUERY_PREFIX", "")]).unwrap();
        assert_eq!(c.embed_query_prefix, "");
    }
}
