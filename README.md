# graph-rag

[![CI](https://github.com/CoderxHarsh/graph-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/CoderxHarsh/graph-rag/actions/workflows/ci.yml)

Question answering over your own documents that **cites its sources and refuses instead of guessing**.
A Rust (axum) service that builds a Neo4j knowledge graph from text and answers questions with hybrid
retrieval, graph expansion, re-ranking and per-sentence claim verification. It ships with an evaluation
harness that measures every component in an ablation.

**Results so far** (hand-written set: 29 questions, `llama3.2` 3B on a laptop GPU):

| | First version | Current |
|---|---|---|
| Overall accuracy | 93.1% (27/29) | **100% (29/29)** |
| Answerable questions wrongly refused | 2 of 21 | **0 of 21** |
| Unanswerable questions answered anyway | 0 of 8 | **0 of 8** |

This is a small smoke test, not a benchmark. Results on HotpotQA, a public multi-hop benchmark, will be
updated later.

**Design notes:** every decision, the alternatives considered, and the measurements behind it are in
[decisions.md](decisions.md).

---

## What it does

```mermaid
flowchart LR
  subgraph Ingest
    A[text] --> B[sentence-aware chunks]
    B --> C[embed<br/>title + chunk]
    B --> D[LLM extracts typed<br/>entities + relations]
    D --> E[entity resolution<br/>merge aliases]
    C & E --> F[(Neo4j<br/>one transaction)]
  end
  subgraph Query
    Q[question] --> V[vector search] & T[full-text search]
    V & T --> R[reciprocal rank fusion]
    R --> G[graph expansion<br/>neighbours, shared &<br/>related entities]
    G --> S[re-rank<br/>hybrid / LLM / cross-encoder]
    S --> K{best score ≥<br/>MIN_SCORE?}
    K -- no --> X[refuse:<br/>low relevance]
    K -- yes --> L[LLM answers from<br/>numbered passages]
    L --> W[verify each sentence<br/>against its citations]
    W --> Y[answer with citations,<br/>or refuse]
  end
```

**Graph model:** `Document -HAS_CHUNK-> Chunk -NEXT-> Chunk`, `Chunk -MENTIONS-> Entity`,
`Entity -RELATED {type, chunk_id}-> Entity`. Every fact keeps the chunk it came from, so answers
can show the facts they used and deleting a document removes exactly its facts.

### Grounding, in three layers

1. **Relevance gate.** If no retrieved passage scores at least `MIN_SCORE`, the system refuses
   without calling the model.
2. **Citation-forcing prompt.** The model answers only from numbered passages and must cite them.
3. **Claim verification** ([src/verify.rs](src/verify.rs)). Every sentence must be supported by the
   passages it cites: all of its numbers present and most of its content words. A sentence with a
   missing or wrong citation is matched to the passage that supports it. Unsupported sentences are
   removed and reported in `unsupported_claims`. If nothing supported remains, the answer becomes a
   refusal.

## Results

### Hand-written set

6 fictional documents (so the model can't answer from memory), 29 questions, top 5 passages. Rows 1 to 5
add one component at a time; the last row is the default with claim verification switched off.

| Configuration | Overall | Multi-hop | Recall | MRR | False refusal | Hallucination | p50 / p95 ms |
|---|---|---|---|---|---|---|---|
| Vector only | 96.6% | 3/4 | 0.976 | 0.917 | 0% | 0% | 1868 / 3050 |
| + full-text (RRF) | 96.6% | 3/4 | 0.976 | 0.893 | 0% | 0% | 1779 / 3014 |
| + graph expansion | 96.6% | 3/4 | 0.976 | 0.893 | 0% | 0% | 1899 / 2722 |
| **+ hybrid re-rank (default)** | **100%** | **4/4** | 0.976 | 0.944 | 0% | 0% | 1567 / 2159 |
| + LLM re-rank | 100% | 4/4 | 0.976 | 0.944 | 0% | 0% | 3621 / 5101 |
| Default, verification off | 100% | 4/4 | 0.976 | 0.944 | 0% | 0% | 1928 / 2980 |

What this does and doesn't show:

- The rows differ by a single question, so this set can't rank the components.
- Graph expansion and claim verification changed no outcome here. With only 14 chunks and 5 retrieved,
  plain vector search already finds almost everything.
- LLM re-ranking roughly doubled latency for no gain, so it is off by default.

### HotpotQA and retrieval at scale

| Benchmark | Setup | Status |
|---|---|---|
| HotpotQA multi-hop | 125 questions (25 unanswerable) over 1,193 paragraphs, full ablation | Will be updated later |
| Retrieval latency | 1k / 10k / 50k chunks (`scale_bench`) | Will be updated later |
| vLLM vs Ollama throughput | Extraction prompt at concurrency 1 to 16 (`llm_bench`) | Will be updated later |

The datasets and harness for these are already in the repo.

Full reports with per-question failures: [eval/](eval/). The method and caveats are in
[eval/README.md](eval/README.md).

## Run it

```bash
docker compose up -d                                   # Neo4j + Ollama + app on http://localhost:8080
docker compose exec ollama ollama pull nomic-embed-text
docker compose exec ollama ollama pull llama3.2
```

Open http://localhost:8080 for the UI, which shows the streamed answer, clickable citations, the
facts used as a graph, and where the time went. Or run it locally:

```bash
docker compose up -d neo4j
ollama pull nomic-embed-text && ollama pull llama3.2
cp .env.example .env
cargo run --release
```

```bash
curl -XPOST localhost:8080/documents -H 'content-type: application/json' \
  -d '{"title":"Notes","text":"Rust connects to Neo4j over Bolt using the neo4rs crate."}'
curl -XPOST localhost:8080/query -H 'content-type: application/json' \
  -d '{"question":"How does Rust connect to Neo4j?"}'
```

### API

| Method | Path | |
|---|---|---|
| `POST` | `/documents` (`/ingest`) | `{title, text}` → chunks, entities, relations, merged entities, per-stage timings. Identical text is detected and not stored twice. |
| `GET` | `/documents` | list |
| `DELETE` | `/documents/{id}` | removes the document, its chunks, the facts extracted from them, and orphaned entities |
| `POST` | `/query` | `{question, top_k?, fulltext?, graph?, rerank?, min_score?, verify?, weights?}` → answer, `refused` + `refusal_reason`, sources, graph facts, `unsupported_claims`, per-stage timings |
| `POST` | `/query/stream` | same, as Server-Sent Events: `sources`, `token`…, `done` (the verified answer) |
| `POST` | `/retrieve` | every candidate with its re-ranking features (debugging, weight tuning) |
| `GET` | `/health`, `/ready`, `/metrics`, `/stats` | liveness; Neo4j + model reachability; Prometheus; counts |

Per-request options exist so one ingested corpus can be evaluated under every configuration.

### Configuration

Everything is an environment variable; see [.env.example](.env.example). Invalid values stop startup
with a message naming the variable. The most important ones:

| Variable | Default | |
|---|---|---|
| `LLM_PROVIDER` / `LLM_URL` | `ollama` / `http://127.0.0.1:11434` | `openai` works with any OpenAI-compatible server (OpenAI, vLLM, llama.cpp, Ollama's `/v1`) |
| `CHAT_MODEL`, `EMBED_MODEL` | `llama3.2`, `nomic-embed-text` | |
| `RERANK_MODE` | `hybrid` | `none`, `hybrid`, `llm`, `cross` (needs `RERANK_URL`, a text-embeddings-inference re-ranker; `docker compose --profile cross up`) |
| `RERANK_WEIGHTS` | `0.55,0.25,0.15,0.05` | cosine, BM25, coverage, graph (tune with `eval --tune`) |
| `MIN_SCORE` | `0.35` | relevance gate |
| `VERIFY_MODE` | `lexical` | `off`, `lexical`, `llm` |
| `API_KEY` | unset | bearer token for everything except `/`, `/health`, `/ready` |
| `LLM_MAX_TOKENS` | `1024` | stops runaway generations |

## Engineering

- **Tests:** 46 unit tests (chunking, fusion, re-ranking, verification, entity rules, config,
  metrics). Integration tests run the real pipeline against Neo4j with a fake in-process model server,
  so they're deterministic and need no GPU:
  `NEO4J_TEST_URI=127.0.0.1:7687 cargo test --test integration`. The integration tests **wipe** that
  database.
- **CI** ([.github/workflows/ci.yml](.github/workflows/ci.yml)): `fmt`, `clippy -D warnings`, unit and
  integration tests against a Neo4j service container, and a Docker build.
- **Operations:**
  - Prometheus metrics: stage latency histogram, query outcomes, extraction failures, truncated
    generations, HTTP metrics.
  - Bounded concurrency for LLM-backed queries, timeouts, a body size limit, optional API key, and
    CORS off by default.
  - Model calls retried with backoff on 429/5xx, internal errors kept out of responses, and graceful
    shutdown.
- **Writes:** each document is one Neo4j transaction with one `UNWIND` per node or edge kind.

## Limitations

- The lexical verifier checks that a sentence's numbers and words appear in the cited passage, not
  that they belong to the same fact. A number from an unrelated sentence of the same passage passes.
  `VERIFY_MODE=llm` adds a model check ([decisions.md](decisions.md) 9.5).
- Entity resolution is rule-based (type + name patterns). It doesn't resolve pronouns or
  descriptions ("the company").
- Ingestion is dominated by the extraction LLM call (more than 94% of the time on a laptop GPU).
- The published results cover only 29 hand-written questions with a 3B local model. That is too few to
  show which components help ([eval/README.md](eval/README.md)).

## Layout

```
src/
  api.rs        HTTP routes, auth, SSE, metrics endpoint
  rag.rs        ingest and answer pipelines
  graph.rs      Neo4j schema, batched writes, retrieval, graph expansion, delete
  rerank.rs     RRF, hybrid features + score, LLM and cross-encoder re-ranking
  verify.rs     per-sentence claim verification and citation repair
  entity.rs     extraction parsing, normalisation, entity resolution
  chunker.rs    sentence-aware chunking
  llm.rs        Ollama / OpenAI-compatible client, retries, streaming
  config.rs     strict env config
  bin/eval.rs           benchmark harness: ablation, LLM judge, weight tuning
  bin/prepare_hotpot.rs HotpotQA -> eval dataset
  bin/scale_bench.rs    retrieval latency vs corpus size
  bin/llm_bench.rs      model server throughput at several concurrency levels
static/index.html       demo UI
tests/integration.rs    end-to-end tests (real Neo4j, fake model server)
```

## Contributing

Issues and pull requests are welcome. Before opening one, run what CI runs: `cargo fmt --check`,
`cargo clippy --all-targets -- -D warnings` and `cargo test`.

## License

Code: [MIT](LICENSE). `eval/hotpot_dataset.json` is derived from [HotpotQA](https://hotpotqa.github.io/)
and stays under CC BY-SA 4.0.
