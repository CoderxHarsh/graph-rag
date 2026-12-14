# Decisions

Every non-trivial decision made while improving this project, with the reason for it. Each entry
says what was decided, why, and what else was considered. Numbers come from measurements on the
development machine (RTX 4050 laptop GPU, Ollama 0.40.4, `llama3.2` 3B, `nomic-embed-text`) unless
stated otherwise.

Entries are grouped by area, not by time. "Evidence" points to the measurement behind a decision.

---

## 0. How the work was done

### 0.1 Measure the original code before changing anything
**Decision:** I copied the original source to a scratch folder, built it, and ran its eval on this
machine before any change.
**Why:** "Improved X by Y%" is only honest if both numbers come from the same machine, models and
data. The README's old numbers came from a different run (for example, 55 s ingest there vs 123.6 s here
on a cold model).
**Evidence:** baseline reproduced: 93.1% overall, same two failures (`s10`, `m02`).

### 0.2 Use a separate, throwaway Neo4j for experiments
**Decision:** all experiments and tests run against a separate container (`graphrag-scratch-neo4j`,
ports 17474/17687), never against the project's `graphdatabase_neo4j_data` volume.
**Why:** the eval and the integration tests wipe the database. The existing volume might hold
data worth keeping, so I didn't touch it.

---

## 1. Diagnosing the two eval failures

### 1.1 Diagnose before tuning
**Decision:** I replayed the exact prompt for each failing question and looked at retrieval scores
and raw model output before changing any setting.
**Why:** the obvious fix ("too many refusals, lower `MIN_SCORE`", as the old README suggested) would
have been wrong.
**Evidence:**
- `s10` ("How long is the warranty for Pixie?"): the correct passage ranked #1 with score 0.774,
  well above the 0.35 gate. The model answered correctly ("The warranty for Pixie is 12 months.")
  but without a `[n]` citation, so the old checker replaced the answer with a refusal.
- `m02`: the model hedged, but it did state the needed fact ("the warranty period for Atlas is 24
  months"), again without citations.
- Neither was a retrieval failure. Both were the citation format being stricter than the evidence
  required.

### 1.2 Fix with claim-level verification, not by loosening checks
**Decision:** I replaced "the answer must contain at least one valid `[n]`" with per-sentence
verification (`src/verify.rs`):
- Every sentence must be supported by the passage(s) it cites.
- A sentence with no citation is matched to the passage that supports it, and that citation is added.
- Unsupported sentences are dropped and reported in `unsupported_claims`.
- If no supported sentence remains, the answer becomes a refusal.

**Why:** the old rule was too strict in one way and too lenient in another:
- **Too strict:** correct answers without `[n]` were refused (the two failures).
- **Too lenient:** one valid `[1]` anywhere made the whole answer count as grounded, even if other
  sentences were invented.

The new rule judges content instead of formatting.

**Alternatives considered:**
- *Only add a citation example to the prompt:* helps, but small models still forget.
- *Lower `MIN_SCORE`:* doesn't touch the actual cause.
- *Accept uncited answers:* loses the hallucination guard.

### 1.3 Lexical support check as the default, LLM check optional
**Decision:** `VERIFY_MODE=lexical` (default) requires:
- every number in the sentence appears in the cited passages, and
- at least 50% of its content words do (stopwords removed, light 5-character prefix stemming).

`VERIFY_MODE=llm` adds an LLM judge on the sentences that survive. `off` only validates citation numbers.

**Why:**
- The lexical check is deterministic, free and fast (under 1 ms). It catches the most damaging
  hallucination in RAG: wrong numbers, dates and quantities.
- The LLM check catches paraphrased fabrications but costs a model call and can itself be wrong.
  So it's opt-in.

**Trade-off:** heavy paraphrase can fail the 50% overlap test. The ablation's "verification off" row
measures what this check costs and buys.

### 1.4 Rules for statements of absence
**Decision:** sentences like "the documents do not mention X" need no word overlap, but any number in
them must still be supported. An answer made only of such sentences counts as a refusal.
**Why:**
- The prompt tells the model to say what is missing, so these sentences are legitimate and must not
  be dropped.
- They can still smuggle in an invented number.
- An answer that says nothing but "not mentioned" is a refusal in substance.

### 1.5 Prompt changes, without naming eval cases
**Decision:** the answer prompt now:
- shows a citation example,
- tells the model to connect facts across passages,
- says to report conflicting passages and cite each side,
- asks for one to three sentences.

The example is generic ("The device weighs 2 kg [3].").
**Why:** each change targets an observed failure (missing citations, hedging on `m02`) or a case
any real corpus has (documents that disagree). I deliberately did **not** write the `m02` case
into the prompt ("if one passage says X deployed Atlas…"). That would be overfitting to the test set
and would inflate the score dishonestly.

---

## 2. Retrieval

### 2.1 Use nomic-embed-text's task prefixes
**Decision:** documents are embedded as `search_document: …` and queries as `search_query: …`
(automatic for nomic models, overridable with `EMBED_DOC_PREFIX` / `EMBED_QUERY_PREFIX`).
**Why:** nomic-embed-text was trained with these prefixes, and its model card says retrieval quality
depends on them. The original code didn't use them.

### 2.2 Put the document title into embeddings and the full-text index
**Decision:**
- Chunks are embedded as `title + "\n" + text`.
- The full-text index covers `text` and `doc_title`.
- BM25 in the reranker also sees the title.

**Why:** chunks often don't name their subject ("It weighs 1.2 kg."), and the title supplies it
("Pixie Drone Handbook"). This matters even more for Wikipedia-style corpora such as HotpotQA, where
the title *is* the entity. This technique is known as contextual chunk headers.

### 2.3 Full-text query without stopwords
**Decision:** the Lucene query is the reranker's tokenizer output (content words, stopwords
removed) OR-ed together.
**Why:** the old version OR-ed every word longer than 2 characters, including "what", "does" and
"the", which matches almost everything and dilutes BM25.

### 2.4 Graph expansion: add a real multi-hop step, cap hubs, rank expanded chunks
**Decision:** expansion now adds three kinds of chunks:
- neighbouring chunks (weight 1),
- chunks sharing an entity with a seed (weight 1),
- **chunks mentioning an entity that is `RELATED` to one the seed mentions (weight 0.5)**.

Entities mentioned by more than `GRAPH_MAX_DEGREE` (50) chunks are skipped, and expanded chunks are
ordered by summed weight before the limit applies.

**Why:**
- The old expansion never used the extracted relations, which are the "graph" in graph RAG.
- Without a degree cap, hub entities ("the company") connect everything, and on large corpora
  expansion would return arbitrary chunks.
- Without ordering, `LIMIT` picked arbitrary chunks.

### 2.5 The relevance gate uses the same score in every ablation row
**Decision:** with `rerank=none`, the fusion order is kept for selecting passages, but every
candidate still gets the hybrid score, and the refusal gate uses it.
**Why:** if the gate used cosine in one row and the hybrid score in another, `MIN_SCORE` would mean
different things per row, and the ablation would compare thresholds, not components. Keeping the gate
fixed means rows differ only in what is retrieved and how it's ordered.

### 2.6 Re-ranking weights: configurable, exposed, and tuned on a held-out split
**Decision:**
- `RERANK_WEIGHTS=cosine,bm25,coverage,graph` (default 0.55, 0.25, 0.15, 0.05).
- `POST /retrieve` returns every candidate's raw features.
- `eval --tune` grid-searches the weights on a dev half of the questions and reports the held-out
  test half, plus a `MIN_SCORE` sweep.

**Why:**
- "Where did 0.55 come from?" had no answer before.
- Tuning offline from returned features costs no LLM calls and takes seconds.
- Reporting on a separate test split keeps the tuned number honest.
- The search keeps cosine + BM25 + coverage = 0.95 so the score scale, and therefore `MIN_SCORE`,
  stays comparable.

### 2.7 Cross-encoder through an HTTP server, not inside the binary
**Decision:** `RERANK_MODE=cross` calls a Hugging Face text-embeddings-inference server
(`RERANK_URL`, `/rerank` API, for example `BAAI/bge-reranker-base`).
**Why:** running a cross-encoder in-process would pull in ONNX Runtime or libtorch (large native
dependencies, a hard Windows build). TEI is the standard serving path and runs as a Docker
container. Its score is blended 50/50 with the hybrid score, like the LLM reranker.

### 2.8 Deterministic tie-breaking
**Decision:** fusion ties are broken by chunk id, and re-rank ties by fusion rank.
**Why:** `HashMap` iteration order is random, so equal-score candidates could swap between runs and
make eval results non-reproducible.

---

## 3. Ingestion

### 3.1 Run entity extraction concurrently
**Decision:** chunks are sent to the extractor `EXTRACT_CONCURRENCY` (default 4) at a time, keeping
order, instead of one by one.
**Why:** extraction is the dominant ingest cost (about 3.4 s per chunk with llama3.2).
**Evidence:** 4 identical requests to Ollama took 13.6 s sequentially and 6.9 s concurrently
(1.98×) on this machine. The gain depends on the Ollama server's `OLLAMA_NUM_PARALLEL`.

### 3.2 Batched writes: one `UNWIND` per kind, one transaction per document
**Decision:** chunks, `NEXT` links, entities, mentions and relations are each written with a single
`UNWIND` statement inside one transaction.
**Why:** the old code issued one round trip per chunk, per entity and per relation (an N+1 pattern).
One transaction also means a failed ingest leaves no half-written document.

### 3.3 Duplicate detection by content hash
**Decision:**
- Each document stores the SHA-256 of its whitespace-normalised text.
- Re-ingesting the same text returns the existing id with `duplicate: true` and writes nothing.
- The title is not part of the hash.

**Why:** re-running an ingest script used to duplicate every chunk, which skews retrieval because the
same text then fills several top-k slots. Identical text under a different title is still the same
content.

### 3.4 Typed entities and self-contained relations
**Decision:**
- The extractor returns `{name, type}` with a fixed type set.
- It's told to name the specific subject of each relation ("Pixie -[has warranty of]-> 12 months",
  not "warranty -[is]-> 12 months").
- Relation endpoints are added as entities.

**Why:**
- Types are needed for safe entity merging (see 3.5).
- The diagnosis in 1.1 showed facts like `warranty -[covers duration]-> 12 months`, which lose which
  product they're about and mislead the model.
- Endpoints that aren't entities never get `MENTIONS` edges, so expansion could not reach them.

### 3.5 Entity resolution is decided by rules; embeddings only find candidates
**Decision:** two names merge into one node only if all of these hold:
- They have the same specific type (unknown/OTHER never merges).
- They pass a name rule: a token prefix ("Helios" → "Helios Robotics"), or an acronym ("ROS" →
  "Robot Operating System"), or, **inside one document only**, a single-token person name matching a
  first or last name.
- There is exactly one possible target ("Daniel" is not merged when both "Daniel Reyes" and
  "Daniel Park" exist).
- They pass a loose embedding floor (`ENTITY_MERGE_THRESHOLD`, 0.60).

The entity vector index is used only to find candidates in existing data.
**Why:** I measured name-embedding similarity and it does **not** separate true from false merges:

| Should merge | cos | Should NOT merge | cos |
|---|---|---|---|
| Helios ~ Helios Robotics | 0.885 | Atlas ~ Atlas Mountains | 0.891 |
| Brightmart ~ Brightmart Group | 0.941 | Helios ~ HeliosOS | 0.913 |
| Maria ~ Maria Okafor | 0.747 | Paris ~ Paris Hilton | 0.833 |
| ROS ~ Robot Operating System | 0.662 | Washington ~ Washington Post | 0.833 |

Any threshold either misses real merges or makes wrong ones. Type plus name rules separate them:
Paris (PLACE) vs Paris Hilton (PERSON), Atlas (PRODUCT) vs Atlas Mountains (PLACE). First names are
not identities across documents, so person-name shortening is allowed only within one document.
**Alternative considered:** LLM-based entity resolution. It's more accurate but costs a model call per
candidate pair. Rules were enough for this project, and that's documented as a known limitation.

### 3.6 Delete removes the facts that came from the document
**Decision:**
- `DELETE /documents/{id}` removes the document and its chunks.
- It removes every `RELATED` edge whose `chunk_id` belonged to those chunks.
- It removes entities that are no longer mentioned anywhere, checking only entities this document
  touched.

**Why:** facts carry their source chunk (provenance), so deletion can be exact. Scanning only touched
entities keeps deletion cost proportional to the document, not the database.

### 3.7 Fail fast when the embedding model changes
**Decision:** at startup, an existing vector index whose dimension differs from the current model's
output stops the server with instructions.
**Why:** before, this failed later with a confusing Neo4j error on the first query. The README only
mentioned it as a tuning note.

### 3.8 Sentence splitter ignores abbreviations and initials
**Decision:** "Dr.", "e.g.", "Inc." and single capital initials ("J. K. Rowling") no longer end a
sentence. I removed "no" from the abbreviation list.
**Why:** wrong splits produce fragments like "J." as sentences. "No." was removed because "The answer
was no." is a real sentence ending and more common than "No. 5".

---

### 3.10 PDF ingestion: text layer, cleaned, with page numbers
**Decision:** `POST /documents/pdf` extracts text per page with the `pdf-extract` crate, cleans it
(`src/pdf.rs`), and then uses the same pipeline as plain text. Chunks store the pages they come from.
**Why each extra step exists:**
- *Cleaning:* a PDF stores positioned glyphs, not paragraphs. Without it, wrapped lines, "main-/tenance"
  and a footer on every page end up in chunks and entities.
- *Chunking across pages:* pages are joined before chunking, so a sentence that runs over a page end stays
  whole. A marker character tracks the page while splitting.
- *Page numbers in sources:* a citation into a 200-page PDF is only checkable if it names the page.
- *Blocking thread:* parsing is CPU-bound and the parser can panic on malformed files. In its own thread
  that becomes a 400 for one request.
- *Separate size limit:* `MAX_PDF_BYTES` (20 MB), since PDFs are much larger than their text.

**Alternatives considered:** PDF-to-Markdown converters (Docling, Marker, MarkItDown). Layout-aware ones
handle tables, headings and scans better, but add a Python service, and some need large models. They fit
as an optional external service, like the cross-encoder (2.7).
**Limitation:** no OCR, tables lose their structure, and private-use glyphs are dropped.
**Measured on a 40-page PDF** (26 questions, first run, before 3.11):
- 23/26 overall. All 19 answered questions cite a passage whose page range includes the expected page.
- The PDF set its code font letter by letter ("c h u n k _ i d"), so cleaning now joins such runs.
- 28 of 128 extraction outputs hit the 1,024-token limit. Cut-off JSON doesn't parse, so those chunks got
  no entities. Fixed in 3.11.
- One wrong answer (an invented "binary search") passed both the lexical verifier and the LLM judge. Word
  overlap can't catch a single invented detail in a supported sentence (9.5).

### 3.11 Cap list lengths with a JSON schema; recover cut-off output
**Decision:**
- On Ollama, extraction sends a JSON schema as `format`, with at most 20 entities and 20 relations.
- If output is still cut off, the complete items are kept instead of dropping the whole reply.
- Repeated relations count once.

**Why:** 28 of 128 chunks of the PDF hit the token limit. The raw replies I opened were not long but stuck,
repeating the same items. A higher limit would only make the loop longer. The schema ends the list, and the
model moves on to the next field.
**Measured:** the same 128 chunks, sent directly to llama3.2:

| | JSON mode | Schema |
|---|---|---|
| Cut-off replies | 27 | 0 |
| Distinct entities / relations found in the text | 1,010 / 764 | 1,391 / 1,101 |
| Output tokens | 63,928 | 52,654 |

A full ingest went from 18.0 to 12.7 minutes. Default accuracy stayed at 23/26 on the PDF and 29/29 on the
hand-written set, so the gain is completeness and speed, not better answers.
**Detail:** the model writes fields in the schema's key order, and `serde_json` sorts keys by default, which
put `relation` before `source`. The `preserve_order` feature keeps the prompt's order.
**Alternatives considered:** a repeat penalty also punishes names that legitimately repeat in JSON.
**Trade-off:** chunks with more than 20 entities or relations lose the rest. OpenAI-compatible servers differ
in schema support, so they get plain JSON mode plus the recovery step.

---

## 4. API and operations

### 4.1 Library crate plus a thin `main.rs`
**Decision:** all logic lives in `src/lib.rs` modules; `main.rs` only wires config, metrics and the
server.
**Why:** integration tests and the extra binaries (`prepare_hotpot`, the scale benchmark) need to call
the pipeline directly. A binary-only crate can't be imported.

### 4.2 Optional API key, constant-time comparison
**Decision:**
- If `API_KEY` is set, every route except `/`, `/health` and `/ready` needs
  `Authorization: Bearer <key>`.
- The comparison is constant-time.
- The server warns at startup when it listens on a non-local address without a key.

**Why:**
- Local development stays frictionless.
- Health probes from orchestrators carry no credentials.
- Constant-time comparison avoids leaking the key through timing.

### 4.3 CORS off by default
**Decision:** no CORS headers unless `CORS_ORIGINS` lists allowed origins (the old code was
`CorsLayer::permissive()`).
**Why:** the bundled UI is served from the same origin, so it needs no CORS. Permissive CORS lets any
website call the API from a visitor's browser.

### 4.4 Concurrency cap and timeouts rather than per-IP rate limiting
**Decision:**
- A semaphore bounds concurrent LLM-backed queries (`MAX_CONCURRENT_QUERIES`).
- Query and ingest calls have timeouts and return 504 on expiry.
- Request bodies are limited (`MAX_BODY_BYTES`).
- Questions are capped at 2,000 characters.

**Why:** the scarce resource is the GPU and model server, not network capacity. A concurrency cap
protects it directly. Per-IP rate limiting belongs in a reverse proxy and would add a dependency for
little gain here.

### 4.5 Internal errors are logged, not returned
**Decision:** 500 responses say "internal error (see server log)"; the details go to the log.
**Why:** error chains can contain hostnames, queries and paths, which shouldn't reach clients.

### 4.6 Prometheus metrics without an HTTP listener
**Decision:** the `metrics` crate with the Prometheus exporter in recorder-only mode, served at
`/metrics` by axum itself. Recorded metrics:
- stage latency histogram (`rag_stage_seconds{stage}`),
- query outcomes (`rag_queries_total{outcome}`),
- extraction failures,
- ingested chunks,
- HTTP request counts and latency per route.

**Why:** a second listener port is one more thing to configure and secure. Without an installed
recorder (tests), the macros do nothing.

### 4.7 Streaming over SSE; the final event is authoritative
**Decision:** `POST /query/stream` sends:
1. `sources` (retrieval results),
2. `token` events (raw model output),
3. `done` with the verified answer, which replaces the streamed text.

**Why:** verification needs the full answer, so streamed tokens can't be verified as they arrive. I
stream for responsiveness, then let the verified answer win. The UI shows the swap, so this is
visible rather than hidden.

### 4.8 Model provider as an enum, not a trait object
**Decision:** one `LlmClient` with `Provider::{Ollama, OpenAi}`; `OpenAi` covers any
OpenAI-compatible server (OpenAI, vLLM, llama.cpp server, Ollama's own `/v1`).
**Why:**
- Two wire formats don't justify `async-trait` and dynamic dispatch.
- "OpenAI-compatible" already covers most providers.
- It can be tested locally against Ollama's `/v1` endpoint.

### 4.9 Retries only where they can help
**Decision:**
- Retry (exponential backoff, `LLM_RETRIES`) on connection errors, timeouts, 429 and 5xx.
- Other 4xx errors fail immediately.

**Why:** a 404 "model not found" will never succeed on retry; a busy or restarting server often will.

### 4.10 Strip `<think>` blocks
**Decision:** reasoning models' `<think>…</think>` output is removed, including when the tags are
split across streamed tokens.
**Why:** reasoning models such as `qwen3` emit their thinking inline. That text would otherwise reach the
answer, the citation check and the UI.

### 4.11 Strict configuration
**Decision:** a set-but-invalid environment variable stops startup with a message naming it.
Cross-field rules are checked too (overlap < chunk size, `RERANK_MODE=cross` needs `RERANK_URL`).
**Why:** before, `MIN_SCORE=0,35` silently ran with 0.35, and `RERANK_MODE=LLM` silently ran
hybrid.

---

## 5. Evaluation

### 5.1 Add a public multi-hop benchmark (HotpotQA)
**Decision:** `prepare_hotpot` builds a dataset from the HotpotQA dev set (distractor setting):
- 100 answerable questions (78 bridge, 22 comparison) with all 10 of their paragraphs in the corpus
  (1,193 documents in total),
- 25 unanswerable questions,
- deterministic sampling (seed 7).

**Why:** the original corpus had 14 chunks with top-5 retrieval, so it returned about a third of the
corpus. High recall was nearly guaranteed. HotpotQA is a standard multi-hop benchmark, and its
distractor paragraphs are selected to be lexically similar, so retrieval has to work.

### 5.2 How the unanswerable questions are built
**Decision:** a question is unanswerable when:
- its gold paragraphs are absent from the corpus,
- its distractor paragraphs are present,
- its answer string appears in no document,
- it is not a yes/no question.

The construction is re-checked after all documents are added.
**Why:**
- The model sees topically close text and must still refuse. That's the realistic failure mode, not
  an obviously unrelated question.
- Yes/no questions are excluded because the answer string check can't apply to them.
- Wikipedia facts may be in the model's weights, so this also tests that it doesn't answer from
  memory.

### 5.3 Download from Hugging Face instead of the original CMU server
**Decision:** I fetched 1,000 dev rows from the Hugging Face datasets-server API (`hf_rows_*.json`).
The raw files go in `eval/data/` (gitignored); the generated `eval/hotpot_dataset.json` is kept.
**Why:** `curtis.ml.cmu.edu` was unreachable (connection timeout). It's the same dataset (dev,
distractor), served as JSON. Keeping the generated file makes results reproducible without
re-downloading. HotpotQA is CC BY-SA 4.0, and the file records its source.

### 5.4 Keyword matching on token boundaries, decimal-aware
**Decision:**
- Answers and keywords are normalised SQuAD-style (lowercase, punctuation and articles removed), then
  matched on whole-token boundaries.
- Decimal points are kept, and thousands separators dropped.

**Why:** plain substring matching counted "no" as present in "I do **no**t know" and "**No**vember",
and "12" in "1.2 kg". HotpotQA has many yes/no answers, so this mattered.

### 5.5 LLM judge as a second opinion, with agreement reported
**Decision:** `--judge MODEL` grades answerable questions with a different model. The report shows
judge accuracy *and* how often it agrees with keyword matching. Keyword matching stays the primary
metric.
**Why:**
- Keyword matching is deterministic but misses correct paraphrases.
- A judge handles paraphrase but has its own errors.
- Reporting agreement shows how far either can be trusted.
- A judge from a different model family than the answering model avoids self-preference bias.

### 5.6 One ingest, many configurations
**Decision:** queries accept per-request overrides (`fulltext`, `graph`, `rerank`, `min_score`,
`verify`, `weights`), and `eval --ablation` runs every configuration against the same ingested data.
**Why:** re-ingesting per configuration would take about 30 minutes each on HotpotQA and add
extraction randomness between rows. Overrides make the rows directly comparable.

### 5.7 Integration tests with a fake model server and a real Neo4j
**Decision:**
- `tests/integration.rs` starts an in-process fake Ollama (deterministic bag-of-words embeddings,
  rule-based extraction, answers that quote passage [1]) and runs the real pipeline against Neo4j.
- The tests are skipped unless `NEO4J_TEST_URI` is set.
- They serialise on a mutex because they share one database.

**Why:**
- Real LLMs are slow and non-deterministic, and CI has no GPU.
- Neo4j behaviour (Cypher, indexes, transactions) is exactly what unit tests can't cover.
- They wipe the database, so they must never run by accident against real data.

**Evidence:** 4/4 pass against Neo4j 5.26. They caught nothing new, but the manual smoke test before
them found the delete-returns-204-for-unknown-id bug (a Cypher aggregation returns one row even with
no match), which the tests now cover.

---

### 3.9 Cap generated tokens; keep enumerations out of JSON examples
**Decision:**
- Every chat call sends a token cap (`LLM_MAX_TOKENS`, default 1024; `num_predict` for Ollama,
  `max_tokens` for OpenAI-compatible servers).
- Hitting the cap is logged and counted (`rag_llm_truncated_total`).
- The extraction prompt now shows a concrete example and lists the entity types in a separate
  sentence instead of inside the JSON template.

**Why:** found during the ingest benchmark. One HotpotQA paragraph ("1st Virginia Regiment") made
llama3.2 loop forever on `"Technology", "Event", "Concept", …`, copying the
`PERSON|ORGANIZATION|…` enumeration from the template. With no cap, and Ollama shifting its context
window, the generation never ended, and that ingest request hung for minutes.
- The cap turns an infinite hang into a bounded failure. The truncated JSON is then dropped for that
  chunk (decision 3.4), and the ingest still succeeds.
- The prompt change removes the trigger: the same paragraph now finishes in 96 tokens.

The original code had the same missing cap, so the bug wasn't introduced by the new prompt; the
new prompt just exposed it.
**Trade-off:** typed extraction produces about 2× more output tokens per chunk than the original
untyped prompt (about 300 vs about 150), so each extraction call is slower. The types are needed for
safe entity merging (3.5).

---

## 6. Demo UI

### 6.1 One static HTML file, served by the server, no build step
**Decision:** `static/index.html` is embedded in the binary with `include_str!` and served at `/`.
It uses vanilla JavaScript, no framework and no CDN.
**Why:**
- Anyone can run one command and click around.
- Nothing to install, no Node toolchain, and it works offline.
- Embedding keeps the binary self-contained (the Docker image needs no extra files).

### 6.2 What the UI shows
**Decision:** the page shows:
- the streamed answer, with citation chips that scroll to and highlight their source,
- badges for grounded or refused (with the reason), citations added by the verifier, and sentences
  removed,
- source cards with score bars and a "via graph" marker,
- a force-directed drawing of the facts used,
- a per-stage timing bar.

**Why:** these are exactly the claims this project makes (grounding, refusal, graph use,
performance), made visible. A reviewer sees the verifier and the graph working instead of reading
about them.

### 6.3 Hand-written graph layout instead of a graph library
**Decision:** a roughly 40-line force-directed layout drawn as inline SVG.
**Why:** the graphs are small (30 facts or fewer). A library such as vis-network or cytoscape would add
hundreds of KB and a CDN dependency for no visible gain.

### 6.4 Delete without `confirm()` dialogs
**Decision:** deleting a document takes two clicks (the button turns into "Confirm").
**Why:** blocking browser dialogs are poor UX and break automated browser testing.

---

## 7. Packaging and CI

### 7.1 Multi-stage Dockerfile with dependency caching, non-root runtime
**Decision:**
- Build stage on `rust:1.90-slim-bookworm` (with cmake and a C toolchain for aws-lc-sys), compiling
  dependencies against stub sources first so code changes don't rebuild them.
- Runtime on `debian:bookworm-slim` as an unprivileged user, with a `HEALTHCHECK`.

**Why:** small image, fast rebuilds, and no root process. aws-lc-sys (pulled in by reqwest's TLS) fails
to build without cmake.

### 7.2 `docker compose up` runs the whole stack
**Decision:**
- Compose adds the `app` service, a Neo4j health check (the app waits for it), and
  `OLLAMA_NUM_PARALLEL=4` on the Ollama container.
- An optional `cross` profile starts the text-embeddings-inference re-ranker.

**Why:**
- The old compose file started only the dependencies.
- Without the health check the app starts before Neo4j accepts connections and exits.
- Without parallel slots in Ollama, concurrent extraction (3.1) serialises.

### 7.3 CI: lint, unit + integration tests, Docker build
**Decision:** a GitHub Actions workflow with three jobs:
1. `cargo fmt --check` and `clippy -D warnings`,
2. unit tests plus integration tests against a Neo4j service container,
3. a Docker build.

**Why:** these are the three ways the project can break without a GPU: style or lint regressions,
logic or Cypher regressions, and an image that no longer builds. LLM-dependent evals are too slow and
non-deterministic for CI, so they stay manual.

### 7.4 `rustfmt.toml` with `max_width = 120`
**Decision:** formatting width 120 with `use_small_heuristics = "Max"`.
**Why:** the original code was already written at about 120 columns. The default 100 would have
re-wrapped the original files and buried real changes under formatting noise.

---

## 8. Scale benchmark

### 8.1 Synthetic corpus, no model calls
**Decision:** `scale_bench` writes synthetic documents and times vector search, full-text search and
graph expansion at 1k, 10k and 50k chunks. The documents have random 768-d unit vectors, random
vocabulary text, and entities drawn from a Zipf(1.1) distribution.
**Why:**
- "How does this scale?" is an obvious question, and the answer should be measured, not
  guessed.
- Real ingestion at 50k chunks would take days of LLM time.
- Retrieval latency depends on index size and graph shape, not on whether the text is meaningful.
- The Zipf distribution reproduces hub entities, which is what makes graph expansion expensive in
  practice.

**Limitation:** random vectors are spread more uniformly than real embeddings, which can make HNSW
search slightly easier or harder than in practice. The numbers are an order-of-magnitude guide.

### 8.2 Refuse to run on a non-empty database
**Decision:** the benchmark refuses unless the database is empty or `--wipe` is passed.
**Why:** it writes tens of thousands of nodes and `--wipe` deletes everything. A safe default prevents
running it against real data by accident.

---

---

## 9. What the measurements changed

### 9.1 Ingestion is LLM-bound; I don't claim an ingestion speedup
**Measured:** 60 HotpotQA paragraphs (71 chunks), fresh Neo4j, warm models, same machine.

| Version | Client concurrency | Time | Chunks/s | Entities | Relations |
|---|---|---|---|---|---|
| original | 1 | 173.5 s | 0.41 | 311 | 294 |
| original | 4 | 165.2 s | 0.43 | 316 | 310 |
| new | 1 | 317.8 s | 0.22 | 458 | 347 |
| new | 4 | 278.7 s | 0.26 | 444 | 322 |

Per-stage breakdown of the new version under concurrency 4 (16 documents), mean per document:

| Stage | Time |
|---|---|
| extraction | 17.2 s |
| embedding | 0.07 s |
| entity resolution | 0.46 s |
| Neo4j write | 0.39 s |

**Conclusions:**
- More than 94% of ingest time is the extraction LLM call. Batched writes (3.2) cut round trips, but
  they were never the bottleneck. Claiming an ingestion speedup from them would be false, so I don't.
- On this GPU, Ollama gains 1.7–1.85× from 4 parallel requests in isolation but only about 1.1–1.2×
  end to end, because longer generations saturate the GPU. Concurrent extraction (3.1) pays off on
  bigger GPUs or hosted APIs, not on a laptop GPU.
- The new extraction is about 1.8× slower per chunk because it asks for typed entities and
  self-contained relations. In exchange it extracts 47% more entities and 18% more relations. Whether
  that richer graph improves answers is what the ablation measures. If it doesn't, the old prompt is
  the better trade.

**Correction to 3.1:** its expected gain was based on a short-prompt micro-benchmark (1.98×). Real
extraction prompts don't reach it here. The setting stays because it costs nothing and helps on
faster backends.

### 9.2 Compare old and new through the same harness
**Decision:** the original server was also run through the *new* eval harness, with the same
metric, judge and reference answers. The harness ingests through `/ingest`, which both versions
support.
**Why:** the new harness scores differently (token-boundary matching, judge). Comparing "old
harness on old code" with "new harness on new code" would mix metric changes with system changes.
**Evidence (hand-written set, 29 questions):**

| Version | Overall | Judge correct | False refusals | Hallucinations |
|---|---|---|---|---|
| original | 93.1% | 90.5% | 9.5% | 0% |
| new, default config | 100% | 100% | 0% | 0% |

### 9.3 What actually fixed `s10` and `m02`: the prompt, not the verifier
**Finding:** in the "verification off" ablation row both questions still pass. With the citation
example (1.5), llama3.2 now writes `[n]` itself, so the old failure mode no longer occurs. On this set
the verifier added one citation and dropped one sentence, but changed no outcome.
**Why this is recorded:** it would have been easy, and wrong, to credit the verifier. The verifier
still matters as a safety net: it is the only thing that stops an invented number that comes with a
valid-looking citation. The HotpotQA ablation (results will be updated later) will show whether it changes outcomes
at scale.

### 9.4 Metric fix: `p05` keyword, and reference answers for the judge
**Decision:**
- `p05`'s keyword became `indoor|indoors`.
- All 21 answerable hand-written questions got a short `reference` answer written from their gold
  evidence.

**Why:**
- The token-boundary matcher (5.4) correctly stopped counting "no" inside "November", but it also
  stopped matching "indoor" inside "indoors". The answer ("may only be flown indoors") was right; the
  metric was wrong.
- The judge was grading against bare keywords. With reference "90" it marked "It takes 90 minutes to
  fully recharge the Atlas robot" as wrong.

Both fixes apply to every row and both versions, and the original code was re-scored with them (9.2).

### 9.5 Known weakness of the lexical verifier
**Observed:** in one ablation row the model wrote "HeliosOS 3.2 was released in 2022 [1][3]". The
true date is March 2024. Passage [3] contains "2022" in an unrelated sentence ("he left in 2022"), so
the number check passed.
**Decision:** a number now counts only if it appears in a passage *sentence* that shares a content word
with the claim or the question:
- Units and month names don't count as shared words. "36 months" of lease is not "36 months" of warranty.
- A sentence starting with a pronoun ("It dates from 1889") also counts the words of the one before it.
- The question counts because short answers leave their subject to it. Found in a manual test: "The
  overlap is 150 characters" was correct but dropped, because the source sentence says "each new chunk
  ... up to 150 chars" and only the question mentions chunks.

**Evidence:** replaying the 159 factual sentences recorded in the hand-written evals against the source
documents, the new rule drops none that the old rule accepted. The check was offline; the full eval has
not been re-run.
**Still open:** two facts in one sentence ("24 months for Atlas and 12 months for Pixie") can be swapped.
That needs `VERIFY_MODE=llm`.

### 9.6 Judge in a separate pass after all queries
**Decision:** the eval now asks every question for every configuration first, then runs the LLM judge
over all answers.
**Why:** on a 6 GB GPU the judge model (gemma3:4b) and the answering model (llama3.2) don't fit
together, so judging between questions evicted and reloaded the answering model. That inflated p95
latency to 15 s in one run and made latency columns meaningless.

---

## 10. vLLM: serving the model for throughput

### 10.1 Why add vLLM at all
**Decision:** chat and extraction can be served by vLLM (`LLM_PROVIDER=openai`, `LLM_URL=http://…:8000/v1`),
behind a `vllm` docker-compose profile.
**Why:** 9.1 showed ingestion is bound by LLM generation and that Ollama barely gains from concurrent
requests on this GPU. vLLM is built for exactly that case:
- **Continuous batching:** new requests join the running batch at every decoding step instead of
  waiting for a batch to finish.
- **PagedAttention:** the KV cache is stored in fixed-size blocks, like virtual memory pages, so many
  sequences share GPU memory without fragmentation.

Both raise aggregate throughput under concurrency. It's also the standard way to self-host models in
production, so it's worth knowing.

### 10.2 Separate endpoints for chat and embeddings
**Decision:** `EMBED_PROVIDER` / `EMBED_URL` / `EMBED_API_KEY`, each defaulting to the chat setting.
**Why:**
- A vLLM server serves one model, so chat on vLLM needs embeddings from somewhere else (Ollama with
  nomic-embed-text here).
- Keeping the same embedding model also means switching the chat engine doesn't invalidate the
  vector index.
- Defaults keep every existing configuration working unchanged.

### 10.3 Model: Qwen2.5-3B-Instruct, 4-bit (AWQ), in both engines
**Decision:**
- vLLM runs `Qwen/Qwen2.5-3B-Instruct-AWQ` with `--gpu-memory-utilization 0.55` and
  `--max-model-len 4096`.
- Ollama runs `qwen2.5:3b` (Q4_K_M) for the comparison.

**Why:**
- The laptop GPU has 6 GB. llama3.2 3B in FP16 needs about 6.5 GB for weights alone, so it doesn't
  fit in vLLM in its standard formats (vLLM's GGUF support is experimental).
- A 4-bit AWQ 3B model is about 2 GB of weights and leaves room for the KV cache, which decides how
  many requests can be batched.
- Qwen2.5 is not gated on Hugging Face (Llama needs an access token).
- Using the same model family and size at 4 bits in both engines means a comparison measures **the
  engine**, not the model.

**Limitation:** AWQ and Q4_K_M are different 4-bit schemes, so outputs are not token-identical. The
comparison is of throughput and latency, plus answer quality reported separately.

### 10.4 One engine on the GPU at a time
**Decision:** each engine is benchmarked alone on the GPU; the other engine's models are unloaded first.
**Why:** both would fight for 6 GB of VRAM. With vLLM pre-allocating memory, running both at once
would either crash or measure contention instead of the engine.

### 10.5 Benchmark the real workload, at several concurrency levels
**Decision:** `llm_bench` sends the project's actual extraction prompt (JSON mode, temperature 0) on
HotpotQA paragraphs at concurrency 1, 2, 4, 8 and 16, and reports TTFT, latency, per-request decode
speed and aggregate throughput.
**Why:**
- Synthetic prompts (fixed length, no JSON mode) can hide real behaviour. JSON mode uses guided
  decoding, which has its own cost.
- Single-request speed and throughput under load are different questions. Continuous batching
  barely changes the first and should change the second. The curve across concurrency levels shows
  this directly: per-request latency rises a little while total tokens per second rises a lot.
