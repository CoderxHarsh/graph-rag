## Eval results - llama3.2, chunk 250/50

Dataset `eval/dataset.json`: 6 documents, 29 questions (21 answerable, 8 unanswerable), top_k = 5.
Categories: multi_hop 4, paraphrase 5, single_fact 12, unanswerable 8.
LLM judge: `gemma3:4b`.

Ingested 6 documents -> 14 chunks, 64 entities (2 merged), 52 relations in 56.9s (0.25 chunks/s; summed stage time: chunk 0.0s, embed 0.8s, extract 49.9s, resolve 3.7s, store 2.3s)

### Ablation

Each row adds one component to the row above (the last row switches claim verification off). The relevance gate uses the same hybrid score in every row.

| Configuration | Overall | Hit rate | Recall | MRR | Answer correct | Judge correct | multi_hop | False refusal | Hallucination | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 96.6% | 95.2% | 0.976 | 0.917 | 95.2% | 90.5% | 75.0% | 0.0% | 0.0% | 505 / 1116 |
| + fulltext (RRF) | 96.6% | 95.2% | 0.976 | 0.890 | 95.2% | 95.2% | 75.0% | 0.0% | 0.0% | 503 / 1030 |
| + graph expansion | 96.6% | 95.2% | 0.976 | 0.890 | 95.2% | 95.2% | 75.0% | 0.0% | 0.0% | 496 / 840 |
| + hybrid re-rank (default) | 100.0% | 95.2% | 0.976 | 0.944 | 100.0% | 95.2% | 100.0% | 0.0% | 0.0% | 476 / 893 |
| + LLM re-rank | 100.0% | 95.2% | 0.976 | 0.944 | 100.0% | 95.2% | 100.0% | 0.0% | 0.0% | 1105 / 1372 |
| default, claim verification off | 100.0% | 95.2% | 0.976 | 0.944 | 100.0% | 95.2% | 100.0% | 0.0% | 0.0% | 467 / 915 |

### Vector only

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 96.6% (28/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.917 |
| Answer correctness, keyword match (answerable) | 95.2% (20/21) |
| Answer correctness, LLM judge (answerable) | 90.5% (19/21) |
| Judge agrees with keyword match | 85.7% (18/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 2 / 1 |
| Latency p50 / p95 | 505 ms / 1116 ms |
| Mean ms per stage | embed_query 53, facts 12, generate 501, retrieve 13, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (1)</summary>

- `m03` Which OS version do Atlas and Pixie both run, and when was it released? (gold evidence not retrieved) -> Atlas and Pixie both run HeliosOS 3.2 [1][4].

</details>

### + fulltext (RRF)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 96.6% (28/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.890 |
| Answer correctness, keyword match (answerable) | 95.2% (20/21) |
| Answer correctness, LLM judge (answerable) | 95.2% (20/21) |
| Judge agrees with keyword match | 90.5% (19/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 2 / 1 |
| Latency p50 / p95 | 503 ms / 1030 ms |
| Mean ms per stage | embed_query 47, facts 8, generate 916, retrieve 16, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (1)</summary>

- `m03` Which OS version do Atlas and Pixie both run, and when was it released? (gold evidence not retrieved) -> Atlas and Pixie both run HeliosOS 3.2 [1][5]. The release date of HeliosOS 3.2 is not specified in the provided passages [5].

</details>

### + graph expansion

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 96.6% (28/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.890 |
| Answer correctness, keyword match (answerable) | 95.2% (20/21) |
| Answer correctness, LLM judge (answerable) | 95.2% (20/21) |
| Judge agrees with keyword match | 90.5% (19/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 2 / 1 |
| Latency p50 / p95 | 496 ms / 840 ms |
| Mean ms per stage | embed_query 46, facts 8, generate 440, graph_expand 23, retrieve 13, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (1)</summary>

- `m03` Which OS version do Atlas and Pixie both run, and when was it released? (gold evidence not retrieved) -> Atlas and Pixie both run HeliosOS 3.2 [1][5]. The release date of HeliosOS 3.2 is not specified in the provided passages [5].

</details>

### + hybrid re-rank (default)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 100.0% (29/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.944 |
| Answer correctness, keyword match (answerable) | 100.0% (21/21) |
| Answer correctness, LLM judge (answerable) | 95.2% (20/21) |
| Judge agrees with keyword match | 95.2% (20/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 1 / 1 |
| Latency p50 / p95 | 476 ms / 893 ms |
| Mean ms per stage | embed_query 47, facts 7, generate 436, graph_expand 10, retrieve 12, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 100.0% (4/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

### + LLM re-rank

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 100.0% (29/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.944 |
| Answer correctness, keyword match (answerable) | 100.0% (21/21) |
| Answer correctness, LLM judge (answerable) | 95.2% (20/21) |
| Judge agrees with keyword match | 95.2% (20/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 1 / 1 |
| Latency p50 / p95 | 1105 ms / 1372 ms |
| Mean ms per stage | embed_query 48, facts 8, generate 449, graph_expand 8, rerank_llm 592, retrieve 11, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 100.0% (4/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

### default, claim verification off

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 100.0% (29/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.944 |
| Answer correctness, keyword match (answerable) | 100.0% (21/21) |
| Answer correctness, LLM judge (answerable) | 95.2% (20/21) |
| Judge agrees with keyword match | 95.2% (20/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 0 / 0 |
| Latency p50 / p95 | 467 ms / 915 ms |
| Mean ms per stage | embed_query 46, facts 6, generate 427, graph_expand 8, retrieve 10, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 100.0% (4/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |
