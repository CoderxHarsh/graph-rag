## Eval results - llama3.2, chunk 250/50

Dataset `eval/dataset.json`: 6 documents, 29 questions (21 answerable, 8 unanswerable), top_k = 5.
Categories: multi_hop 4, paraphrase 5, single_fact 12, unanswerable 8.
LLM judge: `gemma3:4b`.

Ingested 6 documents -> 14 chunks, 69 entities (2 merged), 51 relations in 39.1s (0.36 chunks/s; summed stage time: chunk 0.0s, embed 0.6s, extract 31.2s, resolve 3.1s, store 3.7s)

### Ablation

Each row adds one component to the row above (the last row switches claim verification off). The relevance gate uses the same hybrid score in every row.

| Configuration | Overall | Hit rate | Recall | MRR | Answer correct | Judge correct | multi_hop | False refusal | Hallucination | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 96.6% | 95.2% | 0.976 | 0.917 | 95.2% | 100.0% | 75.0% | 0.0% | 0.0% | 1868 / 3050 |
| + fulltext (RRF) | 96.6% | 95.2% | 0.976 | 0.893 | 95.2% | 100.0% | 75.0% | 0.0% | 0.0% | 1779 / 3014 |
| + graph expansion | 96.6% | 95.2% | 0.976 | 0.893 | 95.2% | 100.0% | 75.0% | 0.0% | 0.0% | 1899 / 2722 |
| + hybrid re-rank (default) | 100.0% | 95.2% | 0.976 | 0.944 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 1567 / 2159 |
| + LLM re-rank | 100.0% | 95.2% | 0.976 | 0.944 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 3621 / 5101 |
| default, claim verification off | 100.0% | 95.2% | 0.976 | 0.944 | 100.0% | 100.0% | 100.0% | 0.0% | 0.0% | 1928 / 2980 |

### Vector only

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 96.6% (28/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.917 |
| Answer correctness, keyword match (answerable) | 95.2% (20/21) |
| Answer correctness, LLM judge (answerable) | 100.0% (21/21) |
| Judge agrees with keyword match | 95.2% (20/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 2 / 1 |
| Latency p50 / p95 | 1868 ms / 3050 ms |
| Mean ms per stage | embed_query 145, facts 23, generate 1681, retrieve 27, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (1)</summary>

- `m03` Which OS version do Atlas and Pixie both run, and when was it released? (gold evidence not retrieved) -> Atlas and Pixie both run HeliosOS 3.2 [1][4]. However, the passage does not mention when HeliosOS 3.2 was released [1].

</details>

### + fulltext (RRF)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 96.6% (28/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.893 |
| Answer correctness, keyword match (answerable) | 95.2% (20/21) |
| Answer correctness, LLM judge (answerable) | 100.0% (21/21) |
| Judge agrees with keyword match | 95.2% (20/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 95.2% (20/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 4 / 2 |
| Latency p50 / p95 | 1779 ms / 3014 ms |
| Mean ms per stage | embed_query 134, facts 18, generate 1592, retrieve 34, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (1)</summary>

- `m03` Which OS version do Atlas and Pixie both run, and when was it released? (gold evidence not retrieved) -> Atlas and Pixie both run HeliosOS 3.2 [1].

</details>

### + graph expansion

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 96.6% (28/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.893 |
| Answer correctness, keyword match (answerable) | 95.2% (20/21) |
| Answer correctness, LLM judge (answerable) | 100.0% (21/21) |
| Judge agrees with keyword match | 95.2% (20/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 5 / 1 |
| Latency p50 / p95 | 1899 ms / 2722 ms |
| Mean ms per stage | embed_query 142, facts 15, generate 1505, graph_expand 47, retrieve 25, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (1)</summary>

- `m03` Which OS version do Atlas and Pixie both run, and when was it released? (gold evidence not retrieved) -> Atlas and Pixie both run HeliosOS 3.2 [1]. According to passage, HeliosOS 3.2 was released after 2022, but the exact release date is not specified [3][4].

</details>

### + hybrid re-rank (default)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 100.0% (29/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.944 |
| Answer correctness, keyword match (answerable) | 100.0% (21/21) |
| Answer correctness, LLM judge (answerable) | 100.0% (21/21) |
| Judge agrees with keyword match | 100.0% (21/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 3 / 1 |
| Latency p50 / p95 | 1567 ms / 2159 ms |
| Mean ms per stage | embed_query 107, facts 14, generate 1219, graph_expand 17, retrieve 22, score 0, verify 0 |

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
| Answer correctness, LLM judge (answerable) | 100.0% (21/21) |
| Judge agrees with keyword match | 100.0% (21/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 3 / 1 |
| Latency p50 / p95 | 3621 ms / 5101 ms |
| Mean ms per stage | embed_query 170, facts 13, generate 520, graph_expand 16, rerank_llm 2664, retrieve 21, score 0, verify 0 |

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
| Answer correctness, LLM judge (answerable) | 100.0% (21/21) |
| Judge agrees with keyword match | 100.0% (21/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (21/21) |
| False refusal rate (answerable but refused) | 0.0% (0/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 0 / 0 |
| Latency p50 / p95 | 1928 ms / 2980 ms |
| Mean ms per stage | embed_query 130, facts 15, generate 1499, graph_expand 22, retrieve 33, score 0, verify 0 |

| Category | Accuracy |
|---|---|
| multi_hop | 100.0% (4/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 100.0% (12/12) |
| unanswerable | 100.0% (8/8) |
