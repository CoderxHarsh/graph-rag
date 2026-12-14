## Eval results - 40-page PDF, llama3.2

Dataset `eval/pdf_guide_dataset.json`: 0 documents, 26 questions (20 answerable, 6 unanswerable), top_k = 5.
Categories: multi_fact 4, paraphrase 6, single_fact 10, unanswerable 6.
LLM judge: `gemma3:4b`.

### Ablation

Each row adds one component to the row above (the last row switches claim verification off). The relevance gate uses the same hybrid score in every row.

| Configuration | Overall | Hit rate | Recall | MRR | Answer correct | Judge correct | multi_fact | False refusal | Hallucination | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 84.6% | 80.0% | 0.800 | 0.735 | 80.0% | 85.0% | 75.0% | 10.0% | 0.0% | 1091 / 1431 |
| + fulltext (RRF) | 84.6% | 90.0% | 0.900 | 0.802 | 80.0% | 90.0% | 75.0% | 10.0% | 0.0% | 962 / 1541 |
| + graph expansion | 84.6% | 90.0% | 0.900 | 0.802 | 80.0% | 90.0% | 75.0% | 10.0% | 0.0% | 653 / 1191 |
| + hybrid re-rank (default) | 88.5% | 90.0% | 0.900 | 0.900 | 85.0% | 90.0% | 100.0% | 5.0% | 0.0% | 841 / 1148 |
| + LLM re-rank | 88.5% | 90.0% | 0.900 | 0.875 | 85.0% | 90.0% | 100.0% | 5.0% | 0.0% | 1837 / 2268 |
| default, claim verification off | 88.5% | 90.0% | 0.900 | 0.900 | 85.0% | 90.0% | 100.0% | 5.0% | 0.0% | 755 / 993 |

### Vector only

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 84.6% (22/26) |
| Retrieval hit rate (all gold evidence retrieved) | 80.0% (16/20) |
| Retrieval recall (avg gold evidence found) | 0.800 |
| MRR | 0.735 |
| Answer correctness, keyword match (answerable) | 80.0% (16/20) |
| Answer correctness, LLM judge (answerable) | 85.0% (17/20) |
| Judge agrees with keyword match | 95.0% (19/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 83.3% (15/18) |
| False refusal rate (answerable but refused) | 10.0% (2/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 4 / 2 |
| Latency p50 / p95 | 1091 ms / 1431 ms |
| Mean ms per stage | embed_query 63, facts 31, generate 969, retrieve 30, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 75.0% (3/4) |
| paraphrase | 66.7% (4/6) |
| single_fact | 90.0% (9/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (4)</summary>

- `g05` Which paper does the RRF constant k come from? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g12` What does a caller receive if their request waits too long for a free slot? (gold evidence not retrieved) -> This is because the semaphore blocks when none are left, and acquiring a slot blocks when none are available [1].
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison avoids leaking information through timing because it uses constant-time comparison, which prevents the response timing from leaking how many leading bytes were correct [1].
- `g19` What are the request body size limit and the question length limit? (refused (unsupported), gold evidence not retrieved) -> I don't know based on the provided documents.

</details>

### + fulltext (RRF)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 84.6% (22/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.802 |
| Answer correctness, keyword match (answerable) | 80.0% (16/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.4% (17/18) |
| False refusal rate (answerable but refused) | 10.0% (2/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 2 / 1 |
| Latency p50 / p95 | 962 ms / 1541 ms |
| Mean ms per stage | embed_query 47, facts 15, generate 1095, retrieve 64, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 75.0% (3/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (4)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison avoids leaking information through timing because it uses constant-time comparison, which prevents the response from timing out at the first mismatching byte, unlike a normal string comparison [1][3].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it requires large native dependencies and a painful Windows build, which would be difficult to handle if it were run in-process with the binary [1].
- `g17` By how much does LLM re-ranking raise the p50 latency on the hand-written set? (refused (unsupported) although gold evidence was retrieved) -> I don't know based on the provided documents.

</details>

### + graph expansion

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 84.6% (22/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.802 |
| Answer correctness, keyword match (answerable) | 80.0% (16/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.4% (17/18) |
| False refusal rate (answerable but refused) | 10.0% (2/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 2 / 1 |
| Latency p50 / p95 | 653 ms / 1191 ms |
| Mean ms per stage | embed_query 48, facts 13, generate 557, graph_expand 25, retrieve 22, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 75.0% (3/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (4)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison avoids leaking information through timing because it uses constant-time comparison, which prevents the response from timing out at the first mismatching byte, unlike a normal string comparison [1][3].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it requires large native dependencies and a painful Windows build, which would be difficult to handle if it were run in-process with the binary [1].
- `g17` By how much does LLM re-ranking raise the p50 latency on the hand-written set? (refused (unsupported) although gold evidence was retrieved) -> I don't know based on the provided documents.

</details>

### + hybrid re-rank (default)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.900 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 95.0% (19/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.7% (18/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 3 / 0 |
| Latency p50 / p95 | 841 ms / 1148 ms |
| Mean ms per stage | embed_query 45, facts 9, generate 785, graph_expand 16, retrieve 15, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison is done in constant-time using a binary search algorithm, which prevents timing leaks by avoiding the need to compare the key byte by byte [1]. This is stated in Q138 [1].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it requires large native dependencies and a painful Windows build, which would be difficult to handle if it were run in-process with the binary [1].

</details>

### + LLM re-rank

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.875 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 95.0% (19/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.7% (18/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 3 / 1 |
| Latency p50 / p95 | 1837 ms / 2268 ms |
| Mean ms per stage | embed_query 47, facts 11, generate 716, graph_expand 17, rerank_llm 1079, retrieve 16, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison is done in constant-time using a binary search algorithm, which prevents timing leaks by avoiding the return of the first mismatching byte [1]. This is stated in Q138 [1].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it requires large native dependencies and a painful Windows build, which would be difficult to handle if it were run in-process with the binary [1].

</details>

### default, claim verification off

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.900 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 95.0% (19/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 89.5% (17/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 0 / 0 |
| Latency p50 / p95 | 755 ms / 993 ms |
| Mean ms per stage | embed_query 45, facts 9, generate 656, graph_expand 16, retrieve 17, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison is done in constant-time using a binary search algorithm, which prevents timing leaks by avoiding the return of the first mismatching byte [2]. This is stated in Q138 [2].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it requires large native dependencies and a painful Windows build, which would be difficult to handle if it were run in-process with the binary [1].

</details>
