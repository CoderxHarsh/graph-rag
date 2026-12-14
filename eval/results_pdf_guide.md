## Eval results - 40-page PDF, llama3.2

Dataset `eval/pdf_guide_dataset.json`: 0 documents, 26 questions (20 answerable, 6 unanswerable), top_k = 5.
Categories: multi_fact 4, paraphrase 6, single_fact 10, unanswerable 6.
LLM judge: `gemma3:4b`.

### Ablation

Each row adds one component to the row above (the last row switches claim verification off). The relevance gate uses the same hybrid score in every row.

| Configuration | Overall | Hit rate | Recall | MRR | Answer correct | Judge correct | multi_fact | False refusal | Hallucination | p50 / p95 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| Vector only | 80.8% | 80.0% | 0.800 | 0.735 | 75.0% | 90.0% | 75.0% | 5.0% | 0.0% | 1002 / 1840 |
| + fulltext (RRF) | 88.5% | 90.0% | 0.900 | 0.802 | 85.0% | 95.0% | 100.0% | 5.0% | 0.0% | 972 / 2101 |
| + graph expansion | 88.5% | 90.0% | 0.900 | 0.802 | 85.0% | 95.0% | 100.0% | 5.0% | 0.0% | 726 / 995 |
| + hybrid re-rank (default) | 88.5% | 90.0% | 0.900 | 0.900 | 85.0% | 95.0% | 100.0% | 5.0% | 0.0% | 895 / 1464 |
| + LLM re-rank | 88.5% | 90.0% | 0.900 | 0.875 | 85.0% | 95.0% | 100.0% | 5.0% | 0.0% | 1911 / 2543 |
| default, claim verification off | 84.6% | 90.0% | 0.900 | 0.900 | 80.0% | 90.0% | 75.0% | 10.0% | 0.0% | 732 / 1048 |

### Vector only

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 80.8% (21/26) |
| Retrieval hit rate (all gold evidence retrieved) | 80.0% (16/20) |
| Retrieval recall (avg gold evidence found) | 0.800 |
| MRR | 0.735 |
| Answer correctness, keyword match (answerable) | 75.0% (15/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 85.0% (17/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 84.2% (16/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 3 / 1 |
| Latency p50 / p95 | 1002 ms / 1840 ms |
| Mean ms per stage | embed_query 54, facts 21, generate 961, retrieve 33, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 75.0% (3/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 90.0% (9/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (5)</summary>

- `g05` Which paper does the RRF constant k come from? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g12` What does a caller receive if their request waits too long for a free slot? (gold evidence not retrieved) -> If their request waits too long for a free slot, a caller receives an error, as the semaphore blocks when none are left [1][2].
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison avoids leaking information through timing because it uses constant-time comparison, which prevents the response timing from leaking how many leading bytes were correct [1].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run as a separate server because it would pull in large native dependencies and a painful Windows build if run in-process, according to Q69 [1].
- `g19` What are the request body size limit and the question length limit? (gold evidence not retrieved) -> The question length limit is not explicitly stated in the passages, but it is mentioned that the tiny hand-written corpus used 250 tokens, and the tiny hand-written corpus was used for retrieval that wasn't trivially ret

</details>

### + fulltext (RRF)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.802 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 95.0% (19/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.7% (18/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 4 / 0 |
| Latency p50 / p95 | 972 ms / 2101 ms |
| Mean ms per stage | embed_query 63, facts 16, generate 1142, retrieve 93, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison avoids leaking information through timing because it uses constant-time comparison, which prevents the response from timing out at the first mismatching byte, unlike a normal string comparison [1][3].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it would pull in large native dependencies and a painful Windows build if run in-process [1].

</details>

### + graph expansion

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.802 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 95.0% (19/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.7% (18/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 4 / 0 |
| Latency p50 / p95 | 726 ms / 995 ms |
| Mean ms per stage | embed_query 70, facts 20, generate 550, graph_expand 33, retrieve 50, score 1, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison avoids leaking information through timing because it uses constant-time comparison, which prevents the response timing from leaking how many leading bytes were correct [1][3].
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run outside the binary because it requires large native dependencies and a painful Windows build, which would be difficult to handle if it were run in-process [1].

</details>

### + hybrid re-rank (default)

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.900 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 95.0% (19/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.7% (18/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 3 / 0 |
| Latency p50 / p95 | 895 ms / 1464 ms |
| Mean ms per stage | embed_query 51, facts 14, generate 787, graph_expand 22, retrieve 34, score 2, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison is done in constant-time using a binary search algorithm, which prevents timing leaks [1][3]. This is because a normal string comparison returns at the first mismatching byte, allowing an attacker to r
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run as a separate server because it would pull in large native dependencies and a painful Windows build if run in-process, and this would be a problem for the Hugging Face text-embeddings-inference s

</details>

### + LLM re-rank

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 88.5% (23/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.875 |
| Answer correctness, keyword match (answerable) | 85.0% (17/20) |
| Answer correctness, LLM judge (answerable) | 95.0% (19/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.7% (18/19) |
| False refusal rate (answerable but refused) | 5.0% (1/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 3 / 0 |
| Latency p50 / p95 | 1911 ms / 2543 ms |
| Mean ms per stage | embed_query 45, facts 16, generate 1270, graph_expand 21, rerank_llm 1093, retrieve 27, score 2, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 100.0% (4/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (3)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison is done in constant-time using a binary search algorithm, which prevents timing leaks [1][3]. This is because a normal string comparison returns at the first mismatching byte, allowing an attacker to r
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run as a separate server because it would pull in large native dependencies and a painful Windows build if run in-process, and this would be avoided by running it as a separate server, such as a cont

</details>

### default, claim verification off

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 84.6% (22/26) |
| Retrieval hit rate (all gold evidence retrieved) | 90.0% (18/20) |
| Retrieval recall (avg gold evidence found) | 0.900 |
| MRR | 0.900 |
| Answer correctness, keyword match (answerable) | 80.0% (16/20) |
| Answer correctness, LLM judge (answerable) | 90.0% (18/20) |
| Judge agrees with keyword match | 90.0% (18/20) |
| Citation faithfulness (a cited passage contains gold evidence) | 94.4% (17/18) |
| False refusal rate (answerable but refused) | 10.0% (2/20) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/6) |
| Citations repaired / unsupported sentences dropped | 0 / 1 |
| Latency p50 / p95 | 732 ms / 1048 ms |
| Mean ms per stage | embed_query 51, facts 13, generate 651, graph_expand 19, retrieve 27, score 2, verify 0 |

| Category | Accuracy |
|---|---|
| multi_fact | 75.0% (3/4) |
| paraphrase | 50.0% (3/6) |
| single_fact | 100.0% (10/10) |
| unanswerable | 100.0% (6/6) |

<details><summary>Failures (4)</summary>

- `g12` What does a caller receive if their request waits too long for a free slot? (refused (model_declined), gold evidence not retrieved) -> I don't know based on the provided documents.
- `g13` How does the key comparison avoid leaking information through timing? (gold evidence not retrieved) -> The key comparison is done in constant-time using a binary search algorithm, which prevents timing leaks [1][3]. This is because a normal string comparison returns at the first mismatching byte, allowing an attacker to r
- `g15` Why isn't the cross-encoder run inside the binary? (retrieved, but answer missing expected keywords) -> The cross-encoder is run as a separate server because it would pull in large native dependencies and a painful Windows build if run in-process, and this would be avoided by running it as a separate server, such as a cont
- `g17` By how much does LLM re-ranking raise the p50 latency on the hand-written set? (refused (unsupported) although gold evidence was retrieved) -> I don't know based on the provided documents.

</details>
