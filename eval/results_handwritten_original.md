## Eval results - ORIGINAL code, llama3.2, chunk 250/50

Dataset `eval/dataset.json`: 6 documents, 29 questions (21 answerable, 8 unanswerable), top_k = 5.
Categories: multi_hop 4, paraphrase 5, single_fact 12, unanswerable 8.
LLM judge: `gemma3:4b`.

Ingested 6 documents -> 14 chunks, 33 entities (0 merged), 41 relations in 31.6s (0.44 chunks/s; summed stage time: )

### server defaults

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 93.1% (27/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.944 |
| Answer correctness, keyword match (answerable) | 90.5% (19/21) |
| Answer correctness, LLM judge (answerable) | 90.5% (19/21) |
| Judge agrees with keyword match | 100.0% (21/21) |
| Citation faithfulness (a cited passage contains gold evidence) | 100.0% (19/19) |
| False refusal rate (answerable but refused) | 9.5% (2/21) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Citations repaired / unsupported sentences dropped | 0 / 0 |
| Latency p50 / p95 | 1961 ms / 15047 ms |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 91.7% (11/12) |
| unanswerable | 100.0% (8/8) |

<details><summary>Failures (2)</summary>

- `s10` How long is the warranty for Pixie? (refused (?) although gold evidence was retrieved) -> I don't know based on the provided documents.
- `m02` What is the warranty period on the robot that Brightmart deployed? (refused (?) although gold evidence was retrieved) -> I don't know based on the provided documents.

</details>
