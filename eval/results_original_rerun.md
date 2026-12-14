## Eval results - baseline (original code), llama3.2, chunk 250/50

29 questions (21 answerable, 8 unanswerable), top_k = 5
Ingested 6 documents -> 14 chunks, 33 entities, 41 relations in 123.6s

| Metric | Value |
|---|---|
| **Overall accuracy** (correct answer, or correct refusal) | 93.1% (27/29) |
| Retrieval hit rate (all gold evidence retrieved) | 95.2% (20/21) |
| Retrieval recall (avg gold evidence found) | 0.976 |
| MRR | 0.944 |
| Answer correctness (answerable) | 90.5% (19/21) |
| Citation faithfulness (cited passage contains gold evidence) | 100.0% (19/19) |
| False refusal rate (answerable but refused) | 9.5% (2/21) |
| Correct refusal rate (unanswerable) | 100.0% (8/8) |
| Hallucination rate (unanswerable but answered) | 0.0% (0/8) |
| Latency p50 / p95 | 576 ms / 1144 ms |

| Category | Accuracy |
|---|---|
| multi_hop | 75.0% (3/4) |
| paraphrase | 100.0% (5/5) |
| single_fact | 91.7% (11/12) |
| unanswerable | 100.0% (8/8) |

### Failures
- `s10` How long is the warranty for Pixie? (refused an answerable question) -> I don't know based on the provided documents.
- `m02` What is the warranty period on the robot that Brightmart deployed? (refused an answerable question) -> I don't know based on the provided documents.
