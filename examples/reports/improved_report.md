# RAG evaluation: run_improved

- Questions scored: 10
- Judge: `heuristic`
- Cut-offs (k): 1, 3, 5
- Intervals are 95% bootstrap intervals over questions; wide intervals mean the eval set is too small to separate close systems.

## Summary

| Metric | Mean | 95% interval | n |
| --- | --- | --- | --- |
| hit@1 | 0.900 | 0.700 - 1.000 | 10 |
| recall@1 | 0.700 | 0.500 - 0.900 | 10 |
| recall@3 | 1.000 | 1.000 - 1.000 | 10 |
| recall@5 | 1.000 | 1.000 - 1.000 | 10 |
| precision@5 | 0.280 | 0.220 - 0.340 | 10 |
| ndcg@1 | 0.900 | 0.700 - 1.000 | 10 |
| ndcg@3 | 0.950 | 0.850 - 1.000 | 10 |
| ndcg@5 | 0.950 | 0.850 - 1.000 | 10 |
| mrr | 0.933 | 0.800 - 1.000 | 10 |
| map | 0.933 | 0.800 - 1.000 | 10 |
| faithfulness | 1.000 | 1.000 - 1.000 | 10 |
| answer_relevance | 0.700 | 0.580 - 0.820 | 10 |
| answer_f1 | 0.838 | 0.804 - 0.865 | 10 |

## Failure tags

| Tag | Cases | Meaning |
| --- | --- | --- |
| `retrieval_miss` | 0 | no relevant passage in the top k |
| `weak_ranking` | 1 | a relevant passage was found, but not at rank 1 |
| `hallucination` | 0 | unsupported claim although relevant context was retrieved (generator fault) |
| `retrieval_gap` | 0 | unsupported claim and no relevant context retrieved (retriever fault) |
| `off_topic` | 0 | answer does not address the question |

## Per question

| Question | First relevant rank | nDCG@5 | Faithfulness | Relevance | Tags |
| --- | --- | --- | --- | --- | --- |
| q01 | 1 | 1.000 | 1.000 | 0.600 | ok |
| q02 | 1 | 1.000 | 1.000 | 0.500 | ok |
| q03 | 1 | 1.000 | 1.000 | 0.500 | ok |
| q04 | 1 | 1.000 | 1.000 | 1.000 | ok |
| q05 | 1 | 1.000 | 1.000 | 1.000 | ok |
| q06 | 1 | 1.000 | 1.000 | 0.600 | ok |
| q07 | 1 | 1.000 | 1.000 | 0.800 | ok |
| q08 | 1 | 1.000 | 1.000 | 0.800 | ok |
| q09 | 1 | 1.000 | 1.000 | 0.800 | ok |
| q10 | 3 | 0.500 | 1.000 | 0.400 | `weak_ranking` |

## What went wrong

### q10: How do I remove someone's access to a shared notebook?

- Tags: weak_ranking
- Retrieved: sharing#1, billing#1, sharing#0, security#0, export#1
- Answer: Owners can revoke access at any time from the Share dialog. [sharing#0]
