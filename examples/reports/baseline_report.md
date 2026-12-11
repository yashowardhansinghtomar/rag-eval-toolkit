# RAG evaluation: run_baseline

- Questions scored: 10
- Judge: `heuristic`
- Cut-offs (k): 1, 3, 5
- Intervals are 95% bootstrap intervals over questions; wide intervals mean the eval set is too small to separate close systems.

## Summary

| Metric | Mean | 95% interval | n |
| --- | --- | --- | --- |
| hit@1 | 0.800 | 0.500 - 1.000 | 10 |
| recall@1 | 0.650 | 0.400 - 0.851 | 10 |
| recall@3 | 0.900 | 0.700 - 1.000 | 10 |
| recall@5 | 0.950 | 0.850 - 1.000 | 10 |
| precision@5 | 0.260 | 0.200 - 0.320 | 10 |
| ndcg@1 | 0.600 | 0.333 - 0.834 | 10 |
| ndcg@3 | 0.791 | 0.580 - 0.943 | 10 |
| ndcg@5 | 0.803 | 0.616 - 0.943 | 10 |
| mrr | 0.875 | 0.699 - 1.000 | 10 |
| map | 0.846 | 0.642 - 0.983 | 10 |
| faithfulness | 0.700 | 0.400 - 0.900 | 10 |
| answer_relevance | 0.620 | 0.470 - 0.750 | 10 |
| answer_f1 | 0.690 | 0.497 - 0.816 | 10 |

## Failure tags

| Tag | Cases | Meaning |
| --- | --- | --- |
| `retrieval_miss` | 0 | no relevant passage in the top k |
| `weak_ranking` | 2 | a relevant passage was found, but not at rank 1 |
| `hallucination` | 2 | unsupported claim although relevant context was retrieved (generator fault) |
| `retrieval_gap` | 1 | unsupported claim and no relevant context retrieved (retriever fault) |
| `off_topic` | 1 | answer does not address the question |

## Per question

| Question | First relevant rank | nDCG@5 | Faithfulness | Relevance | Tags |
| --- | --- | --- | --- | --- | --- |
| q01 | 1 | 1.000 | 1.000 | 0.600 | ok |
| q02 | 2 | 0.631 | 1.000 | 0.500 | `weak_ranking` |
| q03 | 1 | 0.689 | 1.000 | 0.500 | ok |
| q04 | 1 | 1.000 | 1.000 | 1.000 | ok |
| q05 | 1 | 1.000 | 0.000 | 0.800 | `hallucination` |
| q06 | 4 | 0.119 | 0.000 | 0.600 | `weak_ranking`, `retrieval_gap` |
| q07 | 1 | 0.797 | 0.000 | 0.800 | `hallucination` |
| q08 | 1 | 1.000 | 1.000 | 0.800 | ok |
| q09 | 1 | 0.797 | 1.000 | 0.200 | `off_topic` |
| q10 | 1 | 1.000 | 1.000 | 0.400 | ok |

## What went wrong

### q02: How do I cancel my subscription, and what happens to my notes?

- Tags: weak_ranking
- Retrieved: billing#0, billing#1, storage#0, sync#0, security#0
- Answer: Open Settings, choose Billing, and select Cancel plan. Your notes stay available in read-only mode after the plan ends. [billing#1]

### q05: Can support recover a lost vault password?

- Tags: hallucination
- Retrieved: security#1, security#0, billing#1, sync#0, storage#0
- Answer: Yes. Support can reset a lost vault password after you verify your email. [security#1]
- Unsupported claim: "Support can reset a lost vault password after you verify your email." (only 57% of claim terms in context; closest: 'Lost vault passwords cannot be recovered by support.')

### q06: Which formats can I export a notebook to, and how big can attachments be?

- Tags: weak_ranking, retrieval_gap
- Retrieved: storage#0, sharing#0, offline#0, export#1, billing#1
- Answer: You can export notebooks as Markdown or Word files. Attachments up to 50 megabytes are included.
- Unsupported claim: "You can export notebooks as Markdown or Word files." (only 20% of claim terms in context; closest: 'Shared notebooks can give people view or edit access.')
- Unsupported claim: "Attachments up to 50 megabytes are included." (number(s) 50 not found in context)

### q07: How many notebooks can a free account share?

- Tags: hallucination
- Retrieved: sharing#0, sharing#1, storage#0, billing#0, export#0
- Answer: Free accounts can share up to 5 notebooks. [sharing#1]
- Unsupported claim: "Free accounts can share up to 5 notebooks." (number(s) 5 not found in context)

### q09: Can I edit notes offline in the web app?

- Tags: off_topic
- Retrieved: sync#0, offline#0, sync#1, billing#1, export#1
- Answer: Notes sync automatically across devices when you are signed in. [sync#0]
