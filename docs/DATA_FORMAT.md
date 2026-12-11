# Data format

All inputs are JSON Lines: one JSON object per line, blank lines ignored.

## Dataset (`--dataset`)

| Field | Required | Description |
| --- | --- | --- |
| `id` | yes | Unique question id; links the dataset to run records. |
| `question` | yes | The user query. |
| `relevance` | no | Either an object `{"doc_id": grade}` with integer grades >= 0, or a list of relevant ids (each grade 1). Grades >= 1 count as relevant. Leave it out for questions with no relevant document; retrieval metrics are then skipped for that question. |
| `reference_answer` | no | Gold answer, used for `answer_f1`. |

Suggested grades: 2 = answers the question, 1 = useful background, 0 = not relevant.

## Run (`--run`, `--base`, `--new`)

| Field | Required | Description |
| --- | --- | --- |
| `id` | yes | Matches a dataset id. |
| `retrieved` | no | Ranked list of retrieved ids, best first. Defaults to the ids in `contexts`. |
| `contexts` | no | Passages the generator saw: `[{"id": "...", "text": "..."}]` or plain strings. Needed for faithfulness. |
| `answer` | no | Final answer. Needed for faithfulness, relevance and F1. Citation markers like `[doc#0]` are ignored when splitting claims. |

The run name in reports is the file name without its extension.

## Claim labels (`calibrate --labels`)

| Field | Required | Description |
| --- | --- | --- |
| `id` | no | Label id shown in the disagreement table. |
| `claim` | yes | One factual statement. |
| `contexts` | yes | List of passage strings. |
| `human_supported` | yes | `true` if a careful human reader finds the claim fully supported. |

## Metrics produced

| Metric | Meaning |
| --- | --- |
| `hit@1` | 1 if the top result is relevant. |
| `recall@k` | Share of relevant ids found in the top k. |
| `precision@k` | Relevant ids in the top k, divided by k (computed at the largest k). |
| `ndcg@k` | Rank-discounted gain with graded relevance, gain `2^grade - 1`. |
| `mrr` | 1 / rank of the first relevant result. |
| `map` | Average precision over the full retrieved list. |
| `faithfulness` | Share of answer claims the judge finds supported by the contexts. |
| `answer_relevance` | How directly the answer addresses the question (0 to 1). |
| `answer_f1` | Token F1 against `reference_answer`. |

Failure tags: `retrieval_miss`, `weak_ranking`, `hallucination`, `retrieval_gap`, `off_topic`.
