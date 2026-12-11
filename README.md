# ragtk: a RAG evaluation toolkit

Score any retrieval-augmented generation (RAG) system on two questions that
demos usually blur together: **did it find the right evidence**, and **did the
answer stick to that evidence**. Then compare two versions of the system and
fail CI when quality drops.

- **Retrieval metrics** with graded relevance: hit@k, recall@k, precision@k, nDCG@k, MRR, MAP.
- **Answer metrics**: claim-level faithfulness, answer relevance, and token F1 against a reference.
- **Pluggable judges**: an offline heuristic judge (default, used in tests) or any LLM through one `complete(prompt) -> str` function.
- **Failure diagnosis**: every unsupported claim is blamed on the retriever (`retrieval_gap`) or the generator (`hallucination`).
- **Honest numbers**: 95% bootstrap intervals on every mean, paired comparisons between runs.
- **Regression gate**: `ragtk compare --gate ndcg@5 faithfulness` exits 1 when a gated metric drops.
- **Judge calibration**: measure a judge's agreement with human labels (accuracy, Cohen's kappa) before trusting it.
- Standard library only. Python 3.10+. 70 tests run offline in under a second.

It works on the *outputs* of a RAG system, so it does not care whether you use
LangChain, LlamaIndex, a vector database or plain BM25.

## Quickstart

```bash
git clone <this repo> && cd rag-eval-toolkit
python -m pip install -e ".[dev]"
python -m pytest -q

# Score one run
ragtk evaluate --dataset examples/data/dataset.jsonl --run examples/data/run_baseline.jsonl

# Compare two runs and gate on regressions (exit code 1 if a gated metric drops)
ragtk compare --dataset examples/data/dataset.jsonl \
  --base examples/data/run_baseline.jsonl --new examples/data/run_improved.jsonl \
  --gate ndcg@5 faithfulness --tolerance 0.02

# How far can you trust the judge?
ragtk calibrate --labels examples/data/claim_labels.jsonl
```

Every command accepts `--markdown PATH` and `--json PATH`; `evaluate` also takes
`--csv PATH` for per-question metrics. Without installing, use
`PYTHONPATH=src python -m ragtk ...`.

## Input format

Two JSONL files: the **dataset** says what should happen, a **run** says what
your system did. Keeping them apart is what makes run-to-run comparison clean.

```json
{"id": "q07", "question": "How many notebooks can a free account share?",
 "relevance": {"sharing#1": 2, "sharing#0": 1},
 "reference_answer": "Free accounts can share up to 3 notebooks."}
```

```json
{"id": "q07", "retrieved": ["sharing#0", "sharing#1", "storage#0"],
 "contexts": [{"id": "sharing#0", "text": "..."}, {"id": "sharing#1", "text": "..."}],
 "answer": "Free accounts can share up to 5 notebooks. [sharing#1]"}
```

Full field reference: [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md).

## Example: what the report finds

The sample data is a made-up help centre for a notes app, with a baseline run
and an improved run. Failures were planted in the baseline on purpose.
Excerpt from [examples/reports/baseline_report.md](examples/reports/baseline_report.md):

| Question | First relevant rank | nDCG@5 | Faithfulness | Relevance | Tags |
| --- | --- | --- | --- | --- | --- |
| q05 | 1 | 1.000 | 0.000 | 0.800 | `hallucination` |
| q06 | 4 | 0.119 | 0.000 | 0.600 | `weak_ranking`, `retrieval_gap` |
| q07 | 1 | 0.797 | 0.000 | 0.800 | `hallucination` |
| q09 | 1 | 0.797 | 1.000 | 0.200 | `off_topic` |

- **q07**: the answer says "up to 5 notebooks"; the judge reports that `5` is not in the context.
- **q06**: the right passage was ranked 4th, outside the 3 passages the generator saw, so the made-up "50 megabytes" is blamed on retrieval, not the prompt.
- **q09**: every claim is true, yet the answer is about syncing rather than the question asked. Faithful is not the same as useful.

The comparison ([examples/reports/comparison.md](examples/reports/comparison.md)) shows
faithfulness rising from 0.70 to 1.00 (interval +0.10 to +0.60), and still lists
q10, where the improved retriever ranked the right passage lower.
With only 10 questions most intervals cross zero, and the report says so.

## Using an LLM as the judge

```python
from ragtk import LLMJudge, evaluate_run, load_dataset, load_run

judge = LLMJudge(complete=my_model_call)   # any function: prompt str -> reply str
report = evaluate_run(load_dataset("dataset.jsonl"), load_run("run.jsonl"), judge=judge)
```

From the CLI, point `--judge` at a factory: `--judge examples.llm_judge_example:make_ollama_judge`
(local model, no API key) or `make_anthropic_judge` (hosted). See
[examples/llm_judge_example.py](examples/llm_judge_example.py). Replies that
cannot be parsed count as failures and are reported, so a broken judge cannot
quietly inflate scores.

## Judge calibration

[examples/reports/calibration_heuristic.md](examples/reports/calibration_heuristic.md)
scores the built-in heuristic judge against 18 hand-labelled claims that were
written to be hard for it. It agrees with those labels 56% of the time (kappa
0.08): it catches invented numbers, flipped negations and made-up details, but
it flags honest paraphrases ("100 GB of space") and passes claims that reuse the
context's words with the wrong subject ("Pro accounts include 2 gigabytes").

On real model answers it does better. Against the human labels of the RAGTruth
question-answering set (35,793 claims from six LLMs) Cohen's kappa is 0.43:
humans agree with 41% of its flags and it catches 64% of the claims humans
marked (F1 0.50). Raw agreement is 87%, which says little here, because humans
marked only 10% of claims and a judge that flags nothing would agree 90% of the
time. That is good enough for CI smoke tests and for finding
answers that add things the passages never said, and not good enough to report
as a faithfulness score. That is the reason the judge is pluggable, and the
reason `calibrate` exists: check any judge against human labels on your own
domain first.

## Project layout

```text
src/ragtk/
  retrieval.py   ranking metrics (graded nDCG, MRR, MAP, ...)
  text.py        tokenising, claim splitting, negation scope
  judges.py      HeuristicJudge, LLMJudge, prompts, JSON parsing
  generation.py  faithfulness, answer relevance, reference F1
  evaluate.py    per-question scoring, failure tags, summaries
  compare.py     paired run comparison and regression gate
  calibrate.py   judge vs human agreement
  stats.py       bootstrap intervals, Cohen's kappa
  report.py      Markdown / JSON / CSV output
  cli.py         ragtk command
examples/        sample data, data generator, LLM judge factories, reports
tests/           pytest suite (offline)
docs/            data format and design notes
```

## Design notes

Why these metrics, how failures are attributed and what the heuristic judge
cannot do: [docs/DESIGN.md](docs/DESIGN.md).

## Related projects

- [rag-evaluation-workbench](https://github.com/yashowardhansinghtomar/rag-evaluation-workbench): a self-contained RAG pipeline (chunking, BM25, hybrid retrieval) with its own evaluator. ragtk is the system-agnostic scorer that grew out of its roadmap: graded ranking metrics, LLM-as-judge groundedness and regression runs.
- [llm-evaluation-lab](https://github.com/yashowardhansinghtomar/llm-evaluation-lab): rubric-based pairwise evaluation and annotator agreement for RLHF-style review.

## License

MIT
