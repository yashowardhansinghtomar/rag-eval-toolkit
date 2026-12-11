# Design notes

A short account of the choices behind ragtk and the trade-offs they carry.

## 1. Score outputs, not pipelines

Most RAG evaluators are tied to one framework. ragtk reads two plain JSONL
files: a dataset (questions plus relevance labels) and a run (what the system
retrieved, the passages it handed the generator, and the answer). Any system
that can log those three things can be scored, and two runs over the same
dataset can be compared question by question. This is also what makes the
regression gate possible: the dataset stays fixed while the system changes.

## 2. Retrieval and generation are separate questions

A RAG answer can fail because the retriever never found the evidence, or
because the generator ignored or contradicted evidence it had. Averaging those
into one "accuracy" number hides which part to fix. ragtk reports them
separately and, for each unsupported claim, checks whether a relevant passage
was among the contexts the generator actually saw:

- relevant passage present -> `hallucination` (fix the prompt or model)
- relevant passage absent -> `retrieval_gap` (fix retrieval, chunking or k)

The check uses the passages given to the generator, not the full ranked list,
because a relevant document at rank 4 does not help a generator that sees 3.

## 3. Graded relevance

Binary relevance treats "answers the question" and "related background" the
same. nDCG with gain `2^grade - 1` rewards putting the grade-2 passage first.
Binary metrics (recall, precision, MRR, MAP) treat any grade >= 1 as relevant.
Questions without relevant documents get `None` rather than a misleading 0, and
are left out of the averages.

## 4. Claim-level faithfulness

The answer is split into sentences, citation markers and numbered-list
markers ("1.", "2)") are removed, and each list item becomes a sentence of its
own. Contentless sentences such as "Yes." are skipped. So are sentences that
only refuse or say the context lacks the answer ("Unable to answer based on
the given passages", "The passages do not mention the price"): they report on
the context instead of asserting a fact from it, so there is nothing to check
them against. The rule is narrow on purpose: the phrase has to open the
sentence, and a sentence that goes on to assert something ("..., but it was
founded in 1990") stays a claim. An answer that is nothing but a refusal has no
claims and gets no faithfulness score (`None`), like any answer without
claims. Faithfulness is the share of remaining claims the judge accepts.
Claim-level scoring makes the report point at the exact sentence that went
wrong, which is what someone fixing the system needs.

## 5. Judges are pluggable, and the default is deliberately simple

The heuristic judge is deterministic and offline, so tests and CI never call a
paid API. It asks one question: does the claim say something the context does
not? Pointers to the source ("Passage 2", "steps 4 and 5") are removed first,
and framing or filler words that the context does not use ("Based on the given
passages", "importantly") are not checked. A claim is then rejected when:

1. a number in it appears nowhere in the context;
2. it adds new content: six or more of its content words appear nowhere in the
   context, or at least three do and they are 40% or more of the claim;
3. its words are scattered: under 30% of them appear in the best run of three
   neighbouring sentences of one passage; or
4. it makes the same statement as one context sentence with the negation
   flipped. Negation scope is approximated as one token before and three after
   the negation word, inside one clause, so "lost vault passwords cannot be
   recovered" contradicts "support can recover lost vault passwords", while an
   unrelated "with no connection" in the same sentence does not. "Avoid" and
   "without" count as negation, so "avoid rinsing" agrees with "do not rinse".

Before 0.2.0 the main rule was "at least 60% of the claim's content words in
one context sentence". On RAGTruth that flagged 53% of claims where humans
marked 10%: answers merge sentences, paraphrase, and open with framing words,
and all of that counted against them. Counting only words the context never
uses keeps most of the catches and drops most of the false alarms. The cut-offs
were chosen on RAGTruth's training split and checked on its test split.

Its limits are real and measured (see calibration below): it cannot follow
paraphrase and it cannot tell who a sentence is about. For real use, plug in an
LLM. `LLMJudge` needs only a `complete(prompt) -> str` function, so the package
has no vendor dependency. Prompts ask for a JSON verdict; replies that cannot
be parsed count as failures and are tallied, so a misbehaving judge lowers
scores visibly instead of raising them silently. Identical prompts are cached.

## 6. Calibrate the judge before trusting it

An LLM-as-judge number is only as good as its agreement with careful humans.
`ragtk calibrate` takes hand-labelled claims and reports accuracy, Cohen's
kappa, how many of the judge's "unsupported" flags humans agree with, and how
many truly unsupported claims it caught, plus a table of disagreements.

On the 18 sample labels the heuristic judge agrees 56% of the time (kappa
0.08). It catches invented numbers ("30 days"), flipped facts ("support can
recover") and made-up details, flags honest paraphrases ("100 GB of space") and
misses wrong-subject claims ("Pro accounts include 2 gigabytes") and short
claims with one or two new words ("as a Word document"). The sample labels were
written to include those hard cases on purpose; the point is the workflow, not
the number.

On the RAGTruth question-answering set (35,793 claims, human span labels):

| | 0.1.1 | 0.2.0 |
| --- | --- | --- |
| Cohen's kappa | 0.148 | 0.425 |
| Judge flags that humans agree with (precision) | 17.7% | 40.8% |
| Human-marked claims the judge caught (recall) | 90.9% | 64.0% |
| F1 on human-marked claims | 0.296 | 0.498 |
| Share of claims flagged (humans marked 10.4%) | 53.4% | 16.3% |
| Agreement with humans (flagging nothing scores 89.6%) | 55.1% | 86.6% |
| Test split (4,829 claims): kappa | 0.097 | 0.360 |
| Test split: F1 | 0.209 | 0.420 |

Read kappa and F1, not raw agreement: humans marked one claim in ten, so a
judge that flags nothing agrees 89.6% of the time with kappa 0. The gain costs
recall, mostly on claims that contradict the passage while reusing its words,
which a word-level judge cannot see. Nearby cut-offs trade precision against
recall without moving kappa (0.39 to 0.43) or F1 (0.47 to 0.50) by much.

## 7. Uncertainty on small eval sets

Eval sets in practice are often 20 to 200 questions, so a 3-point change can be
noise. Every mean has a 95% percentile bootstrap interval, and comparisons use
a paired bootstrap over shared questions, with better/worse/same counts. The
sample comparison shows the effect: with 10 questions, an nDCG@5 gain of +0.15
still has an interval that crosses zero. Resampling is seeded, so reports are
reproducible.

## 8. A gate that is simple to reason about

`ragtk compare --gate METRIC... --tolerance T` fails (exit 1) when a gated
metric's mean drops by more than T. It deliberately gates on the mean rather
than on significance, because with small sets a real regression is rarely
"significant". Per-question regressions are listed even when the gate passes,
as with q10 in the sample comparison.

## 9. No dependencies

Everything uses the Python standard library, which keeps installs trivial and
the code easy to audit. pytest is the only development dependency.

## Known limitations and next steps

- Claim splitting is sentence-based; compound sentences count as one claim.
- A one- or two-digit number that stands alone between two sentences ("How
  many moons? 2. Mars has two.") is read as a list marker and dropped.
- A false "the passages do not say" is not caught: such sentences are skipped,
  not checked.
- Answer relevance in the heuristic judge is word overlap with the question; an
  answer that repeats the question scores well. Use an LLM judge for this metric.
- No context-precision metric for unlabelled passages yet (an LLM judge could
  grade each retrieved passage).
- Next: per-tag trend tracking across many runs, an embedding-similarity judge
  option, and an HTML report.
