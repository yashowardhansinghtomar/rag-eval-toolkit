# Run comparison: run_baseline -> run_improved

**Regression gate PASSED** (metrics: ndcg@5, faithfulness; allowed drop: 0.020)

Changes are paired by question. "Clear change" means the 95% bootstrap interval for the change excludes zero.

## Metrics

| Metric | Base | New | Change | 95% interval | Better/worse/same | Clear change |
| --- | --- | --- | --- | --- | --- | --- |
| hit@1 | 0.800 | 0.900 | +0.100 | -0.200 to +0.500 | 2/1/7 | no |
| recall@1 | 0.650 | 0.700 | +0.050 | -0.250 to +0.350 | 2/1/7 | no |
| recall@3 | 0.900 | 1.000 | +0.100 | +0.000 to +0.300 | 1/0/9 | no |
| recall@5 | 0.950 | 1.000 | +0.050 | +0.000 to +0.150 | 1/0/9 | no |
| precision@5 | 0.260 | 0.280 | +0.020 | +0.000 to +0.060 | 1/0/9 | no |
| ndcg@1 | 0.600 | 0.900 | +0.300 | -0.067 to +0.667 | 5/1/4 | no |
| ndcg@3 | 0.791 | 0.950 | +0.159 | -0.049 to +0.399 | 5/1/4 | no |
| ndcg@5 | 0.803 | 0.950 | +0.147 | -0.049 to +0.375 | 5/1/4 | no |
| mrr | 0.875 | 0.933 | +0.058 | -0.142 to +0.300 | 2/1/7 | no |
| map | 0.846 | 0.933 | +0.087 | -0.133 to +0.342 | 3/1/6 | no |
| faithfulness | 0.700 | 1.000 | +0.300 | +0.100 to +0.600 | 3/0/7 | yes |
| answer_relevance | 0.620 | 0.700 | +0.080 | +0.000 to +0.220 | 2/0/8 | no |
| answer_f1 | 0.690 | 0.838 | +0.148 | +0.026 to +0.356 | 4/0/6 | yes |

## Questions that got worse

| Question | Metric | Base | New |
| --- | --- | --- | --- |
| q10 | ndcg@5 | 1.000 | 0.500 |

## Questions that got better

| Question | Metric | Base | New |
| --- | --- | --- | --- |
| q02 | ndcg@5 | 0.631 | 1.000 |
| q03 | ndcg@5 | 0.689 | 1.000 |
| q06 | ndcg@5 | 0.119 | 1.000 |
| q07 | ndcg@5 | 0.797 | 1.000 |
| q09 | ndcg@5 | 0.797 | 1.000 |
| q05 | faithfulness | 0.000 | 1.000 |
| q06 | faithfulness | 0.000 | 1.000 |
| q07 | faithfulness | 0.000 | 1.000 |
