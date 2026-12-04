# Retrieval report

Labels were written from the supplied queries and source pages before running retrieval. Cases with no expected passage are excluded from recall and MRR; their access or refusal behavior is evaluated separately.

| Method | Recall@5 | MRR@5 | Forbidden IDs |
| --- | ---: | ---: | ---: |
| keyword | 0.727 | 0.591 | 0 |
| dense | 0.545 | 0.364 | 0 |
| hybrid | 0.773 | 0.533 | 0 |
| rerank | 0.591 | 0.405 | 0 |

## Misses

- keyword: q-01, q-09, q-14
- dense: q-01, q-03, q-08, q-09, q-10
- hybrid: q-01, q-03, q-09
- rerank: q-01, q-03, q-08, q-09, q-10

Detailed top-five IDs are in `runs/week-2/retrieval-eval.jsonl`. This is a small synthetic dataset; a high score does not establish production reliability.

## Answer evaluation

The 15 supplied cases were run through `POST /ask` and are saved in `runs/week-2/answers.jsonl`. The final run matched all supplied evidence-state and expected-citation checks. An earlier run marked q-07 stale instead of enough; the stale heuristic was then refined to treat explicit current-time queries separately. Therefore these cases informed development and are not an independent holdout. Model output may vary across runs.

The cross-tenant request and empty response are saved in `runs/week-2/access-test.json`. This checks the exercise behavior, not real authentication.
