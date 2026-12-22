# Knowledge search with an evaluation gate

Staff often have to search wikis, tickets and code history separately before they can answer one question. This project is building one search over all three, which shows its sources, declines when it cannot answer, and blocks changes that make it worse.

> An independent project built from scratch on public or synthetic data. It is not the system I built professionally.

**Status: step 1 of 6.** The data, the test questions and a keyword-search baseline are in place. Vector search, written answers and the evaluation gate are not built yet.

## Baseline result

Keyword search (BM25) finds 77.0% of the relevant documents in its top 10 results. It is weakest on questions that avoid the document's own words (semantic), and on questions that need every relevant document (completeness).

| Group | Questions | Recall@10 | 95% interval | MRR@10 |
| --- | ---: | ---: | ---: | ---: |
| **All questions** | 178 | 77.0% | 70.9% to 82.6% | 0.698 |
| Tuning half | 94 | 82.0% | 74.6% to 88.9% | 0.750 |
| Held-out half | 84 | 71.3% | 61.9% to 80.2% | 0.639 |
| Category: basic | 62 | 85.5% | 75.8% to 93.5% | 0.729 |
| Category: semantic | 52 | 57.7% | 44.2% to 71.2% | 0.432 |
| Category: constrained | 24 | 91.7% | 83.3% to 97.9% | 0.924 |
| Category: project related | 13 | 87.2% | 77.6% to 95.5% | 0.846 |
| Category: completeness | 12 | 47.2% | 29.2% to 65.6% | 0.699 |
| Category: intra document reasoning | 6 | 100.0% | 100.0% to 100.0% | 1.000 |
| Category: miscellaneous | 6 | 100.0% | 100.0% to 100.0% | 1.000 |
| Category: conflicting info | 3 | 100.0% | 100.0% to 100.0% | 1.000 |

- **Recall@10** is the share of a question's relevant documents found in the first 10 results, averaged over questions.
- **MRR@10** is higher when the first relevant document appears nearer the top. The maximum is 1.

## Run it

You need [uv](https://docs.astral.sh/uv/) and Git 2.35 or newer. No API key is needed.

```bash
uv run knowledge-search download   # about 350 MB on disk
uv run knowledge-search evaluate   # prints the table above
```

Run the tests with `uv run pytest`.

## Data

The data comes from [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), an MIT-licensed set of generated documents from a fictional company. This project uses its Confluence, GitHub and Jira files: 19,361 files that hold 19,359 distinct documents.

The download is pinned to one revision. The data is not copied here, because its authors ask that it stay out of AI training data.

## Decisions

- **Keep only questions the chosen sources can answer.** Of the 500 questions, 178 have all their relevant documents in these three sources.
- **Use a strong baseline.** The benchmark's authors found that [BM25 beat vector search](https://arxiv.org/abs/2605.05253) on the full data, so a weak keyword search would flatter later work.
- **Hold back half of the questions.** Settings are tuned on one fixed half and checked on the other. The halves differ by chance, so compare methods within a half, not across halves.
- **Index only what a reader would see.** The files also carry generator metadata, such as a flag for noise documents, which a real system would not have.

## Limits

- The documents are generated, so real company data may behave differently.
- Scores here cannot be compared with the benchmark's published results, which cover all nine sources and all 500 questions.
- Several categories have very few questions. Their 100% scores say little.

## Licence

Code: Apache 2.0. Data: MIT, from its authors.
