# Knowledge search with an evaluation gate

Staff often have to search wikis, tickets and code history separately before they can answer one question. This service searches all three at once. It answers with sources, declines when it cannot answer, and blocks changes that make it worse.

> An independent project built from scratch on public or synthetic data. It is not the system I built professionally.

**Status:** search is measured, with results below. Written answers work with any OpenAI-compatible model, but have no published scores yet.

## Search results

Combining both methods finds 81.5% of the relevant documents in the top 10 results, against 77.2% for keyword search and 64.0% for search by meaning. Compared with keyword search, it does better on 11 of the 178 questions and worse on 3. The average gain is 4.3 points, with a 95% interval of 1.5 to 7.5 points.

It is still weakest on questions that avoid the document's own words (semantic), and on questions that need every relevant document (completeness), where keyword search does slightly better.

| Recall@10 | Questions | Keyword | Meaning | Combined |
| --- | ---: | ---: | ---: | ---: |
| **All questions** | 178 | 77.2% | 64.0% | 81.5% |
| Tuning half | 94 | 81.9% | 65.5% | 85.9% |
| Held-out half | 84 | 71.9% | 62.4% | 76.4% |
| Category: basic | 62 | 82.3% | 71.0% | 90.3% |
| Category: semantic | 52 | 61.5% | 34.6% | 65.4% |
| Category: constrained | 24 | 91.7% | 95.8% | 93.8% |
| Category: project related | 13 | 84.6% | 75.6% | 88.5% |
| Category: completeness | 12 | 52.8% | 34.7% | 50.0% |
| Category: intra document reasoning | 6 | 100.0% | 100.0% | 100.0% |
| Category: miscellaneous | 6 | 100.0% | 100.0% | 100.0% |
| Category: conflicting info | 3 | 100.0% | 100.0% | 100.0% |
| 95% interval, all questions | | 71.2% to 82.7% | 57.3% to 70.7% | 75.9% to 86.5% |
| MRR@10, all questions | | 0.699 | 0.539 | 0.714 |

- **Recall@10** is the share of a question's relevant documents found in the first 10 results, averaged over questions.
- **MRR@10** is higher when the first relevant document appears nearer the top. The maximum is 1.
- The balance between keyword and meaning was chosen on the tuning half only, so the held-out half is the fairer test.

### Optional reranking

A reranker reads the question and each passage together, then reorders the 20 best documents. It is off by default, because the models that clearly help are slow without a GPU.

| Reranker | Recall@10 | Held-out half | MRR@10 | Added time per question |
| --- | ---: | ---: | ---: | ---: |
| None (default) | 81.5% | 76.4% | 0.714 | |
| TinyBERT-L-2 | 81.4% | 76.1% | 0.687 | under 0.5 s |
| MiniLM-L-6 | 83.5% | 78.6% | 0.745 | 1.4 s |
| **BGE reranker v2-m3** | 84.4% | 79.1% | 0.773 | 7.7 s |
| Qwen3-Reranker-0.6B | 84.3% | 78.7% | 0.787 | 13 s |

- **Why BGE:** it scores about the same as Qwen in less time. Compared with no reranking, its held-out recall is 2.7 points higher, with a 95% interval of 0.4 to 5.9 points.
- **Speed:** times were measured on 4 CPU cores, and depend on the software that runs the model. Speed on a GPU was not measured.
- **Settings:** each model's settings were chosen on the tuning half. MiniLM and Qwen did no better there with the top 50 documents than with the top 20.

To turn it on, run the model on a server with a `/v1/rerank` endpoint, such as [vLLM](https://docs.vllm.ai) or [llama.cpp](https://github.com/ggml-org/llama.cpp), and set `RERANKER_URL` to its address. `RERANKER_MODEL` defaults to `BAAI/bge-reranker-v2-m3`. The `evaluate` command then adds a "Reranked" column.

## How it works

```mermaid
flowchart LR
    people[People and apps] -->|HTTP| access
    agents[Other agents] -->|MCP| access
    access[Access groups<br>from the caller's token] --> search
    subgraph answer[Answer workflow]
        search[Search] --> judge{Enough<br>to answer?}
        judge -->|no, first time| search
        judge -->|yes| write[Write claims<br>with sources]
        write --> check{Every claim<br>supported?}
    end
    search <--> database[(PostgreSQL<br>keywords and vectors)]
    judge -->|no, second time| decline[Decline]
    check -->|no| decline
    check -->|yes| reply[Answer with sources]
```

Calls to the search endpoint and the MCP tool stop after the search and return the documents.

## Run it

You need Docker. Search needs no API key.

```bash
docker compose up --wait
```

The first start downloads the data and indexes 2,000 documents, which takes several minutes. Then search as a demo user:

```bash
curl http://localhost:8000/search \
  -H "Authorization: Bearer demo-engineer" -H "Content-Type: application/json" \
  -d '{"query": "multipart upload limit", "limit": 3}'
```

- **API description:** http://localhost:8000/docs
- **MCP:** connect an agent to `http://localhost:8000/mcp/` with the same `Authorization` header. It gets one tool, `search_knowledge`.
- **Written answers:** set `CHAT_MODEL` and `OPENAI_API_KEY` before starting, then post `{"question": "..."}` to `/ask`. For another service, also set `OPENAI_BASE_URL`.
- **Users:** `API_TOKENS` maps each token to its access groups. The demo tokens in `compose.yml` are public, so replace them before anyone else can reach the service.

### Reproduce the results

You need [uv](https://docs.astral.sh/uv/) and Git 2.35 or newer.

```bash
docker compose up --detach --wait database
uv run knowledge-search download
uv run knowledge-search index        # all documents, about an hour on 4 CPU cores
uv run knowledge-search evaluate     # prints the table above
```

The database tests are skipped unless `TEST_DATABASE_URL` names a database they may empty:

```bash
docker compose exec database createdb -U postgres test
TEST_DATABASE_URL=postgresql://postgres:postgres@localhost/test uv run pytest
```

## The search gate

Every pull request indexes a fixed set of 2,000 documents and asks all 178 questions. The change is blocked if either check fails:

- **Quality:** recall@10 falls more than 2 points below the score stored in `gate.json`.
- **Access:** a user in any single group is shown even one document from another group.

The 2,000 documents include every relevant one, so scores are higher than on the full set. They are only for comparing changes. If a change is meant to move the score, run `uv run knowledge-search gate --update` and commit the new `gate.json`, so the reviewer sees it.

## Written answers

A question goes through four steps, built as a LangGraph graph:

1. **Search** for documents the user may see.
2. **Judge** whether they are enough to answer. If not, search once more in other words.
3. **Write** the answer as short claims, each naming its sources.
4. **Check** that the sources state every claim.

If the second search is not enough, or any claim fails the check, the service declines instead of guessing.

### Measure the answers

Install the extra packages with `uv sync --extra evaluation`, then run `uv run knowledge-search evaluate-answers`. A model compares each answer with the benchmark's reference facts. [Ragas](https://docs.ragas.io) scores how well the sources support it. Twenty questions with no answer in the data test whether the service declines.

- **Cost:** add `--sample 20` to try it on fewer questions. Results are saved as it goes, so a stopped run continues without paying twice. After changing the code or the model, use a new `--results` file.
- **Checking the judge:** `uv run knowledge-search review sheet.csv` writes a sheet of facts for a person to mark. Run it again once the sheet is filled in, and it prints how often the judge agrees.
- **Release gate:** once `release.json` holds the minimum scores, the command fails when any score is lower. The "Release check" workflow runs it on GitHub.
- **Tracing:** install the `tracing` extra and set the [Langfuse](https://langfuse.com) keys to record each step. Without them, nothing is sent.

## Data

The data comes from [EnterpriseRAG-Bench](https://github.com/onyx-dot-app/EnterpriseRAG-Bench), an MIT-licensed set of generated documents from a fictional company. This project uses its Confluence, GitHub and Jira files: 19,361 files that hold 19,359 distinct documents.

The download is pinned to one revision. The data is not copied here, because its authors ask that it stay out of AI training data.

**Access groups are partly made up.** Confluence pages labelled as restricted in the data go to `restricted`. The other rules are this project's own: GitHub goes to `engineering`, customer-support tickets go to `support`, and the rest go to `staff`.

## Decisions

- **Keep only questions the chosen sources can answer.** Of the 500 questions, 178 have all their relevant documents in these three sources.
- **Use a strong baseline.** The benchmark's authors found that [BM25 beat vector search](https://arxiv.org/abs/2605.05253) on the full data, so a weak keyword search would flatter later work. PostgreSQL's own ranking is not BM25, so this project computes BM25 in SQL.
- **Hold back half of the questions.** Settings are tuned on one fixed half and checked on the other. The halves differ by chance, so compare methods within a half, not across halves.
- **Filter access inside the search query.** Text a user may not see never leaves the database, and never reaches a model.
- **Compare every vector.** An approximate index would be faster with millions of passages, but can miss results when an access filter removes most of them.
- **Merge by rank.** Keyword scores and vector distances are not on the same scale, so only positions in each list are used.
- **Take groups from the token, never the request.** A caller, or an agent that has been tricked, cannot ask for more access.
- **Index only what a reader would see.** The files also carry generator metadata, such as a flag for noise documents, which a real system would not have.

## Limits

- The documents are generated, so real company data may behave differently.
- Scores here cannot be compared with the benchmark's published results, which cover all nine sources and all 500 questions.
- Several categories have very few questions. Their 100% scores say little.
- A combined search over all documents takes about 0.9 seconds on 4 CPU cores, mostly spent comparing vectors.
- BM25 counts words over the whole collection, so a word's weight is influenced by documents a user cannot see. The documents themselves are never shown.
- The written answers have no published scores yet. That needs a model key and a full run.
- Fixed tokens keep the demo simple. A real deployment should take groups from the company's sign-in system.

## Licence

Code: Apache 2.0. Data: MIT, from its authors.
