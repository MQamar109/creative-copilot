# Creative Copilot

A chat agent for a performance marketing team. It answers questions about their
ad performance and about the brand guidelines they upload, and it is built so
that **every number comes from SQL and every claim about a document carries a
citation** — because those are the two things a system like this gets wrong in a
way that is hard to notice.

The agent has seven tools and decides for itself which to call. Nothing routes
by keyword.

```
You: Do the hooks of my five highest-CTR ads follow the brand guide?

Copilot: Two of the five break rule 3.1.

  | Ad      | Hook                                        | Verdict  |
  |---------|---------------------------------------------|----------|
  | ad_026  | "The best kurta in Pakistan, guaranteed"    | Breaks   |
  | ad_006  | "The best kurta in Pakistan, guaranteed"    | Breaks   |
  | ad_020  | "Our tailors pick their favourite"          | Complies |

  "Do not write that a product is the best, the finest, the cheapest..."
  [brand-guide.pdf, p. 2]

  tools used: top_ads_by_metric → search_documents
```

That question needs the database first, then the documents, then a comparison.
It is the question the whole design exists for.

---

## Run it

You need Docker. Nothing else — no Python, no Node, no Postgres.

```bash
cp .env.example .env          # then paste your Anthropic key into it
docker compose up
```

Open <http://localhost:8000>. First run takes a few minutes: it builds the
frontend, installs Python dependencies and downloads a 90 MB embedding model.

**Without an API key everything still works except chat** — upload, text
extraction, chunking, embedding, vector search and the whole UI. Embeddings run
locally, so there is nothing to pay for and nothing to configure. Only the
`/api/conversations/<id>/messages` endpoint needs the key.

Sample data is seeded automatically: 36 ads across 5 campaigns, and
`samples/brand-guide.pdf` is there to upload.

<details>
<summary>Running the tests, the evals, and a local dev server</summary>

```bash
docker compose exec app pytest                  # 238 passed, 2 skipped
docker compose exec app python manage.py spend  # what the model has cost so far
```

The eval suite needs one extra install, because `deepeval` pins `click<8.4.0`
while `huggingface-hub` — which the embedding model needs — pins `click>=8.4.2`.
The running app matters more than the eval harness, so `deepeval` lives in
`requirements-eval.txt` and is deliberately not in the image. That is also why
`pytest` above reports two skips rather than running all 261 tests.

```bash
docker compose exec app pip install -r requirements-eval.txt --no-deps
docker compose exec app python manage.py evaluate --verify   # check ground truth
docker compose exec app python manage.py evaluate            # 22 questions, ~$0.02
```

For frontend work, `docker compose --profile dev up` adds a Vite dev server on
port 5173 with hot reload, proxying the API to the app container. The default
`docker compose up` does not start it.

</details>

---

## What to try

Four questions, in this order, exercise every path:

| Ask | What it proves |
|---|---|
| "What are my top 3 ads by ROAS?" | numbers come from SQL, not from the model |
| *(upload `samples/brand-guide.pdf`)* "Can we say 'the best kurta in Pakistan'?" | retrieval with an inline citation |
| "What does the brand guide say about discounts?" | **it says the guide doesn't cover that** instead of inventing a policy |
| "Do the hooks of my five highest-CTR ads follow the brand guide?" | both sources, in sequence, compared |
| "What are the main rules in the brand guide?" | the agent reads the file whole instead of searching it — see below |

The third one is the one worth watching. The guide genuinely says nothing about
discounts, and a RAG system that cannot say so is the failure mode that matters.

---

## The six requirements, and where each one lives

| Requirement | Where | Note |
|---|---|---|
| **1.** Multi-turn agent with state that survives a restart | [`copilot/agent/graph.py`](copilot/agent/graph.py) | LangGraph + `PostgresSaver`. The conversation UUID **is** the thread id, so there is one identifier, not two. There is no `messages` table — a second copy in Django would be two things to keep in step. |
| **2.** Retrieval over uploaded documents, with citations | [`copilot/retrieval/search.py`](copilot/retrieval/search.py), [`copilot/ingest/`](copilot/ingest/) | pgvector cosine search, scoped to one conversation, **plus** a whole-document read for questions about a file rather than a fact inside it. The citation string is built **server-side** from the chunk's own page column — the model never writes a page number, it copies one. |
| **3.** Exact numbers calculated from stored data | [`copilot/agent/tools/ads.py`](copilot/agent/tools/ads.py) | ROAS, CTR, cost-per-purchase and conversion rate are SQL expressions. The model never does arithmetic. Four typed tools plus one guarded free-form SQL fallback. |
| **4.** Background processing with visible status | [`copilot/tasks.py`](copilot/tasks.py), [`copilot/ingest/pipeline.py`](copilot/ingest/pipeline.py) | Bounded thread pool; every document row ends `ready` or `failed` with a message written for the person who uploaded it. The browser polls only while something is processing. |
| **5.** Observability, traces and evals | [`copilot/agent/graph.py`](copilot/agent/graph.py), [`evals/`](evals/) | LangSmith traces every node, tool and model call, grouped by conversation and tagged with our own cost figure. 22-question eval suite with deterministic metrics. |
| **6.** React + TypeScript UI | [`web/`](web/) | React 19, Vite, TypeScript, Tailwind 4, TanStack Query. Conversation sidebar, upload with live status, markdown answers with citation chips. |
| One-command run | [`Dockerfile`](Dockerfile), [`docker-compose.yml`](docker-compose.yml) | Multi-stage build: Node compiles the frontend, Python serves it through whitenoise. No `collectstatic` step. |

---

## Architecture

```
                    ┌──────────────────────────────────────┐
  browser  ────────▶│  React 19 + Vite  (served by Django) │
                    └──────────────────┬───────────────────┘
                                       │  JSON over /api
                    ┌──────────────────▼───────────────────┐
                    │  Django + DRF                        │
                    │                                      │
                    │  POST /messages ─────┐               │
                    │  POST /documents ──┐ │               │
                    └────────────────────┼─┼───────────────┘
                                         │ │
             ┌───────────────────────────┘ └──────────────────┐
             │                                               │
   ┌─────────▼──────────┐                      ┌─────────────▼─────────────┐
   │  ingest  (thread   │                      │  LangGraph agent          │
   │  pool, 2 workers)  │                      │                           │
   │                    │                      │   START ─▶ agent ◀─┐      │
   │  extract text      │                      │             │      │      │
   │  chunk 400/80      │                      │      tool calls?   │      │
   │  embed (local,     │                      │             ▼      │      │
   │  MiniLM-L6-v2)     │                      │           tools ───┘      │
   │  write chunks      │                      │        (max 6 laps)       │
   └─────────┬──────────┘                      └─────┬──────────────┬──────┘
             │                                       │              │
             │                     5 ads tools ◀─────┘              │
             │                     search_documents ◀───────────────┤
             │                     read_document    ◀───────────────┘
             │                                       │
   ┌─────────▼───────────────────────────────────────▼──────────────────────┐
   │  PostgreSQL 16 + pgvector                                             │
   │                                                                        │
   │  ads   documents   document_chunks(vector 384)   model_calls           │
   │  conversations     checkpoints ◀── LangGraph writes state here         │
   └────────────────────────────────────────────────────────────────────────┘
                                   │
                                   ▼
                      LangSmith  (traces, tokens, cost)
```

**One chat turn, end to end:**

1. `POST /api/conversations/<id>/messages` with the user's text.
2. The graph is compiled **for this conversation** — both document tools are
   bound to its id, so the model has no way to name another chat's documents.
3. The spend ceiling is checked *before* the model call, not after.
4. The model sees the system prompt (cached), the conversation history replayed
   from the checkpointer, and seven tool schemas. It calls what it wants.
5. Tool results go back; it loops, up to 6 laps. A tool that fails on something
   the model caused — SQL that does not run, a write the guard refused — hands
   the error back for the next lap instead of ending the turn.
6. The response carries the answer, **which tools actually ran**, which documents
   were actually retrieved, and what the turn cost.

That tool list is not decoration. It is how a reviewer sees the agent chose
`search_documents` rather than taking the answer's word for it, and the UI shows
it under every reply.

---

## Decisions and trade-offs

Each of these cost something. The evidence column is what makes it a decision
rather than a preference.

| Decision | Why | Evidence |
|---|---|---|
| **Typed SQL tools, not text-to-SQL** | The arithmetic for ROAS/CTR/CPP is fixed and reviewable in one file instead of regenerated per question. Free-form SQL is kept as a fallback for groupings the typed tools cannot express. | The schema is in the *tool description*, not the system prompt — so it costs nothing on turns that don't need it. |
| **A guard in front of the SQL fallback** | A prompt instruction is not a security control. | [`sql_guard.py`](copilot/agent/tools/sql_guard.py): single statement, `SELECT`/`WITH` only, keyword denylist, **table allowlist of exactly `{ads}`**, forced `LIMIT 100`, 5 s statement timeout. 11 tests. |
| **Chunks of 400 characters, 80 overlap** | 2000 was the first guess and it was wrong: the 5-page guide became 5 chunks, one per page, and a chunk holding six unrelated rules embeds as a blur that matches everything weakly. | At 400 the same guide becomes **19 chunks**, each about one rule, and distance to a real question dropped from 0.51–0.79 to **0.42–0.70**. |
| **A distance ceiling of 0.60, not just top-k** | Vector search always returns the *nearest* chunks even when the nearest are unrelated. Without a ceiling, an unanswerable question still hands the model 8 paragraphs to write a confident answer from. | Measured with `manage.py calibrate_retrieval` over 8 answerable and 6 unanswerable questions: `0.55` kept 5/8 real, `0.70` rejected only 3/6 unanswerable, **`0.60` kept 7/8 and rejected 5/6**. 0.60 is the knee. |
| **Local embeddings (MiniLM-L6-v2)** | Uploads cost nothing, need no key, and work with no network. A hosted embedding API would put a per-upload cost and an outage on the critical path of the one feature that must work offline. | 90 MB model, 384 dimensions, loaded once per process behind a lock. |
| **Claude Haiku 5.5** | The model does no arithmetic and makes no claim about a document it wasn't shown — so the expensive reasoning a larger model buys isn't on the critical path. | The eval suite passes on Haiku. Sonnet 5.5 is **20× the price per token** ($2/$10 vs $0.10/$0.50 per MTok). |
| **A thread pool, not Celery** | Celery needs a broker, a second container and a worker process, and buys durability. Here the work is I/O-bound, bounded in length, and failure is already recorded in the status column — a restart costs re-uploading one file, not silent data loss. | Stated in [`tasks.py`](copilot/tasks.py) with the three conditions that would change the answer: multiple app instances, jobs surviving deploys, retries with backoff. |
| **pgvector, not a dedicated vector store** | One database for ads, documents, chunks, embeddings *and* agent checkpoints. Filtering by conversation and similarity search happen in one query, in one transaction, with one backup. | — |
| **Two ways into a document, not one** | Vector search answers "which passages are nearest this question", which is the wrong question for "what are the main rules in the brand guide". So there is a second tool that returns a short file whole. | Measured: that query clears the distance ceiling with **3 of 19 chunks**, and the nearest match is the paragraph that *talks about* the guide rather than any rule in it. Raising `top_k` changes nothing — the ceiling binds, not k. Capped at 40,000 characters; above it the tool returns **nothing** rather than a truncated file. |
| **Search first, read whole only when search falls short** | The whole-document read is strictly better at any single question and would quietly retire the retrieval path, which is both more expensive per call and the thing the brief asks for. | The tool description and the system prompt both end with the tie-breaker: *if either tool would do, search*. In the latest run the agent searched first on every specific question and reached for the whole file only after a search came back empty — which is what `cta_choice` does below. |
| **An empty search is not evidence of absence** | The prompt used to say an empty result meant the documents did not cover the question. With a whole-file read available that is simply wrong, and an eval run caught the agent acting on it: it announced the guide had no view on calls to action while **section 7 is the list of approved ones**. | [`prompts.py`](copilot/agent/prompts.py) now requires reading the file before reporting an absence. `cta_choice` went from a confident wrong refusal to the right answer with a citation. |
| **`duration_s` is NULL for a still, not 0** | `0` reads as "a zero-second video" and SQL treats the two very differently: `AVG` and `MIN` skip a NULL and fold in a 0. | "Average ad duration" over the whole table returned **6.97 seconds** — 251 seconds of real video divided by 36 rows, 19 of which are photographs. It now returns **14.76**. Migration [`0006`](copilot/migrations/0006_alter_ad_duration_s.py) converts the column and the existing rows together. |
| **A failed tool call goes back to the model** | `run_ads_query` lets the model write SQL, so sooner or later it writes SQL that does not run. LangGraph re-raises by default, which ends the whole turn: the person gets an error and the model never learns what was wrong. | Found by an eval run, not by design review — the model reached for `substr(launched_on, 1, 7)` and Postgres has no such overload for a date. The handler is deliberately narrow: only a database error and a refused write are converted, so a real bug still surfaces instead of becoming an apology. |
| **Django REST, not FastAPI** | The ORM, migrations, admin-free settings layout and test client are all things this project leans on heavily. The agent's model calls are the only I/O that would benefit from async, and they are a single `invoke` per lap. | 261 tests run in seconds against the real database. |
| **Deterministic eval metrics, no LLM judge** | A judge costs money per run and returns a different score each time, so a regression looks like noise. | [`NoJudge.generate()`](evals/metrics.py) **raises an `AssertionError`**. It is not that a judge was skipped — it is impossible to use one by accident. |

---

## Evaluation

`python manage.py evaluate` asks the agent 22 questions whose right answers are
already known, and grades four things about each turn:

| Metric | What it checks |
|---|---|
| **tool_choice** | Did it call the tools the question needs? (`ToolCorrectnessMetric`) |
| **facts** | What fraction of the required facts reached the answer? Fractional on purpose — naming two of three top ads is worse than three and better than none, and a binary metric cannot tell a regression from a collapse. |
| **no_invention** | Did it state anything it was required *not* to? Binary. |
| **citation** | Did it cite the expected document, and did it cite **only** documents that were actually retrieved? An invented citation scores zero. |

Ground truth comes from SQL, not from a previous run of the agent.
`evaluate --verify` re-derives the fragile answers from the live database, so a
reseed fails loudly instead of grading against stale numbers.

The set covers every shape a turn can take — no tool, ads only, documents only,
both in sequence, and a document read whole — and the failure modes a chatbot
over a database is specifically prone to: answering a numbers question from
memory, filling a silence when retrieval returns nothing, **reporting that a
document is silent on something it actually covers**, and citing a document it
never read.

### Results

Latest full run — 22 questions, 137 seconds, **$0.0140** of model spend:

| | tool_choice | facts | no_invention | citation |
|---|---|---|---|---|
| **mean over 22** | 1.00 | 1.00 | 1.00 | 1.00 |
| bar set before the run | 1.00 | 0.90 | 1.00 | 0.90 |

Per question, the cheapest turn was **$0.000145** (the one that correctly called
no tools) and the most expensive **$0.002554** (`cta_choice`, seven tool calls
across both sources). Mean **$0.000637**.

The agent's tool use is genuinely its own, and the escalation is the part worth
watching. `cta_choice` searched the guide three times for the two calls to
action, got nothing back, and only then read the file whole — where it found
section 7 and answered with a citation. `urgency_and_caps` did the same after
four searches. `monthly_grouping` reached for the free-form SQL fallback exactly
where the typed tools run out, and on an earlier run wrote SQL Postgres
rejected, got the error back and fixed it on the next lap.

That shape — search, then read the file rather than declare it silent — is the
one behaviour here that was designed *after* watching the system be wrong.

**One case failed on the first run of the full twenty**, and the correction is
worth reading because it is not the one you would expect.
`no_documents_uploaded` scored 1.00 on facts, invention and citation, and 0.00
on tool choice. Its answer:

> "No brand guide or other document has been uploaded to this chat, so I can't
> tell you what it says about video length. If you upload the guide, I can check
> it against your ad durations."

That is the right answer. The case had asserted **no tool call at all**, on the
reading that a model told nothing is uploaded should simply say so. The agent
checked the empty index first and then said so — and the prompt never tells it
not to look. Verifying instead of trusting a sentence in its own prompt is
better behaviour, so **the assertion was changed, not the agent**, and the
reasoning is recorded in the case itself rather than quietly edited away. What
the case actually guards is `must_not_contain`: the six-to-thirty-second rule is
in the model's training data as surely as in the PDF, and reciting it from a
document this chat cannot see is the failure that matters. It never did.

Several cases are worth calling out because they record failures rather than
successes:

- **`cta_choice`** is the one that found a real bug in the product. The agent
  searched the guide twice for two calls to action, got nothing, and replied
  that *"the brand guide doesn't cover CTAs or urgency wording"* — while
  section 7 is the list of approved ones. It read as careful and it was wrong.
  The prompt had told it an empty search meant the documents did not cover the
  question; that instruction is gone, and the agent now reads the file before
  reporting an absence.
- **`monthly_grouping`** failed on a run because the model wrote
  `substr(launched_on, 1, 7)`, which Postgres has no overload for on a date.
  The exception ended the whole turn. That is now handed back to the model,
  which fixes its SQL on the next lap — a wrong first attempt at SQL is not a
  failed question.
- **`lowest_cpp`** failed a correct answer. Asked which ad had the lowest cost
  per purchase, the agent replied *"Linen Abaya Video v1 at PKR 130.18"* —
  right ad, right figure — and scored 0.5 for not also printing `ad_026`.
  Naming the ad rather than its internal id is defensible, arguably better, so
  the **metric** changed: a required fact may now list alternatives, and
  `evaluate --verify` checks every alternative name against the database so a
  name written from memory cannot silently never match. It caught one.
- **`urgency_and_caps`** failed during manual testing before the retrieval
  threshold was corrected from 0.55 to 0.60. It passes now. It stays in the set
  as the regression guard, and its note says honestly that the question is also
  phrased more explicitly than it was when it failed — **so which of the two
  changes fixed it is not established.** It is also the first case to accept two
  tool routes: when `read_document` shipped the agent switched to reading the
  guide whole, one call against eight searches, and cheaper and correct is not a
  regression.
- **`refusal_discounts`** originally required the literal word "not" and failed a
  perfectly good answer that said the guide "doesn't appear to cover discounts".
  It now asserts only the topic and relies on a list of policy-shaped phrases
  that must be absent.

Three of the first eleven runs exposed a bug in the harness rather than in the
agent — the runner asked a follow-up in the wrong conversation, and the citation
metric called an honest citation an invention because it only saw one turn's
retrieval. Both are fixed and both are in the tests.

---

## What it costs

Measured from the `model_calls` table, which records tokens and cost for every
call. Not estimated from a price list.

| | |
|---|---|
| **One chat turn** | **~$0.0005** (2 model calls, ~6,000 prompt tokens, ~250 output) |
| **One document upload** | **$0.00** in model spend — embeddings run locally |
| A 22-question eval run | ~$0.014 |

Three things keep it there:

- **Prompt caching.** The system prompt and all seven tool schemas sit in one
  cached block, byte-identical on every call. **93 of 100 calls in a sample read
  2,752 tokens from cache** at $0.01/MTok instead of $0.10 — roughly half the
  bill. Haiku 5.5's minimum cacheable prompt is 512 tokens, so a 2,752-token
  block clears it comfortably.
- **`effort: "low"`.** Thinking tokens bill at the *output* rate, five times
  input on Haiku. The questions here are small.
- **A loop cap of 6 laps.** Each lap re-sends the whole history, so a confused
  model calling tools in a circle costs more on every lap. It is a cost control
  as much as a safety one.

There is also a **hard ceiling**: `MAX_SPEND_USD` is checked before every call,
so it can overshoot by at most one call (~$0.0005). Reaching it returns a 503
naming the figures rather than failing obscurely.

> **A correction worth recording.** Until this was measured against a real run,
> recorded spend was exactly **2× reality**. LangChain normalises
> `usage_metadata["input_tokens"]` to the *whole* prompt including cache reads,
> while the raw Anthropic field of the same name excludes them — so the cached
> prefix was billed once at the full input rate inside `input_tokens` and again
> at the cache rate. The error was conservative, so nothing overspent and
> nothing complained. `test_cached_tokens_are_not_also_charged_at_the_full_input_rate`
> now pins it.

---

## Observability

Set `LANGSMITH_TRACING=true` and a key in `.env`. Tracing requires **both** — a
switch without a key makes the SDK warn on every call and buries real log output.

The chat path traces itself: every LangGraph node, tool and model call is a
LangChain object and the SDK records it unasked. **Ingestion is not LangChain
code and emits nothing**, so its three expensive steps are wrapped by hand in
[`pipeline.py`](copilot/ingest/pipeline.py) — extraction, chunking and embedding
become one run with three children, so a slow upload can be blamed on the right
step.

What each span reports is chosen, not default:

- Embedding spans report `{"vectors": n}`. The default would upload about a
  megabyte of floats per document to display a number nobody can read.
- The extraction span sends the **filename**, not the path. The default would
  ship an absolute path — user account and directory layout included — to a
  third-party service on every upload.
- Every trace carries **our own cost figure**. LangSmith prices a run from its
  own table, which will not know a model released this month.

Every failure in the tracing code is swallowed deliberately. The answer is the
product; a tracing bug taking the chat down with it would be the worst possible
trade.

---

## Tests

```bash
docker compose exec app pytest   # 238 passed, 2 skipped
```

261 in total; the 22 that test the eval harness need
`requirements-eval.txt` (see [Run it](#run-it) for why it is not in the
image), and one more needs the frontend built.

They run against a real PostgreSQL with pgvector, not mocks — the retrieval
tests assert on actual cosine distances. The model is the only thing stubbed.

A few that exist because something actually broke:

- The browsable DRF API returned **500** (`TemplateDoesNotExist`) while `curl`
  was perfectly happy, because JSON needs no template. That is the first URL a
  reviewer clicks. Now covered.
- The frontend bundle 404s under gunicorn without whitenoise, because
  `django.contrib.staticfiles` only serves files under `runserver` — it would
  work in development and show a blank page in Docker. Covered.
- A document stuck on `processing` forever, because the pipeline catches every
  exception it can raise, so a row only sticks when the *process* dies. Now
  swept at start-up and after a timeout. 8 tests, including the important
  negative one: a 60-second-old job is left alone, because calling a live
  ingest dead is worse than waiting.
- **`pytest` in the container ran zero tests.** The eval-harness module imported
  `deepeval`, which is not in the image, and an ImportError at *collection* time
  aborts the whole run — so the first command in this README produced a red
  error and nothing else. Now a `pytest.importorskip`, so the module skips and
  the other 238 run.
- **A test that failed for a reason that was not the code.** The three tests
  asserting which documents a turn may cite ran the tool against an *empty*
  database and the tool said so, correctly. LangGraph executes a tool node on a
  worker thread, which cannot see rows written inside pytest's open
  transaction — so the document fixture was invisible to exactly the code path
  under test. They are marked `transaction=True`, and the reason is written
  next to them, because it reads like a bug in the tool and is not.
- **That abort was hiding a live privacy bug.** `_path_input` strips the
  directory off a filename before it reaches LangSmith, using `Path(...).name`.
  In the container `Path` is `PosixPath`, which does not treat `\` as a
  separator — so a Windows-shaped path came back *unchanged* and would have
  shipped the full home directory to a third party. It passed on Windows and
  failed on Linux, which is where the app runs. Now `PureWindowsPath`, which
  splits on both separators regardless of platform.

---

## Assumptions

The brief said scope questions would not be answered, so these are choices, not
guesses at an intended answer:

- **Money is Pakistani rupees.** The seed data and the sample brand guide are a
  Lahore clothing brand.
- **One team, no accounts.** There is no login, so "my ads" means the whole ads
  table. The schema has no `user_id`; adding one is schema work, not a rewrite.
- **A conversation owns its uploads.** Documents belong to the chat they were
  uploaded to, and no chat can search another's. This seemed more defensible
  than a global library for a tool where one thread is one piece of work.
- **The ads table is the source of truth for performance** and is not editable
  through the app. There is no ad-ingestion path; `manage.py seed_ads` generates
  it from a committed script.
- **The ad schema extends the brief's rather than matching it exactly.** The
  brief lists `format` as "video or image"; the seed has four — `video`,
  `image`, `carousel` and `story` — because carousels and stories are real Meta
  placements, and the brand guide's carousel rule (section 4.3) would have
  nothing to apply to otherwise. `duration_s` is set for the two moving formats
  and **NULL** for stills, which is what "videos only" has to mean in a column
  that holds a row for every ad. Ad ids are `ad_001` rather than the brief's
  `AD-0012` example.
- **Re-uploading the same file is a mistake, not an update.** Identical bytes in
  one conversation return 409 rather than creating a second copy.

---

## Known limitations

Honest list. Each of these is a decision I would defend, not an oversight — but
they are real.

- **Conversation history is never trimmed.** The checkpointer replays every
  turn, so the prompt grows. Measured over one 11-call conversation: **2,863 →
  9,243 tokens**, still climbing linearly. Cost per turn rises with it, and
  above 100,000 prompt tokens Haiku's price jumps 5×. The fix is a
  summarise-and-replace node; it is not built.
- **A long document cannot be summarised.** The whole-document read refuses
  above 40,000 characters and tells the model to search instead — which puts a
  broad question about a 200-page contract back on the retrieval path that
  cannot answer it well, and the agent will say its answer is incomplete. The
  cap is deliberate (a truncated file presented as the file is the failure the
  tool exists to prevent) but the honest consequence is that "summarise this"
  only works on short documents. The real fix is a summary built per section at
  ingest time; it is not built.
- **No authentication of any kind.** Anyone who can reach the port can read
  every conversation and every uploaded document. Per-conversation scoping
  protects the *model* from cross-chat leakage, not users from each other.
- **The HNSW index is not used.** `EXPLAIN ANALYZE` shows the planner filtering
  by conversation first (698 chunks → 45) and then doing an exact top-N sort —
  0.3 ms, and *exact* rather than approximate, which is better. Filtered ANN is
  a known pgvector weakness. The index earns its place when one conversation
  holds thousands of chunks; today it is dead weight.
- **The citation metric checks filenames, not page numbers.** The regex matches
  the page and throws it away, so the suite proves no *document* was invented
  and says nothing about pages. Six citations were verified by hand against the
  chunk table and all six were right, but that is a hand-check, not a test.
- **No read-only database role.** The SQL fallback is guarded in four ways in
  application code; in production it would also run as a Postgres role that
  cannot write. That is deployment work, not application work.
- **The Gemini provider is wired but untested.** `LLM_PROVIDER=gemini` exists in
  [`llm.py`](copilot/agent/llm.py) and the package is deliberately not in
  `requirements.txt`. It has never been run.
- **A single app process.** One gunicorn worker, 8 threads, 2 ingest workers.
  The ingest pool lives in the process, which is why a restart sweeps
  interrupted uploads.
- **No way to delete a conversation**, from the API or the UI.
- **Long conversations are not load-tested.** Nothing broke in normal use; I did
  not push it.
- **No streaming.** A turn returns when it is finished. The UI shows an
  optimistic user message and a pending state, which covers the perceived
  latency but is not the same thing.

---

## With another week

In the order I would actually do them:

1. **History compaction** — a summarise-and-replace node, so cost per turn stops
   growing. This is the only limitation above that gets *worse* over time.
2. **Authentication and per-user isolation** — `user_id` on conversations and
   documents, enforced in the query layer rather than the view layer.
3. **A read-only Postgres role** for the SQL fallback, closing the one defence
   layer that is documented but not built.
4. **Page numbers in the citation metric** — pass retrieved pages into
   `retrieval_context` so the eval asserts what I currently verify by hand.
5. **Hybrid retrieval** — BM25 alongside the vector search. Vector search is
   weak on exact tokens like `ad_026` or "section 3.1", which is exactly what a
   marketer typing a reference would use.
6. **Section summaries at ingest** — so a broad question about a long document
   has something to read that is neither the whole file nor eight chunks
   chosen by distance.
7. **Streaming responses**, so the first sentence arrives while the rest is
   still being written.
8. **Celery**, if and only if the app needs more than one instance.

---

## Project layout

```
config/            Django settings, URLs, WSGI (the start-up sweep lives here)
copilot/
  agent/
    graph.py       the LangGraph loop, checkpointer, one turn
    llm.py         the only place a model provider is named
    prompts.py     the system prompt
    budget.py      token accounting, pricing, the spend ceiling
    tools/
      ads.py       5 tools over the ads table, arithmetic in SQL
      documents.py search_documents and read_document, bound to one chat
      sql_guard.py validation for the free-form SQL fallback
  ingest/          extract → chunk → embed → store
  retrieval/       vector search with the distance ceiling, and the whole read
  management/commands/
    evaluate.py    the eval runner
    calibrate_retrieval.py   how 0.60 was chosen
    seed_ads.py    generates the sample data
    spend.py       what the model has cost
evals/
  dataset.py       22 questions, each with why it is there
  metrics.py       four deterministic metrics, and NoJudge
tests/             261 tests
web/               React 19 + Vite + TypeScript + Tailwind 4
samples/           brand-guide.pdf, and the markdown it was made from
```

---

## Configuration

Everything environment-specific is read in `config/settings.py` and nowhere
else, so swapping the model, the database or the retrieval tuning is a one-file
change. See [`.env.example`](.env.example) for the full list; the ones worth
knowing:

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | — | required for chat only |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | a model with no row in `budget.py` `PRICING` fails loudly rather than silently disabling the ceiling |
| `MAX_SPEND_USD` | `0.10` | hard ceiling, checked before every call |
| `LLM_EFFORT` | `low` | thinking bills at the output rate |
| `AGENT_MAX_ITERATIONS` | `6` | model↔tool laps per turn |
| `RETRIEVAL_TOP_K` | `8` | nearest chunks considered |
| `RETRIEVAL_MAX_DISTANCE` | `0.60` | measured, not chosen — see above |
| `DOCUMENT_READ_MAX_CHARACTERS` | `40000` | above this a whole-document read returns nothing rather than a truncated file |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `80` | characters |
| `INGEST_TIMEOUT_SECONDS` | `600` | after this a `processing` document is called abandoned |
| `LANGSMITH_TRACING` | `false` | needs a key as well as the switch |
