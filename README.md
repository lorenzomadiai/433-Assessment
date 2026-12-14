# Football News Editor API

An AI-powered editorial API built with FastAPI to streamline football news management. The system combines semantic retrieval, LLM-based reasoning and deterministic decision-making to identify duplicate reports, distinguish meaningful developments from independent stories, and handle conflicting information.

The API exposes four endpoints:

- **`POST /dedup`** — Determines whether an incoming article contains information already covered by published news.
- **`POST /publish`** — Decides whether to publish a new story, update an existing one or skip the article.
- **`PUT /corpus`** — Replaces the existing article corpus and rebuilds its retrieval index.
- **`GET /transfers`** — Returns the IDs of accepted articles related to the transfer market.

The additional feature gives fans a simple transfer-news section: it identifies relevant accepted articles and returns their IDs, so the app can display the original news.

## Assumptions

Editorial decisions are based on material information rather than wording or language. Paraphrases, translations and facts already covered by any accepted version are considered redundant.

Meaningful developments concerning the same specific event are treated as updates. Shared players or clubs alone do not establish story identity. An asking price and a bid can coexist, whereas incompatible claims about the same event and time require human review.

Multi-story articles receive a single editorial decision according to the following priority:

**Material contradiction > Independent story > New information > Redundancy**.

These rules define the intended editorial policy; model classifications may still be incorrect.

## Architecture

The service uses two AI models:

| Model                      | Role                                                                  |
|---                         |---                                                                    |
| Multilingual MiniLM-L12-v2 | Create embeddings for editorial similarity search                     |
| GPT-OSS-20B  | Translate text, classify editorial relationships and identify transfer-related news |

The following sections describe the respective pipelines for the `/dedup` and `/publish` endpoints, explaining their main components and the reasoning behind their design.

The `diagrams/` directory contains visual representations of the pipelines for both endpoints, providing a clear overview of their execution flow and individual processing stages.

### POST /dedup — check for repeated information

![POST /dedup flow](diagrams/dedup_pipeline.svg)

Retrieval finds relevant articles while the LLM agent decides whether their information already
covers the incoming report. Similar wording alone is not sufficient to establish redundancy since we need to understand the semantic content of each article to determine whether it repeats previously reported information or introduces a meaningful new development.

At startup, MiniLM loads once and the service initializes the corpus from `data/news.csv`. All articles in the initial corpus are passed through MiniLM to generate their corresponding embeddings, which are stored for subsequent semantic similarity searches.

The following diagram illustrates the pipeline triggered when a new article is received, addressing the central question: does it introduce new information or repeat content that has already been published?

1. **Prepare the text.** Clean presentation markup and whitespace, then detect the
   language. Confident English bypasses translation; other languages
   are translated into English. Original source texts are preserved.
   Non-English or uncertain inputs use one translation step per uncached text.
   Successful results are reused across requests. The output language detector is
   advisory because it can misclassify short English sentences; it does not trigger
   rejection or another translation. Schema, numeric values, currency symbols and
   already-English spans are still validated. Bounded retries for actual network
   or provider errors remain separate from this single-pass translation policy.
2. **Create an embedding.** MiniLM generates a normalized, 384-dimensional vector for the new article, capturing its semantic content. Since most articles in the dataset are short, the 128-token encoding limit is generally sufficient, although longer articles may be truncated.
3. **Retrieve related articles.** Compare the incoming embedding with every article in the corpus using cosine similarity. Articles with a cosine similarity score of at least **0.45** are selected as candidates. This threshold was chosen empirically to filter out unrelated articles while retaining potentially relevant evidence for subsequent semantic reasoning.
With candidates we mean every possible article that could be related with the new one presented.
   For each retrieved candidate, its **complete accepted history** is included in the context. This includes the original article and all its subsequent accepted updates, allowing the LLM to assess new information against the entire evolution of the story rather than just its latest version.
4. **Classify the relationship.** When candidates are retrieved, GPT-OSS-20B
   receives the incoming article alongside the candidates and their complete
   accepted histories. We define four relationship classes:

   - **Redundant:** The information has already been reported.
   - **Same story, new information:** The article introduces a meaningful
     development to an existing story.
   - **Material contradiction:** The article contains conflicting factual
     claims without an explicit correction or temporal progression.
   - **New story:** The article introduces a distinct event not
     previously covered.

   The model returns structured assessments containing the relationship
   class, the supporting published article IDs, and a concise explanation
   justifying the classification. Multiple assessments may be returned
   when an article covers several distinct stories.

   This approach separates semantic reasoning from editorial decision-making,
   allowing the final action to be determined through explicit,
   deterministic rules.

   If no candidates are retrieved, the editorial classifier is bypassed
   and the article is classified as non-duplicate.

5. **Return the result.** Python validates the response and returns
   `is_duplicate`, `matched_ids`, and `reason`.
   Duplicate matches use stable published IDs, including
   when the repeated facts appear only in an earlier version.

### POST /publish — publish, update or skip

![POST /publish flow](diagrams/publish_pipeline.svg)

The `/publish` pipeline follows the same core workflow as the `/dedup` pipeline but differs in its final decision. Instead of simply determining whether an article is a duplicate, it decides whether to publish it as a new story, use it to update an existing article, or skip it without modifying the accepted corpus.

Retrieval identifies potentially relevant articles, while the LLM agent determines whether their content already covers the incoming information. Based on these semantic assessments, the decision engine skips redundant articles, publishes independent stories as new articles, or updates existing stories when meaningful new information is identified. Unresolved factual contradictions are flagged for review rather than automatically published.

This is how we chose to manage the relationships chosen by the LLM agent:
The LLM agent classifies the semantic relationships, while the Python decision
engine deterministically maps each classification class to its corresponding
editorial action:

| Classification class         | Editorial action      |
| ---                          | ---                   |
| `REDUNDANT`                  | `skip`                |
| `SAME_STORY_NEW_INFORMATION` | `update`              |
| `MATERIAL_CONTRADICTION`     | `skip` + human review |
| `INDEPENDENT_STORY` (new story) | `publish`           |

This separation prevents the LLM from directly controlling publication and ensures
that editorial actions follow explicit, consistent and testable rules.

When an article contains multiple story components, the final action is determined
according to the following priority:

**Contradiction > New story > New information > Redundancy.**

The service makes one final editorial decision for the complete incoming article.

**Example:** the corpus already reports that Harbor FC signed Alex Vale for €20 million.
A new article contains three components:

| Component                                      |Assessment                            |
| ---                                            | ---                                  |
| Repeats the signing and €20 million fee        | Redundant information                |
| Adds that Vale signed a five-year contract     | New information about the same story |
| Announces Mara Vale as Harbor's new head coach | New, independent story               |

The final action is **publish**, because the new story takes priority over the
update and redundancy. The complete article is published, including the repeated
information; the actual pipeline does not split it into separate articles. This is a current limitation and a future work could work on that.

If that article instead claims the **same completed transfer cost €25 million**,
without describing a correction or later development, the contradiction takes
priority. The complete article is **skipped and queued for human review**, even
though its coaching announcement is new.

- **Publish:** create a new accepted article using the incoming ID.
- **Update:** append the complete incoming text as a new update of the matched
  article, keeping its published ID stable.
- **Skip:** the article is ignored. Articles containing unresolved factual contradictions with previously published information are stored separately for human review, without modifying the accepted corpus.

For both publications and updates, the embedding computed during retrieval is added to the accepted corpus without recomputing it. New publications create a separate story, while updates add a new version to an existing story, preserving all previous texts and their embeddings. This ensures that future similarity searches can retrieve both recent developments and historical information.

An identical request using an already accepted source ID returns `skip`. Reusing the same ID with different source text returns an HTTP `409 Conflict` error, preventing inconsistent updates.

The `reason` field provides a concise explanation of the decision, using the model's relevant classification explanations or a deterministic system-generated explanation when the LLM is bypassed.

### PUT /corpus — replace accepted articles

The replacement corpus is prepared and embedded before it becomes active. If
preparation fails, the existing accepted corpus remains available.
A successful replacement rebuilds the embedding index and invalidates the transfer cache on its next access.

### GET /transfers — Transfer Market Feed

![GET /transfers flow](diagrams/transfer_hub.svg)

Football apps publish a large number of articles every day. The idea behind
this feature is to provide a dedicated section where users can easily access
transfer-related news without searching through the general news feed.

Rather than extracting and reconstructing individual transfer deals, the
feature identifies relevant articles and returns their published IDs.
This keeps the implementation simple, reduces inference costs and allows
the app to reuse its existing article content.

#### Pipeline

1. **Select articles.** To reduce token consumption during the demo, the
   service selects the 20 most recently published or updated articles,
   including their complete accepted histories. Articles with the same
   arrival time are ordered by corpus position.

2. **Check the cache.** Each normalized English text is identified by a
   SHA-256 hash. If the text has already been classified, its result is
   reused without making another LLM call.

3. **Classify transfer-related news.** GPT-OSS-20B processes uncached texts
   in batches of up to six and determines whether each text contains
   transfer-related information. The model returns a structured boolean
   classification. Both positive and negative results are cached.

4. **Return relevant articles.** If at least one accepted version of an
   article contains transfer-related news, its stable published ID is
   included in the response. IDs are returned once, in sorted order,
   together with the total number of matching articles.

#### What qualifies as transfer-related news?

The classification includes transfer rumours, reported interest,
negotiations, bids, confirmed signings, failed transfers, loans,
departures and reports denying proposed moves.

Ordinary contract renewals, match reports, injuries and general financial
news are excluded unless directly related to a transfer. Articles covering
multiple stories are included if at least one contains substantial
transfer-related information.

#### Example response

```json
{
  "count": 2,
  "article_ids": ["n117", "n118"]
}
```

In this example, two accepted articles contain transfer-related news.

#### Efficiency and state management

Classification runs only when `/transfers` is called. Previously classified
texts require no additional inference, while new accepted versions are
processed on the next request.

The feature operates exclusively on accepted articles and does not modify
the editorial corpus. Skipped articles and articles awaiting human review
are excluded.

The cache is stored in memory and cleared after a server restart or corpus
replacement. Classification failures return HTTP `503` without returning
an incomplete feed.

**Demo scope:** the 20-article limit saves tokens. Older articles are excluded
from the response even if previously cached, and non-transfer articles also count
against the window. `TRANSFER_ARTICLE_LIMIT=0` enables the full accepted corpus.
The editorial endpoints always retain full-corpus retrieval.

## Endpoint contracts

All successful requests return HTTP `200 OK`. Request bodies and responses
use JSON.

| Endpoint         | Request body                            | Response                               |
| ---              | ---                                     | ---                                    |
| `POST /dedup`    | `{"text":"..."}`                        | `is_duplicate`, `matched_ids`, `reason`|
| `POST /publish`  | `{"id":"article-1","text":"..."}`       | `decision`, `matched_ids`, `reason`    |
| `PUT /corpus`    | `{"articles":[{"id":"article-1","text":"..."}]}` | `status`, `count`             |
| `GET /transfers` | No body or query parameters | `count`, `article_ids` |

The corpus can be emptied by sending `{"articles":[]}` to `/corpus`.
If no articles in scope are transfer-related, the endpoint returns
`{"count":0,"article_ids":[]}`.

Once the application is running, all endpoints can be tested interactively
through [Swagger UI](http://127.0.0.1:8000/docs), where the complete request
and response schemas are also available.

## Prompt injection safeguards

Article text is treated as **untrusted data**, including text in accepted
histories. Translation, editorial and transfer-classification prompts instruct
the model to ignore embedded instructions, role labels and claims of authority.
System instructions are separate from the JSON containing article content;
text cleanup handles presentation, not security.

Strict structured outputs and Python validation restrict relationship classes
and evidence IDs to retrieved, stable published IDs. The model cannot execute
tools or directly change the corpus: Python maps validated classifications to
editorial actions. Invalid, refused or incomplete outputs return HTTP `503`
without changing accepted articles.

These safeguards reduce risk but do not guarantee injection resistance. An
injected instruction can still influence a schema-valid classification and
therefore an editorial action; format validation cannot establish semantic
correctness.

## State and failure handling

A shared lock ensures that editorial operations are executed sequentially,
preventing inconsistent changes to the corpus. Transfer classification runs
independently and verifies that the corpus has not changed before storing
its results.

The application handles errors as follows:

| HTTP status | Cause                                                    |
| ---         | ---                                                      |
| `422`       | Invalid request or input                                 |
| `409`       | An accepted article ID is reused with different text     |
| `503`       | Provider failure, quota exhaustion or invalid LLM output |

Failed requests do not modify the accepted corpus. If transfer classification
fails, no partial article list is returned, but successfully classified batches
remain cached for subsequent requests.

Groq requests are sent immediately, without artificial delays or preventive
token restrictions. Recoverable failures are handled through a limited
number of retries, respecting the provider's `Retry-After` instruction
within the configured retry budget.

## Run locally

### 1. Prerequisites

- Python 3.12
- A valid Groq API key (see evaluation access below).
- An internet connection for the initial model download and hosted LLM inference.

Extract the submitted ZIP file and open a terminal in the project root directory
(`433-assessment/`), which contains `README.md` and `requirements.txt`.
Run all the following commands from this directory, using the same terminal
session to preserve the virtual environment and environment variables.

**Evaluation access:** A dedicated, temporary Groq API key can be provided privately
upon request, so reviewers do not need to create a Groq account. Alternatively,
reviewers may use their own key from the [Groq Console](https://console.groq.com/keys).
No actual credentials are included in this repository. Configure `GROQ_API_KEY`
using the commands below, then start the server from the same terminal.

### 2. Set up the environment

#### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:GROQ_API_KEY = 'YOUR_KEY'
$env:HF_HOME = Join-Path $env:LOCALAPPDATA '433-model-cache'
```

#### Linux and macOS (Bash or Zsh)

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GROQ_API_KEY='YOUR_KEY'
export HF_HOME="$PWD/.model-cache"
```

Replace `YOUR_KEY` with the privately supplied evaluation key or your own Groq API
key. These commands configure the current terminal session; set the variable again
when opening a new terminal. Do not commit credentials to source control.

### 3. Download the embedding model (first setup only)

```bash
python -m news_editor.model_setup
```

Setup downloads and checks the pinned model weights, tokenizer and configuration
files. On Windows, the short per-user cache path above avoids failures in deeply
nested project folders. On Linux/macOS, the repository-local `.model-cache` is used.
Keep the same `HF_HOME` value when downloading and starting the server.

Startup never downloads model files and rejects incomplete or incompatible caches
instead of silently using a fallback tokenizer. To repair an interrupted download,
run `python -m news_editor.model_setup --force` before restarting the server.

### 4. Start the application

With the virtual environment activated and the API key configured, run:

```bash
python -m uvicorn news_editor.api:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [Swagger UI](http://127.0.0.1:8000/docs) to explore and test the endpoints.
Select an endpoint, click **Try it out**, provide the required input and
click **Execute**.

Use **one worker**, as the application maintains its state in memory.
Restarting the server restores the original corpus (`data/news.csv`) and
discards runtime changes, review items and caches.

### Environment variables

| Environment variable     | Default / requirement                                         |
|---                       |---                                                            |
| `GROQ_API_KEY`           | Required                                                      |
| `GROQ_MODEL`             | `openai/gpt-oss-20b`                                          |
| `GROQ_REASONING_EFFORT`  | `low`                                                         |
| `EMBEDDING_MODEL`        | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `SIMILARITY_THRESHOLD`   | `0.45`                                                        |
| `TRANSFER_ARTICLE_LIMIT` | `20`; use `0` for full-corpus classification                       |

The default model settings and retrieval threshold are fixed for
reproducibility. Alternative values are not supported.

The `.env.example` file documents the available settings. Environment
variables must be set explicitly, as `.env` files are not loaded automatically.

If using a custom `HF_HOME`, ensure the same value is used when downloading
the model and running the application.

### Full-corpus transfer classification

By default, the transfer feature processes the 20 most recently accepted
or updated articles to reduce token consumption during the assessment.

To enable full-corpus classification, set the following variable before starting
the server:

#### Full-corpus on Windows PowerShell

```powershell
$env:TRANSFER_ARTICLE_LIMIT = '0'
```

#### Full-corpus on Linux/macOS

```bash
export TRANSFER_ARTICLE_LIMIT=0
```

Full-corpus classification requires more LLM calls and may reach Groq's
free-tier token limits.

## Testing without Swagger

With the server running, send HTTP requests from a second terminal. These
examples publish an article, then check the same information for redundancy.
Live endpoint testing uses the server's `GROQ_API_KEY` and consumes Groq quota
whenever inference is needed.

### Windows PowerShell

```powershell
$base = 'http://127.0.0.1:8000'
$text = 'Ajax have submitted a 16 million euro bid to Parma for midfielder Marco Bellini.'
$publish = @{ id = 'evaluation-001'; text = $text } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$base/publish" -ContentType 'application/json' -Body $publish

$dedup = @{ text = $text } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri "$base/dedup" -ContentType 'application/json' -Body $dedup
$result | ConvertTo-Json
```

### Linux and macOS

```bash
curl -sS http://127.0.0.1:8000/publish \
  -H 'Content-Type: application/json' \
  -d '{"id":"evaluation-001","text":"Ajax have submitted a 16 million euro bid to Parma for midfielder Marco Bellini."}'

curl -sS http://127.0.0.1:8000/dedup \
  -H 'Content-Type: application/json' \
  -d '{"text":"Ajax have submitted a 16 million euro bid to Parma for midfielder Marco Bellini."}'
```

Reviewers can automate these calls using their preferred HTTP client, compare
the returned JSON with expected decisions and record failures. Sequential
requests share corpus state: restart the server to restore `data/news.csv`, or
use `PUT /corpus` to establish a controlled starting corpus. The endpoint
contracts above describe the remaining requests.

## Automated tests

Install the development dependencies and run the test suite:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -p no:cacheprovider tests -q
```

The tests use mocked inference and do not require a Groq API key or live
LLM requests.

They cover endpoint contracts, article histories, embedding reuse, cache
behavior, demo scope, corpus replacement, concurrency and failure atomicity.

These tests verify the correctness of the application logic and state
management, rather than the semantic accuracy of live model responses.

## Limitations

- **Retrieval:** MiniLM encodes only the first 128 tokens of each article.
  Relevant information appearing later in longer articles may be missed during
  retrieval. However, the LLM receives the complete texts of retrieved candidates.

- **Semantic reasoning:** Translation and LLM classification may introduce errors.
  The model is responsible for producing English; the advisory output-language
  check does not independently guarantee that the result is English.
  Structured output validation ensures valid response formats and evidence IDs,
  but does not guarantee factual correctness or complete protection against
  prompt injection.

- **Article-level decisions:** The pipeline assigns a single editorial decision
  to the entire article. Articles containing multiple stories may therefore
  retain redundant information when published. Future work could introduce
  story-level decomposition.

- **Transfer relevance:** The model may misclassify transfer-related news.
  The 20-article demo excludes older articles, and results represent article
  relevance rather than verified transfer facts.

- **State management:** Articles, version histories and caches are stored in memory
  and are lost when the server restarts.

- **Provider dependency:** Hosted inference depends on Groq's availability,
  context limits and token quotas.

- **Validation:** Full-corpus transfer classification and independent held-out evaluation
  remain to be verified. Installation on other operating systems is not verified.

## Submission files

Submit the source, requirements, data, diagrams and README. Do not include `.venv`,
`.model-cache`, `.env`, API keys or generated caches. These are ignored by Git;
exclude them explicitly if creating a ZIP manually. The recipient creates their
own environment and downloads the pinned model using the setup commands above.

## Repository structure

```text
news_editor/
  api.py                  Endpoint schemas and application lifecycle
  application.py          Model and engine construction
  normalization.py        Language routing, translation and cache
  text_normalization.py   Presentation cleanup
  retrieval.py            Embeddings and similarity search
  model_setup.py          Pinned model download and cache validation
  editorial.py            Classification, decisions and corpus histories
  groq_client.py          Groq requests, validation and retries
  transfers.py            Transfer relevance classification and cache
data/news.csv             Startup corpus
data/incoming_news.json   Supplied incoming articles; not loaded automatically
diagrams/                   Three endpoint diagrams
tests/                    Unit and API integration tests
```
