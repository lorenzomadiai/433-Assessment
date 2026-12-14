# Assignment

---

## Instructions

You're provided with two data files in the `data` folder:

- `news.csv`: news articles that have already been published (`id`, `text`)
- `incoming_news.json`: newly received articles that need to be handled, in the order they arrive

Your goal is to build a small **FastAPI** service that works through the tasks below. We will evaluate your solution by calling its endpoints, also with data you haven't seen, so aim for a solution that is **generalizable** and not tailored to this dataset.

The exercises are chosen to reflect real-world problems, and we're mainly interested in how you think and approach them. You're free to use any models, libraries or AI coding tools you like.

Have fun with it, we're excited to see your ideas!

---

## Tasks

1. **Deduplication.** Create an endpoint that, given an article, tells whether it contains essentially the same information as an already published article, and which one(s).

   `POST /dedup` `{"text": "..."}` → `{"is_duplicate": bool, "matched_ids": [...]}`

2. **Publishing.** Create an endpoint that receives the incoming articles one by one and decides, as an editor would, whether to `publish` it as a new article, use it to `update` a published article, or `skip` it. What you publish or update becomes part of the published articles.

   `POST /publish` `{"id": "...", "text": "..."}` → `{"decision": "publish" | "update" | "skip", "matched_ids": [...]}`

3. **Your feature.** Design and implement a small feature that you believe would bring value to a football-focused app, using this dataset, and expose it as an endpoint. Focus on **usefulness over complexity**.

Also provide `PUT /corpus` `{"articles": [{"id": "...", "text": "..."}]}`, which replaces the published articles, so your service can run on other data.

---

## Models

Use any model or provider you like, hosted or local. Read any keys and model settings from environment variables, and list them in your README.

---

## Deliverables

Please submit a single ZIP file containing:

- All source code and any resources needed to run your solution.
- A clear `README` explaining how to run it, your approach and your assumptions.
- A `requirements.txt` (or equivalent) listing all dependencies.
