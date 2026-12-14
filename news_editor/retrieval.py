"""CPU embedding cache and exhaustive version-level retrieval."""
import hashlib
import time

import numpy as np
from sentence_transformers import SentenceTransformer

from .model_setup import MODEL, REVISION, ModelSetupError, cached_snapshot


class Embedder:
    def __init__(self):
        started = time.perf_counter()
        self.revision = REVISION
        snapshot = cached_snapshot()
        self.model = SentenceTransformer(str(snapshot), device="cpu", local_files_only=True)
        if self.model.max_seq_length != 128 or self.model.get_sentence_embedding_dimension() != 384:
            raise ModelSetupError('Embedding model configuration differs from the pinned 128-token, 384-dimensional model')
        self.load_seconds = time.perf_counter() - started
        self.cache = {}
        self.encoding_seconds = 0.0
        self.encoded_texts = 0

    def encode(self, texts):
        missing = list(dict.fromkeys(t for t in texts if t not in self.cache))
        if missing:
            started = time.perf_counter()
            vectors = self.model.encode(missing, normalize_embeddings=True,
                                        convert_to_numpy=True, show_progress_bar=False)
            self.encoding_seconds += time.perf_counter() - started
            self.encoded_texts += len(missing)
            self.cache.update(zip(missing, vectors))
        return np.stack([self.cache[t] for t in texts]) if texts else np.empty(
            (0, self.model.get_sentence_embedding_dimension()), dtype=np.float32)

    def token_profile(self, article):
        ids = self.model.tokenizer(article["text"], truncation=False)["input_ids"]
        limit = self.model.max_seq_length
        # Decode the actually retained prefix (excluding final separator budget).
        retained = self.model.tokenizer(article["text"], truncation=True, max_length=limit)
        return {"id": article["id"], "tokens": len(ids), "limit": limit,
                "truncated": len(ids) > limit,
                "retained_text": self.model.tokenizer.decode(retained["input_ids"], skip_special_tokens=True),
                "text_sha256": hashlib.sha256(article["text"].encode()).hexdigest()}


def retrieve(embedder, articles, text, threshold):
    """Return stable IDs in corpus order; any matching version brings full history."""
    versions = [(a["id"], v["text"]) for a in articles for v in a["versions"]]
    query = embedder.encode([text])[0]
    scores = embedder.encode([t for _, t in versions]) @ query
    best = {}
    for (article_id, _), score in zip(versions, scores):
        best[article_id] = max(best.get(article_id, -1.0), float(score))
    ids = {i for i, score in best.items() if score >= threshold}
    return [a for a in articles if a["id"] in ids], best
