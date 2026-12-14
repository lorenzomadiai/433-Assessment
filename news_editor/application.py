"""Construct the local corpus engine; no server or assessment data loading."""
import os

from .editorial import OperationalError
from .groq_client import GroqReasoner
from .retrieval import Embedder, MODEL
from .normalization import EnglishEngine, EnglishNormalizer, GroqTranslator, LocalLanguageDetector


def create_engine():
    if os.getenv('EMBEDDING_MODEL', MODEL) != MODEL:
        raise OperationalError('The embedding model is frozen for this experiment')
    threshold = float(os.getenv('SIMILARITY_THRESHOLD', '.45'))
    if threshold != .45:
        raise OperationalError('The retrieval threshold is frozen at 0.45')
    reasoner = GroqReasoner()
    detector = LocalLanguageDetector()
    normalizer = EnglishNormalizer(detector, GroqTranslator(reasoner, detector))
    return EnglishEngine(Embedder(), reasoner, threshold, normalizer)
