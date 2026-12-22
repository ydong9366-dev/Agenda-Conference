import os
from functools import lru_cache

from sentence_transformers import SentenceTransformer


@lru_cache(maxsize=1)
def _get_embedding_model():
    return SentenceTransformer(os.getenv("AGENDA_EMBEDDING_MODEL", "models/all-MiniLM-L6-v2"))


@lru_cache(maxsize=4096)
def get_sentence_embedding(sentence):
    return _get_embedding_model().encode(str(sentence))
