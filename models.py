"""Modèles lourds, chargés une seule fois (embeddings et reranker)."""
from functools import lru_cache

EMBED_MODEL = "intfloat/multilingual-e5-base"
from config import RERANK_MODEL


@lru_cache(maxsize=1)
def get_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def get_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, max_length=384)