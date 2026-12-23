"""Profil de fonctionnement. Changez PROFIL, enregistrez, puis relancez Streamlit.

standard : plus précis, demande environ 8 Go de mémoire LIBRE (PC avec 16 Go ou plus).
leger    : conçu pour un PC avec 8 Go de RAM au total (modèles plus petits, environ 3 Go économisés).
"""
PROFIL = "leger"

PROFILS = {
    # sigmoid : le reranker renvoie des scores bruts (logits) qu'il faut ramener entre 0 et 1
    "standard": {"reranker": "BAAI/bge-reranker-v2-m3", "llm": "qwen2.5:3b", "sigmoid": False},
    "leger": {"reranker": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "llm": "qwen2.5:1.5b", "sigmoid": True},
}

RERANK_MODEL = PROFILS[PROFIL]["reranker"]
LLM_MODEL = PROFILS[PROFIL]["llm"]
RERANK_SIGMOID = PROFILS[PROFIL]["sigmoid"]

# Modes de recherche : k = passages donnés au modèle, pool = candidats relus par le reranker
MODES = {"rapide": {"k": 3, "pool": 10}, "précis": {"k": 4, "pool": 20}}