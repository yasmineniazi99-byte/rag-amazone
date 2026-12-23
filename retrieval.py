import time

import numpy as np

import config
import models
import store
from query_utils import prepare_query


def retrieve(question, doc_id, k=3, pool=10):
    """Recherche hybride (dense + BM25), fusion RRF, puis reranking. Retourne les k meilleurs passages."""
    d = store.load_document(doc_id)
    meta, chunks, by_id, bm25, col = d["meta"], d["chunks"], d["by_id"], d["bm25"], d["col"]
    pool = min(pool, len(chunks))

    t0 = time.time()
    q_lang, q_orig, q_search = prepare_query(question, meta["lang"], meta.get("use_glossary", False))
    t_translate = time.time() - t0

    t0 = time.time()
    embedder = models.get_embedder()
    rankings = []
    for q in dict.fromkeys([q_search, q_orig]):
        emb = embedder.encode([f"query: {q}"], normalize_embeddings=True)
        rankings.append(col.query(query_embeddings=emb.tolist(), n_results=pool)["ids"][0])
    sc = bm25.get_scores(store.tokenize(q_search))
    rankings.append([chunks[i]["id"] for i in sorted(range(len(chunks)), key=lambda i: -sc[i])[:pool]])

    rrf = {}
    for ranking in rankings:
        for r, cid in enumerate(ranking):
            rrf[cid] = rrf.get(cid, 0) + 1 / (60 + r + 1)
    cands = sorted(rrf, key=rrf.get, reverse=True)[:pool]
    t_search = time.time() - t0

    t0 = time.time()
    reranker = models.get_reranker()
    rs = np.asarray(reranker.predict([(q_search, by_id[c]["context"] + "\n" + by_id[c]["text"]) for c in cands]),
                    dtype=float)
    if config.RERANK_SIGMOID:
        rs = 1.0 / (1.0 + np.exp(-rs))  # scores bruts -> entre 0 et 1
    ranked = sorted(zip(cands, rs), key=lambda x: -x[1])[:k]
    t_rerank = time.time() - t0

    passages = [{**by_id[cid], "score": float(s)} for cid, s in ranked]
    return {"lang": q_lang, "q_search": q_search, "passages": passages, "doc": meta,
            "timings": {"traduction": t_translate, "recherche": t_search, "reranking": t_rerank}}