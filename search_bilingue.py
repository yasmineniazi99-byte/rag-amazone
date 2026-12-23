import sys, re, json
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder
from query_utils import prepare_query

chunks = [json.loads(l) for l in open("chunks.jsonl", encoding="utf-8")]
by_id = {c["id"]: c for c in chunks}
tok = lambda s: re.findall(r"[a-z0-9\.%]+", s.lower())
bm25 = BM25Okapi([tok(c["context"] + " " + c["text"]) for c in chunks])

embedder = SentenceTransformer("intfloat/multilingual-e5-base")
reranker = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=512)
col = chromadb.PersistentClient(path="chroma_db").get_collection("amazon")

K = 20
lang, q_orig, q_en = prepare_query(" ".join(sys.argv[1:]))
print(f"Langue détectée : {lang}")
print(f"Requête de recherche (EN) : {q_en}")

rankings = []
for q in dict.fromkeys([q_en, q_orig]):  # dense sur les deux, sans doublon
    emb = embedder.encode([f"query: {q}"], normalize_embeddings=True)
    rankings.append(col.query(query_embeddings=emb.tolist(), n_results=K)["ids"][0])

scores = bm25.get_scores(tok(q_en))
rankings.append([chunks[i]["id"] for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:K]])

rrf = {}
for ranking in rankings:
    for r, cid in enumerate(ranking):
        rrf[cid] = rrf.get(cid, 0) + 1 / (60 + r + 1)
cands = sorted(rrf, key=rrf.get, reverse=True)[:K]

pairs = [(q_en, by_id[cid]["context"] + "\n" + by_id[cid]["text"]) for cid in cands]
rs = reranker.predict(pairs)
ranked = sorted(zip(cands, rs), key=lambda x: -x[1])[:5]

print("\n=== APRES RERANKING ===")
for i, (cid, s) in enumerate(ranked, 1):
    c = by_id[cid]
    print(f"#{i} score={s:.3f} | p.{c['page_start']} | {c['article']} | {c['section']} | {c['text'][:100]}")