import sys, re, json
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

chunks = [json.loads(l) for l in open("chunks.jsonl", encoding="utf-8")]
tok = lambda s: re.findall(r"[a-z0-9\.%]+", s.lower())
bm25 = BM25Okapi([tok(c["context"] + " " + c["text"]) for c in chunks])

model = SentenceTransformer("intfloat/multilingual-e5-base")
col = chromadb.PersistentClient(path="chroma_db").get_collection("amazon")

q = " ".join(sys.argv[1:])
K = 10

# Dense
emb = model.encode([f"query: {q}"], normalize_embeddings=True)
res = col.query(query_embeddings=emb.tolist(), n_results=K)
dense = res["ids"][0]

# BM25
scores = bm25.get_scores(tok(q))
bm = [chunks[i]["id"] for i in sorted(range(len(chunks)), key=lambda i: -scores[i])[:K]]

# Fusion RRF
rrf = {}
for ranking in (dense, bm):
    for r, cid in enumerate(ranking):
        rrf[cid] = rrf.get(cid, 0) + 1 / (60 + r + 1)
fused = sorted(rrf, key=rrf.get, reverse=True)[:5]

by_id = {c["id"]: c for c in chunks}
def show(title, ids):
    print(f"\n=== {title} ===")
    for i, cid in enumerate(ids, 1):
        c = by_id[cid]
        print(f"#{i} p.{c['page_start']} | {c['article']} | {c['section']} | {c['text'][:110]}")

show("DENSE", dense[:5]); show("BM25", bm[:5]); show("FUSION", fused)