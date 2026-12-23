import sys
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("intfloat/multilingual-e5-base")
col = chromadb.PersistentClient(path="chroma_db").get_collection("amazon")

q = " ".join(sys.argv[1:])
emb = model.encode([f"query: {q}"], normalize_embeddings=True)
res = col.query(query_embeddings=emb.tolist(), n_results=5)

for i in range(5):
    m = res["metadatas"][0][i]
    print(f"\n#{i+1} dist={res['distances'][0][i]:.3f} | p.{m['page_start']} | {m['article']} | {m['section']}")
    print(res["documents"][0][i][:200])