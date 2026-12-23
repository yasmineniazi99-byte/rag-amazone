import json
import chromadb
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-base"
chunks = [json.loads(l) for l in open("chunks.jsonl", encoding="utf-8")]

# E5 demande le préfixe "passage: " côté documents
texts = [f"passage: {c['context']}\n{c['text']}" for c in chunks]

model = SentenceTransformer(MODEL)
emb = model.encode(texts, batch_size=16, show_progress_bar=True, normalize_embeddings=True)

client = chromadb.PersistentClient(path="chroma_db")
try:
    client.delete_collection("amazon")
except Exception:
    pass
col = client.create_collection("amazon", metadata={"hnsw:space": "cosine"})

col.add(
    ids=[c["id"] for c in chunks],
    embeddings=emb.tolist(),
    documents=[c["text"] for c in chunks],
    metadatas=[{
        "document": c["document"], "zone": c["zone"], "article": c["article"],
        "section": c["section"], "page_start": c["page_start"], "page_end": c["page_end"],
    } for c in chunks],
)
print(f"{col.count()} chunks indexés avec {MODEL}")