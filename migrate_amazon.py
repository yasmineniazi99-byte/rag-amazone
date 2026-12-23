"""À lancer UNE SEULE FOIS : enregistre le document Amazon déjà indexé dans le nouveau système,
sans recalculer les embeddings (la collection Chroma 'amazon' existante est réutilisée)."""
import json, os, shutil, time
import chromadb

SRC_CHUNKS, SRC_PDF = "chunks.jsonl", "amazone_10k.pdf"
folder = os.path.join("docs", "amazon")
os.makedirs(folder, exist_ok=True)

shutil.copy(SRC_CHUNKS, os.path.join(folder, "chunks.jsonl"))
if os.path.exists(SRC_PDF):
    shutil.copy(SRC_PDF, os.path.join(folder, "source.pdf"))

n = sum(1 for l in open(SRC_CHUNKS, encoding="utf-8") if l.strip())
col = chromadb.PersistentClient(path="chroma_db").get_collection("amazon")
assert col.count() == n, f"Index ({col.count()}) et chunks ({n}) différents : relancez index.py"

meta = {"id": "amazon", "name": "Amazon 8-K 2026-12-04", "filename": SRC_PDF, "lang": "en",
        "pages": 123, "skipped_pages": [8, 9, 10, 11], "n_chunks": n, "collection": "amazon",
        "use_glossary": True, "added": time.strftime("%Y-%m-%d %H:%M")}
json.dump(meta, open(os.path.join(folder, "meta.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"Document 'amazon' enregistré ({n} passages).")