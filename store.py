"""Gestion des documents : ajout (ingestion + indexation), liste, chargement, suppression.

Chaque document a un dossier docs/<id>/ (source.pdf, chunks.jsonl, meta.json)
et sa propre collection dans la base vectorielle Chroma (chroma_db/).
"""
import json
import os
import re
import shutil
import time
import uuid
from functools import lru_cache

import chromadb
from rank_bm25 import BM25Okapi

import models
from ingest_generic import ingest_pdf

DOCS_DIR = "docs"
CHROMA_PATH = "chroma_db"
_CACHE = {}


def tokenize(s):
    return re.findall(r"\w+(?:[.,]\w+)*%?", s.lower())


@lru_cache(maxsize=1)
def client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def list_documents():
    out = []
    if not os.path.isdir(DOCS_DIR):
        return out
    for d in os.listdir(DOCS_DIR):
        p = os.path.join(DOCS_DIR, d, "meta.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                out.append(json.load(f))
    out.sort(key=lambda m: m["name"].lower())
    return out


def add_document(pdf_bytes, filename, progress=None):
    """Ingère et indexe un PDF. progress(fraction, message) est facultatif."""
    def prog(f, m):
        if progress:
            progress(f, m)

    base = os.path.splitext(os.path.basename(filename))[0]
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower()).strip("-")[:30] or "doc"
    doc_id = f"{slug}-{uuid.uuid4().hex[:6]}"
    coll_name = f"doc_{doc_id}"
    folder = os.path.join(DOCS_DIR, doc_id)
    os.makedirs(folder, exist_ok=True)
    try:
        pdf_path = os.path.join(folder, "source.pdf")
        with open(pdf_path, "wb") as f:
            f.write(pdf_bytes)

        prog(0.02, "Lecture et découpage du PDF...")
        chunks, info = ingest_pdf(pdf_path, base)
        if not chunks:
            raise ValueError("Aucun texte extractible. Le PDF est probablement un scan "
                             "(l'OCR n'est pas géré dans ce projet).")

        embedder = models.get_embedder()
        texts = [f"passage: {c['context']}\n{c['text']}" for c in chunks]
        n = len(texts)
        vecs = []
        for i in range(0, n, 16):
            batch = texts[i:i + 16]
            vecs.extend(embedder.encode(batch, batch_size=16, normalize_embeddings=True).tolist())
            done = min(i + 16, n)
            prog(0.05 + 0.90 * done / n, f"Calcul des embeddings : {done}/{n} passages")

        prog(0.96, "Écriture de l'index...")
        col = client().get_or_create_collection(coll_name, metadata={"hnsw:space": "cosine"})
        for i in range(0, n, 500):
            sl = slice(i, i + 500)
            col.add(
                ids=[c["id"] for c in chunks[sl]],
                embeddings=vecs[sl],
                documents=[c["text"] for c in chunks[sl]],
                metadatas=[{"document": c["document"], "zone": c["zone"], "article": c["article"],
                            "section": c["section"], "page_start": c["page_start"],
                            "page_end": c["page_end"]} for c in chunks[sl]],
            )

        with open(os.path.join(folder, "chunks.jsonl"), "w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        meta = {"id": doc_id, "name": base, "filename": filename, "lang": info["lang"],
                "pages": info["pages"], "skipped_pages": info["skipped_pages"],
                "n_chunks": n, "collection": coll_name, "use_glossary": False,
                "added": time.strftime("%Y-%m-%d %H:%M")}
        with open(os.path.join(folder, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        prog(1.0, "Terminé")
        return meta
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        try:
            client().delete_collection(coll_name)
        except Exception:
            pass
        raise


def load_document(doc_id):
    """Charge (et met en cache) chunks, index BM25 et collection Chroma d'un document."""
    if doc_id in _CACHE:
        return _CACHE[doc_id]
    folder = os.path.join(DOCS_DIR, doc_id)
    with open(os.path.join(folder, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    with open(os.path.join(folder, "chunks.jsonl"), encoding="utf-8") as f:
        chunks = [json.loads(l) for l in f if l.strip()]
    d = {
        "meta": meta,
        "chunks": chunks,
        "by_id": {c["id"]: c for c in chunks},
        "bm25": BM25Okapi([tokenize(c["context"] + " " + c["text"]) for c in chunks]),
        "col": client().get_collection(meta["collection"]),
    }
    _CACHE[doc_id] = d
    return d


def delete_document(doc_id):
    d = load_document(doc_id)
    try:
        client().delete_collection(d["meta"]["collection"])
    except Exception:
        pass
    shutil.rmtree(os.path.join(DOCS_DIR, doc_id), ignore_errors=True)
    _CACHE.pop(doc_id, None)