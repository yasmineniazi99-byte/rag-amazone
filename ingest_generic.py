"""Ingestion générique d'un PDF : nettoyage, détection de la structure, découpage en chunks.

Fonctionne sur n'importe quel PDF contenant du texte (pas d'OCR pour les scans).
"""
import re
import bisect
from collections import Counter

import pymupdf
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

MAX_CHARS = 1200        # taille maximale d'un chunk
OVERLAP_MAX = 250       # une phrase courte est répétée au début du chunk suivant
MIN_SECTION_BODY = 120  # une section plus courte est fusionnée avec la suivante
REPEAT_RATIO = 0.30     # ligne présente sur plus de 30 % des pages = en-tête / pied de page

RE_TOC_DOTS = re.compile(r"\.{3,}\s*\d{1,4}\s*$")
RE_PAGE_NUM = re.compile(r"^(page\s+)?\d{1,4}(\s*(/|of|sur)\s*\d{1,4})?$", re.I)
RE_MAJOR = re.compile(
    r"^(ARTICLE|Article|CHAPITRE|Chapitre|CHAPTER|Chapter|PARTIE|Partie|PART|Part|TITRE|Titre)"
    r"\s+([IVXLC]+|\d+)\b(\s*[.:\-–—]\s*|\s+|$)(.*)$"
)
RE_SECTION = re.compile(
    r"^(Section|SECTION|Sec\.|§)\s*(\d+(?:\.\d+)+)(\.\s*|\s+(?=[A-ZÀ-Ý])|$)(.*)$"
)
RE_NUMBERED = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})[.)]?\s+([A-ZÀ-Ý].{2,90})$")
SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-ZÀ-Ý0-9(\[“\"'])")


def _clean(t):
    t = t.replace("\u200e", "").replace("\u200f", "").replace("\u00ad", "")
    return re.sub(r"\s+", " ", t).strip()


def _page_lines(page):
    """Lignes d'une page avec taille de police et gras."""
    out = []
    for b in page.get_text("dict", sort=True)["blocks"]:
        if b.get("type") != 0:
            continue
        lines = b.get("lines", [])
        for ln in lines:
            spans = [s for s in ln["spans"] if s["text"].strip()]
            if not spans:
                continue
            text = _clean("".join(s["text"] for s in ln["spans"]))
            if not text:
                continue
            size = max(s["size"] for s in spans)
            bold = all(bool(s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
            out.append({"text": text, "size": round(size * 2) / 2,
                        "bold": bold, "single": len(lines) == 1})
    return out


def _body_size(pages_lines):
    c = Counter()
    for lines in pages_lines:
        for l in lines:
            c[l["size"]] += len(l["text"])
    return c.most_common(1)[0][0] if c else 10.0


def _major_ok(m):
    sep, rest = m.group(3), m.group(4).strip()
    if rest == "" or re.search(r"[.:\-–—]", sep):
        return True
    return rest[0].isupper()


def _classify(ln, body):
    """0 = texte normal, 1 = titre de niveau 1, 2 = titre de niveau 2."""
    t = ln["text"]
    if len(t) > 110 or len(t) < 3:
        return 0
    m = RE_MAJOR.match(t)
    if m and _major_ok(m):
        return 1
    if RE_SECTION.match(t):
        return 2
    big = ln["size"] >= body * 1.15
    emphasis = big or (ln["bold"] and ln["single"] and len(t) <= 80)
    if (emphasis and not t.endswith((",", ";")) and not RE_PAGE_NUM.match(t)
            and sum(c.isalpha() for c in t) >= 3):
        mnum = RE_NUMBERED.match(t)
        if mnum:
            return 1 if "." not in mnum.group(1) else 2
        return 1 if big else 2
    if (t.isupper() and 4 <= len(t) <= 80 and len(t.split()) <= 10
            and not t.endswith(".") and sum(c.isalpha() for c in t) >= 4):
        return 1
    return 0


def _is_toc(lines):
    dots = sum(1 for l in lines if RE_TOC_DOTS.search(l["text"]))
    heads = sum(1 for l in lines
                if (RE_MAJOR.match(l["text"]) and _major_ok(RE_MAJOR.match(l["text"])))
                or RE_SECTION.match(l["text"]))
    return dots >= 5 or heads > 12


def _hard_split(s, start):
    """Découpe une phrase trop longue en morceaux de MAX_CHARS au plus (aux espaces)."""
    pieces = []
    while len(s) > MAX_CHARS:
        cut = s.rfind(" ", 0, MAX_CHARS)
        if cut < MAX_CHARS * 0.5:
            cut = MAX_CHARS
        pieces.append((start, s[:cut].strip()))
        start += cut
        s = s[cut:].lstrip()
    if s:
        pieces.append((start, s))
    return pieces


def _section_chunks(lines):
    """lines = [(page, texte)] -> liste de (texte, page_debut, page_fin)."""
    offs, pages, parts, pos = [], [], [], 0
    for page, t in lines:
        offs.append(pos)
        pages.append(page)
        parts.append(t)
        pos += len(t) + 1
    text = " ".join(parts)

    def page_at(p):
        return pages[max(0, bisect.bisect_right(offs, p) - 1)]

    bounds = [0] + [m.end() for m in SENT_SPLIT.finditer(text)] + [len(text)]
    units = []
    for i in range(len(bounds) - 1):
        s = text[bounds[i]:bounds[i + 1]].strip()
        if s:
            units.extend(_hard_split(s, bounds[i]) if len(s) > MAX_CHARS else [(bounds[i], s)])

    chunks, cur, cur_len = [], [], 0
    for off, s in units:
        if cur and cur_len + len(s) + 1 > MAX_CHARS:
            chunks.append(cur)
            last = cur[-1]
            cur = [last] if len(last[1]) <= OVERLAP_MAX else []
            cur_len = sum(len(x[1]) + 1 for x in cur)
        cur.append((off, s))
        cur_len += len(s) + 1
    if cur:
        chunks.append(cur)

    out = []
    for c in chunks:
        txt = " ".join(s for _, s in c)
        out.append((txt, page_at(c[0][0]), page_at(c[-1][0] + len(c[-1][1]) - 1)))
    return out


def detect_doc_language(chunks):
    step = max(1, len(chunks) // 15)
    sample = " ".join(c["text"] for c in chunks[::step])[:4000]
    try:
        return detect(sample)
    except Exception:
        return "en"


def ingest_pdf(path, doc_name):
    """Retourne (chunks, info). chunks : liste de dicts au même format que chunks.jsonl."""
    doc = pymupdf.open(path)
    if doc.needs_pass:
        raise ValueError("Le PDF est protégé par un mot de passe.")
    n_pages = len(doc)
    pages_lines = [_page_lines(p) for p in doc]

    # 1) En-têtes / pieds de page répétés et numéros de page
    repeated = set()
    if n_pages >= 4:
        cnt = Counter()
        for lines in pages_lines:
            for k in {re.sub(r"\d+", "#", l["text"].lower()) for l in lines if len(l["text"]) <= 100}:
                cnt[k] += 1
        repeated = {k for k, v in cnt.items() if v >= max(3, REPEAT_RATIO * n_pages)}
    cleaned = []
    for lines in pages_lines:
        cleaned.append([l for l in lines
                        if not RE_PAGE_NUM.match(l["text"])
                        and re.sub(r"\d+", "#", l["text"].lower()) not in repeated])

    body = _body_size(cleaned)

    # 2) Pages de table des matières
    skipped, kept = [], []
    for i, lines in enumerate(cleaned):
        if _is_toc(lines):
            skipped.append(i + 1)
        else:
            kept.append((i + 1, lines))

    # 3) Sections
    sections = []
    cur = {"article": "", "section": "Début du document", "lines": [], "body": 0}
    article, section = "", "Début du document"
    for pno, lines in kept:
        for ln in lines:
            level = _classify(ln, body)
            if level:
                label = ln["text"][:80]
                if level == 1:
                    article, section = label, label
                else:
                    section = label
                if cur["body"] >= MIN_SECTION_BODY:
                    sections.append(cur)
                    cur = {"article": article, "section": section, "lines": [], "body": 0}
                else:
                    cur["article"], cur["section"] = article, section
                cur["lines"].append((pno, ln["text"]))
            else:
                cur["lines"].append((pno, ln["text"]))
                cur["body"] += len(ln["text"])
    if cur["lines"]:
        sections.append(cur)

    # 4) Chunks
    chunks = []
    for sec in sections:
        for text, p0, p1 in _section_chunks(sec["lines"]):
            if sum(c.isalnum() for c in text) < 20:
                continue
            ctx = " | ".join(x for x in (doc_name, sec["article"],
                                         sec["section"] if sec["section"] != sec["article"] else "") if x)
            chunks.append({
                "id": f"c{len(chunks):04d}",
                "document": doc_name,
                "zone": "body",
                "article": sec["article"],
                "section": sec["section"],
                "page_start": p0,
                "page_end": p1,
                "context": ctx,
                "text": text,
            })
    info = {"pages": n_pages, "skipped_pages": skipped,
            "lang": detect_doc_language(chunks) if chunks else "en"}
    return chunks, info