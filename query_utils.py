import re
from functools import lru_cache

from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

# Glossaire propre au contrat Amazon (appliqué seulement si meta["use_glossary"] est vrai)
GLOSSARY = {
    r"\bbonds?\b": "notes",
    r"\bdebentures?\b": "notes",
    r"\bbondholders?\b": "holders",
    r"\bsecurity holders?\b": "holders",
    r"\bfiduciary\b": "trustee",
    r"\bbasic change\b": "fundamental change",
    r"\bdefault events?\b": "event of default",
    r"\bcontract\b": "indenture",
}

MT_MODELS = {"fr-en": "Helsinki-NLP/opus-mt-fr-en", "en-fr": "Helsinki-NLP/opus-mt-en-fr"}


@lru_cache(maxsize=2)
def _mt(direction):
    from transformers import MarianMTModel, MarianTokenizer
    name = MT_MODELS[direction]
    return MarianTokenizer.from_pretrained(name), MarianMTModel.from_pretrained(name)


def translate(q, direction):
    tok, mt = _mt(direction)
    batch = tok([q], return_tensors="pt", padding=True)
    out = mt.generate(**batch, max_new_tokens=128)
    return tok.decode(out[0], skip_special_tokens=True)


def detect_lang(q):
    """'en' si la question est détectée comme anglaise, sinon 'fr' (le système gère fr et en)."""
    try:
        return "en" if detect(q) == "en" else "fr"
    except Exception:
        return "en"


def prepare_query(q, doc_lang="en", use_glossary=False):
    """Retourne (langue de la question, question originale, question pour la recherche).

    La question est traduite dans la langue du document quand c'est possible (fr <-> en).
    """
    q_lang = detect_lang(q)
    target = doc_lang if doc_lang in ("en", "fr") else q_lang
    if q_lang == target:
        return q_lang, q, q
    q_search = translate(q, f"{q_lang}-{target}")
    if use_glossary and target == "en":
        for pat, rep in GLOSSARY.items():
            q_search = re.sub(pat, rep, q_search, flags=re.I)
    return q_lang, q, q_search