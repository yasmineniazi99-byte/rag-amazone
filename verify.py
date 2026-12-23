import re
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

NLI_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
ENTAIL_SEUIL = 0.50   # provisoire : à calibrer sur le jeu de test

_tok = AutoTokenizer.from_pretrained(NLI_MODEL)
_nli = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).eval()
_ENT = [i for i, l in _nli.config.id2label.items() if l.lower().startswith("entail")][0]


def entailment(premise: str, hypothesis: str) -> float:
    enc = _tok(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = _nli(**enc).logits
    return float(torch.softmax(logits, dim=-1)[0][_ENT])


def split_sentences(answer: str):
    # place les citations avant le point final : "Date. [1] [2]" -> "Date [1] [2]."
    text = re.sub(r"([.!?])\s*((?:\[\d+\]\s*)+)",
                  lambda m: " " + m.group(2).strip() + m.group(1) + " ", answer)
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def verify(answer: str, passages: list, auto_cite: bool = False):
    n = len(passages)
    sentences = []
    for s in split_sentences(answer):
        cited = sorted({int(x) for x in re.findall(r"\[(\d+)\]", s)} & set(range(1, n + 1)))
        hyp = re.sub(r"\s*\[\d+\]", "", s).strip()
        scores = {}
        auto = False

        def score(i):
            # calcul à la demande : chaque couple (phrase, passage) n'est évalué qu'une fois
            if i not in scores:
                scores[i] = entailment(passages[i - 1]["text"], hyp)
            return scores[i]

        if not cited:
            for i in range(1, n + 1):
                score(i)
            best_i = max(scores, key=scores.get)
            if auto_cite and scores[best_i] >= ENTAIL_SEUIL:
                # le modèle n'a pas cité : le vérificateur retrouve lui-même le passage qui soutient la phrase
                status, support, cited, auto = "soutenue", scores[best_i], [best_i], True
            else:
                status, support = "non citée", scores[best_i]
        else:
            for i in cited:               # on s'arrête dès qu'un passage cité soutient la phrase
                if score(i) >= ENTAIL_SEUIL:
                    break
            cited_best_i = max((i for i in cited if i in scores), key=scores.get)
            cited_best = scores[cited_best_i]
            if cited_best >= ENTAIL_SEUIL:
                status, support, best_i = "soutenue", cited_best, cited_best_i
            else:
                for i in range(1, n + 1):  # sinon, on cherche un autre passage qui la soutient
                    score(i)
                best_i = max(scores, key=scores.get)
                if scores[best_i] >= ENTAIL_SEUIL:
                    status, support = "mal attribuée", scores[best_i]
                else:
                    status, support = "non soutenue", cited_best
        sentences.append({"text": hyp, "cited": cited, "status": status,
                          "support": support, "best_passage": best_i, "auto": auto})

    n_ok = sum(1 for s in sentences if s["status"] == "soutenue")
    if sentences and n_ok == len(sentences):
        verdict = "validée"
    elif n_ok == 0 and all(s["status"] in ("non soutenue", "non citée") for s in sentences):
        verdict = "refusée"
    else:
        verdict = "partiellement validée"
    return {"verdict": verdict, "sentences": sentences}