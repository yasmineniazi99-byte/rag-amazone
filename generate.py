import re, sys, time
from config import MODES
from retrieval import retrieve
from llm import ask
from verify import verify

REFUS_SEUIL = 0.10   # provisoire : à calibrer avec  python evaluate.py --retrieval
NOT_FOUND = "INFORMATION_NON_TROUVEE"

# Mode rapide : moins de passages lus par le reranker et par le LLM (plus rapide sur CPU).
# Mode précis : plus de contexte, plus lent. (valeurs dans config.py)
MODE = "rapide"
_CACHE = {}

MAX_PASSAGE_CHARS = 900  # un passage plus long est tronqué dans le prompt (moins de texte = génération plus rapide)


def make_system(doc_name):
    return f"""You answer questions about a document titled "{doc_name}".
Rules:
1. Use ONLY the numbered passages provided. Never use outside knowledge.
2. After every sentence, cite the supporting passage(s) like [1] or [2][3].
3. If the passages do not contain the answer, reply exactly: {NOT_FOUND}
4. Answer in the same language as the user's question. Be concise (maximum 4 sentences).
5. Do not invent numbers, dates or section numbers.

Example of the required format:
PASSAGES: [1] The loan bears interest at 5% per year. [2] Payment is due on 1 March.
QUESTION: What is the interest rate and when is payment due?
ANSWER: The interest rate is 5% per year [1]. Payment is due on 1 March [2]."""


def _cut(text):
    if len(text) <= MAX_PASSAGE_CHARS:
        return text
    return text[:MAX_PASSAGE_CHARS].rsplit(" ", 1)[0] + " ..."


def build_prompt(question, passages):
    blocks = [f"[{i}] ({p['context']}, page {p['page_start']})\n{_cut(p['text'])}"
              for i, p in enumerate(passages, 1)]
    return ("PASSAGES:\n\n" + "\n\n".join(blocks) +
            f"\n\nQUESTION: {question}\n\nANSWER (end every sentence with its passage number like [1]):")


def generate_draft(question, doc_id, on_step=None, on_token=None, force_llm=False):
    """Étapes communes : recherche des passages puis rédaction par le LLM.
    force_llm=True appelle le LLM même si les passages sont jugés peu pertinents (utilisé par l'évaluation)."""
    step = on_step or (lambda m: None)
    t0 = time.time()
    step("Recherche des passages pertinents")
    r = retrieve(question, doc_id, **MODES[MODE])
    t_retr = time.time() - t0
    ps = r["passages"]
    best = ps[0]["score"]
    raw, t_llm = None, 0.0
    if force_llm or best >= REFUS_SEUIL:
        step("Rédaction de la réponse par le modèle local")
        t1 = time.time()
        raw = ask(build_prompt(question, ps), system=make_system(r["doc"]["name"]), on_token=on_token)
        t_llm = time.time() - t1
    return {"question": question, "doc": r["doc"]["name"], "lang": r["lang"], "q_search": r["q_search"],
            "passages": ps, "best_score": best, "timings": r["timings"], "raw": raw,
            "t_retr": t_retr, "t_llm": t_llm}


def finalize(d, verification=True, on_step=None):
    """Décision finale à partir d'un brouillon.
    verification=True  : RAG avec vérification (seuil de refus, citations, ancrage phrase par phrase).
    verification=False : RAG simple (réponse du modèle telle quelle, sauf s'il déclare ne pas savoir)."""
    step = on_step or (lambda m: None)
    ps, raw, best = d["passages"], d["raw"], d["best_score"]
    out = {k: d[k] for k in ("question", "doc", "lang", "q_search", "passages", "best_score", "timings")}
    out["cached"] = False
    t_llm, t_verify = d["t_llm"], 0.0

    if not verification:
        if raw is None or NOT_FOUND in raw:
            out.update(verdict="refusée", answer="Information non trouvée dans le document.",
                       reason="le LLM déclare que les passages ne contiennent pas la réponse")
        else:
            out.update(verdict="non vérifiée", answer=raw, reason="")
    elif best < REFUS_SEUIL:
        t_llm = 0.0  # en production, le modèle n'est pas appelé dans ce cas
        out.update(verdict="refusée", answer="Information non trouvée dans le document.",
                   reason=f"score de pertinence {best:.3f} < seuil {REFUS_SEUIL}")
    else:
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", raw)}
        invalid = sorted(n for n in cited if n < 1 or n > len(ps))
        if NOT_FOUND in raw:
            out.update(verdict="refusée", answer="Information non trouvée dans le document.",
                       reason="le LLM déclare que les passages ne contiennent pas la réponse")
        elif invalid:
            out.update(verdict="refusée", answer=raw, reason=f"citations invalides : {invalid}")
        else:
            step("Vérification de chaque phrase")
            t2 = time.time()
            if cited:
                v = verify(raw, ps)
                answer_text, auto = raw, False
            else:
                # petit modèle qui oublie les citations : le vérificateur cherche lui-même le passage de chaque phrase
                v = verify(raw, ps, auto_cite=True)
                answer_text = " ".join(s["text"] + "".join(f" [{i}]" for i in s["cited"]) for s in v["sentences"])
                auto = True
            t_verify = time.time() - t2
            reason = ""
            if v["verdict"] == "refusée":
                reason = "aucune phrase de la réponse n'est soutenue par les passages"
            out.update(verdict=v["verdict"], answer=answer_text, sentences=v["sentences"],
                       auto_cited=auto, reason=reason)
    out["t_retr"], out["t_llm"], out["t_verify"] = d["t_retr"], t_llm, t_verify
    out["seconds"] = d["t_retr"] + t_llm + t_verify
    return out


def answer(question, doc_id, on_step=None, on_token=None):
    """on_step(message) est appelé au début de chaque étape ; on_token(texte) reçoit le brouillon en direct."""
    t0 = time.time()
    key = (doc_id, question.strip().lower(), round(REFUS_SEUIL, 3), MODE)
    if key in _CACHE:  # même question déjà posée : réponse immédiate
        out = dict(_CACHE[key])
        out.update(cached=True, seconds=time.time() - t0)
        return out

    out = finalize(generate_draft(question, doc_id, on_step, on_token), verification=True, on_step=on_step)
    # on ne mémorise que les réponses fiables : un échec du modèle doit pouvoir être retenté
    if out["verdict"] != "refusée" or out.get("reason", "").startswith("score de pertinence"):
        _CACHE[key] = dict(out)
    return out


if __name__ == "__main__":
    # usage : python generate.py <doc_id> "question"
    doc_id, question = sys.argv[1], " ".join(sys.argv[2:])
    res = answer(question, doc_id, on_step=lambda m: print(f"... {m}"))
    print(f"\nDocument : {res['doc']} | Langue : {res['lang']} | Recherche : {res['q_search']}")
    print(f"Meilleur score : {res['best_score']:.3f}")
    print(f"\nVERDICT : {res['verdict']} {('- ' + res['reason']) if res['reason'] else ''}")
    print(f"\nRÉPONSE :\n{res['answer']}")
    for s in res.get("sentences", []):
        print(f"  [{s['status']} {s['support']:.2f}] {s['text']}")
    print("\nSOURCES :")
    for i, p in enumerate(res["passages"], 1):
        print(f"[{i}] p.{p['page_start']} | {p['context']} | score {p['score']:.3f}")
    tm = res["timings"]
    print(f"\n(total {res['seconds']:.1f} s | traduction {tm['traduction']:.1f} | recherche {tm['recherche']:.1f} "
          f"| reranking {tm['reranking']:.1f} | LLM {res['t_llm']:.1f} | vérification {res['t_verify']:.1f})")