import html
import json
import re
import time

import requests
import streamlit as st

import config

st.set_page_config(page_title="Assistant documentaire", page_icon="📄", layout="wide")

AUDIT_LOG = "audit_log.jsonl"

CSS = """<style>
.block-container{padding-top:1.6rem;max-width:1180px}
[data-testid="stSidebar"]{border-right:1px solid #E3E8EF}
[data-testid="stSidebar"] .stButton>button{width:100%}
.hero{background:linear-gradient(120deg,#16406A 0%,#2E6DA4 100%);color:#fff;border-radius:14px;padding:22px 28px;margin-bottom:16px}
.hero-title{font-size:1.7rem;font-weight:700;letter-spacing:-.01em}
.hero-sub{opacity:.9;margin-top:4px;font-size:.98rem}
.chip{display:inline-block;padding:3px 11px;border-radius:999px;background:#E8EFF7;color:#1F4E79;font-size:.82rem;margin:0 6px 6px 0;font-weight:500}
.card{background:#fff;border:1px solid #E3E8EF;border-radius:12px;padding:16px 18px;margin-bottom:12px}
.answer{font-size:1.05rem;line-height:1.7;color:#1B2430}
.cite{display:inline-block;min-width:1.4em;text-align:center;background:#E8EFF7;color:#1F4E79;border-radius:5px;font-size:.74em;font-weight:700;padding:0 4px;margin:0 1px;vertical-align:super;line-height:1.3}
.verdict{display:flex;align-items:center;gap:14px;border-radius:12px;padding:14px 18px;margin:6px 0 14px 0;border:1px solid}
.v-icon{width:38px;height:38px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:1.2rem;color:#fff;flex:none}
.v-title{font-weight:700;font-size:1.05rem}
.v-sub{font-size:.9rem;opacity:.85}
.v-ok{background:#E6F4EC;border-color:#BFE3CE;color:#14573A}.v-ok .v-icon{background:#1E8E5A}
.v-warn{background:#FFF4DB;border-color:#F2DDA4;color:#7A5200}.v-warn .v-icon{background:#C98A0B}
.v-bad{background:#FDECEA;border-color:#F3C4BE;color:#8A241A}.v-bad .v-icon{background:#C0392B}
.kpis{display:flex;gap:12px;margin:4px 0 14px 0;flex-wrap:wrap}
.kpi{flex:1;min-width:150px;background:#fff;border:1px solid #E3E8EF;border-radius:12px;padding:12px 16px}
.kpi-label{font-size:.78rem;color:#667585;text-transform:uppercase;letter-spacing:.04em}
.kpi-value{font-size:1.45rem;font-weight:700;color:#16406A}
.bar{height:7px;border-radius:99px;background:#E3E8EF;overflow:hidden;margin-top:6px}
.bar-fill{height:100%;border-radius:99px;background:#2E6DA4}
.srow{display:flex;gap:12px;align-items:flex-start;padding:10px 0;border-bottom:1px solid #EEF1F5}
.srow:last-child{border-bottom:none}
.badge{flex:none;font-size:.76rem;font-weight:700;border-radius:6px;padding:2px 9px;white-space:nowrap}
.b-ok{background:#E6F4EC;color:#14573A}.b-warn{background:#FFF4DB;color:#7A5200}.b-bad{background:#FDECEA;color:#8A241A}
.stext{flex:1;line-height:1.55}
.sscore{flex:none;font-size:.82rem;color:#667585;min-width:46px;text-align:right}
.src-head{display:flex;justify-content:space-between;gap:10px;font-size:.84rem;color:#51606f;margin-bottom:8px}
.rank{background:#1F4E79;color:#fff;border-radius:6px;padding:1px 8px;font-weight:700;margin-right:8px}
.src-cited{border-left:4px solid #1E8E5A}
.src-text{font-size:.93rem;line-height:1.6;color:#2A3441}
.src-tag{color:#14573A;font-weight:600}
mark{background:#FFE9A8;padding:0 2px;border-radius:3px}
.foot{color:#7A8794;font-size:.8rem;margin-top:26px;text-align:center}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource(show_spinner="Chargement des modèles (1 à 2 minutes la première fois)...")
def load():
    import models
    models.get_embedder()
    models.get_reranker()
    import store
    import generate  # charge aussi le modèle NLI (verify.py)
    try:
        import llm
        llm.warmup()  # charge le LLM en mémoire à l'avance
    except Exception:
        pass  # Ollama éteint : l'erreur sera signalée à la première question
    try:
        import query_utils
        query_utils.translate("Bonjour", "fr-en")  # charge le traducteur à l'avance (évite ~20 s à la 1re question en français)
    except Exception:
        pass
    return generate, store


generate, store = load()
esc = html.escape


# ---------- utilitaires ----------
def log_event(kind, res, extra=None):
    """Journal d'audit (F12) : une ligne JSON par question ou signalement."""
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "kind": kind,
        "doc_id": res.get("doc_id"), "doc": res.get("doc"), "question": res.get("asked"),
        "verdict": res.get("verdict"), "reason": res.get("reason"), "answer": res.get("answer"),
        "best_score": round(res.get("best_score", 0), 4), "seconds": round(res.get("seconds", 0), 1),
        "sentences": [{"text": s["text"], "status": s["status"], "support": round(s["support"], 3)}
                      for s in res.get("sentences", [])],
        "sources": [{"id": p["id"], "page": p["page_start"], "section": p["section"],
                     "score": round(p["score"], 4)} for p in res.get("passages", [])],
    }
    if extra:
        rec.update(extra)
    with open(AUDIT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def read_log(n=50):
    try:
        with open(AUDIT_LOG, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
    except FileNotFoundError:
        return []
    return rows[-n:][::-1]


def tokens(s):
    return set(re.findall(r"\w{3,}", s.lower()))


def highlight(text, claims):
    """Surligne les phrases du passage qui correspondent le mieux aux affirmations de la réponse."""
    sents = [s for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]
    marked = set()
    for claim in claims:
        ct = tokens(claim)
        if not ct or not sents:
            continue
        scores = [len(ct & tokens(s)) / len(ct) for s in sents]
        j = max(range(len(sents)), key=scores.__getitem__)
        if scores[j] >= 0.30:
            marked.add(j)
    return " ".join(f"<mark>{esc(s)}</mark>" if i in marked else esc(s) for i, s in enumerate(sents))


def cite_badges(text):
    return re.sub(r"\[(\d+)\]", r'<span class="cite">\1</span>', esc(text))


def kpi(label, value, bar=None):
    b = f'<div class="bar"><div class="bar-fill" style="width:{bar:.0f}%"></div></div>' if bar is not None else ""
    return f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>{b}</div>'


# ---------- sélection du document ----------
if "_select_doc" in st.session_state:
    st.session_state["doc_id"] = st.session_state.pop("_select_doc")

docs = store.list_documents()
names = {d["id"]: d["name"] for d in docs}
doc_id = None

with st.sidebar:
    st.markdown("### 📄 Documents")
    if docs:
        ids = [d["id"] for d in docs]
        if st.session_state.get("doc_id") not in ids:
            st.session_state["doc_id"] = ids[0]
        doc_id = st.selectbox("Document interrogé", ids, key="doc_id", format_func=lambda i: names[i])

    with st.expander("➕ Ajouter un PDF", expanded=not docs):
        up = st.file_uploader("PDF", type="pdf", label_visibility="collapsed")
        st.caption("Indexation sur CPU : environ 1 minute pour 60 passages "
                   "(6 minutes pour 120 pages). PDF avec texte uniquement, pas de scans.")
        if up is not None and st.button("Indexer ce PDF", type="primary"):
            bar = st.progress(0.0, text="Démarrage...")
            try:
                meta = store.add_document(up.getvalue(), up.name,
                                          progress=lambda f, m: bar.progress(min(float(f), 1.0), text=m))
            except Exception as e:
                bar.empty()
                st.error(f"Échec de l'indexation : {e}")
            else:
                st.session_state["_select_doc"] = meta["id"]
                st.rerun()

    with st.expander("⚙️ Réglages"):
        generate.MODE = st.radio("Mode de recherche", list(generate.MODES), horizontal=True,
                                 help="Rapide : 3 passages lus par le modèle. Précis : 4 passages et une recherche "
                                      "plus large, mais plus lent sur CPU.")
        generate.REFUS_SEUIL = st.slider("Seuil de refus (score du reranker)", 0.0, 1.0, 0.10, 0.01,
                                         help="Sous ce score, le système refuse de répondre sans appeler le LLM.")
        if doc_id and doc_id != "amazon":
            if st.button("🗑️ Supprimer ce document"):
                store.delete_document(doc_id)
                st.session_state.pop("result", None)
                st.rerun()

    st.caption("Tout fonctionne en local : aucun document ni question ne quitte cet ordinateur.")

# ---------- en-tête ----------
st.markdown('<div class="hero"><div class="hero-title">Assistant documentaire</div>'
            '<div class="hero-sub">Des réponses citées, contrôlées phrase par phrase, '
            'avec les passages sources affichés.</div></div>', unsafe_allow_html=True)

if not docs:
    st.info("Aucun document indexé. Ouvrez « Ajouter un PDF » dans la barre latérale.")
    st.stop()

meta = next(d for d in docs if d["id"] == doc_id)
chips = (f'<span class="chip">📘 {esc(meta["name"])}</span>'
         f'<span class="chip">{meta["pages"]} pages</span>'
         f'<span class="chip">{meta["n_chunks"]} passages</span>'
         f'<span class="chip">langue : {esc(meta["lang"])}</span>')
st.markdown(chips, unsafe_allow_html=True)
if meta["lang"] not in ("en", "fr"):
    st.warning("La langue de ce document n'est ni le français ni l'anglais : "
               "les questions ne sont pas traduites et la qualité de la recherche peut baisser.")

# ---------- question ----------
run_now = False
if doc_id == "amazon":
    st.caption("Exemples")
    ex_cols = st.columns(4)
    for col, ex in zip(ex_cols, ["Quel est le taux d'intérêt des obligations ?",
                                 "What happens in case of a fundamental change?",
                                 "Qui est le trustee ?",
                                 "Combien d'employés Amazon a-t-elle ?"]):
        if col.button(ex, key=f"ex_{ex}"):
            st.session_state["q"] = ex
            run_now = True

with st.form("ask", border=False):
    c_in, c_btn = st.columns([5, 1], vertical_alignment="bottom")
    question = c_in.text_input("Votre question", key="q",
                               placeholder="Posez votre question en français ou en anglais")
    submitted = c_btn.form_submit_button("Poser la question", type="primary")

if (submitted or run_now) and question.strip():
    t_start = time.time()
    with st.status("Analyse de la question...", expanded=True) as status:
        def on_step(msg):
            status.write(f"{msg}... (démarré à {time.time() - t_start:.0f} s)")
        draft = status.empty()

        def on_token(text):
            draft.markdown(f"*Brouillon en cours de rédaction :* {text}")
        try:
            res = generate.answer(question.strip(), doc_id, on_step=on_step, on_token=on_token)
        except requests.exceptions.ConnectionError:
            status.update(label="Ollama injoignable", state="error")
            st.error("Impossible de joindre Ollama. Ouvrez l'application Ollama (icône de lama près de l'horloge), "
                     "puis reposez la question.")
            res = None
        else:
            label = "Réponse déjà calculée" if res.get("cached") else f"Terminé en {res['seconds']:.0f} s"
            status.update(label=label, state="complete", expanded=False)
    if res is not None:
        res["doc_id"], res["asked"] = doc_id, question.strip()
        st.session_state["result"], st.session_state["flagged"] = res, False
        log_event("answer", res)

# ---------- résultat ----------
res = st.session_state.get("result")
tab_ans, tab_ver, tab_src, tab_tech, tab_hist = st.tabs(
    ["Réponse", "Vérification", "Sources", "Détails techniques", "Historique"])

if res and res.get("doc_id") == doc_id:
    sents = res.get("sentences", [])
    verdict = res["verdict"]
    avg = sum(s["support"] for s in sents) / len(sents) if sents else None
    cited = {int(n) for n in re.findall(r"\[(\d+)\]", res["answer"])}

    with tab_ans:
        st.markdown(f"**Question :** {esc(res['asked'])}")
        if verdict == "validée":
            st.markdown('<div class="verdict v-ok"><div class="v-icon">✔</div><div><div class="v-title">Réponse validée</div>'
                        '<div class="v-sub">Chaque phrase est soutenue par les passages cités.</div></div></div>',
                        unsafe_allow_html=True)
        elif verdict == "partiellement validée":
            bad = sum(1 for s in sents if s["status"] != "soutenue")
            st.markdown(f'<div class="verdict v-warn"><div class="v-icon">!</div><div><div class="v-title">Réponse partiellement validée</div>'
                        f'<div class="v-sub">{bad} phrase(s) sur {len(sents)} à vérifier : voir l\'onglet Vérification.</div></div></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="verdict v-bad"><div class="v-icon">✖</div><div><div class="v-title">Réponse refusée</div>'
                        f'<div class="v-sub">{esc(res.get("reason") or "aucune phrase soutenue par les sources")}</div></div></div>',
                        unsafe_allow_html=True)

        st.markdown(f'<div class="card answer">{cite_badges(res["answer"])}</div>', unsafe_allow_html=True)
        if res.get("auto_cited"):
            st.caption("Le modèle n'a pas produit de citations : elles ont été retrouvées automatiquement par le "
                       "vérificateur, qui associe chaque phrase au passage qui la soutient.")

        k = [kpi("Score d'ancrage", f"{avg * 100:.0f} %", avg * 100) if avg is not None else kpi("Score d'ancrage", "n/a"),
             kpi("Pertinence des sources", f"{res['best_score']:.2f}", min(res["best_score"], 1) * 100),
             kpi("Temps de réponse", f"{res['seconds']:.0f} s" + (" (cache)" if res.get("cached") else "")),
             kpi("Langue de la question", esc(res["lang"]))]
        st.markdown('<div class="kpis">' + "".join(k) + "</div>", unsafe_allow_html=True)
        st.caption("Le score d'ancrage est la moyenne des scores du modèle de vérification (NLI) sur les phrases "
                   "de la réponse. Ce n'est pas une probabilité calibrée : fiez-vous d'abord aux sources.")

        if st.button("🚩 Signaler une réponse erronée", disabled=st.session_state.get("flagged", False)):
            log_event("flag", res)
            st.session_state["flagged"] = True
            st.toast("Signalement enregistré dans le journal d'audit.")

    with tab_ver:
        if sents:
            style = {"soutenue": ("b-ok", "Soutenue"), "mal attribuée": ("b-warn", "Mal attribuée"),
                     "non soutenue": ("b-bad", "Non soutenue"), "non citée": ("b-bad", "Non citée")}
            rows = ""
            for s in sents:
                cls, lab = style[s["status"]]
                if s.get("auto"):
                    lab += " (citation ajoutée)"
                rows += (f'<div class="srow"><span class="badge {cls}">{lab}</span>'
                         f'<div class="stext">{esc(s["text"])}</div>'
                         f'<div class="sscore">{s["support"] * 100:.0f} %</div></div>')
            st.markdown(f'<div class="card">{rows}</div>', unsafe_allow_html=True)
            st.caption("Soutenue : un passage cité implique la phrase. Mal attribuée : la phrase est vraie mais "
                       "soutenue par un autre passage que celui cité. Non soutenue : aucun passage ne l'implique "
                       "(risque d'hallucination). Non citée : la phrase n'a pas de citation.")
        else:
            st.info("Pas de vérification phrase par phrase : la réponse a été refusée avant cette étape.")

    with tab_src:
        for i, p in enumerate(res["passages"], 1):
            claims = [s["text"] for s in sents
                      if (s["status"] == "soutenue" and i in s["cited"])
                      or (s["status"] == "mal attribuée" and s["best_passage"] == i)]
            tag = '<span class="src-tag">✔ citée dans la réponse</span>' if i in cited else ""
            where = esc(" › ".join(x for x in (p["article"], p["section"]) if x))
            pages = f'{p["page_start"]}-{p["page_end"]}' if p["page_end"] != p["page_start"] else f'{p["page_start"]}'
            st.markdown(
                f'<div class="card {"src-cited" if i in cited else ""}"><div class="src-head">'
                f'<div><span class="rank">{i}</span>page {pages} · {where}</div>'
                f'<div>{tag} &nbsp; pertinence {p["score"]:.2f}</div></div>'
                f'<div class="src-text">{highlight(p["text"], claims)}</div></div>',
                unsafe_allow_html=True)
        st.caption("Les phrases surlignées sont celles du passage qui correspondent le mieux aux affirmations "
                   "de la réponse (comparaison de mots, plus fiable quand la réponse et le document sont dans la même langue).")

    with tab_tech:
        st.markdown(
            f"- **Document** : {esc(res['doc'])}\n"
            f"- **Requête utilisée pour la recherche** : {esc(res['q_search'])}\n"
            f"- **Meilleur score du reranker** : {res['best_score']:.3f} (seuil de refus : {generate.REFUS_SEUIL:.2f})\n"
            f"- **Temps** : total {res['seconds']:.1f} s{' (réponse en cache)' if res.get('cached') else ''}\n"
            f"    - traduction de la question : {res.get('timings', {}).get('traduction', 0):.1f} s\n"
            f"    - recherche (vectorielle + BM25) : {res.get('timings', {}).get('recherche', 0):.1f} s\n"
            f"    - reranking : {res.get('timings', {}).get('reranking', 0):.1f} s\n"
            f"    - génération (LLM) : {res.get('t_llm', 0):.1f} s\n"
            f"    - vérification des phrases : {res.get('t_verify', 0):.1f} s\n"
            f"- **Mode** : {generate.MODE}\n"
            f"- **Profil** : {config.PROFIL}\n"
            f"- **Modèles** : multilingual-e5-base (embeddings), {config.RERANK_MODEL} (reranking), "
            f"mDeBERTa NLI (vérification), {config.LLM_MODEL} via Ollama (génération)")
else:
    with tab_ans:
        st.markdown('<div class="card" style="color:#51606f">Posez une question sur le document sélectionné. '
                    'La réponse s\'affichera ici avec son verdict, ses citations et les passages sources.</div>',
                    unsafe_allow_html=True)

with tab_hist:
    rows = [r for r in read_log(100) if r.get("kind") == "answer"][:15]
    if rows:
        st.dataframe(
            [{"Heure": r["time"], "Document": r["doc"], "Question": r["question"],
              "Verdict": r["verdict"], "Temps (s)": r["seconds"]} for r in rows],
            hide_index=True)
        st.caption(f"Journal complet (réponses et signalements) : fichier {AUDIT_LOG}.")
    else:
        st.info("Aucune question posée pour le moment.")

st.markdown('<div class="foot">Projet de fin d\'année · RAG documentaire avec vérification des sources · '
            'Les réponses doivent être contrôlées grâce aux passages cités.</div>', unsafe_allow_html=True)