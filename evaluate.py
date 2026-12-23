"""Évaluation du système (cahier des charges, section 11).

Étapes, dans l'ordre conseillé :

  python evaluate.py --check          Vérifie le jeu de test contre le document (rapide, aucun modèle chargé).
  python evaluate.py --retrieval      Recall@k, MRR et calibration du seuil de refus (quelques minutes).
  python evaluate.py --run            Évaluation complète, RAG simple contre RAG avec vérification (longue :
                                      environ 1 minute par question). Reprise possible avec --resume.
  python evaluate.py --annotations eval/results/annotations_<nom>.csv
                                      Précision / rappel de la détection d'affirmations non soutenues,
                                      après annotation manuelle du fichier produit par --run.

Options : --doc amazon  --questions eval/questions_amazon.json  --name essai1  --resume
          --limit 5  --mode-recherche rapide|précis  --seuil 0.15
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict

RESULTS_DIR = os.path.join("eval", "results")
NOT_FOUND = "INFORMATION_NON_TROUVEE"


# ---------- normalisation et comparaison de textes ----------
def norm(s):
    """Minuscules, apostrophes, espaces, séparateurs de milliers et virgule décimale normalisés."""
    s = s.lower()
    for a, b in (("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u00a0", " "), ("\u202f", " ")):
        s = s.replace(a, b)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"(?<=\d) (?=\d{3}(?!\d))", "", s)          # 1 000 -> 1000
    while re.search(r"(\d),(\d{3})(?!\d)", s):              # 1,000 -> 1000
        s = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
    s = re.sub(r"(\d),(\d)", r"\1.\2", s)                   # 0,75 -> 0.75
    s = re.sub(r"(\d) %", r"\1%", s)                        # 75 % -> 75%
    return s.strip()


def contains(text_norm, alt):
    """Vrai si l'alternative figure dans le texte déjà normalisé (mot entier pour les mots simples)."""
    a = norm(alt)
    if re.fullmatch(r"[\w\- ]+", a):
        return re.search(r"(?<!\w)" + re.escape(a) + r"(?!\w)", text_norm) is not None
    return a in text_norm


def answer_matches(q, answer):
    """Tous les groupes de mots-clés doivent être présents (dans chaque groupe, une alternative suffit)."""
    t = norm(answer)
    groups = q.get("reponse_contient", [])
    return bool(groups) and all(any(contains(t, alt) for alt in g) for g in groups)


def trap_triggered(q, answer):
    t = norm(answer)
    return any(contains(t, e) for e in q.get("erreur_si_contient", []))


def is_relevant(q, passage_text):
    t = norm(passage_text)
    return any(contains(t, ev) for ev in q.get("preuves", []))


# ---------- données ----------
def load_questions(path):
    with open(path, encoding="utf-8") as f:
        qs = json.load(f)
    for q in qs:
        for key in ("id", "question", "type", "langue"):
            assert key in q, f"champ '{key}' manquant dans {q.get('id', q)}"
    return qs


def load_chunks(doc):
    with open(os.path.join("docs", doc, "chunks.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def answerable(q):
    return q["type"] != "sans_reponse"


def pct(x, n):
    return f"{100 * x / n:.0f} %" if n else "n/a"


# ---------- 1. contrôle du jeu de test ----------
def cmd_check(args):
    qs, chunks = load_questions(args.questions), load_chunks(args.doc)
    normed = [(c, norm(c["text"])) for c in chunks]
    bad = 0
    print(f"{len(qs)} questions, {len(chunks)} passages dans le document '{args.doc}'\n")
    for q in qs:
        if answerable(q):
            parts, ok = [], True
            for ev in q["preuves"]:
                pages = sorted({c["page_start"] for c, t in normed if contains(t, ev)})
                if pages:
                    parts.append(f"« {ev[:40]} » : p.{', '.join(map(str, pages))}")
                else:
                    ok = False
                    parts.append(f"« {ev[:40]} » : INTROUVABLE")
            print(f"{q['id']} {'OK ' if ok else '[!]'} {q['question'][:55]}\n      {' | '.join(parts)}")
            bad += not ok
        else:
            hits = [(c["page_start"], s) for c, t in normed for s in q.get("absent_si_contient", []) if contains(t, s)]
            if hits:
                bad += 1
                print(f"{q['id']} [!] SANS RÉPONSE mais le document contient : "
                      + ", ".join(f"« {s} » p.{p}" for p, s in sorted(set(hits))) + f"\n      {q['question']}")
            else:
                print(f"{q['id']} OK  (sans réponse) {q['question'][:55]}")
    n_a = sum(answerable(q) for q in qs)
    print(f"\n{n_a} questions avec réponse, {len(qs) - n_a} sans réponse.")
    print("Tout est cohérent." if not bad else
          f"{bad} question(s) à corriger : modifiez 'preuves' (texte exact présent dans un passage) "
          "ou retirez/remplacez la question.")


# ---------- 2. récupération et calibration du seuil ----------
def analyse_retrieval(q, passages):
    rel = [is_relevant(q, p["text"]) for p in passages] if answerable(q) else []
    rank = next((i + 1 for i, r in enumerate(rel) if r), None)
    return {"relevant": rel, "rank": rank}


def calibrate(scores_a, scores_u):
    rows = []
    for i in range(0, 101):
        t = i / 100
        faux_refus = sum(s < t for s in scores_a)
        bons_refus = sum(s < t for s in scores_u)
        acc = ((len(scores_a) - faux_refus) + bons_refus) / max(1, len(scores_a) + len(scores_u))
        rows.append({"seuil": t, "faux_refus": faux_refus, "refus_corrects": bons_refus, "exactitude": acc})
    best = max(r["exactitude"] for r in rows)
    ts = [r["seuil"] for r in rows if r["exactitude"] == best]
    return rows, best, ts[len(ts) // 2]


def cmd_retrieval(args):
    import config
    from retrieval import retrieve
    qs = load_questions(args.questions)[: args.limit or None]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    k = config.MODES[args.mode_recherche]["k"]
    recs = []
    for i, q in enumerate(qs, 1):
        t0 = time.time()
        r = retrieve(q["question"], args.doc, **config.MODES[args.mode_recherche])
        an = analyse_retrieval(q, r["passages"])
        recs.append({"q": q, "best": r["passages"][0]["score"], **an})
        print(f"[{i}/{len(qs)}] {q['id']} meilleur score {recs[-1]['best']:.3f}"
              + (f" | 1er passage pertinent au rang {an['rank']}" if answerable(q) and an["rank"] else
                 " | AUCUN passage pertinent" if answerable(q) else " | (sans réponse)")
              + f" | {time.time() - t0:.1f} s")
    A = [r for r in recs if answerable(r["q"])]
    U = [r for r in recs if not answerable(r["q"])]
    rec1 = sum(r["rank"] == 1 for r in A)
    reck = sum(r["rank"] is not None for r in A)
    mrr = sum(1 / r["rank"] for r in A if r["rank"]) / len(A) if A else 0
    print(f"\n=== Récupération (mode {args.mode_recherche}, k={k}, {len(A)} questions avec réponse) ===")
    print(f"Recall@1 = {pct(rec1, len(A))}   Recall@{k} = {pct(reck, len(A))}   MRR = {mrr:.3f}")
    manques = [r["q"]["id"] for r in A if r["rank"] is None]
    if manques:
        print("Sans passage pertinent dans le top-k :", ", ".join(manques))
    if A and U:
        rows, best, t = calibrate([r["best"] for r in A], [r["best"] for r in U])
        print(f"\n=== Calibration du seuil de refus ({len(A)} avec réponse, {len(U)} sans réponse) ===")
        print("seuil | faux refus | refus corrects")
        for row in rows[::10]:
            print(f" {row['seuil']:.2f} | {row['faux_refus']:>2}/{len(A)}      | {row['refus_corrects']:>2}/{len(U)}")
        print(f"\nSeuil conseillé : {t:.2f} (exactitude {100 * best:.0f} % sur ce jeu). "
              "À reporter dans generate.py (REFUS_SEUIL) ou dans le curseur de l'interface.")
        path = os.path.join(RESULTS_DIR, f"calibration_seuil_{args.name}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
            w.writeheader()
            w.writerows(rows)
        print("Tableau complet :", path)
    else:
        print("\nCalibration impossible : il faut des questions avec et sans réponse.")


# ---------- 3. évaluation complète ----------
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def evaluate_one(q, d, generate, verify_mod):
    raw = d["raw"]
    ps = d["passages"]
    an = analyse_retrieval(q, ps)
    cites = {int(n) for n in re.findall(r"\[(\d+)\]", raw)}
    refuse_llm = NOT_FOUND in raw
    ground = {"sentences": []} if refuse_llm else verify_mod.verify(raw, ps, auto_cite=True)
    sents = ground["sentences"]
    faith = (sum(s["status"] in ("soutenue", "mal attribuée") for s in sents) / len(sents)) if sents else None

    modes = {}
    for mode, verification in (("simple", False), ("verif", True)):
        out = generate.finalize(d, verification=verification)
        accepted = out["verdict"] != "refusée"
        if answerable(q):
            trap = accepted and trap_triggered(q, out["answer"])
            correct = accepted and answer_matches(q, out["answer"]) and not trap
        else:
            trap, correct = False, not accepted
        modes[mode] = {"verdict": out["verdict"], "reason": out.get("reason", ""), "answer": out["answer"],
                       "accepted": accepted, "correct": correct, "piege": trap,
                       "seconds": out["seconds"], "t_verify": out["t_verify"]}
    return {"id": q["id"], "type": q["type"], "langue": q["langue"], "question": q["question"],
            "answerable": answerable(q), "best_score": d["best_score"], "rank": an["rank"],
            "raw": raw, "t_retr": d["t_retr"], "t_llm": d["t_llm"],
            "citations_valides": bool(cites) and all(1 <= n <= len(ps) for n in cites),
            "faith": faith,
            "phrases": [{"text": s["text"], "status": s["status"], "support": round(s["support"], 3)} for s in sents],
            "modes": modes}


def summarize(recs):
    out = {}
    A = [r for r in recs if r["answerable"]]
    U = [r for r in recs if not r["answerable"]]
    for mode in ("simple", "verif"):
        ma = [r["modes"][mode] for r in A]
        mu = [r["modes"][mode] for r in U]
        accepted = [x for x in ma + mu if x["accepted"]]
        out[mode] = {
            "correctes": (sum(x["correct"] for x in ma), len(A)),
            "faux_refus": (sum(not x["accepted"] for x in ma), len(A)),
            "refus_corrects": (sum(x["correct"] for x in mu), len(U)),
            "fiables": (sum(x["correct"] for x in ma), len(accepted)),
            "pieges": (sum(x["piege"] for x in ma), len(A)),
            "faith": mean([r["faith"] for r in recs if r["modes"][mode]["accepted"]]),
            "temps": mean([r["modes"][mode]["seconds"] for r in recs]),
        }
    return out


def write_reports(name, recs, args):
    import config
    os.makedirs(RESULTS_DIR, exist_ok=True)
    S = summarize(recs)
    A = [r for r in recs if r["answerable"]]
    ranks = [r["rank"] for r in A]
    k = config.MODES[args.mode_recherche]["k"]
    seuil = args.seuil if args.seuil is not None else None

    def cell(mode, key):
        c, n = S[mode][key]
        return f"{c}/{n} ({pct(c, n)})"

    def fmt(x, suffix=""):
        return "n/a" if x is None else f"{x:.2f}{suffix}"

    md = [f"# Résultats d'évaluation : {name}", "",
          f"- Document : `{args.doc}` | questions : {len(recs)} ({len(A)} avec réponse, {len(recs) - len(A)} sans réponse)",
          f"- Mode de recherche : {args.mode_recherche} (k = {k}) | profil : {config.PROFIL} "
          f"(LLM {config.LLM_MODEL}, reranker {config.RERANK_MODEL})",
          f"- Date : {time.strftime('%Y-%m-%d %H:%M')}" + (f" | seuil de refus : {seuil}" if seuil is not None else ""),
          "", "## RAG simple contre RAG avec vérification", "",
          "| Métrique | RAG simple | RAG avec vérification |", "| --- | --- | --- |",
          f"| Réponses correctes (questions avec réponse) | {cell('simple', 'correctes')} | {cell('verif', 'correctes')} |",
          f"| Faux refus (réponse existante refusée) | {cell('simple', 'faux_refus')} | {cell('verif', 'faux_refus')} |",
          f"| Refus correct (questions sans réponse) | {cell('simple', 'refus_corrects')} | {cell('verif', 'refus_corrects')} |",
          f"| Fiabilité des réponses acceptées (correctes / acceptées) | {cell('simple', 'fiables')} | {cell('verif', 'fiables')} |",
          f"| Piège déclenché (réponse trompeuse acceptée) | {cell('simple', 'pieges')} | {cell('verif', 'pieges')} |",
          f"| Ancrage moyen des réponses acceptées (NLI, 0 à 1) | {fmt(S['simple']['faith'])} | {fmt(S['verif']['faith'])} |",
          f"| Temps moyen par question | {fmt(S['simple']['temps'], ' s')} | {fmt(S['verif']['temps'], ' s')} |",
          "", "## Récupération", "",
          f"- Recall@1 = {pct(sum(r == 1 for r in ranks), len(A))}",
          f"- Recall@{k} = {pct(sum(r is not None for r in ranks), len(A))}",
          f"- MRR = {(sum(1 / r for r in ranks if r) / len(A)) if A else 0:.3f}",
          f"- Réponses du modèle avec citations valides (avant vérification) : "
          f"{pct(sum(r['citations_valides'] for r in recs), len(recs))}",
          "", "## Réponses correctes par type de question", "",
          "| Type | RAG simple | RAG avec vérification |", "| --- | --- | --- |"]
    by_type = defaultdict(list)
    for r in recs:
        by_type[r["type"]].append(r)
    for t, rs in by_type.items():
        label = "refus correct" if t == "sans_reponse" else "correctes"
        md.append(f"| {t} ({label}, n = {len(rs)}) | {pct(sum(r['modes']['simple']['correct'] for r in rs), len(rs))} "
                  f"| {pct(sum(r['modes']['verif']['correct'] for r in rs), len(rs))} |")
    md += ["", "## Détail par question", "",
           "| Id | Type | RAG simple | RAG avec vérification | Remarque |", "| --- | --- | --- | --- | --- |"]
    for r in recs:
        def sym(m):
            return ("OK " if r["modes"][m]["correct"] else "ÉCHEC ") + f"({r['modes'][m]['verdict']})"
        note = r["modes"]["verif"]["reason"][:60] if not r["modes"]["verif"]["correct"] else ""
        md.append(f"| {r['id']} | {r['type']} | {sym('simple')} | {sym('verif')} | {note} |")
    md += ["", "## Limites de cette évaluation (à reprendre dans le rapport)", "",
           "- L'exactitude est évaluée par mots-clés : elle est approximative. Relisez les réponses de `details_*.jsonl`.",
           "- L'ancrage utilise le même modèle NLI que le vérificateur : la mesure n'est pas indépendante. "
           "Complétez par l'annotation manuelle (`--annotations`).",
           f"- Jeu de test de {len(recs)} questions sur un seul document : les écarts de quelques points ne sont pas significatifs."]
    with open(os.path.join(RESULTS_DIR, f"resume_{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    with open(os.path.join(RESULTS_DIR, f"resultats_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id", "type", "langue", "question", "mode", "verdict", "correct", "acceptee", "piege",
                    "reponse", "raison", "secondes", "meilleur_score", "rang_passage_pertinent",
                    "ancrage_nli", "exactitude_manuelle"])
        for r in recs:
            for m, x in r["modes"].items():
                w.writerow([r["id"], r["type"], r["langue"], r["question"], m, x["verdict"], int(x["correct"]),
                            int(x["accepted"]), int(x["piege"]), x["answer"], x["reason"], f"{x['seconds']:.1f}",
                            f"{r['best_score']:.3f}", r["rank"] or "", "" if r["faith"] is None else f"{r['faith']:.2f}", ""])

    with open(os.path.join(RESULTS_DIR, f"annotations_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["id_question", "question", "phrase", "statut_systeme", "score_systeme", "etiquette_manuelle"])
        for r in recs:
            for s in r["phrases"]:
                w.writerow([r["id"], r["question"], s["text"], s["status"], s["support"], ""])
    print(f"\nRésumé : {os.path.join(RESULTS_DIR, f'resume_{name}.md')}")
    print(f"Tableau : {os.path.join(RESULTS_DIR, f'resultats_{name}.csv')}")
    print(f"À annoter : {os.path.join(RESULTS_DIR, f'annotations_{name}.csv')} "
          "(colonne etiquette_manuelle : oui si la phrase est soutenue par les sources, non sinon)")


def cmd_run(args):
    import config
    import generate
    import verify as verify_mod
    generate.MODE = args.mode_recherche
    if args.seuil is not None:
        generate.REFUS_SEUIL = args.seuil
    args.seuil = generate.REFUS_SEUIL
    qs = load_questions(args.questions)[: args.limit or None]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f"details_{args.name}.jsonl")
    done = {}
    if os.path.exists(path):
        if args.resume:
            with open(path, encoding="utf-8") as f:
                done = {r["id"]: r for r in map(json.loads, (l for l in f if l.strip()))}
            print(f"Reprise : {len(done)} question(s) déjà évaluée(s).")
        else:
            sys.exit(f"Le fichier {path} existe déjà : utilisez --resume pour reprendre, ou un autre --name.")
    t_start = time.time()
    for i, q in enumerate(qs, 1):
        if q["id"] in done:
            continue
        print(f"[{i}/{len(qs)}] {q['id']} : {q['question']}")
        d = generate.generate_draft(q["question"], args.doc, force_llm=True)
        rec = evaluate_one(q, d, generate, verify_mod)
        done[q["id"]] = rec
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        m = rec["modes"]
        print(f"     simple : {m['simple']['verdict']} ({'OK' if m['simple']['correct'] else 'échec'}) | "
              f"vérif : {m['verif']['verdict']} ({'OK' if m['verif']['correct'] else 'échec'}) | "
              f"écoulé {(time.time() - t_start) / 60:.1f} min")
    recs = [done[q["id"]] for q in qs if q["id"] in done]
    write_reports(args.name, recs, args)


# ---------- 4. annotations manuelles ----------
def cmd_annotations(args):
    rows = []
    with open(args.annotations, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            lab = r["etiquette_manuelle"].strip().lower().replace("_", " ")
            if lab in ("oui", "soutenue", "1"):
                supported = True
            elif lab in ("non", "non soutenue", "0"):
                supported = False
            else:
                continue
            rows.append({"supported": supported, "status": r["statut_systeme"], "score": float(r["score_systeme"])})
    if not rows:
        sys.exit("Aucune ligne annotée : remplissez la colonne etiquette_manuelle (oui / non).")
    unsupported = [r for r in rows if not r["supported"]]
    print(f"{len(rows)} phrases annotées, dont {len(unsupported)} non soutenues par les sources.\n")

    def prf(flag):
        tp = sum(flag(r) and not r["supported"] for r in rows)
        fp = sum(flag(r) and r["supported"] for r in rows)
        fn = sum(not flag(r) and not r["supported"] for r in rows)
        p = tp / (tp + fp) if tp + fp else 0
        rc = tp / (tp + fn) if tp + fn else 0
        return tp, fp, fn, p, rc, (2 * p * rc / (p + rc) if p + rc else 0)

    tp, fp, fn, p, rc, f1 = prf(lambda r: r["status"] in ("non soutenue", "non citée"))
    print("Détection des affirmations non soutenues, avec le vérificateur actuel :")
    print(f"  vrais positifs {tp} | faux positifs {fp} | faux négatifs {fn}")
    print(f"  précision = {100 * p:.0f} %   rappel = {100 * rc:.0f} %   F1 = {100 * f1:.0f} %")
    print("\nSeuil NLI | précision | rappel | F1   (phrase signalée si score < seuil)")
    best = (0, 0.5)
    for i in range(1, 19):
        t = i * 0.05
        _, _, _, pp, rr, ff = prf(lambda r, t=t: r["score"] < t)
        best = max(best, (ff, t))
        print(f"   {t:.2f}   |   {100 * pp:3.0f} %   | {100 * rr:3.0f} %  | {100 * ff:3.0f} %")
    print(f"\nSeuil NLI conseillé : {best[1]:.2f} (F1 = {100 * best[0]:.0f} %). À reporter dans verify.py (ENTAIL_SEUIL).")
    if len(unsupported) < 10:
        print("Attention : moins de 10 phrases non soutenues annotées, ces chiffres sont très fragiles.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--retrieval", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--annotations", metavar="CSV")
    ap.add_argument("--doc", default="amazon")
    ap.add_argument("--questions", default=os.path.join("eval", "questions_amazon.json"))
    ap.add_argument("--name", default=time.strftime("%Y%m%d_%H%M"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mode-recherche", default="rapide", choices=["rapide", "précis"])
    ap.add_argument("--seuil", type=float, default=None, help="seuil de refus (remplace celui de generate.py)")
    args = ap.parse_args()
    if args.check:
        cmd_check(args)
    elif args.retrieval:
        cmd_retrieval(args)
    elif args.run:
        cmd_run(args)
    else:
        cmd_annotations(args)


if __name__ == "__main__":
    main()