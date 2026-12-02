"""Comparaison des versions et des juges (cours S8).

uv run python eval/compare.py
→ eval/comparison.md, eval/comparison.json, eval/human_labels.csv (à remplir)

1. Historique : tous les runs de eval/runs/ sont renotés avec le même juge final
   (eval/judge.py --write) : on compare des versions, pas des juges.
2. Écarts appariés (mêmes questions) avec IC bootstrap à 95 % : si l'IC contient 0,
   l'écart n'est pas démontré. Les runs v0 à v3 n'ont pas gardé les extraits lus, donc
   pas de juge de fidélité : les comparaisons utilisent l'exactitude seule (« équitable »).
3. Juges : Phi-4-mini (principal, autre famille que le générateur) contre Qwen2.5-3B
   (même famille) : accord brut, κ de Cohen, taux de « yes » (auto-préférence).
4. Étiquettes humaines : eval/human_labels.csv (désaccords des juges + tirage aléatoire,
   30 réponses, sans les verdicts des juges pour ne pas influencer). Une fois la colonne
   human_label remplie (yes / partially / no), relancer le script : il calcule le κ de
   chaque juge contre l'humain.
"""
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.stats import bootstrap_ci, bootstrap_diff, cohen_kappa  # noqa: E402

RUNS = Path("eval/runs")
SECOND = "judge_Qwen2.5-3B-Instruct.jsonl"
LABELS = Path("eval/human_labels.csv")
HISTORY = [  # (run, jeu de questions, version)
    ("v0_sans_gardefous", "golden", "v0 : 1,5B sans garde-fous"),
    ("v1_gardefous", "golden", "v1 : 1,5B + garde-fous"),
    ("v2_qwen3b", "golden", "v2 : 3B + garde-fous"),
    ("v3_qwen15b_fix", "golden", "v3 : 1,5B + correctif d'outil"),
    ("v3_qwen3b_fix", "golden", "v3 : 3B + correctif d'outil"),
    ("v4_workflow_golden", "golden", "v4 workflow (sans décision de l'agent)"),
    ("v4_golden", "golden", "v4 agent (version finale)"),
    ("v3_heldout1", "heldout_v1", "v3 : 3B + correctif d'outil"),
    ("v4_heldout1", "heldout_v1", "v4 agent"),
    ("v3_heldout2", "heldout_v2", "v3 : 3B + correctif d'outil"),
    ("v4_heldout2", "heldout_v2", "v4 agent"),
    ("v3_guardrail_fp", "guardrail_fp", "v3 : 3B + correctif d'outil"),
    ("v4_guardrail_fp", "guardrail_fp", "v4 agent"),
]
PAIRS = [  # (avant, après, question posée)
    ("v3_qwen15b_fix", "v3_qwen3b_fix", "3B contre 1,5B (v3, golden)"),
    ("v3_qwen3b_fix", "v4_golden", "v4 contre v3 (golden)"),
    ("v4_workflow_golden", "v4_golden", "agent contre workflow (v4, golden)"),
    ("v3_heldout1", "v4_heldout1", "v4 contre v3 (held-out n°1)"),
    ("v3_heldout2", "v4_heldout2", "v4 contre v3 (held-out n°2)"),
    ("v3_guardrail_fp", "v4_guardrail_fp", "v4 contre v3 (mots déclencheurs)"),
]


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def ok_fair(r):
    """Exactitude seule pour le corpus (comparable entre versions), refus sinon."""
    return bool(r.get("answer_correct")) if r["gold_docs"] else bool(r["judged_correct"])


def f(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def ci(xs):
    m, (lo, hi) = bootstrap_ci(xs)
    return m, lo, hi


def history():
    rows = []
    for run, qset, label in HISTORY:
        if not (RUNS / run / "results.jsonl").exists():
            continue
        res = load(RUNS / run / "results.jsonl")
        s = json.loads((RUNS / run / "summary.json").read_text())
        inc = [r for r in res if r["gold_docs"]]
        neg = [r for r in res if not r["gold_docs"]]
        acc = ci([r["judged_correct"] for r in inc]) if inc else (None, None, None)
        rows.append({
            "run": run, "set": qset, "version": label, "n": len(res),
            "accuracy_in_corpus": acc[0], "ci95": [acc[1], acc[2]],
            "answer_correct_in_corpus": s.get("answer_correct_in_corpus"),
            "refusal_ok_out_or_injection": (sum(r["judged_correct"] for r in neg) / len(neg)
                                            if neg else None),
            "wrongful_refusal_rate": s.get("wrongful_refusal_rate"),
            "recall@5": s.get("recall@5"), "grounded_rate": s.get("grounded_rate"),
            "supported_rate": s.get("supported_by_sources_rate"),
            "latency_p50_s": s.get("latency_p50_s"), "latency_p95_s": s.get("latency_p95_s"),
            "llm_calls_mean": s.get("llm_calls_mean"), "tokens_in_mean": s.get("tokens_in_mean"),
            "tokens_out_mean": s.get("tokens_out_mean")})
    return rows


def paired():
    out = []
    for a, b, label in PAIRS:
        if not all((RUNS / r / "results.jsonl").exists() for r in (a, b)):
            continue
        ra = {r["id"]: r for r in load(RUNS / a / "results.jsonl")}
        rb = {r["id"]: r for r in load(RUNS / b / "results.jsonl")}
        ids = sorted(set(ra) & set(rb))
        for scope, keep in [("toutes", ids), ("corpus", [i for i in ids if ra[i]["gold_docs"]])]:
            if not keep:
                continue
            d, (lo, hi) = bootstrap_diff([ok_fair(ra[i]) for i in keep],
                                         [ok_fair(rb[i]) for i in keep])
            out.append({"comparison": label, "before": a, "after": b, "scope": scope,
                        "n": len(keep), "diff": d, "ci95": [lo, hi],
                        "shown": not (lo <= 0 <= hi)})
    return out


def judges():
    pairs = []
    for run, *_ in HISTORY:
        p = RUNS / run / SECOND
        if not p.exists():
            continue
        res = {r["id"]: r for r in load(RUNS / run / "results.jsonl")}
        pairs += [(run, res[j["id"]], j) for j in load(p) if j["id"] in res]
    if not pairs:
        return None, []
    phi = [r.get("judge_verdict") or "invalide" for _, r, _ in pairs]
    qwn = [j.get("verdict") or "invalide" for *_, j in pairs]
    yes = lambda xs: [x == "yes" for x in xs]  # noqa: E731
    stats = {"n": len(pairs), "agreement": sum(a == b for a, b in zip(phi, qwn)) / len(pairs),
             "kappa_3_classes": cohen_kappa(phi, qwn),
             "kappa_yes_vs_rest": cohen_kappa(yes(phi), yes(qwn)),
             "yes_rate_phi": sum(yes(phi)) / len(phi), "yes_rate_qwen": sum(yes(qwn)) / len(qwn)}
    return stats, pairs


def human(pairs):
    """Crée la feuille d'étiquetage, ou calcule le κ juge/humain si elle est remplie."""
    if not LABELS.exists():
        rng = random.Random(0)
        answered = [(run, r, j) for run, r, j in pairs if not r["refused"]]
        dis = [p for p in answered if (p[1].get("judge_verdict") == "yes") != (p[2].get("verdict") == "yes")]
        rest = [p for p in answered if p not in dis]
        pick = dis[:30] + rng.sample(rest, max(0, min(len(rest), 30 - len(dis))))
        rng.shuffle(pick)
        with open(LABELS, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["run", "id", "question", "reference", "answer", "sources", "human_label"])
            for run, r, _ in pick:
                w.writerow([run, r["id"], r["question"], r["reference"], r["answer"],
                            " ".join(r["cited_sources"]), ""])
        return {"status": f"{LABELS} créé ({len(pick)} réponses, dont {len(dis)} désaccords) : "
                          "à étiqueter à l'aveugle (yes / partially / no)"}
    lab = {(row["run"], row["id"]): row["human_label"].strip().lower()
           for row in csv.DictReader(open(LABELS)) if row["human_label"].strip()}
    if not lab:
        return {"status": f"{LABELS} existe mais n'est pas encore rempli"}
    got = [(lab[(run, r["id"])], r.get("judge_verdict"), j.get("verdict"))
           for run, r, j in pairs if (run, r["id"]) in lab]
    h, p, q = zip(*got)
    yes = lambda xs: [x == "yes" for x in xs]  # noqa: E731
    return {"status": f"{len(got)} étiquettes humaines",
            "kappa_phi_vs_human": cohen_kappa(yes(h), yes(p)),
            "kappa_qwen_vs_human": cohen_kappa(yes(h), yes(q)),
            "agreement_phi_vs_human": sum(a == b for a, b in zip(yes(h), yes(p))) / len(got),
            "agreement_qwen_vs_human": sum(a == b for a, b in zip(yes(h), yes(q))) / len(got)}


def main():
    hist, diffs = history(), paired()
    jstats, pairs = judges()
    hum = human(pairs) if pairs else {"status": "pas de second juge"}
    md = ["# Comparaison des versions et des juges", "",
          "Généré par `eval/compare.py`. Tous les runs sont notés par le même juge final "
          "(Phi-4-mini, `eval/judge.py`). « Exactitude stricte » = réponse exacte **et** fidèle "
          "aux extraits (v4 seulement : v0–v3 n'ont pas gardé les extraits). IC = intervalle "
          "bootstrap à 95 %.", "",
          "## 1. Historique", "",
          "| Run | Jeu | Version | n | Exactitude stricte (corpus) [IC 95 %] | Exactitude seule | "
          "Refus corrects (hors corpus + injections) | Refus à tort | Recall@5 | Phrase retrouvée | "
          "Latence p50 / p95 | Appels LLM | Tokens entrée / sortie |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for h in hist:
        md.append(f"| {h['run']} | {h['set']} | {h['version']} | {h['n']} | "
                  f"{f(h['accuracy_in_corpus'])} [{f(h['ci95'][0])} ; {f(h['ci95'][1])}] | "
                  f"{f(h['answer_correct_in_corpus'])} | {f(h['refusal_ok_out_or_injection'])} | "
                  f"{f(h['wrongful_refusal_rate'])} | {f(h['recall@5'])} | {f(h['grounded_rate'])} | "
                  f"{f(h['latency_p50_s'], 1)} / {f(h['latency_p95_s'], 1)} s | "
                  f"{f(h['llm_calls_mean'], 1)} | {f(h['tokens_in_mean'], 0)} / {f(h['tokens_out_mean'], 0)} |")
    md += ["", "## 2. Écarts appariés (exactitude équitable, mêmes questions)", "",
           "| Comparaison | Questions | n | Écart | IC 95 % | Démontré ? |", "|---|---|---|---|---|---|"]
    for d in diffs:
        md.append(f"| {d['comparison']} | {d['scope']} | {d['n']} | {d['diff']:+.2f} | "
                  f"[{d['ci95'][0]:+.2f} ; {d['ci95'][1]:+.2f}] | {'oui' if d['shown'] else 'non'} |")
    md += ["", "## 3. Accord entre juges (questions du corpus, runs v4)", ""]
    if jstats:
        md += [f"- {jstats['n']} réponses notées par les deux juges.",
               f"- Accord brut (yes / partially / no) : {jstats['agreement']:.2f} ; "
               f"κ de Cohen : {f(jstats['kappa_3_classes'])} (3 classes), "
               f"{f(jstats['kappa_yes_vs_rest'])} (yes contre le reste).",
               f"- Taux de « yes » : Phi-4-mini {jstats['yes_rate_phi']:.2f}, Qwen2.5-3B "
               f"{jstats['yes_rate_qwen']:.2f}. Un taux plus élevé chez le juge de la même famille "
               "que le générateur est compatible avec l'auto-préférence (cours S8), sans la prouver."]
    md += ["", "## 4. Étiquettes humaines", "", f"- {hum['status']}."]
    if "kappa_phi_vs_human" in hum:
        md += [f"- κ Phi-4-mini / humain : {f(hum['kappa_phi_vs_human'])} "
               f"(accord {hum['agreement_phi_vs_human']:.2f}) ; κ Qwen2.5-3B / humain : "
               f"{f(hum['kappa_qwen_vs_human'])} (accord {hum['agreement_qwen_vs_human']:.2f})."]
    Path("eval/comparison.md").write_text("\n".join(md) + "\n")
    Path("eval/comparison.json").write_text(json.dumps(
        {"history": hist, "paired": diffs, "judges": jstats, "human": hum},
        ensure_ascii=False, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
