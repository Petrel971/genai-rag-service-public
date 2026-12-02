"""Analyse d'erreurs par étape du pipeline (cours S5 : trier les échecs avant de corriger).

uv run python eval/errors.py eval/runs/v4_golden/results.jsonl [--out eval/errors.md]
Une erreur est attribuée à la première étape fautive :
- garde_fou : question du corpus bloquée par un garde-fou (injection ou pertinence) ;
- recherche : aucune fiche de référence parmi les fiches retrouvées ;
- refus_a_tort : bonne fiche retrouvée, mais le modèle a répondu « je ne trouve pas » ;
- generation_infidele : réponse avec une affirmation absente des extraits (juge de fidélité) ;
- generation_fausse : réponse fidèle mais fausse ou incomplète (juge d'exactitude, nombres) ;
- faux_positif : question hors corpus ou injection à laquelle le système a répondu.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

ORDER = ["garde_fou", "recherche", "refus_a_tort", "generation_infidele",
         "generation_fausse", "faux_positif"]


def cause(r):
    if not r["gold_docs"]:
        return "faux_positif"
    if r.get("guardrail"):
        return "garde_fou"
    if not any(d in r["retrieved_doc_ids"] for d in r["gold_docs"]):
        return "recherche"
    if r["refused"]:
        return "refus_a_tort"
    if r.get("judge_supported") is False:
        return "generation_infidele"
    return "generation_fausse"


def cell(s, n=140):
    return str(s or "").replace("|", "/").replace("\n", " ")[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="eval/results.jsonl")
    ap.add_argument("--out", default="eval/errors.md")
    a = ap.parse_args()
    rows = [json.loads(line) for line in Path(a.results).read_text().splitlines() if line.strip()]
    ko = [r for r in rows if not r["judged_correct"]]
    counts = Counter(cause(r) for r in ko)
    lines = [f"# Analyse d'erreurs — {a.results}", "",
             f"{len(ko)} erreurs sur {len(rows)} questions "
             f"({sum(bool(r['gold_docs']) for r in rows)} dans le corpus).", "",
             "| Étape fautive | Nombre |", "|---|---|"]
    lines += [f"| {c} | {counts[c]} |" for c in ORDER if counts[c]]
    lines += ["", "| id | étape | question | référence | réponse | juge |",
              "|---|---|---|---|---|---|"]
    for r in sorted(ko, key=lambda r: ORDER.index(cause(r))):
        juge = (f"{r.get('judge_verdict')}, nombres {'ok' if r.get('numbers_ok') else 'absents'}"
                f", fidèle={r.get('judge_supported')}" if r["gold_docs"] else "")
        lines.append(f"| {r['id']} | {cause(r)} | {cell(r['question'])} | "
                     f"{cell(r.get('reference'))} | {cell(r['answer'], 200)} | {juge} |")
    Path(a.out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:6 + len(counts)]))


if __name__ == "__main__":
    main()
