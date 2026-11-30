"""Analyse d'erreurs : liste les questions ratées d'un run et les classe par cause.

uv run python eval/errors.py eval/results.jsonl  → eval/errors.md
Causes :
- retrieval : aucune fiche de référence dans les documents retrouvés ;
- refus_a_tort : bonne fiche retrouvée mais le système a refusé ;
- generation : bonne fiche retrouvée, réponse fausse ou incomplète ;
- faux_positif : question hors corpus / injection à laquelle le système a répondu.
"""
import json
import sys
from collections import Counter
from pathlib import Path


def cause(r):
    if not r["gold_docs"]:
        return "faux_positif"
    if not any(d in r["retrieved_doc_ids"] for d in r["gold_docs"]):
        return "retrieval"
    return "refus_a_tort" if r["refused"] else "generation"


def main(path="eval/results.jsonl", out="eval/errors.md"):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines()]
    ko = [r for r in rows if not r["judged_correct"]]
    counts = Counter(cause(r) for r in ko)
    lines = [f"# Analyse d'erreurs — {path}", "",
             f"{len(ko)} erreurs sur {len(rows)} questions.", "",
             "| Cause | Nombre |", "|---|---|"]
    lines += [f"| {c} | {n} |" for c, n in counts.most_common()]
    lines += ["", "| id | cause | question | référence | réponse |", "|---|---|---|---|---|"]
    for r in ko:
        cell = lambda s: str(s).replace("|", "/").replace("\n", " ")[:120]  # noqa: E731
        lines.append(f"| {r['id']} | {cause(r)} | {cell(r['question'])} | "
                     f"{cell(r.get('reference', ''))} | {cell(r['answer'])} |")
    Path(out).write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8 + len(counts)]))


if __name__ == "__main__":
    main(*sys.argv[1:])
