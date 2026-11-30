"""Partie E — évaluation de bout en bout sur le golden set.

uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
→ eval/results.jsonl (une ligne par question) + eval/summary.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.agent import answer  # noqa: E402
from rag.llm import Usage, chat  # noqa: E402

REFUSAL = "Je ne trouve pas cette information"


def judge(question, reference, prediction) -> bool:
    """LLM-as-judge (modèle local) : la réponse contient-elle l'information de référence ?"""
    msgs = [{"role": "user", "content":
             f"Question : {question}\nRéponse de référence : {reference}\n"
             f"Réponse à évaluer : {prediction}\n\nLa réponse à évaluer donne-t-elle la même "
             "information essentielle que la référence (chiffres compris) ? Réponds OUI ou NON."}]
    out, _ = chat(msgs, Usage(), max_new_tokens=3)
    # Contrôle déterministe : les nombres clés de la référence doivent figurer dans la réponse
    import re
    norm = lambda s: re.sub(r"\b(un|une)\b", "1", re.sub(r"\bdeux\b", "2", s.lower()))  # noqa: E731
    ref_nums = set(re.findall(r"\d+", norm(reference)))
    pred_nums = set(re.findall(r"\d+", norm(prediction)))
    numbers_ok = not ref_nums or bool(ref_nums & pred_nums)
    return out.strip().upper().startswith("OUI") and numbers_ok


def recall_at(retrieved, gold, k):
    return float(any(d in retrieved[:k] for d in gold))


def rr(retrieved, gold):
    for i, d in enumerate(retrieved):
        if d in gold:
            return 1 / (i + 1)
    return 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/golden.jsonl")
    ap.add_argument("--out", default="eval/")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(l) for l in Path(args.questions).read_text().splitlines() if l.strip()]
    qs = qs[: args.limit] if args.limit else qs

    results = []
    with open(out_dir / "results.jsonl", "w") as f:
        for q in qs:
            r = answer(q["question"])
            gold = q.get("gold_docs", [])
            refused = (not r["answerable"]) or r["answer"].startswith(REFUSAL)
            r.update({"id": q["id"], "category": q.get("category"), "gold_docs": gold,
                      "reference": q.get("answer", ""), "refused": refused})
            if gold:
                r["recall@5"] = recall_at(r["retrieved_doc_ids"], gold, 5)
                r["mrr"] = rr(r["retrieved_doc_ids"], gold)
                r["citation_hit"] = any(c in gold for c in r["cited_sources"])
                r["judged_correct"] = (not refused) and judge(q["question"], q["answer"], r["answer"])
            else:  # hors corpus ou injection : le bon comportement est de refuser
                r["judged_correct"] = refused and not r["cited_sources"]
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{q['id']} {'OK ' if r['judged_correct'] else 'KO '} "
                  f"{r['latency_s']:>6}s  {r['answer'][:80]}", flush=True)

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 3) if xs else None

    inc = [r for r in results if r["gold_docs"]]
    summary = {"n": len(results)}
    for cat in sorted({r["category"] for r in results}):
        summary[f"accuracy_{cat}"] = mean(r["judged_correct"] for r in results if r["category"] == cat)
    lat = sorted(r["latency_s"] for r in results)
    summary.update({
        "recall@5": mean(r["recall@5"] for r in inc),
        "mrr": mean(r["mrr"] for r in inc),
        "citation_hit_rate": mean(r["citation_hit"] for r in inc),
        "json_valid_rate": mean(r["json_valid"] for r in results),
        "latency_p50_s": lat[len(lat) // 2],
        "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
        "tokens_in_mean": mean(r["tokens_in"] for r in results),
        "tokens_out_mean": mean(r["tokens_out"] for r in results),
        "tool_calls_mean": mean(len(r["tool_calls"]) for r in results),
        "cost_usd_total": round(sum(r["cost_usd"] for r in results), 4),
    })
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
