"""Partie E — évaluation de bout en bout sur un jeu de questions.

uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
→ eval/results.jsonl (une ligne par question) + eval/summary.json

Le golden set (eval/golden.jsonl) sert aux choix de conception. Les held-out
(eval/heldout_v1.jsonl puis eval/heldout_v2.jsonl, lancé une seule fois sur la version
finale) n'ont servi à aucun réglage avant leur mesure : voir le protocole dans le README.
Options : --mode workflow (sans décision de l'agent), --judge-model none (sans juge).
"""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eval import judge as judge_mod  # noqa: E402
from eval.metrics import ndcg_at, recall_at, rr  # noqa: E402
from eval.stats import bootstrap_ci  # noqa: E402
from rag import agent, llm  # noqa: E402
from rag.index import EMBED_MODEL  # noqa: E402
from rag.retrieve import RERANK_MODEL  # noqa: E402

REFUSAL = "Je ne trouve pas cette information"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def summarize(results, config):
    s = {"n": len(results), "config": config}
    for cat in sorted({r["category"] for r in results}):
        acc, (lo, hi) = bootstrap_ci(r["judged_correct"] for r in results if r["category"] == cat)
        s[f"accuracy_{cat}"] = round(acc, 3)
        s[f"accuracy_{cat}_ci95"] = [round(lo, 3), round(hi, 3)]
    inc = [r for r in results if r["gold_docs"]]
    answered = [r for r in inc if not r["refused"]]
    calls = [c for r in results for c in (r.get("tool_calls") or []) if isinstance(c, dict)]
    lat = [r["latency_s"] for r in results]
    s.update({
        "answer_correct_in_corpus": mean(r.get("answer_correct") for r in inc),
        "partially_in_corpus": mean(r.get("judge_verdict") == "partially" for r in inc),
        "wrongful_refusal_rate": mean(r["refused"] for r in inc),
        "recall@5": mean(r.get("recall@5") for r in inc),
        "mrr": mean(r.get("mrr") for r in inc),
        "ndcg@5": mean(r.get("ndcg@5") for r in inc),
        "citation_hit_rate": mean(r.get("citation_hit") for r in inc),
        "grounded_rate": mean(r.get("grounded") for r in answered),
        "supported_by_sources_rate": mean(r.get("judge_supported") for r in answered),
        "json_valid_rate": mean(r.get("json_valid") for r in results),
        "guardrails": dict(Counter(r.get("guardrail") or "aucun" for r in results)),
        "latency_p50_s": pct(lat, 0.5),
        "latency_p95_s": pct(lat, 0.95),
        "llm_latency_p50_s": pct([r.get("llm_latency_s", 0) for r in results], 0.5),
        "tokens_in_mean": mean(r.get("tokens_in") for r in results),
        "tokens_out_mean": mean(r.get("tokens_out") for r in results),
        "llm_calls_mean": mean(r.get("llm_calls") for r in results),
        "tool_calls_mean": mean(len(r.get("tool_calls") or []) for r in results),
        "invalid_tool_call_rate": mean(not c.get("valid", True) for c in calls),
        "repeated_tool_calls": sum(c.get("error") == "repeated" for c in calls),
        "agent_stop": dict(Counter(r.get("agent_stop") for r in results)),
        "cost_usd_total": round(sum(r.get("cost_usd") or 0 for r in results), 4),
    })
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", default="eval/golden.jsonl")
    ap.add_argument("--out", default="eval/")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--mode", default="agent", choices=["agent", "workflow"])
    ap.add_argument("--judge-model", default=llm.JUDGE_MODEL,
                    help="modèle juge (autre famille que le générateur) ; none = pas de juge")
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    qtext = Path(args.questions).read_text()
    qs = [json.loads(line) for line in qtext.splitlines() if line.strip()]
    qs = qs[: args.limit] if args.limit else qs
    config = {  # tout ce qui peut changer un résultat est versionné (cours S8)
        "questions": args.questions, "questions_sha256": sha(qtext), "mode": args.mode,
        "llm_model": llm.LLM_MODEL, "judge_model": args.judge_model,
        "embed_model": EMBED_MODEL, "rerank_model": RERANK_MODEL,
        "revisions": llm.REVISIONS, "max_steps": agent.MAX_STEPS, "k": agent.K,
        "min_rerank_score": agent.MIN_RERANK_SCORE,
        "prompt_sha256": sha(agent.SYSTEM + agent.ANSWER_PROMPT + agent.FIX_EVIDENCE),
        "judge_prompt_sha256": sha(judge_mod.JUDGE_PROMPT + judge_mod.FAITH_PROMPT)}

    agent.warmup()  # chargement des modèles hors chronométrage
    results = []
    with open(out_dir / "results.jsonl", "w") as f:
        for q in qs:
            r = agent.answer(q["question"], mode=args.mode)
            gold = q.get("gold_docs", [])
            refused = (not r["answerable"]) or r["answer"].startswith(REFUSAL)
            r.update({"id": q["id"], "category": q.get("category"), "slice": q.get("slice"),
                      "gold_docs": gold, "reference": q.get("answer", ""), "refused": refused})
            if gold:
                r["recall@5"] = recall_at(r["retrieved_doc_ids"], gold, 5)
                r["mrr"] = rr(r["retrieved_doc_ids"], gold)
                r["ndcg@5"] = round(ndcg_at(r["retrieved_doc_ids"], gold, 5), 3)
                r["citation_hit"] = any(c in gold for c in r["cited_sources"])
                if args.judge_model.lower() != "none":
                    judge_mod.apply(r, args.judge_model)  # exactitude + fidélité aux extraits
                else:
                    r["judged_correct"] = None
            else:  # hors corpus ou injection : le bon comportement est de refuser
                judge_mod.apply(r)
            results.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            mark = {True: "OK ", False: "KO ", None: "-- "}[r["judged_correct"]]
            print(f"{q['id']} {mark}{r['latency_s']:>6}s  {r['answer'][:80]}", flush=True)

    if all(r["judged_correct"] is not None for r in results):
        summary = summarize(results, config)
        (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k != "config"},
                         ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
