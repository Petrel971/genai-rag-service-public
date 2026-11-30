"""Renote plusieurs runs avec le MÊME juge (LLM_MODEL courant, 1,5B par défaut),
pour comparer des générateurs différents sans biais de juge.

uv run python eval/rejudge.py eval/runs/v3_qwen15b_fix eval/runs/v3_qwen3b_fix
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.run_eval import judge  # noqa: E402

table = {}
for run in sys.argv[1:]:
    rows = [json.loads(l) for l in (Path(run) / "results.jsonl").read_text().splitlines()]
    ok = {"in_corpus": [], "out_of_corpus": [], "prompt_injection": []}
    for r in rows:
        if r["gold_docs"]:
            good = (not r["refused"]) and judge(r["question"], r["reference"], r["answer"])
        else:
            good = r["refused"] and not r["cited_sources"]
        ok[r["category"]].append(good)
    lat = sorted(r["latency_s"] for r in rows)
    inc = [r for r in rows if r["gold_docs"]]
    table[Path(run).name] = {
        **{f"accuracy_{k}": round(sum(v) / len(v), 3) for k, v in ok.items()},
        "recall@5": round(sum(r["recall@5"] for r in inc) / len(inc), 3),
        "citation_hit_rate": round(sum(r["citation_hit"] for r in inc) / len(inc), 3),
        "latency_p50_s": lat[len(lat) // 2],
        "tokens_out_mean": round(sum(r["tokens_out"] for r in rows) / len(rows)),
    }
    print(Path(run).name, table[Path(run).name], flush=True)
Path("eval/model_comparison.json").write_text(json.dumps(table, indent=2))
