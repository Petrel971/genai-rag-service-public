"""Comparaison des retrievers (sans LLM) : BM25, dense, hybride, hybride + reranking.

uv run python eval/retrieval_ablation.py  → eval/retrieval_ablation.json
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rag.retrieve import search  # noqa: E402

qs = [json.loads(l) for l in Path("eval/golden.jsonl").read_text().splitlines()]
qs = [q for q in qs if q["gold_docs"]]
table = {}
for mode in ["bm25", "dense", "hybrid", "hybrid_rerank"]:
    r1 = r5 = mrr = 0.0
    t0 = time.perf_counter()
    for q in qs:
        ids = list(dict.fromkeys(h["doc_id"] for h in search(q["question"], k=10, mode=mode)))
        r1 += any(d in ids[:1] for d in q["gold_docs"])
        r5 += any(d in ids[:5] for d in q["gold_docs"])
        mrr += next((1 / (i + 1) for i, d in enumerate(ids) if d in q["gold_docs"]), 0)
    n = len(qs)
    table[mode] = {"recall@1": round(r1 / n, 3), "recall@5": round(r5 / n, 3),
                   "mrr@10": round(mrr / n, 3),
                   "ms_per_query": round(1000 * (time.perf_counter() - t0) / n)}
    print(mode, table[mode])
Path("eval/retrieval_ablation.json").write_text(json.dumps(table, indent=2))
