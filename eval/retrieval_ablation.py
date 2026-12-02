"""Comparaison des retrievers (sans LLM) : BM25, dense, hybride, hybride + reranking.

uv run python eval/retrieval_ablation.py --questions eval/golden.jsonl eval/heldout_v1.jsonl
→ eval/retrieval_ablation.json : Recall@1/3/5, MRR@10, nDCG@5 et ms par requête,
pour chaque jeu de questions (questions dans le corpus seulement).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import ndcg_at, recall_at, rr  # noqa: E402
from rag.retrieve import search  # noqa: E402

MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def load(path):
    qs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [q for q in qs if q["gold_docs"]]


def evaluate(qs, mode, index_dir=None):
    m = {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr@10": 0.0, "ndcg@5": 0.0}
    t0 = time.perf_counter()
    for q in qs:
        ids = [h["doc_id"] for h in search(q["question"], k=10, mode=mode, index_dir=index_dir)]
        g = q["gold_docs"]
        m["recall@1"] += recall_at(ids, g, 1)
        m["recall@3"] += recall_at(ids, g, 3)
        m["recall@5"] += recall_at(ids, g, 5)
        m["mrr@10"] += rr(ids, g)
        m["ndcg@5"] += ndcg_at(ids, g, 5)
    n = len(qs)
    return {"n": n, **{k: round(v / n, 3) for k, v in m.items()},
            "ms_per_query": round(1000 * (time.perf_counter() - t0) / n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", nargs="+", default=["eval/golden.jsonl"])
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--index-dir", default=None)
    ap.add_argument("--out", default="eval/retrieval_ablation.json")
    a = ap.parse_args()
    table = {}
    for path in a.questions:
        qs = load(path)
        table[Path(path).stem] = {}
        for mode in a.modes:
            table[Path(path).stem][mode] = evaluate(qs, mode, a.index_dir)
            print(Path(path).stem, mode, table[Path(path).stem][mode], flush=True)
    Path(a.out).write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
