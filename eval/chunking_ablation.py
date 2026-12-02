"""Ablation de la taille des chunks : 600 / 1 200 / 2 000 caractères (recouvrement ~1/6).

uv run python eval/chunking_ablation.py
→ data/index_<taille>/ (non versionnés) + eval/chunking_ablation.json
Recherche seule (sans LLM), en dense et en hybride + reranking, sur le golden set et le
held-out n°1. Le cours S5 conseille 300–800 tokens : 1 200 caractères ≈ 300 tokens.
"""
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.retrieval_ablation import evaluate, load  # noqa: E402

CONFIGS = [(600, 100), (1200, 200), (2000, 330)]
SETS = ["eval/golden.jsonl", "eval/heldout_v1.jsonl"]


def main():
    out = {}
    for max_chars, overlap in CONFIGS:
        d = Path(f"data/index_{max_chars}")
        if not (d / "chunks.jsonl").exists():
            subprocess.run([sys.executable, "-m", "rag.index", "--max-chars", str(max_chars),
                            "--overlap", str(overlap), "--out", str(d)], check=True)
        cfg = json.loads((d / "config.json").read_text())
        row = {"overlap": overlap, "n_chunks": cfg["n_chunks"],
               "chars_median": cfg.get("chars_median")}
        for path in SETS:
            for mode in ["dense", "hybrid_rerank"]:
                row[f"{Path(path).stem}/{mode}"] = evaluate(load(path), mode, str(d))
        out[str(max_chars)] = row
        print(max_chars, json.dumps(row), flush=True)
    Path("eval/chunking_ablation.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
