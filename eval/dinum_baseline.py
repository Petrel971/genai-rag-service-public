"""Baseline DINUM : le découpage fourni avec le jeu de données (colonne chunk_text) contre
le nôtre, avec le même embedder (e5-small), le même BM25 et le même reranker.

uv run python eval/dinum_baseline.py → data/index_dinum/ (non versionné) + eval/dinum_baseline.json

On isole ainsi le choix du découpage. Les embeddings bge-m3 fournis par la DINUM ne sont pas
comparés : il faudrait télécharger bge-m3 (environ 2,3 Go) pour encoder les questions, et ce
modèle de 568 M de paramètres est plus lent en local que e5-small (118 M).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.retrieval_ablation import evaluate, load  # noqa: E402
from rag.index import CORPUS, EMBED_MODEL, INDEX_DIR, tokenize  # noqa: E402
from rag.llm import REVISIONS  # noqa: E402

RAW = Path("data/raw/service_public.parquet")
OUT = Path("data/index_dinum")
SETS = ["eval/golden.jsonl", "eval/heldout_v1.jsonl"]


def build():
    import pyarrow.parquet as pq
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer
    ids = {json.loads(line)["doc_id"] for line in CORPUS.read_text().splitlines()}
    t = pq.read_table(RAW, columns=["chunk_id", "doc_id", "title", "surtitle", "url",
                                    "chunk_text"]).to_pandas()
    t = t[t["doc_id"].isin(ids)]
    chunks = [{"chunk_id": r.chunk_id, "doc_id": r.doc_id, "title": r.title, "url": r.url,
               "type": r.surtitle, "path": [], "text": r.chunk_text} for r in t.itertuples()]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "bm25.pkl", "wb") as f:
        pickle.dump(BM25Okapi([tokenize(c["text"]) for c in chunks]), f)
    model = SentenceTransformer(EMBED_MODEL, revision=REVISIONS.get(EMBED_MODEL))
    emb = model.encode(["passage: " + c["text"] for c in chunks], batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True)
    np.save(OUT / "dense.npy", emb.astype(np.float32))
    (OUT / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n")
    lens = [len(c["text"]) for c in chunks]
    (OUT / "config.json").write_text(json.dumps(
        {"source": "DINUM chunk_text", "embed_model": EMBED_MODEL, "n_docs": len(ids),
         "n_chunks": len(chunks), "chars_median": int(np.median(lens))}, indent=2))


def main():
    if not (OUT / "chunks.jsonl").exists():
        build()
    out = {}
    for name, d in [("dinum", OUT), ("notre_decoupage", INDEX_DIR)]:
        chunks = [json.loads(line) for line in (d / "chunks.jsonl").read_text().splitlines()]
        out[name] = {"n_chunks": len(chunks),
                     "chars_median": int(np.median([len(c["text"]) for c in chunks]))}
        for path in SETS:
            for mode in ["bm25", "dense", "hybrid_rerank"]:
                out[name][f"{Path(path).stem}/{mode}"] = evaluate(load(path), mode, str(d))
        print(name, json.dumps(out[name]), flush=True)
    Path("eval/dinum_baseline.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
