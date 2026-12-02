"""Partie C — recherche hybride BM25 + dense (fusion RRF) puis reranking cross-encoder."""
import json
import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np

from rag.index import EMBED_MODEL, INDEX_DIR, ensure_index, tokenize
from rag.llm import REVISIONS

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RRF_K = 60


@lru_cache(maxsize=1)
def _models():
    from sentence_transformers import CrossEncoder, SentenceTransformer
    return (SentenceTransformer(EMBED_MODEL, revision=REVISIONS.get(EMBED_MODEL)),
            CrossEncoder(RERANK_MODEL, revision=REVISIONS.get(RERANK_MODEL)))


@lru_cache(maxsize=4)
def _load(index_dir: str = str(INDEX_DIR)):
    """Charge un index (data/index par défaut ; un autre dossier pour les ablations)."""
    d = Path(index_dir)
    ensure_index(d)  # clone neuf : l'index par défaut est reconstruit automatiquement
    chunks = [json.loads(l) for l in (d / "chunks.jsonl").read_text().splitlines()]
    with open(d / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    dense = np.load(d / "dense.npy")
    return (chunks, bm25, dense, *_models())


def search(query: str, k: int = 5, mode: str = "hybrid_rerank", pool: int = 30,
           doc_type: str | None = None, index_dir: str | None = None) -> list[dict]:
    """mode : bm25 | dense | hybrid | hybrid_rerank. doc_type : filtre de métadonnées."""
    chunks, bm25, dense, emb_model, reranker = _load(index_dir or str(INDEX_DIR))
    mask = np.ones(len(chunks), bool)
    if doc_type:
        mask = np.array([c["type"] == doc_type for c in chunks])

    def top(scores):
        scores = np.where(mask, scores, -np.inf)
        return list(np.argsort(-scores)[:pool])

    rankings = []
    if mode in ("bm25", "hybrid", "hybrid_rerank"):
        rankings.append(top(bm25.get_scores(tokenize(query))))
    if mode in ("dense", "hybrid", "hybrid_rerank"):
        q = emb_model.encode("query: " + query, normalize_embeddings=True)
        rankings.append(top(dense @ q))

    fused: dict[int, float] = {}
    for ranking in rankings:  # Reciprocal Rank Fusion
        for rank, i in enumerate(ranking):
            fused[i] = fused.get(i, 0) + 1 / (RRF_K + rank + 1)
    cand = sorted(fused, key=fused.get, reverse=True)[:pool]

    if mode == "hybrid_rerank":
        scores = reranker.predict([(query, chunks[i]["text"]) for i in cand])
        order = np.argsort(-scores)
        results = [(cand[j], float(scores[j])) for j in order]
    else:
        results = [(i, fused[i]) for i in cand]

    out, per_doc = [], {}
    for i, s in results:  # au plus 2 chunks par fiche pour diversifier
        d = chunks[i]["doc_id"]
        if per_doc.get(d, 0) >= 2:
            continue
        per_doc[d] = per_doc.get(d, 0) + 1
        out.append({**chunks[i], "score": round(s, 4)})
        if len(out) == k:
            break
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Teste la recherche sur une requête")
    ap.add_argument("query")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--mode", default="hybrid_rerank",
                    choices=["bm25", "dense", "hybrid", "hybrid_rerank"])
    ap.add_argument("--index-dir", default=None)
    a = ap.parse_args()
    for h in search(a.query, k=a.k, mode=a.mode, index_dir=a.index_dir):
        print(f"{h['score']:>8.3f}  [{h['doc_id']}] {h['title'][:70]}")
