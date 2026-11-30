"""Partie C — recherche hybride BM25 + dense (fusion RRF) puis reranking cross-encoder."""
import json
import pickle
from functools import lru_cache

import numpy as np

from rag.index import EMBED_MODEL, INDEX_DIR, tokenize

RERANK_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
RRF_K = 60


@lru_cache(maxsize=1)
def _load():
    from sentence_transformers import CrossEncoder, SentenceTransformer
    chunks = [json.loads(l) for l in (INDEX_DIR / "chunks.jsonl").read_text().splitlines()]
    with open(INDEX_DIR / "bm25.pkl", "rb") as f:
        bm25 = pickle.load(f)
    dense = np.load(INDEX_DIR / "dense.npy")
    return chunks, bm25, dense, SentenceTransformer(EMBED_MODEL), CrossEncoder(RERANK_MODEL)


def search(query: str, k: int = 5, mode: str = "hybrid_rerank", pool: int = 30,
           doc_type: str | None = None) -> list[dict]:
    """mode : bm25 | dense | hybrid | hybrid_rerank. doc_type : filtre de métadonnées."""
    chunks, bm25, dense, emb_model, reranker = _load()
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
    a = ap.parse_args()
    for h in search(a.query, k=a.k, mode=a.mode):
        print(f"{h['score']:>8.3f}  [{h['doc_id']}] {h['title'][:70]}")
