"""Partie B — chunking structuré + index (BM25 et dense) avec métadonnées.

Choix de chunking (justifié par la lecture des fiches) :
- les fiches sont organisées en situations (« Moins de 50 salariés », « CDD »...).
  Un chunk ne mélange jamais deux chemins de titres différents ;
- chaque chunk est préfixé par « titre > chemin » : sans ce contexte, une section
  comme « Non, le CSE n'a pas de budget. » est inutilisable ;
- sections courtes du même chemin fusionnées, sections longues coupées
  à ~MAX_CHARS caractères aux frontières de phrases, avec recouvrement.
"""
import json
import pickle
import re
import unicodedata
from pathlib import Path

import numpy as np

CORPUS = Path("data/corpus.jsonl")
INDEX_DIR = Path("data/index")
MAX_CHARS = 1200
OVERLAP = 200
EMBED_MODEL = "intfloat/multilingual-e5-small"

STOP = set("""le la les un une des du de d l et ou a au aux en dans par pour sur
avec sans ce cet cette ces que qui quoi est sont etre se sa son ses il elle ils
on vous nous je tu ne pas plus y ce s n qu c j m t""".split())


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return [w for w in re.findall(r"[a-z0-9]+", text) if w not in STOP]


def split_long(text: str) -> list[str]:
    if len(text) <= MAX_CHARS:
        return [text]
    sents = re.split(r"(?<=[.!?:])\s+", text)
    parts, cur = [], ""
    for s in sents:
        if cur and len(cur) + len(s) > MAX_CHARS:
            parts.append(cur.strip())
            cur = cur[-OVERLAP:] + " "  # recouvrement
        cur += s + " "
    if cur.strip():
        parts.append(cur.strip())
    return parts


def chunk_doc(doc: dict) -> list[dict]:
    groups = []  # fusion des sections consécutives de même chemin
    for s in doc["sections"]:
        if groups and groups[-1]["path"] == s["path"] and \
                len(groups[-1]["text"]) + len(s["text"]) < MAX_CHARS:
            groups[-1]["text"] += "\n" + s["text"]
        else:
            groups.append({"path": s["path"], "text": s["text"]})
    chunks = []
    for g in groups:
        header = " > ".join([doc["title"], *g["path"]])
        for piece in split_long(g["text"]):
            chunks.append({
                "chunk_id": f"{doc['doc_id']}_{len(chunks)}",
                "doc_id": doc["doc_id"], "title": doc["title"],
                "url": doc["url"], "type": doc["type"],
                "path": g["path"], "text": f"{header}\n{piece}"})
    return chunks


def build(max_chars: int | None = None, overlap: int | None = None):
    """Construit l'index. max_chars / overlap permettent de tester d'autres tailles de chunk."""
    global MAX_CHARS, OVERLAP
    MAX_CHARS = max_chars or MAX_CHARS
    OVERLAP = overlap if overlap is not None else OVERLAP
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    docs = [json.loads(l) for l in CORPUS.read_text().splitlines()]
    chunks = [c for d in docs for c in chunk_doc(d)]
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
    model = SentenceTransformer(EMBED_MODEL)
    emb = model.encode(["passage: " + c["text"] for c in chunks], batch_size=64,
                       normalize_embeddings=True, show_progress_bar=True)
    np.save(INDEX_DIR / "dense.npy", emb.astype(np.float32))
    with open(INDEX_DIR / "bm25.pkl", "wb") as f:
        pickle.dump(bm25, f)
    (INDEX_DIR / "chunks.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n")
    lens = [len(c["text"]) for c in chunks]
    (INDEX_DIR / "config.json").write_text(json.dumps(
        {"max_chars": MAX_CHARS, "overlap": OVERLAP, "embed_model": EMBED_MODEL,
         "n_chunks": len(chunks)}, indent=2))
    print(f"{len(chunks)} chunks, longueur médiane {int(np.median(lens))} car., max {max(lens)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chars", type=int, default=None)
    ap.add_argument("--overlap", type=int, default=None)
    a = ap.parse_args()
    build(a.max_chars, a.overlap)
