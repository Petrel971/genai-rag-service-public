"""Partie A — sélection, nettoyage et reconstruction du corpus.

Source : AgentPublic/service-public (DINUM, Hugging Face, Licence Ouverte),
fichier `service-public-latest`. On garde les fiches « Particuliers » du thème
« Travail - Formation » (~548 fiches) et on reconstruit chaque fiche entière
à partir de ses sections, avec le chemin de titres de chaque section.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path("data/raw/service_public.parquet")
OUT = Path("data/corpus.jsonl")
THEME = "Travail - Formation"


def clean(text: str) -> str:
    text = text.replace(" ", " ").replace("’", "'")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def ctx_list(ctx) -> list[str]:
    if ctx is None or (isinstance(ctx, float) and np.isnan(ctx)):
        return []
    return [clean(str(c)) for c in list(ctx) if str(c).strip()]


def build_corpus() -> list[dict]:
    df = pd.read_parquet(RAW, columns=[
        "doc_id", "chunk_index", "audience", "theme", "title", "surtitle",
        "introduction", "url", "context", "text"])
    df = df[df.audience.str.contains("Particuliers")
            & df.theme.str.startswith(THEME)]
    docs = []
    for doc_id, g in df.sort_values("chunk_index").groupby("doc_id", sort=False):
        first = g.iloc[0]
        sections, seen = [], set()
        for _, r in g.iterrows():
            txt = clean(r.text)
            if not txt or txt in seen:  # sections dupliquées dans la source
                continue
            seen.add(txt)
            sections.append({"path": ctx_list(r.context), "text": txt})
        docs.append({
            "doc_id": doc_id,
            "title": clean(first.title),
            "type": first.surtitle,
            "url": first.url,
            "introduction": clean(first.introduction or ""),
            "sections": sections,
        })
    return docs


def sample(n: int = 20, seed: int = 0):
    """Affiche n fiches tirées au hasard (consigne : lire ses données avant de choisir le chunking)."""
    import random
    docs = [json.loads(l) for l in OUT.read_text().splitlines()]
    for d in random.Random(seed).sample(docs, n):
        first = d["sections"][0]["text"][:200].replace("\n", " ") if d["sections"] else ""
        print(f"[{d['doc_id']}] {d['type']} | {d['title']}\n    {len(d['sections'])} sections | {first}\n")


def main():
    import sys
    if "--sample" in sys.argv:
        return sample()
    docs = build_corpus()
    OUT.write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in docs) + "\n")
    lens = [sum(len(s["text"]) for s in d["sections"]) for d in docs]
    types = pd.Series([d["type"] for d in docs]).value_counts().to_dict()
    stats = {"n_docs": len(docs), "types": types,
             "chars_median": int(np.median(lens)), "chars_max": int(max(lens)),
             "sections_total": sum(len(d["sections"]) for d in docs)}
    Path("data/corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
