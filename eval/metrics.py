"""Métriques de recherche (cours S5 et S8), au niveau des fiches.

Recall@k : la bonne fiche est-elle dans les k premières ? MRR : à quel rang arrive la
première bonne fiche ? nDCG@k : récompense les bonnes fiches classées tôt (1 au rang 1,
0,63 au rang 2, 0,5 au rang 3…). Sans LLM : déterministes, à relancer à chaque changement.
"""
import math


def dedupe(ids):
    return list(dict.fromkeys(ids))


def recall_at(retrieved, gold, k):
    return float(any(d in dedupe(retrieved)[:k] for d in gold))


def rr(retrieved, gold):
    for i, d in enumerate(dedupe(retrieved)):
        if d in gold:
            return 1 / (i + 1)
    return 0.0


def ndcg_at(retrieved, gold, k=5):
    """nDCG@k à pertinence binaire (une fiche comptée une fois)."""
    ids = dedupe(retrieved)[:k]
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ids) if d in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(set(gold)), k)))
    return dcg / ideal if ideal else 0.0
