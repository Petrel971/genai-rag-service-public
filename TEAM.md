# Groupe 5 — répartition

| Part | Responsable | Fichiers | À l'oral (~2 min) |
|---|---|---|---|
| A · Données | Amine | `rag/data.py`, `DATA_CARD.md`, `eval/heldout_v1.jsonl`, `eval/heldout_v2.jsonl`, `eval/guardrail_fp.jsonl` | corpus, lecture des fiches, nettoyage, jeux de questions |
| B · Chunking + index | Manuel | `rag/index.py`, `eval/chunking_ablation.py`, `eval/dinum_baseline.py`, `tests/` | découpage par structure, tailles de chunk, baseline DINUM, tests |
| C · Recherche | Jean | `rag/retrieve.py`, `eval/retrieval_ablation.py`, `eval/metrics.py` | BM25 / dense / hybride / rerank, Recall, MRR, nDCG |
| D · Agent + démo | Lucas | `rag/agent.py`, `rag/llm.py`, `app.py` | agent, garde-fous, phrase citée vérifiée, démo live |
| E · Évaluation | Nathan | `eval/golden.jsonl`, `eval/run_eval.py`, `eval/judge.py`, `eval/stats.py`, `eval/compare.py`, `eval/errors.py` | protocole, juge, résultats v0 → v4, held-out, erreurs, risques |

## Ordre de passage à l'oral (10 min)
1. Amine : corpus, data card, lecture des fiches, jeux de questions
2. Manuel : chunking structuré, tailles de chunk, baseline DINUM, tests
3. Jean : recherche hybride, tableau BM25 / dense / hybride / rerank
4. Lucas : agent, garde-fous, démo live (vidéo de secours)
5. Nathan : protocole d'évaluation, résultats, held-out, analyse d'erreurs, risques

## Avant la soutenance
- **Étiquettes humaines** (Nathan et Lucas, 15 min) : remplir la colonne `human_label` de `eval/human_labels.csv` (yes / partially / no) **sans regarder les verdicts des juges**, puis lancer `uv run python eval/compare.py` : le κ juge/humain s'ajoute à `eval/comparison.md`.
- **Démo** : lancer `uv run streamlit run app.py` 5 minutes avant ; le premier chargement des modèles prend environ 30 s.
- Répéter l'oral une fois en entier, chrono en main (10 min).

Code freeze : mer 2/12 23:59, `git tag v1.0`.
