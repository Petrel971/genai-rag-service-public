# Groupe 5 — répartition (à valider par le groupe)

| Part | Responsable | Fichiers | À l'oral (~2 min) |
|---|---|---|---|
| A · Données | à définir | `rag/data.py`, `DATA_CARD.md` | corpus, analyse rapide, nettoyage |
| B · Chunking + index | à définir | `rag/index.py` | choix du chunking, embeddings |
| C · Recherche | à définir | `rag/retrieve.py`, `eval/retrieval_ablation.py` | BM25 vs dense vs hybride vs rerank |
| D · Agent + démo | Lucas | `rag/agent.py`, `rag/llm.py`, `app.py` | architecture et démo live |
| E · Évaluation | à définir | `eval/golden.jsonl`, `eval/run_eval.py` | résultats, erreurs, risques |

## Ce qui reste à faire par chacun (mar 1/12 – mer 2/12)
- A : relire 20 fiches au hasard, compléter la data card (graphique de longueur des fiches).
- B : tester 2 tailles de chunk (600 / 1200) avec `retrieval_ablation.py`.
- C : tester k du pool, filtre `doc_type`, éventuellement bge-m3 DINUM comme baseline.
- D : comparer Qwen2.5-1.5B et 3B (qualité / latence), enregistrer la démo.
- E : analyser les erreurs de `eval/results.jsonl`, ajouter des questions difficiles.

Commits : chacun commit ses propres fichiers avec sa vraie date (pas d'antidatage).
Code freeze : mer 2/12 23:59, `git tag v1.0`.
