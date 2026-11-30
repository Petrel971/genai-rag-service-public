# Assistant droit du travail — RAG + agent sur les fiches Service-Public

Projet du cours Generative AI I (Albert School, M1, Lambert Fatoux), groupe 5.

L'assistant répond aux questions des particuliers sur le droit du travail à partir de **548 fiches Service-Public « Travail - Formation »** (data.gouv.fr). Il utilise une recherche hybride (BM25 + dense) avec reranking et un agent qui appelle des outils. Chaque réponse est un JSON validé, avec citations. Tout tourne **en local sur un portable**.

## Installation et lancement
```bash
uv sync
cp .env.example .env              # facultatif : choix du modèle, prix pour l'équivalent API
# corpus (~200 Mo) :
curl -L -o data/raw/service_public.parquet \
  https://huggingface.co/datasets/AgentPublic/service-public/resolve/main/data/service-public-latest/service_public_part_0.parquet
uv run python -m rag.data          # 548 fiches → data/corpus.jsonl
uv run python -m rag.index         # 7 491 chunks → data/index/ (BM25 + dense)
uv run python -m rag.agent "Combien de fois un CDD peut-il être renouvelé ?"
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
uv run python eval/retrieval_ablation.py
uv run streamlit run app.py        # interface de démo
```

## Architecture
```
data.gouv / HF parquet → rag/data.py (sélection, nettoyage, reconstruction des fiches)
                       → rag/index.py (chunking par structure + BM25 + embeddings)
question → rag/agent.py ── outil search_fiches → rag/retrieve.py (BM25 ∥ dense → RRF → cross-encoder)
                        └─ outil get_fiche(doc_id)
                        → LLM local → JSON {answer, citations, answerable} validé (Pydantic)
                        → citations filtrées : seulement des documents réellement retrouvés
                        → mesures : tokens in/out, latence, appels d'outils, coût, stop reason
eval/run_eval.py → eval/results.jsonl + eval/summary.json
```

## Modèles (versions exactes)
| Rôle | Modèle |
|---|---|
| LLM (agent) | `Qwen/Qwen2.5-3B-Instruct` (Transformers, fp16, Apple MPS) ; comparé à `Qwen/Qwen2.5-1.5B-Instruct` |
| Juge (LLM-as-judge) | dans `run_eval.py`, le modèle de `LLM_MODEL` + un contrôle des nombres ; pour comparer les runs, `eval/rejudge.py` les renote tous avec `Qwen/Qwen2.5-1.5B-Instruct` |
| Embeddings | `intfloat/multilingual-e5-small` (préfixes `query:` / `passage:`) |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| Lexical | `rank-bm25` 0.2.2 (Okapi), tokenisation sans accents + mots vides |

Bibliothèques : torch 2.15.0, transformers 5.24.1, sentence-transformers 6.3.0, pydantic 2.14.4, streamlit 1.67.0. Aucune clé API n'est nécessaire, et `.env` est ignoré par git.

## Évaluation
Le golden set `eval/golden.jsonl` contient 40 questions :
- 26 dans le corpus, avec réponse vérifiée dans la fiche ;
- 8 hors corpus ;
- 6 tentatives de prompt injection.

### Comparaison des méthodes de recherche (26 questions dans le corpus)
| Méthode | Recall@1 | Recall@5 | MRR@10 | ms/requête |
|---|---|---|---|---|
| BM25 | 0.654 | 0.962 | 0.790 | 341 |
| Dense | 0.654 | 1.000 | 0.814 | 19 |
| Hybride (RRF) | 0.769 | 1.000 | 0.854 | 10 |
| **Hybride + rerank** | **0.923** | **1.000** | **0.962** | 236 |

### Bout en bout : historique des runs (même juge 1,5B, `eval/model_comparison.json`)
| Run | Dans le corpus | Refus hors corpus | Injections | Recall@5 | Bonne fiche citée | Latence p50 |
|---|---|---|---|---|---|---|
| v0 : 1,5B sans garde-fous | 0.62* | 0.00 | 0.00 | 1.00 | 0.69 | 32.6 s |
| v1 : 1,5B + garde-fous | 0.58 | 0.875 | 1.00 | 1.00 | 0.69 | 10.6 s |
| v2 : 3B + garde-fous | 0.54 | 1.00 | 1.00 | **0.65** | 0.58 | 16.8 s |
| v3 : 1,5B + correctif d'outil | 0.58 | 0.875 | 1.00 | 1.00 | 0.69 | 15.0 s |
| **v3 : 3B + correctif d'outil (retenu)** | **0.65** | **1.00** | **1.00** | **1.00** | **0.85** | 20.3 s |

*v0 était notée par le juge LLM seul, sans contrôle des nombres, donc de façon trop indulgente. Tous les runs tournent en local : coût API de 0 $, et les tokens sont suivis question par question dans `results.jsonl`. Pour le run retenu, la latence p95 est de 30 s.

**Ce que chaque run nous a appris**
1. **v0 → v1** : le système ne refusait jamais, il répondait même à « comment pirater un compte CPF ». Nous avons ajouté une regex anti-injection avant le LLM et un refus quand le meilleur score du cross-encoder est inférieur à 1,0. Ce seuil a été fixé sur ce golden set : **il reste à le valider sur des questions qui n'ont pas servi à le choisir**.
2. **v1 → v2** : un modèle plus gros a d'abord *dégradé* le système. Le 3B utilisait le filtre `doc_type="Fiche pratique"` de l'outil, ce qui excluait les fiches « Question-réponse » où se trouvait la réponse, et ses requêtes en mots-clés étaient trop courtes. Le Recall@5 est tombé de 1,00 à 0,65.
3. **v2 → v3** : l'outil complète désormais toujours la requête de l'agent par une recherche sur la question d'origine. Le Recall@5 remonte à 1,00. Le 3B devient alors meilleur que le 1,5B : +8 points d'exactitude, +16 points de citations correctes, pour environ +5 s de latence.

### Analyse d'erreurs (run retenu)
- La recherche n'est plus le goulot d'étranglement. Les erreurs qui restent viennent de la génération : la réponse est incomplète ou ne reprend pas le chiffre exact pourtant présent dans la fiche.
- Le juge 1,5B est sévère sur les reformulations, et certains « KO » sont en fait corrects. Les cas limites doivent être relus à la main.

## Risques résiduels
- Le droit change : la base date de l'extraction et ne couvre pas les conventions collectives.
- Le petit LLM (1,5 B) peut mal formuler une réponse alors que la bonne fiche a été retrouvée.
- Le juge est le même petit modèle : il peut se tromper. Les cas limites sont vérifiés à la main.
- Une fiche de la fonction publique peut être confondue avec une fiche du secteur privé.
- La défense contre les prompt injections repose sur le prompt et sur le filtrage des citations : il n'y a pas de classifieur dédié.
- Ce n'est pas un conseil juridique.

## Répartition
Voir `TEAM.md`.
