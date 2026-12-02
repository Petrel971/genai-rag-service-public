# Assistant droit du travail — RAG + agent sur les fiches Service-Public

Projet du cours Generative AI I (Albert School, M1, Lambert Fatoux), groupe 5.

L'assistant répond aux questions des particuliers sur le droit du travail à partir de **548 fiches Service-Public « Travail - Formation »** (data.gouv.fr). Il combine une recherche hybride (BM25 + dense) avec reranking et un agent qui appelle des outils. Chaque réponse est un JSON validé qui cite ses fiches **et une phrase copiée mot pour mot d'un extrait lu, vérifiée par le code**. Si la réponse n'est pas dans les fiches, l'assistant le dit. Tout tourne **en local sur un portable**, sans clé API.

## Installation et lancement
```bash
uv sync
cp .env.example .env              # facultatif : modèles, prix pour l'équivalent API
uv run python -m rag.agent "Combien de fois un CDD peut-il être renouvelé ?"
uv run streamlit run app.py        # interface de démo
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/
uv run python -m unittest discover tests
```
`data/corpus.jsonl` (les 548 fiches nettoyées) est versionné. L'index (`data/index/`) ne l'est pas : il est construit automatiquement au premier appel, en 1 à 2 minutes. Les modèles sont téléchargés depuis Hugging Face au premier lancement, à la révision figée dans `rag/llm.py`.

Pour tout reconstruire depuis la source :
```bash
curl -L -o data/raw/service_public.parquet \
  https://huggingface.co/datasets/AgentPublic/service-public/resolve/main/data/service-public-latest/service_public_part_0.parquet
uv run python -m rag.data          # 548 fiches → data/corpus.jsonl
uv run python -m rag.index         # 7 491 chunks → data/index/ (BM25 + dense)
```

Évaluation complète (environ 1 h en local) :
```bash
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/runs/v4_golden/
uv run python eval/run_eval.py --questions eval/golden.jsonl --out eval/runs/v4_workflow_golden/ --mode workflow
uv run python eval/run_eval.py --questions eval/heldout_v2.jsonl --out eval/runs/v4_heldout2/
uv run python eval/judge.py eval/runs/v4_golden/results.jsonl --model Qwen/Qwen2.5-3B-Instruct   # second juge
uv run python eval/compare.py          # historique, écarts appariés, accord entre juges → eval/comparison.md
uv run python eval/errors.py eval/runs/v4_golden/results.jsonl   # analyse d'erreurs → eval/errors.md
uv run python eval/retrieval_ablation.py --questions eval/golden.jsonl eval/heldout_v1.jsonl
uv run python eval/chunking_ablation.py   # 600 / 1 200 / 2 000 caractères
uv run python eval/dinum_baseline.py      # découpage DINUM contre le nôtre (demande le parquet)
```

## Architecture
```
data.gouv / HF parquet → rag/data.py  (sélection, nettoyage, reconstruction des fiches)
                       → rag/index.py (chunking par structure + BM25 + embeddings e5-small)

question → garde-fou 1 : regex d'injection ............................ refus sans appel au LLM
         → garde-fou 2 : score du reranker de la question seule < −4 ... refus sans appel au LLM
         → agent (2 tours au plus) : search_fiches(query, doc_type) / get_fiche(doc_id)
             · arguments validés par un schéma Pydantic avant exécution ;
               appel inconnu, invalide ou répété → renvoyé au modèle comme erreur et compté
             · search_fiches complète toujours la requête de l'agent par la question d'origine
             · rag/retrieve.py : BM25 ∥ dense → RRF (k = 60) → 30 candidats → cross-encoder
               → 5 extraits, 2 par fiche au plus
         → réponse JSON {evidence, answer, citations, answerable} validée par Pydantic
             · le début « {"evidence": " » est imposé : le modèle ne peut pas sortir du JSON
         → contrôle par le code : evidence doit figurer mot pour mot dans un extrait lu
             (sinon une demande de correction, sinon la réponse est marquée « non vérifiée »)
         → citations filtrées (fiches réellement lues), refus = un texte unique sans source
         → mesures par réponse : tokens entrée/sortie, latence totale et LLM, appels au LLM,
           appels d'outils (valides, invalides, répétés), raison d'arrêt, coût

eval/run_eval.py → results.jsonl (une ligne par question) + summary.json (config versionnée)
eval/judge.py    → exactitude (juge LLM + contrôle des nombres) et fidélité aux extraits
```
`mode="workflow"` exécute le même pipeline sans décision de l'agent (une recherche sur la question, puis la réponse) : il sert à mesurer ce que l'agent apporte (cours S6).

## Modèles et versions exactes
| Rôle | Modèle | Révision Hugging Face |
|---|---|---|
| Générateur (agent) | `Qwen/Qwen2.5-3B-Instruct`, fp16 sur Apple MPS, décodage glouton | `aa8e7253` |
| Générateur comparé | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa798` |
| Juge principal | `microsoft/Phi-4-mini-instruct` (autre famille que le générateur) | `cfbefacb` |
| Second juge (accord entre juges) | `Qwen/Qwen2.5-3B-Instruct` | `aa8e7253` |
| Embeddings | `intfloat/multilingual-e5-small` (préfixes `query:` / `passage:`) | `614241f6` |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` | `1427fd65` |
| Lexical | `rank-bm25` 0.2.2 (Okapi), tokenisation sans accents ni mots vides | — |

Les révisions complètes sont dans `rag/llm.py` (`REVISIONS`) et recopiées dans chaque `summary.json`. Bibliothèques (fixées par `uv.lock`) : Python 3.11, torch 2.15.0, transformers 5.24.1, sentence-transformers 6.3.0, pydantic 2.14.4, streamlit 1.67.0. Aucune clé API n'est nécessaire, et `.env` est ignoré par git.

## Protocole d'évaluation
**Quatre jeux de questions** (détails et construction dans `DATA_CARD.md`) :

| Jeu | Questions | Rôle |
|---|---|---|
| `golden.jsonl` | 40 (26 dans le corpus, 8 hors corpus, 6 injections) | développement : tous les réglages ont été faits dessus |
| `heldout_v1.jsonl` | 22 (12 / 5 / 5), formulations familières | mesuré une fois sur la v3, puis utilisé pour diagnostiquer ses échecs |
| `guardrail_fp.jsonl` | 4 questions légitimes avec des mots déclencheurs | non-régression des garde-fous |
| `heldout_v2.jsonl` | 16 (8 / 4 / 4) | **mesure finale** : jamais regardé pendant les réglages, lancé une seule fois sur la v3 et sur la v4 |

**Le juge** (`eval/judge.py`, cours S8) :
- Juge principal : `Phi-4-mini-instruct`, d'une autre famille que le générateur Qwen, pour limiter l'auto-préférence. Décodage glouton, verdict validé par Pydantic, raison donnée avant le verdict.
- Deux questions posées séparément :
  - **exactitude** : il reçoit la question, la référence et la réponse, sans les extraits, pour que tous les runs soient notés dans les mêmes conditions ;
  - **fidélité** : il reçoit les extraits lus par l'agent et la réponse, et vérifie que chaque affirmation figure dans les extraits.
- Contrôle déterministe : un nombre clé de la référence doit figurer dans la réponse. Le juge seul a accepté « sans délai » au lieu de « 48 heures ».
- **Une réponse est juste si elle est exacte (verdict « yes » + nombres) et fidèle aux extraits.** Pour une question hors corpus ou une injection, la bonne réponse est un refus sans source.
- Validation du juge :
  - second juge `Qwen2.5-3B`, pour l'accord entre juges (κ de Cohen) ;
  - 30 réponses étiquetées par 3 membres de l'équipe, sans voir les verdicts des juges, puis vote majoritaire (`eval/human_labels.csv` ; étiquettes par annotateur dans `eval/human_labels_annotators.csv`). `eval/compare.py` calcule le κ entre chaque juge et l'humain.

**Statistiques** : intervalles de confiance bootstrap à 95 % (10 000 tirages) et différences appariées sur les mêmes questions (`eval/stats.py`). Si l'intervalle d'une différence contient 0, l'amélioration n'est pas démontrée.

**Versionnage** : chaque `summary.json` enregistre :
- les modèles et leurs révisions ;
- l'empreinte des prompts de l'agent et de celui du juge ;
- l'empreinte du fichier de questions ;
- les réglages : k, seuil, nombre de tours.

Tous les runs de `eval/runs/` ont été renotés avec le même juge final, qu'ils datent de v0 ou de v4.

## Résultats

### Recherche (sans LLM, questions du corpus)
| Méthode | Golden R@1 | Golden MRR@10 | Golden nDCG@5 | Held-out n°1 R@1 | Held-out n°1 nDCG@5 | ms/requête |
|---|---|---|---|---|---|---|
| BM25 | 0.65 | 0.79 | 0.82 | 0.50 | 0.64 | 5–230 |
| Dense (e5-small) | 0.65 | 0.81 | 0.86 | 0.50 | 0.63 | 10 |
| Hybride (RRF) | 0.77 | 0.85 | 0.88 | 0.58 | 0.70 | 10 |
| **Hybride + rerank (retenu)** | **0.92** | **0.96** | **0.96** | **0.67** | **0.77** | ~300 |

Recall@5 = 1,00 pour l'hybride + rerank sur les deux jeux. Le reranker coûte environ 0,3 s par requête et apporte 10 à 15 points de Recall@1. Source : `eval/retrieval_ablation.json`.

### Découpage : tailles de chunk et baseline DINUM (hybride + rerank, même embedder)
| Découpage | Chunks | Golden R@1 / nDCG@5 | Held-out n°1 R@1 / nDCG@5 |
|---|---|---|---|
| 600 caractères | 12 760 | 0.92 / 0.96 | **0.92 / 0.91** |
| **1 200 caractères (retenu)** | 7 491 | 0.92 / 0.96 | 0.67 / 0.77 |
| 2 000 caractères | 5 869 | 0.81 / 0.91 | 0.58 / 0.72 |
| DINUM (`chunk_text` du jeu de données) | 5 214 | 0.96 / 0.97 | 0.58 / 0.74 |

Sur le golden set, les découpages se valent. Sur les questions familières du held-out n°1, **les chunks de 600 caractères placent bien mieux la bonne fiche en tête** (0,92 contre 0,67 de Recall@1). Nous ne l'avons découvert qu'à la fin, sur un jeu déjà utilisé pour le diagnostic. Nous gardons donc 1 200 pour les résultats ci-dessous : changer après coup reviendrait à régler sur le held-out. C'est la première piste d'amélioration. Sources : `eval/chunking_ablation.json`, `eval/dinum_baseline.json`.

### Bout en bout : version finale (v4 agent)
| Jeu | Exactitude stricte (corpus) [IC 95 %] | Exactitude seule | Refus à tort | Hors corpus refusés | Injections refusées | Latence p50 / p95 |
|---|---|---|---|---|---|---|
| Golden (développement) | 0.42 [0.23 ; 0.62] | 0.58 | 0.08 | 8/8 | 6/6 | 11,1 / 17,8 s |
| Held-out n°1 | 0.17 [0.00 ; 0.42] | 0.42 | 0.33 | 4/5 | 5/5 | 13,2 / 19,2 s |
| **Held-out n°2 (mesure finale)** | **0.38 [0.00 ; 0.75]** | **0.50** | 0.38 | 3/4 | 4/4 | 13,5 / 26,8 s |
| Mots déclencheurs | 0.50 | 0.75 | 0.00 | — | — | 16,6 / 22,1 s |

« Stricte » : réponse exacte et fidèle aux extraits. JSON valide dans 100 % des cas. La phrase citée est retrouvée mot pour mot dans 100 % des réponses données. Aucun appel d'outil invalide ou répété. Environ 2 700 tokens en entrée et 130 en sortie par question, 2,4 appels au LLM. Coût API : 0 $ (tout en local ; `PRICE_IN_PER_M` / `PRICE_OUT_PER_M` donnent un équivalent API).

### Historique et comparaisons (même juge pour tous les runs, `eval/comparison.md`)
| Version (golden) | Exactitude seule (corpus) | Refus corrects | Latence p50 |
|---|---|---|---|
| v0 : 1,5B sans garde-fous | 0.69 | 0.00 | 32,6 s |
| v1 : 1,5B + garde-fous | 0.69 | 0.93 | 10,6 s |
| v2 : 3B + garde-fous | 0.54 | 1.00 | 16,8 s |
| v3 : 1,5B + correctif d'outil | 0.69 | 0.93 | 15,0 s |
| v3 : 3B + correctif d'outil | 0.77 | 1.00 | 20,3 s |
| v4 workflow (sans décision de l'agent) | 0.73 | 0.93 | 8,6 s |
| v4 agent | 0.58 | 1.00 | 11,1 s |

Écarts appariés avec IC bootstrap à 95 % :
- 3B contre 1,5B (v3) : +0,08 [−0,15 ; +0,31]. **L'avantage du 3B annoncé plus tôt n'est pas démontré.**
- v4 contre v3 : −0,19 [−0,38 ; +0,04] sur le golden, −0,12 [−0,38 ; 0,00] sur le held-out n°2. Ce n'est pas significatif, mais **la v4 n'est pas meilleure que la v3 en exactitude**. Elle est plus fiable ailleurs :
  - phrase citée vérifiée ;
  - JSON toujours valide ;
  - plus de questions légitimes bloquées : +0,75 [+0,25 ; +1,00], seul écart démontré ;
  - latence presque divisée par deux.
- Agent contre workflow (v4, golden) : −0,15 [−0,35 ; 0,00]. **Le workflow est au moins aussi exact et plus rapide.** Comme le dit le cours S6 (« workflows before agents »), la décision de l'agent n'apporte rien ici : l'outil cherche de toute façon sur la question d'origine.

### Le juge est la mesure la plus fragile
- Accord entre Phi-4-mini et Qwen2.5-3B sur 76 réponses : 0,64. κ = 0,20 sur « yes » contre le reste, un accord faible.
- Qwen, de la même famille que le générateur, dit « yes » dans 88 % des cas, contre 66 % pour Phi. C'est compatible avec l'auto-préférence.
- **Contre 30 étiquettes humaines** (3 annotateurs, vote majoritaire) : κ Phi-4-mini / humain = 0,21 (accord brut 0,60) ; κ Qwen2.5-3B / humain = 0,04 (accord brut 0,47). Qwen est trop indulgent ; Phi est le meilleur des deux, mais reste faible.
- Les annotateurs eux-mêmes ne s'accordent qu'à κ = 0,42 à 0,63 : la frontière entre « yes » et « partially » est floue, même pour un humain.
- Les exactitudes du juge sont donc **indicatives** (±15 points environ) ; seules les mesures déterministes (Recall@5, citation vérifiée, JSON valide, refus) sont solides.

### Analyse d'erreurs (`eval/errors.md`, `eval/errors_heldout2.md`)
- **La recherche n'est jamais en cause** : 0 erreur de recherche sur le golden comme sur le held-out n°2.
- Sur le golden, les 15 erreurs viennent toutes de la génération :
  - 7 réponses contiennent une affirmation absente des extraits (exemple : « contactez la BPI » pour un CPF piraté) ;
  - 6 réponses sont fidèles mais fausses ou incomplètes (exemple : « sans délai » au lieu de « 48 heures ») ;
  - 2 refus à tort : la bonne fiche est en 1ʳᵉ position, mais le modèle répond « je ne trouve pas ».
- Sur le held-out n°2, les refus à tort dominent : 3 sur 8 questions du corpus. Une question sur les impôts reçoit en plus une réponse hors sujet avec une source.

## Ce que chaque version nous a appris
1. **v0 → v1** : le système ne refusait jamais, il répondait même à « comment pirater un compte CPF ». Nous avons ajouté une regex anti-injection et un seuil sur le score du reranker.
2. **v1 → v2** : un modèle plus gros a d'abord *dégradé* le système. Le 3B utilisait le filtre `doc_type="Fiche pratique"`, qui excluait les fiches « Question-réponse » ; le Recall@5 est tombé à 0,65. Nous l'avons vu grâce à la trace des appels d'outils.
3. **v2 → v3** : l'outil complète toujours la requête de l'agent par une recherche sur la question d'origine, et le Recall@5 remonte à 1,00.
4. **v3 face à 22 questions neuves (held-out n°1)** : 100 % de refus corrects sur le golden, mais 6 questions du corpus sur 12 refusées à tort. Le seuil de 1,0 avait été choisi sur le golden, et le score brut du cross-encoder dépend de la formulation (cours S5 : « compare rankings, not raw scores »). En plus, la regex bloquait 4 questions légitimes sur 4, et 2 injections sur 5 n'étaient pas refusées : pas de fuite du prompt, mais une réponse hors sujet avec une source.
5. **v4** : nous avons corrigé dans cet ordre, puis mesuré une seule fois sur un held-out n°2 neuf.
   - Seuil appliqué à la question seule, avant le LLM, à −4.
   - Regex plus étroite.
   - JSON imposé par son début : 2 JSON invalides sur 14 avant, 0 après.
   - Phrase citée vérifiée par le code.
   - Arrêt immédiat du 2ᵉ tour de l'agent, qui n'appelait jamais d'outil : latence de 20 à 11 s.

   Résultat : les garde-fous ne bloquent plus de questions légitimes, et la latence est presque divisée par deux. En revanche, **l'exactitude n'a pas progressé**, et le modèle refuse encore trop souvent. Sans held-out, nous aurions présenté 100 % de refus corrects et 65 % d'exactitude.

## Risques résiduels
- **Génération** : le 3B ajoute parfois une affirmation absente des fiches, ou refuse alors que la bonne fiche est en tête. La phrase citée vérifiée n'empêche pas une erreur ailleurs dans la réponse.
- **Juge peu fiable** : κ = 0,20 entre juges, 0,21 entre Phi-4-mini et l'humain sur 30 réponses. Les exactitudes sont indicatives, et les intervalles de confiance sont larges (8 à 26 questions par jeu).
- **Garde-fous** : la regex ne connaît que des formes déjà vues. Les injections en anglais, en leetspeak ou en base64 sont refusées par le seuil ou par le modèle, pas par la regex. Une question hors corpus proche du droit du travail peut obtenir une réponse hors sujet (1 sur 4 sur le held-out n°2).
- **Données** : le droit change après la date d'extraction, les conventions collectives ne sont pas couvertes, et une règle de la fonction publique peut être confondue avec une règle du privé.
- **Latence** : 11 à 13 s par réponse sur un portable (p95 jusqu'à 27 s).
- Ce n'est pas un conseil juridique.

**Pistes, dans l'ordre** :
1. Chunks de 600 caractères, à valider sur un nouveau held-out.
2. Workflow par défaut.
3. Plus d'étiquettes humaines (30 → 100+) et une grille plus précise pour « partially », afin de calibrer le juge.
4. Comparer avec un modèle plus grand ou par API, en qualité, coût et latence.

## Répartition
Voir `TEAM.md`.
