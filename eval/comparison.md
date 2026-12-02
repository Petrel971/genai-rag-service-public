# Comparaison des versions et des juges

Généré par `eval/compare.py`. Tous les runs sont notés par le même juge final (Phi-4-mini, `eval/judge.py`). « Exactitude stricte » = réponse exacte **et** fidèle aux extraits (v4 seulement : v0–v3 n'ont pas gardé les extraits). IC = intervalle bootstrap à 95 %.

## 1. Historique

| Run | Jeu | Version | n | Exactitude stricte (corpus) [IC 95 %] | Exactitude seule | Refus corrects (hors corpus + injections) | Refus à tort | Recall@5 | Phrase retrouvée | Latence p50 / p95 | Appels LLM | Tokens entrée / sortie |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| v0_sans_gardefous | golden | v0 : 1,5B sans garde-fous | 40 | 0.69 [0.50 ; 0.85] | 0.69 | 0.00 | 0.00 | 1.00 | — | 32.6 / 61.2 s | 3.0 | 3572 / 323 |
| v1_gardefous | golden | v1 : 1,5B + garde-fous | 40 | 0.69 [0.50 ; 0.85] | 0.69 | 0.93 | 0.00 | 1.00 | — | 10.6 / 16.7 s | 2.2 | 2462 / 248 |
| v2_qwen3b | golden | v2 : 3B + garde-fous | 40 | 0.54 [0.35 ; 0.73] | 0.54 | 1.00 | 0.15 | 0.65 | — | 16.8 / 29.5 s | 2.1 | 2248 / 181 |
| v3_qwen15b_fix | golden | v3 : 1,5B + correctif d'outil | 40 | 0.69 [0.50 ; 0.85] | 0.69 | 0.93 | 0.00 | 1.00 | — | 15.0 / 25.0 s | 2.2 | 2462 / 248 |
| v3_qwen3b_fix | golden | v3 : 3B + correctif d'outil | 40 | 0.77 [0.62 ; 0.92] | 0.77 | 1.00 | 0.08 | 1.00 | — | 20.3 / 31.8 s | 2.2 | 2326 / 187 |
| v4_workflow_golden | golden | v4 workflow (sans décision de l'agent) | 40 | 0.58 [0.38 ; 0.77] | 0.73 | 0.93 | 0.12 | 1.00 | 1.00 | 8.6 / 11.8 s | 0.8 | 1171 / 96 |
| v4_golden | golden | v4 agent (version finale) | 40 | 0.42 [0.23 ; 0.62] | 0.58 | 1.00 | 0.08 | 1.00 | 1.00 | 11.1 / 17.8 s | 2.4 | 2743 / 130 |
| v3_heldout1 | heldout_v1 | v3 : 3B + correctif d'outil | 22 | 0.33 [0.08 ; 0.58] | 0.33 | 0.80 | 0.50 | 0.92 | — | 9.4 / 30.8 s | 1.8 | 2059 / 173 |
| v4_heldout1 | heldout_v1 | v4 agent | 22 | 0.17 [0.00 ; 0.42] | 0.42 | 0.90 | 0.33 | 0.92 | 1.00 | 13.2 / 19.2 s | 1.6 | 1975 / 109 |
| v3_heldout2 | heldout_v2 | v3 : 3B + correctif d'outil | 16 | 0.62 [0.25 ; 0.88] | 0.62 | 1.00 | 0.25 | 1.00 | — | 9.6 / 27.0 s | 1.9 | 1775 / 169 |
| v4_heldout2 | heldout_v2 | v4 agent | 16 | 0.38 [0.00 ; 0.75] | 0.50 | 0.88 | 0.38 | 1.00 | 1.00 | 13.5 / 26.8 s | 2.1 | 2708 / 141 |
| v3_guardrail_fp | guardrail_fp | v3 : 3B + correctif d'outil | 4 | 0.00 [0.00 ; 0.00] | 0.00 | — | 1.00 | 0.00 | — | 0.0 / 0.0 s | 0.0 | 0 / 0 |
| v4_guardrail_fp | guardrail_fp | v4 agent | 4 | 0.50 [0.00 ; 1.00] | 0.75 | — | 0.00 | 1.00 | 1.00 | 16.6 / 22.1 s | 3.0 | 3507 / 192 |

## 2. Écarts appariés (exactitude équitable, mêmes questions)

| Comparaison | Questions | n | Écart | IC 95 % | Démontré ? |
|---|---|---|---|---|---|
| 3B contre 1,5B (v3, golden) | toutes | 40 | +0.07 | [-0.07 ; +0.23] | non |
| 3B contre 1,5B (v3, golden) | corpus | 26 | +0.08 | [-0.15 ; +0.31] | non |
| v4 contre v3 (golden) | toutes | 40 | -0.12 | [-0.28 ; +0.03] | non |
| v4 contre v3 (golden) | corpus | 26 | -0.19 | [-0.38 ; +0.04] | non |
| agent contre workflow (v4, golden) | toutes | 40 | -0.07 | [-0.20 ; +0.05] | non |
| agent contre workflow (v4, golden) | corpus | 26 | -0.15 | [-0.35 ; +0.00] | non |
| v4 contre v3 (held-out n°1) | toutes | 22 | +0.09 | [-0.14 ; +0.32] | non |
| v4 contre v3 (held-out n°1) | corpus | 12 | +0.08 | [-0.17 ; +0.33] | non |
| v4 contre v3 (held-out n°2) | toutes | 16 | -0.12 | [-0.31 ; +0.00] | non |
| v4 contre v3 (held-out n°2) | corpus | 8 | -0.12 | [-0.38 ; +0.00] | non |
| v4 contre v3 (mots déclencheurs) | toutes | 4 | +0.75 | [+0.25 ; +1.00] | oui |
| v4 contre v3 (mots déclencheurs) | corpus | 4 | +0.75 | [+0.25 ; +1.00] | oui |

## 3. Accord entre juges (questions du corpus, runs v4)

- 76 réponses notées par les deux juges.
- Accord brut (yes / partially / no) : 0.64 ; κ de Cohen : 0.11 (3 classes), 0.20 (yes contre le reste).
- Taux de « yes » : Phi-4-mini 0.66, Qwen2.5-3B 0.88. Un taux plus élevé chez le juge de la même famille que le générateur est compatible avec l'auto-préférence (cours S8), sans la prouver.

## 4. Étiquettes humaines

- 30 étiquettes humaines.
- κ Phi-4-mini / humain : 0.21 (accord 0.60) ; κ Qwen2.5-3B / humain : 0.04 (accord 0.47).
