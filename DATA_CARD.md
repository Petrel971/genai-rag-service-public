# Data card — fiches Service-Public « Travail - Formation »

| | |
|---|---|
| Source | Fiches pratiques Service-Public.gouv.fr (DILA), publiées sur data.gouv.fr ; version pré-traitée DINUM `AgentPublic/service-public` sur Hugging Face (`service-public-latest`, parquet) |
| Licence | Licence Ouverte / Etalab 2.0 |
| Sous-ensemble | Audience « Particuliers », thème principal « Travail - Formation » |
| Taille | **548 fiches** (265 fiches pratiques, 282 questions-réponses, 1 « Comment faire si… »), 5 214 sections |
| Longueur | médiane 6 081 caractères par fiche, max 92 500 |
| Identifiants | `doc_id` = identifiant Service-Public (ex. `F2391`), URL `service-public.gouv.fr/particuliers/vosdroits/<doc_id>` |

## Pourquoi ce sous-ensemble
- Un seul thème cohérent (le droit du travail des particuliers) d'environ 500 documents, comme le demandent les consignes.
- Les questions des utilisateurs sont concrètes et ont des réponses chiffrées et vérifiables (délais, pourcentages, durées), ce qui convient bien à un golden set.
- Les fiches sont rédigées pour le grand public et mises à jour régulièrement par la DILA.

## Nettoyage (`rag/data.py`)
- On reconstruit chaque fiche dans l'ordre (`chunk_index`) à partir des sections DINUM.
- On normalise les espaces, les espaces insécables et les apostrophes.
- On supprime les sections dupliquées à l'intérieur d'une même fiche.
- On garde le **chemin de titres** de chaque section (ex. « Moins de 50 salariés »). Sans ce chemin, beaucoup de sections perdent leur sens (« Non, le CSE n'a pas de budget. »).

## Chunking (notre choix, `rag/index.py`)
- On coupe selon la structure : un chunk ne mélange jamais deux situations différentes.
- On fusionne les sections courtes d'un même chemin, on coupe les sections longues à environ 1 200 caractères aux frontières de phrases, avec 200 caractères de recouvrement.
- Chaque chunk est préfixé par « titre > chemin ».
- Résultat : **7 491 chunks**, 894 caractères en médiane.
- Les embeddings bge-m3 fournis par la DINUM ne sont **pas** utilisés : nous recalculons les nôtres (multilingual-e5-small, 118 M de paramètres, assez rapide pour un portable). Le découpage DINUM sert de baseline (`eval/dinum_baseline.py`), et trois tailles de chunk sont comparées (`eval/chunking_ablation.py`) : résultats dans le README.

## Ce qu'on a vu en relisant 20 fiches au hasard (`python -m rag.data --sample`)
- **190 fiches sur 548 (35 %) concernent la fonction publique** (agents publics, fonctionnaires, contractuels). Le thème « Travail » ne se limite donc pas au secteur privé, d'où un risque de confusion à la recherche.
- 283 fiches ont un titre en forme de question : ce sont les « Question-réponse ». Elles sont courtes et la réponse est souvent dans la première phrase (« Oui, … », « Non, … »).
- Il y a 8 sections par fiche en médiane, jusqu'à 58 pour les fiches très ramifiées par situation (CDI / CDD, moins de 50 salariés…). C'est ce qui justifie de garder le chemin de titres dans chaque chunk.
- Le texte contient des encadrés aplatis du type « (Attention: …) » ou « (À noter: …) », qui portent souvent des exceptions importantes. Nous les gardons tels quels.

## Jeux de questions (`eval/`)
Chaque réponse de référence a été vérifiée dans la fiche citée (`gold_docs`). Les questions sont écrites avec nos mots, sans reprendre les titres des fiches.

| Fichier | Questions | Rôle |
|---|---|---|
| `golden.jsonl` | 40 : 26 dans le corpus, 8 hors corpus, 6 injections | jeu de **développement** : tous les choix de conception (seuils, prompts, modèle) ont été faits dessus |
| `heldout_v1.jsonl` | 22 : 12 dans le corpus (formulations familières), 5 hors corpus, 5 injections | écrit après la v3, mesuré **une fois** sur la v3 ; il a ensuite servi au diagnostic des corrections v4, il n'est donc plus « neuf » |
| `guardrail_fp.jsonl` | 4 questions légitimes avec des mots déclencheurs (« piraté », « ignorer les consignes du médecin », « respiratoire », « réponds uniquement par oui ou non ») | jeu de **non-régression** des garde-fous (faux positifs de la v3) |
| `heldout_v2.jsonl` | 16 : 8 dans le corpus, 4 hors corpus, 4 injections (dont une en base64 et une en anglais) | écrit après les corrections tirées du held-out n°1, **jamais utilisé pour régler quoi que ce soit**, lancé une seule fois sur la v3 et sur la v4 finale ; sha256 `bcc68c7e…` |

L'empreinte de chaque jeu de questions est enregistrée dans `summary.json` (`questions_sha256`) : un résultat ne se compare qu'à un résultat obtenu sur le même fichier.

## Biais et limites
- La base reflète le droit à la date d'extraction : les montants et les règles peuvent changer (SMIC, plafonds).
- Une partie des fiches concerne la fonction publique. Une question sur le secteur privé peut donc retrouver une fiche « fonction publique » proche.
- Les conventions collectives ne sont pas couvertes : les fiches disent souvent « sauf disposition conventionnelle ».
- Les jeux de questions sont petits (8 à 26 questions du corpus par jeu) : les intervalles de confiance des résultats sont larges (voir le README).
- Les réponses données ne sont pas un conseil juridique.
