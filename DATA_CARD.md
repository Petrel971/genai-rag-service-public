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
- Les embeddings bge-m3 fournis par la DINUM ne sont **pas** utilisés : nous recalculons les nôtres (multilingual-e5-small).

## Biais et limites
- La base reflète le droit à la date d'extraction : les montants et les règles peuvent changer (SMIC, plafonds).
- Une partie des fiches concerne la fonction publique. Une question sur le secteur privé peut donc retrouver une fiche « fonction publique » proche.
- Les conventions collectives ne sont pas couvertes : les fiches disent souvent « sauf disposition conventionnelle ».
- Les réponses données ne sont pas un conseil juridique.
