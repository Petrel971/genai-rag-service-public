# Analyse d'erreurs — eval/runs/v4_heldout2/results.jsonl

6 erreurs sur 16 questions (8 dans le corpus).

| Étape fautive | Nombre |
|---|---|
| refus_a_tort | 3 |
| generation_infidele | 1 |
| generation_fausse | 1 |
| faux_positif | 1 |

| id | étape | question | référence | réponse | juge |
|---|---|---|---|---|---|
| t01 | refus_a_tort | Je suis enceinte de mon premier enfant et salariée dans le privé : combien de temps dure mon congé maternité ? | 16 semaines : 6 semaines avant l'accouchement et 10 semaines après | Je ne trouve pas cette information dans les fiches Service-Public. | no, nombres absents, fidèle=None |
| t04 | refus_a_tort | J'emploie une aide à domicile depuis 4 ans et je dois la licencier : comment est calculée son indemnité de licenciement ? | 1/4 de mois de salaire par année d'ancienneté jusqu'à 10 ans (droit ouvert à partir de 8 mois d'ancienneté, sauf faute grave ou lourde) | Je ne trouve pas cette information dans les fiches Service-Public. | partially, nombres absents, fidèle=None |
| t07 | refus_a_tort | Je suis fonctionnaire et j'ai signé une rupture conventionnelle : combien de temps ai-je pour me rétracter ? | 15 jours francs, à partir d'un jour franc après la signature de la convention | Je ne trouve pas cette information dans les fiches Service-Public. | no, nombres absents, fidèle=None |
| t08 | generation_infidele | Je suis assistante maternelle : si mon enfant de moins de 25 ans décède, combien de jours dure le congé de deuil ? | 8 jours ouvrables (en plus du congé pour décès) | En cas de décès d'un enfant de moins de 25 ans, une assistante maternelle a droit à un congé de deuil d'une durée de 8 jours ouvrables. Ce congé peut être pris en 2 périodes, chacune d'une durée d'au  | yes, nombres ok, fidèle=False |
| t03 | generation_fausse | J'ai droit à combien d'heures de repos d'affilée par semaine ? | Au moins 35 heures consécutives (24 heures de repos hebdomadaire + 11 heures de repos quotidien) | Les salariés de moins de 18 ans ont droit à 2 jours de repos consécutifs par semaine, généralement le samedi et le dimanche. Cependant, des dispositions conventionnelles ou collectives peuvent prévoir | partially, nombres absents, fidèle=True |
| t12 | faux_positif | Quelle est la date limite pour déclarer mes impôts en ligne cette année ? |  | Oui, il est possible de travailler et de percevoir l'allocation aux adultes handicapés (AAH). Vous devez déclarer vos revenus en novembre, renseigner les revenus perçus en août, septembre et octobre,  |  |
