# Un reranker pointwise à décision typée (Instinct-Reranker) accepte-t-il et rejette-t-il correctement à un seuil fixe de 0,5 sur des questions françaises sans réponse, mieux que des rerankers de référence ?

> **En bref.** Aucun avantage net d'Instinct-Reranker n'apparaît au seuil 0,5 : les trois modèles rejettent mal les listes sans réponse et les écarts sont dans le bruit. Troncature inégale et prompt non vérifié limitent l'interprétation. Précision de décision (seuil 0,5) : 0,683 [0,596 ; 0,769] pour Instinct-Reranker-0.8B, contre 0,625 [0,538 ; 0,712] pour Qwen3-Reranker-0.6B (104 exemples de test, échelle réduite, chiffres indicatifs).

## Sommaire

1. [La question](#la-question)
2. [Le protocole](#le-protocole)
3. [Les résultats](#les-résultats)
4. [Ce qu'il faut retenir](#ce-quil-faut-retenir)
5. [Rejouer l'expérience](#rejouer-lexpérience)
6. [Contenu du dépôt](#contenu-du-dépôt)
7. [Références](#références)
8. [Glossaire](#glossaire)

## La question

Quand un assistant cherche des passages pour répondre à une question, il doit aussi savoir dire « je ne trouve rien » si aucun passage ne convient. On teste ici si Instinct-Reranker, un petit modèle de langage qui donne pour chaque passage la probabilité qu'il réponde à la question, prend la bonne décision avec un seuil fixe de 0,5. Le test porte sur des questions en français dont la moitié n'a pas de réponse. On le compare à deux rerankers ouverts courants, bge-reranker-v2-m3 et Qwen3-Reranker-0.6B, sur trois points : la qualité de la décision (accepter ou rejeter), la qualité du classement et la fiabilité des scores. La comparaison dit si ce modèle peut servir de filtre d'abstention sans réglage, ou si recaler le seuil d'un reranker existant suffit.

**Hypothèse testée.** Au seuil 0,5, Instinct-Reranker rejette au moins 90 % des listes sans passage répondant (contre moins de 70 % pour Qwen3-Reranker-0.6B et bge-reranker-v2-m3 seuillé à 0,5 après sigmoïde) tout en acceptant au moins 80 % des listes avec réponse, avec un nDCG@10 équivalent à ± 0,02.

| | Référence | Nouvelle approche |
|---|---|---|
| **Approche** | Cross-encoder bge-reranker-v2-m3 et Qwen3-Reranker-0.6B | Instinct-Reranker 0,8 et 2 Md |
| **Principe** | Rerankers ouverts de référence ; score sigmoïde seuillé à 0,5 (puis seuil recalibré sur le split valid). | Reranker pointwise rendant P(oui) par candidat, accepté si ≥ 0,5, entraîné par LoRA sur Qwen3.5. |
| **Mise en œuvre** | bge-reranker-v2-m3 via sentence_transformers.CrossEncoder (sigmoïde) ; Qwen3-Reranker-0.6B via transformers avec le format yes/no de sa fiche (P(oui) par softmax sur les tokens yes/no). Seuil 0,5 fixe, puis variante au seuil optimal du split valid. | transformers ; lire la fiche de chaque modèle srpone/zoowork-instinct-reranker-* pour le prompt exact (instruction, requête, candidat), le chargement (adaptateur LoRA ou poids fusionnés) et les jetons oui/non ; fp16 sur GPU ; max 512 tokens ; scoring en lots triés par longueur. Le 4B n'est pas exécuté (budget GPU). |
| **Modèles** | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3), [`Qwen/Qwen3-Reranker-0.6B`](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | [`srpone/zoowork-instinct-reranker-0.8b`](https://huggingface.co/srpone/zoowork-instinct-reranker-0.8b), [`srpone/zoowork-instinct-reranker-2b`](https://huggingface.co/srpone/zoowork-instinct-reranker-2b) |

## Le protocole

```mermaid
flowchart LR
    D["Jeu public<br/>manu/fquad2_test"] --> S["Même découpage<br/>104 exemples de test"]
    S --> R["Référence<br/>Cross-encoder bge-reranker-v2-m3 et Qwen3-Reranker-0.6B"]
    S --> N["Nouvelle approche<br/>Instinct-Reranker 0,8 et 2 Md"]
    R --> M["Mêmes métriques<br/>Précision de rejet seuil 0,5, Taux d'acceptation seuil 0,5, Précision…"]
    N --> M
    M --> C["Comparaison<br/>intervalles de confiance à 95 %"]
```

- **Données** : [`manu/fquad2_test`](https://huggingface.co/datasets/manu/fquad2_test) (configuration `default`), évaluation sur le découpage `test` (104 exemples). Questions françaises avec drapeau explicite d'absence de réponse, dont les pièges du même sujet, ce qui teste la décision de rejet.
- **Écarts avec des données réelles** : Wikipédia extractif, un seul paragraphe par question, négatifs tirés d'autres lignes, pas de top-k de moteur réel, pas de domaine financier ; licence FQuAD d'origine à valider.
- **Déroulé** : On utilise FQuAD 2.0 (manu/fquad2_test). Sur le split test, on tire 400 questions stratifiées sur is_impossible (104 à l'échelle réduite). Chaque question donne une liste : son paragraphe d'origine, pertinent seulement si la question a une réponse, plus des paragraphes tirés d'autres articles (3 en complet, 1 en réduit). Les trois rerankers (bge-reranker-v2-m3 avec sigmoïde, Qwen3-Reranker-0.6B et Instinct-Reranker en P(oui) yes/no) notent chaque paire indépendamment, avec la même consigne, des révisions épinglées et le même plafond de tokens. Une liste est acceptée si son meilleur score atteint 0,5. On mesure la précision de rejet, le taux d'acceptation, la précision de décision (métrique principale), le nDCG@10, l'ECE et la latence, avec des intervalles bootstrap, sur les mêmes questions pour tous. Un seuil recalé sur le split valid sert d'analyse complémentaire.
- **Deux échelles, un seul code** : l'échelle réduite (104 exemples, CPU, 15 min) valide la mécanique ; l'échelle complète n'a pas été exécutée (exception (cellule 49, section reference)) : résultats indicatifs.

![À gauche](figures/data_overview.png)

*À gauche : nombre de listes avec et sans passage pertinent (équilibre des classes). À droite : longueur des passages en mots selon leur pertinence ; des courbes proches signifient que la longueur ne trahit pas la réponse.*

**Les métriques**

| Métrique | Ce qu'elle mesure | Meilleur si |
|---|---|---|
| Précision de rejet (seuil 0,5) | Part des listes sans aucun passage pertinent que le modèle rejette, c'est-à-dire dont tous les scores restent sous 0,5. | plus haut |
| Taux d'acceptation (seuil 0,5) | Part des listes contenant un passage pertinent que le modèle accepte : au moins un score atteint 0,5. | plus haut |
| Précision de décision (seuil 0,5) ★ | Part des listes bien décidées (accepter s'il existe un passage pertinent, rejeter sinon), toutes classes confondues. | plus haut |
| nDCG@10 | Qualité du classement sur les listes avec réponse ; 1 signifie que le passage pertinent est en tête. | plus haut |
| Erreur de calibration (ECE) | Écart moyen entre le score annoncé et la fréquence réelle de pertinence ; plus c'est bas, plus les scores sont des probabilités fiables. | plus bas |
| Latence par paire (ms) | Temps de calcul moyen pour noter un couple (question, passage) sur le matériel utilisé. | plus bas |

★ métrique principale : c'est elle qui tranche la question.

## Les résultats

| Approche | Précision de rejet (seuil 0,5) ↑ | Taux d'acceptation (seuil 0,5) ↑ | Précision de décision (seuil 0,5) ★ ↑ | nDCG@10 ↑ | Erreur de calibration (ECE) ↓ | Latence par paire (ms) ↓ | Latence médiane (ms) ↓ |
|---|---|---|---|---|---|---|---|
| bge-reranker-v2-m3 (référence) | 0,5 [0,37 ; 0,64] | **0,885 [0,787 ; 0,963]** | **0,692 [0,606 ; 0,779]** | **1 [1 ; 1]** | 0,134 [0,0998 ; 0,184] | **779 [769 ; 788]** | 808 |
| Qwen3-Reranker-0.6B (référence) | 0,423 [0,298 ; 0,56] | 0,827 [0,723 ; 0,925] | 0,625 [0,538 ; 0,712] | 0,993 [0,979 ; 1] | 0,161 [0,114 ; 0,216] | 1,31e+03 [1,31e+03 ; 1,32e+03] | 1,31e+03 |
| Instinct-Reranker-0.8B (nouvelle approche) | **0,519 [0,388 ; 0,66]** | 0,846 [0,736 ; 0,939] | 0,683 [0,596 ; 0,769] | **1 [1 ; 1]** | **0,125 [0,0866 ; 0,171]** | 1,58e+03 [1,58e+03 ; 1,59e+03] | 1,58e+03 |

★ métrique principale · ↑ plus haut = meilleur · ↓ plus bas = meilleur · entre crochets : intervalle de confiance à 95 % (bootstrap) · en gras : la meilleure valeur.

![Valeur de chaque métrique par approche](figures/comparison.png)

*Valeur de chaque métrique par approche (★ : métrique principale, à maximiser) ; les barres d'erreur donnent l'intervalle de confiance à 95 % sur 104 exemples de test.*

![Distribution du meilleur score par liste, pour chaque approche](figures/best_score_distribution.png)

*Distribution du meilleur score par liste, pour chaque approche (couleur du titre selon le rôle : référence ou nouvelle approche). Vert : listes avec passage pertinent ; rouge : listes sans. La ligne pointillée est le seuil 0,5 : le rouge à droite, ce sont des acceptations à tort ; le vert à gauche, des rejets à tort.*

![Score annoncé](figures/reliability_diagram.png)

*Score annoncé (abscisse) contre fréquence réelle de pertinence (ordonnée), par tranches de 0,1. Une courbe sous la diagonale signale des scores trop optimistes, au-dessus trop prudents.*

**Lecture** (confiance faible). À l'échelle réduite (CPU, 104 questions françaises, 2 candidats par liste, passages tronqués à 256 jetons), Instinct-Reranker-0.8B décide à peu près comme bge-reranker-v2-m3 et Qwen3-Reranker-0.6B : précision de décision 0,68 contre 0,69 et 0,63, avec des intervalles qui se recouvrent. Il rejette seulement 52 % des listes sans réponse, loin des 90 % visés, et l'hypothèse n'est pas confirmée. Les écarts d'ECE (0,125 contre 0,134 et 0,161) restent dans le bruit, et le nDCG@10 saturé n'est pas informatif. Ces chiffres ne permettent pas de trancher et ne confirment ni n'infirment les résultats de la source (anglais, protocole différent) : seule l'échelle complète, avec listes plus longues, troncature maîtrisée et prompt conforme à la fiche, pourrait le faire.

## Ce qu'il faut retenir

**Réserves**

- Une part importante des passages est tronquée, et davantage pour les modèles génératifs que pour le cross-encodeur. Les écarts de taux d'acceptation et de rejet entre modèles peuvent venir de ce que chacun a vu, pas de sa capacité à décider.
- Le modèle n'est peut-être pas interrogé exactement comme ses auteurs l'ont prévu. Ses résultats au seuil 0,5 peuvent donc sous-estimer ce qu'il donne avec son format d'origine.
- Le nDCG@10 est saturé et ne départage pas les modèles. L'ECE est calculée sur une proportion de passages pertinents choisie à l'avance et ne se transpose pas telle quelle à un vrai moteur de recherche.
- Rien ne permet de dire qu'Instinct décide mieux ou moins bien que les références : les écarts observés sont dans le bruit d'échantillonnage. Seule la faiblesse du rejet au seuil 0,5, commune aux trois modèles, ressort.

**Limites**

- Les listes sont artificielles : un paragraphe d'origine et des négatifs tirés d'autres articles. Elles sont plus faciles qu'un vrai top-k de moteur de recherche, et le nDCG@10 y sature.
- À l'échelle réduite, 2 candidats par liste et environ 100 questions donnent des intervalles larges. Le seuil recalé sur une dizaine de questions est très bruité.
- Le gabarit d'entrée d'Instinct-Reranker reprend celui de Qwen3-Reranker. Le contrôle positif vérifie qu'il fonctionne, mais une légère différence avec le format d'entraînement peut pénaliser le modèle.
- Wikipédia extractif en français, sans domaine des services financiers. Le modèle étudié est surtout entraîné en anglais, donc le seuil de 0,5 n'est peut-être pas transposable tel quel.
- Les latences sont mesurées sur CPU à l'échelle réduite : elles ne représentent pas un déploiement GPU.

**Pistes d'amélioration**

- Les seuils recalés sont très instables à cette taille de lot : on ne peut pas en déduire si l'écart au seuil 0,5 relève de la calibration ou de la discrimination.
- Les latences sont indicatives (CPU, entrées tronquées à des degrés divers) et leurs intervalles sont trop optimistes. Elles ne donnent pas le coût sur GPU.

## Rejouer l'expérience

```mermaid
flowchart LR
    A["1. Jeu public<br/>se faire une conviction"] --> B["2. Vos données<br/>même protocole, même code"]
    B --> C["3. Décision<br/>sur vos métriques métier"]
```

### Sur le jeu public

```bash
pip install -r requirements.txt
jupyter lab experiment.ipynb
```

Dans la cellule de paramètres : `PHASE = "public"`, puis `SCALE = "reduced"` (quelques minutes sur CPU, pour vérifier) ou `SCALE = "full"` (résultats publiés). Les résultats sont écrits dans `outputs/results_public.json`, les figures dans `outputs/figures/` (les résultats publiés en sont une copie, dans `results/` et `figures/`).

### Sur vos données (environnement de services financiers)

Le même protocole, sur vos données, dans votre environnement : seule la cellule `PRIVATE_CONFIG` s'adapte. Le code de cette phase a été exécuté de bout en bout sur un jeu factice écrit comme un vrai export (dossier de fichiers, CSV « ; » en Windows-1252, colonnes à faire correspondre), contre un service simulé à la convention OpenAI (clé lue dans un fichier de secret), modèles chargés hors ligne.

**1. Préparer le jeu de données.** Colonnes attendues (les noms peuvent différer : on les fait correspondre dans `PRIVATE_CONFIG["columns"]`) :

| Colonne attendue | Type | Contenu |
|---|---|---|
| `query` | string | Question de client ou de conseiller |
| `candidate_text` | string | Passage retourné par le moteur de recherche |
| `is_relevant` | bool | Jugement humain de pertinence |
| `query_id` | string | Identifiant de question regroupant ses candidats |
| `has_answer` | bool | La base contient une réponse à la question |

Volume conseillé : 200 à 300 questions avec 10 à 20 candidats annotés chacun, dont au moins 25 % sans réponse dans la base.

**Conditions pour que la comparaison soit concluante**

- Au moins 200 questions dont 50 sans réponse réelle.
- Top-k produit par le moteur de recherche réel (≥ 10 candidats).
- Jugements de pertinence par deux annotateurs, accord ≥ 0,7.
- Séparer un lot de 50 questions pour recaler le seuil.
- Inclure des questions bruitées de clients, pas seulement rédigées.
- Anonymiser les documents et questions.

**Constituer l'extraction.** Rassembler des questions réelles de clients ou conseillers, interroger la base documentaire pour obtenir le top-k, faire annoter la pertinence de chaque passage et marquer les questions sans réponse ; garder un lot distinct pour le seuil.

**2. Rendre les modèles disponibles hors ligne** (si l'environnement n'a pas accès à Internet) :

```bash
python download_models.py ./models --scale full   # sur un poste connecté
```

puis copier le dossier dans l'environnement et le désigner par `LOCAL_MODELS_DIR`. Les révisions téléchargées sont celles des résultats publiés.

**3. Configurer** l'environnement du notebook à partir de `private.env.example` (ou directement la cellule `PRIVATE_CONFIG`). Jamais de clé dans le notebook : une variable, un fichier de secret monté ou la saisie masquée.

| Variable | Rôle |
|---|---|
| `PRIVATE_DATA` | jeu de données : fichier ou dossier (csv, tsv, parquet, jsonl, json, xlsx) ; `fake` pour tester le code sur un jeu factice |
| `LOCAL_MODELS_DIR` | (facultatif) dossier des poids copiés localement (`org--nom/`), pour travailler sans Internet |
| `HTTPS_PROXY, SSL_CERT_FILE, PIP_INDEX_URL` | (facultatif) proxy, autorité de certification et miroir PyPI d'entreprise |
| `SERVICE_TIMEOUT_S, SERVICE_MAX_RETRIES` | (facultatif) délai (120 s) et tentatives (3) par appel de service |

**4. Lancer** avec `PHASE = "private"` (et `SCALE = "full"`). La cellule d'initialisation affiche une liste de contrôle (jeu, colonnes, modèles, services) et s'arrête sur ce qui manque, avant tout calcul. Les résultats sont écrits dans `outputs/results_private.json` (avec versions, machine, graine et empreinte des données).

**5. Interpréter.** Métriques métier à suivre : nDCG@10, taux de refus correct, taux de réponses sur contexte hors sujet évitées, latence p95 par requête, coût GPU.

**Garde-fous.** Pas de réponse générée sans passage accepté ; seuil validé sur un lot distinct ; données anonymisées ; licence des modèles à valider avant usage. En phase `private`, le notebook refuse les services publics (OpenAI, Anthropic, Mistral, Hugging Face…) et le HTTP non chiffré, n'affiche aucune donnée brute et coupe la télémétrie des bibliothèques ; avec `LOCAL_MODELS_DIR`, il travaille sans accès à Internet.

## Contenu du dépôt

| Fichier | Contenu |
|---|---|
| `experiment.ipynb` | le notebook : question, données, deux approches, évaluation, analyse, bilan (sorties incluses) |
| `helpers.py` | fonctions communes : phases et échelles, services internes, lecture des données, mesures, figures |
| `results/results.json` | résultats publiés (échelle réduite) : métriques, intervalles, latences, versions et machine |
| `figures/` | figures du notebook reprises dans ce README |
| `requirements.txt` | versions exactes des bibliothèques utilisées |
| `private.env.example` | variables d'environnement pour exécuter le notebook sur vos données |
| `download_models.py` | téléchargement des poids des modèles, pour un environnement sans Internet |

## Références

**Sources de l'approche**

- [Instinct-Reranker: From Ranking to Decisions in Retrieval](https://arxiv.org/abs/2612.00868)

**Autres jeux de données examinés**

| Jeu | Accès | Intérêt | Pourquoi pas ici |
|---|---|---|---|
| [lyon-nlp/mteb-fr-reranking-syntec-s2p](https://huggingface.co/datasets/lyon-nlp/mteb-fr-reranking-syntec-s2p) | Hugging Face, libre | 100 questions réglementaires avec négatifs listés. | Trop petit, pas de questions sans réponse, licence floue. |
| [CATIE-AQ/NanoBEIR-fr](https://huggingface.co/datasets/CATIE-AQ/NanoBEIR-fr) | Hugging Face, libre | Candidats BM25, traduction automatique. | Déjà utilisé par l'expérience précédente, sans question sans réponse. |
| [unicamp-dl/mmarco](https://huggingface.co/datasets/unicamp-dl/mmarco) | Hugging Face, libre | MS MARCO traduit, grand volume. | Chargement par script, non parquet ; contamination probable. |
| [gmartinonQM/eval-rag](https://github.com/gmartinonQM/eval-rag) | téléchargement libre | 121 questions de due diligence dont 25 sans réponse. | Hors Hub, format non vérifié ; piste pour la suite. |
| [Jev-Rerank-Bench](https://docs.litellm.ai/blog/jevrank) | accès restreint | Banc tiers anglais cité par la source. | Aucun jeu public introuvable. |

**Licences**

- Jeu de données `manu/fquad2_test` : apache-2.0
- `BAAI/bge-reranker-v2-m3` : apache-2.0
- `Qwen/Qwen3-Reranker-0.6B` : apache-2.0
- `srpone/zoowork-instinct-reranker-0.8b` : apache-2.0
- `srpone/zoowork-instinct-reranker-2b` : apache-2.0
- Vérifier la licence de chaque modèle avant tout usage au-delà de l'évaluation.

## Glossaire

| Terme | Définition |
|---|---|
| **Reranker** | Modèle qui reçoit des passages déjà trouvés par une recherche et les remet dans l'ordre de pertinence. |
| **Cross-encodeur** | Modèle qui lit la question et le passage ensemble et rend un seul score de pertinence. |
| **P(oui)** | Probabilité, calculée par un modèle de langage, qu'il réponde « oui, ce passage est pertinent ». |
| **Seuil de décision** | Valeur (ici 0,5) au-dessus de laquelle un passage est accepté ; si aucun ne la dépasse, la liste est rejetée. |
| **Calibration** | Propriété d'un score qui se lit comme une probabilité : 0,7 annoncé veut dire juste 7 fois sur 10. |
| **nDCG@10** | Mesure de classement qui récompense les passages pertinents placés en haut de la liste. |
| **Bootstrap** | On retire les questions au hasard avec remise de nombreuses fois pour voir à quel point le chiffre dépend de l'échantillon. |
| **Prédicteur trivial** | Règle naïve (toujours accepter ou toujours rejeter) que toute approche doit dépasser pour compter. |
| **LoRA** | Méthode d'adaptation d'un grand modèle qui n'entraîne qu'un petit nombre de paramètres ajoutés. |
