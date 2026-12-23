# Notes de projet (à ne pas rendre telles quelles)

# Couche Bronze

| Contrôle | Résultat |
|---|---|
| Lignes de données | 1 159 764 (comptage du fichier : 1 159 765 avec l'en-tête) |
| Colonnes | 20 (19 de données + _corrupt_record) |
| Lignes corrompues | 0 |
| Valeurs manquantes | 0 sur les 19 colonnes |
| Taille brute | 175,8 Mo |

- L'exigence est satisfaite par le nombre de lignes (au moins 1 million de lignes ou 1 Go).
- Difficulté rencontrée : 1 673 lignes corrompues à un premier essai, 0 ensuite. Cause à confirmer (option `escape` à la lecture du CSV ?).

# Analyse exploratoire des données (EDA)

## Objectif
Comprendre le contenu et la qualité du jeu Spotify avant toute transformation ou modélisation.

## Données et méthode
- Source : Spotify 1 Million Tracks (Kaggle), 175,8 Mo bruts.
- Couche Bronze au format Parquet, explorée avec PySpark. Graphiques Matplotlib construits sur des agrégats.
- 1 159 764 lignes et 19 colonnes (morceaux de 2000 à 2023). L'exigence du million de lignes est satisfaite.

## Qualité
- Aucune valeur nulle, aucune ligne corrompue.
- Aucun doublon exact (lignes, track_id, couples artiste-titre). Les variantes d'écriture ne sont pas testées.
- 1 199 morceaux avec tempo = 0, tous avec time_signature = 0 (1 228 au total). Leur profil audio est presque vide : hypothèse d'une analyse audio en échec.
- danceability = 0 : 1 199 morceaux. energy = 0 : 25.
- loudness > 0 : 1 198 morceaux. Rien ne prouve qu'il s'agit d'erreurs.
- Durées : 171 morceaux de moins de 10 s, 2 637 de plus de 20 min.
- Valeurs hors bornes IQR (quartiles approchés) : duration_ms 63 521 (5,5 %), loudness 73 274 (6,3 %), tempo 5 701 (0,5 %). Un outlier statistique n'est pas forcément une erreur.

## Variable cible
- popularity de 0 à 100 : moyenne 18,38, médiane 15, écart-type 15,89.
- Distribution asymétrique, avec 13,66 % de zéros.

## Distributions
- danceability et tempo en cloche, energy concentrée vers les valeurs hautes, valence étalée.
- speechiness, liveness, acousticness et instrumentalness très asymétriques.
- Durée médiane : 225 s (quartiles : 181 et 285 s).

## Année et genre
- Entre 38 649 et 56 572 morceaux par an, sans année manquante.
- Popularité moyenne : 10,7 (2000), 31,1 (2022), 19,9 (2023). La médiane suit la même tendance : 6, 31, 17.
- Part de zéros : 24,3 % (2000), 4,0 % (2022), 18,2 % (2023).
- Hypothèse pour 2023 : les titres récents n'ont pas encore accumulé leurs écoutes.
- 82 genres de 589 à 21 852 morceaux (médiane : 15 136).
- Forts écarts de popularité : pop 55,7, hip-hop 46,3, rock 46,2.

## Autres variables catégorielles
- key (17,4 à 19,7) et mode (18,9 contre 18,1) : faibles écarts de popularité moyenne.
- time_signature : la mesure à 4 temps domine (1 010 673 morceaux) avec une moyenne de 18,7, contre 15,3 à 17,7 pour les autres valeurs.

## Relations avec la popularité
- Corrélations de Pearson faibles, sauf year (0,35). Puis instrumentalness (-0,15), duration_ms (-0,12), loudness (0,10), danceability (0,10).
- L'analyse par tranches montre des effets non linéaires que Pearson résume mal :
  - energy : maximum vers 0,6-0,7 (20,2), plus bas aux extrêmes ;
  - valence : courbe en cloche, maximum vers 0,3-0,4 (19,7) ;
  - acousticness : maximum vers 0,1-0,2 (21,7), puis baisse jusqu'à 14,8 ;
  - danceability : tendance globalement croissante (14,7 à 23,3) ;
  - instrumentalness : baisse de 20,3 à 14,0, avec une remontée dans la dernière tranche (15,6).
- Ces écarts sont des associations, pas des effets causaux.

## Redondance entre variables
energy et loudness (0,78), energy et acousticness (-0,75), loudness et acousticness (-0,62). Risque d'instabilité des coefficients en régression linéaire.

## Artistes
- 64 159 artistes, médiane de 6 morceaux, maximum 4 058 ("Traditional", étiquette générique à exclure de l'enrichissement).
- Pour les artistes ayant au moins 2 morceaux, la popularité moyenne de leurs autres titres donne un R² de 0,667. Ce diagnostic, calculé sur toutes les données, n'est pas un résultat de modèle.
- Conséquence : un découpage aléatoire risque de surestimer la performance sur un artiste inconnu.

## Limites
- Échantillon possiblement non représentatif du catalogue Spotify (effectifs par genre inégaux).
- Popularité mesurée à une date donnée.

## Suites
Couche Silver (traitement des anomalies), enrichissement Wikidata, puis modélisation avec un protocole de découpage tenant compte des artistes.

# Couche Silver

## Objectif
Neutraliser les valeurs issues d'analyses audio probablement en échec, sans supprimer de lignes.

## Méthode
Pour les morceaux avec tempo = 0 ou time_signature = 0, mise à null de danceability, speechiness, valence, tempo et time_signature. Écriture en Parquet (`python main.py --steps silver`).

## Résultat
1 159 764 lignes conservées et 1 228 valeurs nulles dans chacune des cinq colonnes.

## Choix
- loudness > 0, popularités à 0 et durées extrêmes conservées.
- Imputation reportée dans le pipeline MLlib, ajustée sur le train uniquement.

## Protocole prévu
- Découpage combiné : 10 % des artistes réservés (test « inconnus »), puis 80/20 sur le reste (train et test « connus »).
- Métriques aussi calculées sur le test sans les popularités à 0, sans réentraînement.
- Ajout de log(duration_ms) aux variables.

## Découpage obtenu
| Jeu | Morceaux | Part | Artistes | Popularité moyenne |
|---|---|---|---|---|
| train | 835 183 | 72,0 % | 55 105 | 18,48 |
| test_known | 207 997 | 17,9 % | 37 773 | 18,50 |
| test_unknown | 116 584 | 10,1 % | 6 389 | 17,46 |

2 665 artistes hors test_unknown n'ont aucun morceau dans le train : test_known contient donc quelques artistes non vus.

# Mise en œuvre technique

## Architecture
Projet Python modulaire sous `src/`, orchestré par `main.py --steps`. Couches Raw, Bronze, Silver et Gold en Parquet.

| Module | Rôle |
|---|---|
| ingestion.py | Téléchargement et couche Bronze (schéma explicite) |
| preprocessing.py | Couche Silver |
| split.py | Découpage reproductible par hachage |
| baseline.py | Prédiction par la moyenne du train, métriques |
| features.py | Pipeline MLlib : log de la durée, imputation, encodage, assemblage |
| models.py | Régression linéaire, Random Forest, GBT, courbes d'apprentissage |

## Protocole
- Transformations apprises ajustées sur le train. La validation interne (TrainValidationSplit, 80/20, aléatoire) réutilise ces transformations : limite à noter.
- Grilles : regParam et elasticNetParam (linéaire), maxDepth (Random Forest et GBT).
- Métriques : MAE, RMSE, R² et temps d'entraînement, sur test_known et test_unknown.

## État
Code des modèles écrit et testé sur données factices. Résultats réels à produire.

## Choix des modèles
- Retenus : régression linéaire, Random Forest, GBT, comparés à la baseline (moyenne du train).
- Écartés car peu adaptés : régression isotonique, modèle de survie.
- À essayer s'il reste du temps : régression généralisée, arbre de décision, Factorization Machines.
- Impossibles ou exclus : SVR (absent de MLlib), XGBoost et LightGBM (consignes).

## Hyperparamètres (valeurs de départ)
| Modèle | Grille | Réglages fixes (essais et courbes) |
|---|---|---|
| Linéaire | regParam 0,001 / 0,01 / 0,1 ; elasticNetParam 0 / 0,5 / 1 | 0,01 ; 0,5 |
| Random Forest | maxDepth 8 / 10 | 50 arbres, profondeur 8 |
| GBT | maxDepth 3 / 5 | 50 itérations, profondeur 5 |

## Reste à faire
1. Lancer la baseline et les modèles (expérience A), puis les courbes.
2. Enrichissement Wikidata et expérience B.
3. Importance des variables et dashboard Databricks.
4. Rapport, diapos, README, dépendances (dont kagglehub et setuptools), dépôt avant le 30.