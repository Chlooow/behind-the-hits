from pyspark.sql import functions as F

from src.config import load_config
from src.spark import get_spark
from src.utils.exploration import *
from src.utils.visualisations import bar_chart, grouped_bar_chart, heatmap, save_figure


def run_eda(spark, cfg):
    df = read_bronze(spark, cfg).cache()

    # PARTIE 1 : EDA
    # Objectif
    # Cette analyse exploratoire des donnees (EDA) vise a comprendre le contenu et la qualite du
    # jeu de donnees Spotify avant toute transformation ou modelisation. Elle permettra de
    # reperer les problemes de donnees, de decrire les caracteristiques des morceaux et de faire
    # emerger des tendances utiles pour la suite du projet.
    # Jeu de donnees
    # Les donnees a analyser sont stockees au format Parquet dans data/bronze/spotify. Elles
    # contiennent des informations sur les morceaux (artiste, titre, genre, annee, popularite)
    # ainsi que leurs caracteristiques audio (danceabilite, energie, tempo, etc.).
    # Deroulement de l'EDA
    # 1. Charger les donnees Bronze et examiner le schema ainsi que quelques lignes.
    # 2. Mesurer la taille du jeu de donnees et verifier les valeurs manquantes, les doublons et
    # les lignes corrompues.
    # 3. Etudier les distributions des variables numeriques et categoriales, notamment la
    # popularite, les annees et les genres.
    # 4. Explorer les relations entre les caracteristiques audio et la popularite, puis comparer
    # les tendances selon le genre ou l'annee.
    # 5. Resumer les observations, limites et pistes de preparation des donnees pour les etapes
    # suivantes.

    # 1. Structure et volumétrie
    # Objectif : vérifier schéma, volume, exigence du million de lignes

    df.printSchema()
    df.show(5)
    print(df.count(), "lignes,", len(df.columns), "colonnes")

    # 1 159 764 lignes, 19 colonnes, types conformes. L'exigence du million de lignes est
    # satisfaite (au moins 1 million de lignes ou 1 Go).  Taille brute : 175,8 Mo.

    # Valeurs manquantes et lignes corrompues
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show(vertical=True)
    brut = spark.read.parquet(f"{cfg['paths']['bronze']}/spotify")
    print(brut.filter(F.col("_corrupt_record").isNotNull()).count())

    # Aucune valeur nulle dans les 19 colonnes et aucune ligne corrompue. Les zéros suspects
    # (tempo, time_signature) sont traités en section 4.

    # 2. Unicité
    # Objectif : détecter les doublons.

    duplicate_report(df).show(truncate=False)

    # Il n'y a aucun doublon : lignes, lignes distinctes, track_id et couples (artiste, titre)
    # valent tous 1 159 764. Pas de déduplication à faire. La comparaison est exacte : les
    # variantes de casse ou d'écriture ne sont pas testées.

    # 3. Variable cible
    # Objectif : forme de la distribution de popularity

    popularity_summary(df).show()
    fig = bar_chart(popularity_histogram(df), "tranche", "count",
                    "Distribution de la popularité", "Tranche de popularité", "Nombre de morceaux")
    save_figure(fig, "popularite_histogramme")

    # Min 0, max 100, moyenne 18,38, médiane 15, écart-type 15,89, 13,66 % de zéros. La
    # distribution est asymétrique, avec une moyenne supérieure à la médiane.
    # Sur un jeu de test, on attend d'une base dite " moyenne", un RMSE proche de 15,9 et un R²
    # proche de 0.

    # 4. Qualité des variables audio
    # Objectif : repérer les valeurs impossibles et tester si elles coïncident.

    numeric_ranges(df).show(truncate=False)
    anomaly_counts(df).show(truncate=False)
    anomaly_overlap(df).show()

    # Les durées extrêmes (jusqu'à 100 min) sont conservées. Les zéros de danceability et
    # d'energy sont comptés avec les outliers.

    # Les 1 199 morceaux avec tempo = 0 ont tous time_signature = 0 (29 autres ont seulement
    # time_signature = 0).
    # Hypothèse métier : une analyse audio en échec.
    # loudness > 0 concerne 1 198 morceaux, dont 2 seulement ont aussi un audio nul. Le maximum
    # (6,17 dB) ne suffit pas à conclure à une erreur.
    # danceability = 0, energy = 0 et les durées extrêmes (jusqu'à 100 min)

    # Distributions des variables audio
    cols = ["danceability", "energy", "loudness", "speechiness", "acousticness",
            "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]

    for col, q in zip(cols, df.approxQuantile(cols, [0.25, 0.5, 0.75], 0.01)):
        print(col, q)

    for col in cols[:-1]:
        save_figure(bar_chart(histogram(df, col), "tranche", "count", col, col, "Morceaux"), f"hist_{col}")

    # danceability et tempo forment des distributions en cloche (médianes 0,55 et 122 BPM).
    # energy est concentrée vers les valeurs hautes (médiane 0,69), et valence est assez étalée.
    # speechiness, liveness, acousticness et instrumentalness sont très asymétriques, et près de
    # 0. acousticness et instrumentalness remontent aussi près de 1 alors que speechiness
    # présente un petit groupe au-delà de 0,87.
    # La durée médiane est de 225 s (quartiles : 181 et 285 s). Ces quantiles sont approchés.

    profile = anomaly_group_profile(df)
    profile.show(truncate=False)
    fig = bar_chart(profile, "groupe", "popularite_moy", "Popularité moyenne par groupe", "Groupe", "Popularité moyenne")
    save_figure(fig, "anomalies_popularite")

    cols = ["danceability", "energy", "speechiness", "acousticness", "instrumentalness", "liveness", "valence"]
    fig = grouped_bar_chart(profile, "groupe", cols, "Profil audio moyen par groupe")
    save_figure(fig, "anomalies_profil_audio")

    # Le groupe « audio nul » (1 228 morceaux) a une danceability, une speechiness et une
    # valence presque nulles, ce qui renforce l'hypothèse d'une analyse en échec. Le groupe
    # loudness > 0 (1 196) est très énergique (0,95 contre 0,64). Les popularités moyennes
    # restent proches : 17,7, 17,3 et 18,4.

    # Popularité médiane par année
    df.groupBy("year").agg(F.percentile_approx("popularity", 0.5).alias("mediane")).orderBy("year").show(30)

    # Outliers (IQR) et zéros restants
    for c in ["duration_ms", "tempo", "loudness"]:
        q1, q3 = df.approxQuantile(c, [0.25, 0.75], 0.01)
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        print(c, low, high, df.filter((F.col(c) < low) | (F.col(c) > high)).count())
    for c in ["danceability", "energy"]:
        print(c, "= 0 :", df.filter(F.col(c) == 0).count())

    # 5,5 % des durées, 6,3 % des loudness et 0,5 % des tempos sortent des bornes IQR. Ce ne
    # sont pas forcément des erreurs. danceability = 0 concerne 1 199 morceaux, energy = 0 en
    # concerne 25.

    # 5. Genres et années
    # Objectif : répartition et popularité moyenne par catégorie.

    df.groupBy("genre").count().orderBy(F.desc("count")).show(10, truncate=False)
    popularity_by(df, "year").show(30)
    popularity_by(df, "genre").orderBy(F.desc("popularite_moy")).show(10)

    # 82 genres aux effectifs inégaux : 21 852 morceaux pour black-metal, 6 235 pour pop, 3 319
    # pour rock. L'échantillon n'est pas forcément représentatif du catalogue Spotify.
    # La popularité moyenne passe de 10,7 (2000) à 31,1 (2022), puis à 19,9 en 2023. Hypothèse :
    # les titres récents n'ont pas encore accumulé leurs écoutes.
    # Les écarts entre genres sont forts : pop 55,7, hip-hop 46,3, rock 46,2.

    df.groupBy("year").agg(
        F.round(F.avg((F.col("popularity") == 0).cast("double")), 3).alias("part_de_zeros")
    ).orderBy("year").show(30)

    # La part de zéros baisse de 24,3 % (2000) à 4,0 % (2022), puis remonte à 18,2 % en 2023.

    # Variables catégorielles
    for c in ["key", "mode", "time_signature"]:
        popularity_by(df, c, min_count=1).show()
    df.groupBy("genre").count().agg(
        F.min("count"), F.percentile_approx("count", 0.5), F.max("count")).show()

    # 6. Artistes
    # Objectif : dimensionner l'enrichissement externe et le risque de fuite.

    cardinalities(df).show()
    tracks_per_artist(df).show()
    df.groupBy("artist_name").count().orderBy(F.desc("count")).show(10, truncate=False)

    # 64 159 artistes uniques, médiane de 6 morceaux par artiste, max 4 058. Le top 10 contient
    # "Traditional" (4 058), qui n'est pas un artiste mais une étiquette générique. point de
    # vigilance : Elle ne doit jamais être envoyée à Wikidata, sous peine de faux appariements.

    artist_effect(df).show()

    # Pour les artistes ayant au moins 2 morceaux, la popularité moyenne de leurs autres titres
    # explique à elle seule environ 67 % de la variance (R² = 0,667). Un découpage aléatoire
    # train/test risque donc de surestimer la capacité à prédire pour un artiste inconnu. Ce
    # diagnostic porte sur toutes les données : ce n'est pas un résultat de modèle.

    # 7. Relations avec la cible
    # Objectif : variables les plus liées à popularity.

    correlations(df).show(truncate=False)

    # Les corrélations linéaires avec la popularité sont faibles, sauf year (0,35). Suivent
    # instrumentalness (−0,15), duration_ms (−0,12), loudness (+0,10) et danceability (+0,10).
    # Les autres sont sous 0,06 en valeur absolue.
    # Pearson ne mesure ni les effets non linéaires ni la causalité.

    labels, matrix = correlation_matrix(df)
    fig = heatmap(matrix, labels, "Corrélations de Pearson")
    save_figure(fig, "correlations_pearson")

    # Certaines variables explicatives sont fortement liées : energy et loudness (0,78), energy
    # et acousticness (−0,75), loudness et acousticness (−0,62). Cette redondance peut rendre
    # instables les coefficients d'une régression linéaire.

    # Popularité par tranche audio
    for c in ["danceability", "energy", "acousticness", "instrumentalness", "valence"]:
        tranche = F.least(F.floor(F.col(c) * 10), F.lit(9)) / 10
        df.groupBy(tranche.alias(c)).agg(
            F.count("*").alias("morceaux"), F.round(F.avg("popularity"), 2).alias("popularite_moy")
        ).orderBy(c).show()

    # energy, valence et acousticness ont des effets non linéaires, ce qui justifie de tester
    # des modèles à base d'arbres.

    # 8. Synthèse
    # - Données : 1 159 764 morceaux (2000-2023), 82 genres, 64 159 artistes, sans doublon
    # exact.
    # - Cible : asymétrique, 13,66 % de zéros.
    # - Qualité : audios nuls, loudness positif et durées extrêmes à traiter.
    # - Signaux : année et genre ; variables audio faiblement corrélées à la cible.
    # - Limites : effectifs par genre inégaux, popularité mesurée à une date donnée.
    # - À décider en préparation : traitement des anomalies et des zéros, séparation aléatoire
    # ou par artiste.
    # - Artistes : forte dépendance entre la popularité et l'artiste (R² diagnostic de 0,667).
    # - Redondance : energy, loudness et acousticness sont fortement corrélées.
    # - Distributions : plusieurs variables audio très asymétriques.
    # - Outliers (IQR) : 5,5 % des durées, 6,3 % des loudness, 0,5 % des tempos ; conservés.
    # - Effets non linéaires : energy, valence et acousticness, ce qui justifie des modèles à
    # base d'arbres.
    # - Catégorielles : key et mode ont des écarts de popularité faibles.
    # - Décisions : audios en échec mis à null, loudness > 0 conservé, découpage combiné.

    df.unpersist()


if __name__ == "__main__":
    cfg = load_config()
    spark = get_spark(cfg)
    try:
        run_eda(spark, cfg)
    finally:
        spark.stop()