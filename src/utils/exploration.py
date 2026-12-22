from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation

NUMERIC_COLUMNS = [
    "popularity", "year", "danceability", "energy", "key", "loudness", "mode",
    "speechiness", "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms", "time_signature",
]

AUDIO_COLUMNS = ["danceability", "energy", "loudness", "speechiness", "acousticness",
                 "instrumentalness", "liveness", "valence", "tempo"]

def correlation_matrix(df: DataFrame, columns: list[str] = NUMERIC_COLUMNS, method: str = "pearson"):
    vectors = VectorAssembler(inputCols=columns, outputCol="features").transform(df).select("features")
    return columns, Correlation.corr(vectors, "features", method).head()[0].toArray()

def anomaly_group_profile(df: DataFrame) -> DataFrame:
    group = (
        F.when((F.col("tempo") == 0) | (F.col("time_signature") == 0), "audio nul")
        .when(F.col("loudness") > 0, "loudness > 0")
        .otherwise("normal")
    )
    return df.groupBy(group.alias("groupe")).agg(
        F.count("*").alias("morceaux"),
        F.round(F.avg("popularity"), 2).alias("popularite_moy"),
        *[F.round(F.avg(c), 3).alias(c) for c in AUDIO_COLUMNS],
    )

def read_bronze(spark: SparkSession, cfg: dict) -> DataFrame:
    path = str(Path(cfg["paths"]["bronze"]) / "spotify")
    return spark.read.parquet(path).drop("_corrupt_record")

def duplicate_report(df: DataFrame) -> DataFrame:
    rows = [
        ("lignes", df.count()),
        ("lignes distinctes (toutes colonnes)", df.dropDuplicates().count()),
        ("track_id distincts", df.select("track_id").distinct().count()),
        ("(artiste, titre) distincts", df.select("artist_name", "track_name").distinct().count()),
    ]
    return df.sparkSession.createDataFrame(rows, ["mesure", "valeur"])


def popularity_summary(df: DataFrame) -> DataFrame:
    return df.agg(
        F.min("popularity").alias("min"),
        F.max("popularity").alias("max"),
        F.round(F.avg("popularity"), 2).alias("moyenne"),
        F.round(F.stddev("popularity"), 2).alias("ecart_type"),
        F.percentile_approx("popularity", 0.5).alias("mediane"),
        F.round(F.avg((F.col("popularity") == 0).cast("double")), 4).alias("part_de_zeros"),
    )


def popularity_histogram(df: DataFrame) -> DataFrame:
    return (
        df.withColumn("tranche", F.least(F.floor(F.col("popularity") / 10) * 10, F.lit(90)))
        .groupBy("tranche").count().orderBy("tranche")
    )


def numeric_ranges(df: DataFrame) -> DataFrame:
    aggs = []
    for c in NUMERIC_COLUMNS:
        aggs += [F.min(c).alias(f"{c}__min"), F.max(c).alias(f"{c}__max"), F.avg(c).alias(f"{c}__moy")]
    row = df.agg(*aggs).first()
    rows = [(c, float(row[f"{c}__min"]), float(row[f"{c}__max"]), round(row[f"{c}__moy"], 4))
            for c in NUMERIC_COLUMNS]
    return df.sparkSession.createDataFrame(rows, ["colonne", "min", "max", "moyenne"])


def anomaly_counts(df: DataFrame) -> DataFrame:
    checks = {
        "popularity = 0": F.col("popularity") == 0,
        "tempo = 0": F.col("tempo") == 0,
        "time_signature = 0": F.col("time_signature") == 0,
        "loudness > 0": F.col("loudness") > 0,
        "duration_ms < 10 s": F.col("duration_ms") < 10_000,
        "duration_ms > 20 min": F.col("duration_ms") > 1_200_000,
    }
    row = df.agg(*[F.sum(cond.cast("int")).alias(name) for name, cond in checks.items()]).first()
    return df.sparkSession.createDataFrame([(k, int(row[k])) for k in checks], ["controle", "lignes"])


def cardinalities(df: DataFrame) -> DataFrame:
    return df.agg(
        F.countDistinct("artist_name").alias("artistes_uniques"),
        F.countDistinct("genre").alias("genres_uniques"),
        F.min("year").alias("annee_min"),
        F.max("year").alias("annee_max"),
    )


def tracks_per_artist(df: DataFrame) -> DataFrame:
    return (
        df.groupBy("artist_name").count()
        .agg(
            F.min("count").alias("min"),
            F.percentile_approx("count", 0.5).alias("mediane"),
            F.max("count").alias("max"),
        )
    )


def run_exploration(spark: SparkSession, cfg: dict) -> None:
    df = read_bronze(spark, cfg)
    reports = [
        ("Doublons", duplicate_report),
        ("Popularité : résumé", popularity_summary),
        ("Popularité : histogramme (tranches de 10)", popularity_histogram),
        ("Plages des variables numériques", numeric_ranges),
        ("Contrôles d'anomalies", anomaly_counts),
        ("Cardinalités", cardinalities),
        ("Morceaux par artiste", tracks_per_artist),
    ]
    for title, fn in reports:
        print(f"\n=== {title} ===")
        fn(df).show(truncate=False)
    print("\n=== Top 10 genres ===")
    df.groupBy("genre").count().orderBy(F.desc("count")).show(10, truncate=False)
    print("=== Top 10 artistes ===")
    df.groupBy("artist_name").count().orderBy(F.desc("count")).show(10, truncate=False)

def anomaly_overlap(df: DataFrame) -> DataFrame:
    return (
        df.withColumn("tempo_0", F.col("tempo") == 0)
        .withColumn("time_signature_0", F.col("time_signature") == 0)
        .withColumn("loudness_pos", F.col("loudness") > 0)
        .groupBy("tempo_0", "time_signature_0", "loudness_pos").count()
        .orderBy(F.desc("count"))
    )

def popularity_by(df: DataFrame, col: str, min_count: int = 100) -> DataFrame:
    return (
        df.groupBy(col)
        .agg(F.count("*").alias("morceaux"), F.round(F.avg("popularity"), 2).alias("popularite_moy"))
        .filter(F.col("morceaux") >= min_count)
        .orderBy(col)
    )

def correlations(df: DataFrame) -> DataFrame:
    features = [c for c in NUMERIC_COLUMNS if c != "popularity"]
    rows = [(c, round(df.stat.corr(c, "popularity"), 4)) for c in features]
    return df.sparkSession.createDataFrame(rows, ["variable", "correlation_pearson"]).orderBy(
        F.desc(F.abs(F.col("correlation_pearson")))
    )

def artist_effect(df: DataFrame) -> DataFrame:
    by_artist = Window.partitionBy("artist_name")
    tracks = (
        df.withColumn("n", F.count("*").over(by_artist))
        .withColumn("total", F.sum("popularity").over(by_artist))
        .filter(F.col("n") >= 2)
        .withColumn("loo_mean", (F.col("total") - F.col("popularity")) / (F.col("n") - 1))
        .withColumn(
            "tranche_artiste",
            F.when(F.col("n") <= 5, "2-5").when(F.col("n") <= 20, "6-20").otherwise("21+"),
        )
    )
    return (
        tracks.rollup("tranche_artiste")
        .agg(
            F.count("*").alias("morceaux"),
            F.round(F.corr("loo_mean", "popularity"), 4).alias("correlation"),
            F.round(1 - F.avg((F.col("popularity") - F.col("loo_mean")) ** 2) / F.var_pop("popularity"), 4)
            .alias("r2_artiste"),
        )
        .withColumn("tranche_artiste", F.coalesce("tranche_artiste", F.lit("tous")))
        .orderBy("tranche_artiste")
    )

def histogram(df: DataFrame, col: str, bins: int = 10) -> DataFrame:
    low, high = df.agg(F.min(col), F.max(col)).first()
    width = (high - low) / bins
    bucket = F.least(F.floor((F.col(col) - low) / width), F.lit(bins - 1))
    return (
        df.groupBy(F.round(low + bucket * width, 2).alias("tranche"))
        .count()
        .orderBy("tranche")
    )