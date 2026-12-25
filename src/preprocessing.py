from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils.exploration import read_bronze
from src.ingestion import raw_dir

FAILED_AUDIO_COLUMNS = ["danceability", "speechiness", "valence", "tempo", "time_signature"]

def null_failed_audio(df: DataFrame) -> DataFrame:
    failed = (F.col("tempo") == 0) | (F.col("time_signature") == 0)
    return df.withColumns(
        {c: F.when(failed, F.lit(None)).otherwise(F.col(c)) for c in FAILED_AUDIO_COLUMNS}
    )

def build_silver(spark: SparkSession, cfg: dict) -> None:
    path = str(Path(cfg["paths"]["silver"]) / "spotify")
    null_failed_audio(read_bronze(spark, cfg)).write.mode("overwrite").parquet(path)
    check_silver(spark.read.parquet(path))

def check_silver(df: DataFrame) -> None:
    print(f"Lignes : {df.count()}")
    df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in FAILED_AUDIO_COLUMNS]).show()

# rapprochement

def match_artists(candidates: DataFrame) -> DataFrame:
    return (
        candidates.groupBy("name")
        .agg(
            F.countDistinct("item").alias("items"),
            F.min("item").alias("wikidata_id"),
            F.min("artist_type").alias("artist_type"),
            F.min("country").alias("artist_country"),
            F.min("start_year").alias("artist_start_year"),
        )
        .filter(F.col("items") == 1)
        .drop("items")
        .withColumnRenamed("name", "artist_name")
    )


def build_enriched(spark: SparkSession, cfg: dict) -> None:
    candidates = spark.read.parquet(str(raw_dir(cfg) / "wikidata" / "artists"))
    matches_path = str(Path(cfg["paths"]["silver"]) / "wikidata_artists")
    match_artists(candidates).write.mode("overwrite").parquet(matches_path)
    matches = spark.read.parquet(matches_path)

    split = spark.read.parquet(str(Path(cfg["paths"]["gold"]) / "spotify_split"))
    enriched = split.join(F.broadcast(matches), "artist_name", "left")
    enriched_path = str(Path(cfg["paths"]["gold"]) / "spotify_enriched")
    enriched.write.mode("overwrite").partitionBy("split").parquet(enriched_path)

    ambiguous = candidates.groupBy("name").agg(F.countDistinct("item").alias("n")).filter("n > 1")
    print(f"artistes associés : {matches.count()}, homonymes écartés : {ambiguous.count()}")
    spark.read.parquet(enriched_path).groupBy("split").agg(
        F.count("*").alias("morceaux"),
        F.round(F.avg(F.col("wikidata_id").isNotNull().cast("int")), 3).alias("part_enrichie"),
        F.round(F.avg(F.col("artist_country").isNotNull().cast("int")), 3).alias("part_pays"),
        F.round(F.avg(F.col("artist_start_year").isNotNull().cast("int")), 3).alias("part_annee"),
    ).show()
