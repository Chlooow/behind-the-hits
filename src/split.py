from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

def assign_split(df: DataFrame) -> DataFrame:
    artist_bucket = F.pmod(F.xxhash64(F.lower(F.trim("artist_name"))), F.lit(100))
    track_bucket = F.pmod(F.xxhash64("track_id"), F.lit(100))
    return df.withColumn(
        "split",
        F.when(artist_bucket < 10, "test_unknown")
        .when(track_bucket < 20, "test_known")
        .otherwise("train"),
    )

def build_split(spark: SparkSession, cfg: dict) -> None:
    silver = spark.read.parquet(str(Path(cfg["paths"]["silver"]) / "spotify"))
    path = str(Path(cfg["paths"]["gold"]) / "spotify_split")
    assign_split(silver).write.mode("overwrite").partitionBy("split").parquet(path)
    spark.read.parquet(path).groupBy("split").agg(
        F.count("*").alias("morceaux"),
        F.countDistinct("artist_name").alias("artistes"),
        F.round(F.avg("popularity"), 2).alias("popularite_moy"),
    ).show()