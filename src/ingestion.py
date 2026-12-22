import shutil
from pathlib import Path

import kagglehub
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import (
    DoubleType, IntegerType, LongType, StringType, StructField, StructType,
)

DATASET = "amitanshjoshi/spotify-1million-tracks"
CSV_NAME = "spotify_data.csv"

SCHEMA = StructType([
    StructField("_c0", LongType()),
    StructField("artist_name", StringType()),
    StructField("track_name", StringType()),
    StructField("track_id", StringType()),
    StructField("popularity", IntegerType()),
    StructField("year", IntegerType()),
    StructField("genre", StringType()),
    StructField("danceability", DoubleType()),
    StructField("energy", DoubleType()),
    StructField("key", IntegerType()),
    StructField("loudness", DoubleType()),
    StructField("mode", IntegerType()),
    StructField("speechiness", DoubleType()),
    StructField("acousticness", DoubleType()),
    StructField("instrumentalness", DoubleType()),
    StructField("liveness", DoubleType()),
    StructField("valence", DoubleType()),
    StructField("tempo", DoubleType()),
    StructField("duration_ms", LongType()),
    StructField("time_signature", IntegerType()),
    StructField("_corrupt_record", StringType()),
])

def download_raw(cfg: dict) -> None:
    raw_dir = Path(cfg["paths"]["raw"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    source_dir = Path(kagglehub.dataset_download(DATASET))
    for file in source_dir.rglob("*"):
        if file.is_file():
            shutil.copy2(file, raw_dir / file.name)
            print(f"{file.name} : {file.stat().st_size / 1e6:.1f} Mo")

def read_raw(spark: SparkSession, cfg: dict) -> DataFrame:
    return (
        spark.read.option("header", True)
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", "_corrupt_record")
        .schema(SCHEMA)
        .csv(str(Path(cfg["paths"]["raw"]) / CSV_NAME))
    )

def build_bronze(spark: SparkSession, cfg: dict) -> None:
    df = read_raw(spark, cfg).drop("_c0").cache()
    df.write.mode("overwrite").parquet(str(Path(cfg["paths"]["bronze"]) / "spotify"))
    check_bronze(spark.read.parquet(str(Path(cfg["paths"]["bronze"]) / "spotify")))
    df.unpersist()

def check_bronze(df: DataFrame) -> None:
    print(f"Lignes : {df.count()}")
    print(f"Colonnes : {len(df.columns)}")
    print(f"Lignes corrompues : {df.filter(F.col('_corrupt_record').isNotNull()).count()}")
    nulls = df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns])
    nulls.show(vertical=True)

# def inspect_corrupt(spark: SparkSession, cfg: dict) -> None:
#     df = spark.read.parquet(str(Path(cfg["paths"]["bronze"]) / "spotify"))
#     bad = df.filter(F.col("_corrupt_record").isNotNull())
#     bad.select("_corrupt_record").show(15, truncate=200, vertical=False)
#     bad.groupBy("genre").count().orderBy(F.desc("count")).show(10)
#     bad.groupBy("year").count().orderBy(F.desc("count")).show(10)