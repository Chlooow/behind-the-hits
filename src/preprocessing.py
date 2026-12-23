from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils.exploration import read_bronze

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