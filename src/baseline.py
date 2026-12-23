from pathlib import Path

from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

METRICS = ["mae", "rmse", "r2"]
TEST_SPLITS = ["test_known", "test_unknown"]


def evaluate(predictions: DataFrame) -> dict[str, float]:
    evaluator = RegressionEvaluator(labelCol="popularity", predictionCol="prediction")
    return {m: round(evaluator.setMetricName(m).evaluate(predictions), 4) for m in METRICS}


def run_baseline(spark: SparkSession, cfg: dict) -> None:
    data = spark.read.parquet(str(Path(cfg["paths"]["gold"]) / "spotify_split"))
    mean = data.filter(F.col("split") == "train").agg(F.avg("popularity")).first()[0]
    print(f"Moyenne du train : {mean:.4f}")
    for split in TEST_SPLITS:
        test = data.filter(F.col("split") == split).withColumn("prediction", F.lit(mean))
        print(split, evaluate(test))