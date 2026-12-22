import os
import sys

from pyspark.sql import SparkSession

def get_spark(cfg: dict) -> SparkSession:
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    s = cfg["spark"]
    return (
        SparkSession.builder.master(s["master"])
        .appName(s["app_name"])
        .config("spark.driver.memory", s["driver_memory"])
        .config("spark.sql.shuffle.partitions", s["shuffle_partitions"])
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.ui.enabled", str(s["ui_enabled"]).lower())
        # .config("spark.local.dir", s["local_dir"])
        .getOrCreate()
    )