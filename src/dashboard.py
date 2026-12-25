import shutil
from functools import reduce
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.baseline import TEST_SPLITS, evaluate


def read_folders(spark: SparkSession, root: Path) -> DataFrame:
    frames = [
        spark.read.parquet(str(folder)).withColumn("source", F.lit(folder.name))
        for folder in sorted(root.iterdir()) if folder.is_dir()
    ]
    return reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), frames)


def add_model_columns(df: DataFrame, column: str) -> DataFrame:
    parts = F.split(F.col(column), "_")
    experiment = F.coalesce(F.get(parts, 1), F.lit("spotify"))
    return df.withColumn("algorithme", F.get(parts, 0)).withColumn("experience", experiment)


def baseline_rows(spark: SparkSession, gold: Path) -> DataFrame:
    data = spark.read.parquet(str(gold / "spotify_enriched"))
    mean = data.filter(F.col("split") == "train").agg(F.avg("popularity")).first()[0]
    rows = []
    for split in TEST_SPLITS:
        test = data.filter(F.col("split") == split).withColumn("prediction", F.lit(mean))
        rows.append({"model": "baseline", "split": split, **evaluate(test)})
    return spark.createDataFrame(rows)


def write_single_file(df: DataFrame, folder: Path, name: str) -> None:
    temp = folder / f"_{name}"
    df.coalesce(1).write.mode("overwrite").parquet(str(temp))
    shutil.move(str(next(temp.glob("part-*.parquet"))), str(folder / f"{name}.parquet"))
    shutil.rmtree(temp)
    print(f"{name} : écrit")


def export_dashboard(spark: SparkSession, cfg: dict, final_model: str = "gbt_combined") -> None:
    gold = Path(cfg["paths"]["gold"])
    folder = gold.parent / "dashboard"
    folder.mkdir(parents=True, exist_ok=True)

    results = read_folders(spark, gold / "results").drop("source")
    results = results.unionByName(baseline_rows(spark, gold), allowMissingColumns=True)
    results = (
        add_model_columns(results, "model")
        .withColumn("jeu", F.when(F.col("split").startswith("test_known"), "connus").otherwise("inconnus"))
        .withColumn("sous_ensemble",
                    F.when(F.col("split").endswith("_wikidata"), "enrichis")
                    .when(F.col("split").endswith("_popular"), "populaires")
                    .otherwise("tous"))
    )
    importances = add_model_columns(read_folders(spark, gold / "importances"), "source")

    data = spark.read.parquet(str(Path(cfg["paths"]["silver"]) / "spotify"))
    popularity = data.groupBy("year", "genre").agg(
        F.count("*").alias("morceaux"), F.sum("popularity").alias("popularite_totale")
    )
    predictions = (
        spark.read.parquet(str(gold / "predictions" / final_model))
        .withColumn("prediction", F.round("prediction", 1))
        .withColumn("ecart", F.round(F.col("prediction") - F.col("popularity"), 1))
        .withColumn("morceau", F.concat_ws(" - ", "artist_name", "track_name"))
    )

    tables = {
        "resultats": results,
        "importances": importances,
        "courbes_apprentissage": read_folders(spark, gold / "curves").drop("source"),
        "courbes_gbt": add_model_columns(read_folders(spark, gold / "gbt_iterations"), "model"),
        "popularite": popularity,
        "predictions": predictions,
    }
    for name, table in tables.items():
        write_single_file(table, folder, name)