import time
from pathlib import Path

import matplotlib.pyplot as plt
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.ml.tuning import ParamGridBuilder, TrainValidationSplit
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.baseline import TEST_SPLITS, evaluate
from src.features import feature_stages, enriched_stages, add_artist_history, history_stages
from src.utils.visualisations import curve_chart, save_figure

SEED = 42
FRACTIONS = [0.1, 0.25, 0.5, 1.0]
POPULAR_THRESHOLD = 50
ID_COLUMNS = ["track_id", "artist_name", "track_name", "year", "genre", "split"]
VARIANTS = {"spotify": feature_stages, "enriched": enriched_stages, "history": history_stages}

ESTIMATORS = {
    "linear": (LinearRegression, {"regParam": 0.01, "elasticNetParam": 0.5},
               {"regParam": [0.001, 0.01, 0.1], "elasticNetParam": [0.0, 0.5, 1.0]}),
    "rf": (RandomForestRegressor, {"numTrees": 50, "maxDepth": 8, "seed": SEED},
           {"maxDepth": [8, 10]}),
    "gbt": (GBTRegressor, {"maxIter": 50, "maxDepth": 5, "seed": SEED},
            {"maxDepth": [3, 5]}),
}

def make_estimator(name: str):
    cls, params, _ = ESTIMATORS[name]
    return cls(labelCol="popularity", **params)

def make_search(name: str) -> TrainValidationSplit:
    estimator = make_estimator(name)
    builder = ParamGridBuilder()
    for param, values in ESTIMATORS[name][2].items():
        builder.addGrid(estimator.getParam(param), values)
    evaluator = RegressionEvaluator(labelCol="popularity", metricName="rmse")
    return TrainValidationSplit(
        estimator=estimator, estimatorParamMaps=builder.build(), evaluator=evaluator,
        trainRatio=0.8, seed=SEED,
    )

# def read_split(spark: SparkSession, cfg: dict) -> DataFrame:
#     return spark.read.parquet(str(Path(cfg["paths"]["gold"]) / "spotify_split"))
def read_split(spark: SparkSession, cfg: dict) -> DataFrame:
    return spark.read.parquet(str(Path(cfg["paths"]["gold"]) / "spotify_enriched"))

def save_rows(spark: SparkSession, cfg: dict, folder: str, name: str, rows: list[dict]) -> None:
    path = str(Path(cfg["paths"]["gold"]) / folder / name)
    spark.createDataFrame(rows).write.mode("overwrite").parquet(path)

def prepare(features, data: DataFrame, keep: list[str] | None = None) -> DataFrame:
    return features.transform(data).select("features", "popularity", *(keep or []))

def feature_importances(model, prepared: DataFrame) -> list[dict]:
    attrs = prepared.schema["features"].metadata["ml_attr"]["attrs"]
    names = {a["idx"]: a["name"] for group in attrs.values() for a in group}
    values = model.featureImportances.toArray()
    return [{"feature": names[i], "importance": float(v)} for i, v in enumerate(values)]

# def run_model(spark: SparkSession, cfg: dict, name: str, debug: bool = False) -> None:
#     data = read_split(spark, cfg)
#     train = data.filter(F.col("split") == "train")
#     if debug:
#         train = train.sample(fraction=0.01, seed=SEED)

#     start = time.time()
#     features = Pipeline(stages=feature_stages()).fit(train)
#     prepared = prepare(features, train).cache()
#     fitted = (make_estimator(name) if debug else make_search(name)).fit(prepared)
#     duration = round(time.time() - start, 1)

#     model = fitted if debug else fitted.bestModel
#     best = {p: model.getOrDefault(p) for p in ESTIMATORS[name][2]}
#     print(f"{name} : {best}, entraînement {duration} s")

#     results = []
#     for split in TEST_SPLITS:
#         test = prepare(features, data.filter(F.col("split") == split)).cache()
#         metrics = evaluate(model.transform(test))
#         print(split, metrics)
#         results.append({"model": name, "split": split, "train_seconds": duration, **metrics})
#         if name == "gbt" and not debug:
#             errors = model.evaluateEachIteration(test, "squared")
#             save_rows(spark, cfg, "gbt_iterations", split, [
#                 {"split": split, "trees": i + 1, "rmse": float(mse) ** 0.5}
#                 for i, mse in enumerate(errors)
#             ])
#         test.unpersist()

#     if not debug:
#         save_rows(spark, cfg, "results", name, results)
#         if name != "linear":
#             save_rows(spark, cfg, "importances", name, feature_importances(model, prepared))
#     prepared.unpersist()

def save_model(cfg: dict, name: str, features: PipelineModel, model) -> None:
    path = str(Path(cfg["paths"].get("models", "models")) / name)
    PipelineModel(stages=[*features.stages, model]).write().overwrite().save(path)
    print(f"Modèle sauvegardé : {path}")

def run_model(spark: SparkSession, cfg: dict, name: str, debug: bool = False,
              variant: str = "spotify") -> None:
    data = read_split(spark, cfg)
    if variant == "history":
        data = add_artist_history(data).cache()
    train = data.filter(F.col("split") == "train")
    if debug:
        train = train.sample(fraction=0.01, seed=SEED)
    suffix = "" if variant == "spotify" else f"_{variant}"
    label = f"{name}{suffix}"

    start = time.time()
    features = Pipeline(stages=VARIANTS[variant]()).fit(train)
    prepared = prepare(features, train).cache()
    fitted = (make_estimator(name) if debug else make_search(name)).fit(prepared)
    duration = round(time.time() - start, 1)

    model = fitted if debug else fitted.bestModel
    best = {p: model.getOrDefault(p) for p in ESTIMATORS[name][2]}
    print(f"{label} : {best}, entraînement {duration} s")

    results = []
    for split in TEST_SPLITS:
        rows = data.filter(F.col("split") == split)
        subsets = {
            split: rows,
            f"{split}_wikidata": rows.filter(F.col("wikidata_id").isNotNull()),
            f"{split}_popular": rows.filter(F.col("popularity") >= POPULAR_THRESHOLD),
        }
        for subset, subset_rows in subsets.items():
            test = prepare(features, subset_rows).cache()
            predictions = model.transform(test)
            bias = predictions.agg(F.avg(F.col("prediction") - F.col("popularity"))).first()[0]
            metrics = {**evaluate(predictions), "bias": round(bias, 4)}
            print(subset, metrics)
            results.append({"model": label, "split": subset, "train_seconds": duration, **metrics})
            if name == "gbt" and not debug and subset == split:
                errors = model.evaluateEachIteration(test, "squared")
                save_rows(spark, cfg, "gbt_iterations", f"{split}{suffix}", [
                    {"model": label, "split": split, "trees": i + 1, "rmse": float(mse) ** 0.5}
                    for i, mse in enumerate(errors)
                ])
            test.unpersist()

    if not debug:
        save_rows(spark, cfg, "results", label, results)
        if name != "linear":
            save_rows(spark, cfg, "importances", label, feature_importances(model, prepared))
    prepared.unpersist()

def learning_curve(spark: SparkSession, cfg: dict, name: str) -> list[dict]:
    data = read_split(spark, cfg)
    full_train = data.filter(F.col("split") == "train")
    rows = []
    for fraction in FRACTIONS:
        train = full_train if fraction == 1.0 else full_train.sample(fraction=fraction, seed=SEED)
        features = Pipeline(stages=feature_stages()).fit(train)
        prepared = prepare(features, train).cache()
        model = make_estimator(name).fit(prepared)
        row = {"model": name, "fraction": fraction, "train": evaluate(model.transform(prepared))["rmse"]}
        for split in TEST_SPLITS:
            test = prepare(features, data.filter(F.col("split") == split))
            row[split] = evaluate(model.transform(test))["rmse"]
        prepared.unpersist()
        print(row)
        rows.append(row)
    return rows

def run_curves(spark: SparkSession, cfg: dict) -> None:
    for name in ESTIMATORS:
        rows = learning_curve(spark, cfg, name)
        save_rows(spark, cfg, "curves", name, rows)
        fig = curve_chart(rows, TEST_SPLITS, name)
        save_figure(fig, f"courbe_{name}")
        plt.close(fig)

def fit_model(train: DataFrame, name: str, variant: str, debug: bool = False):
    features = Pipeline(stages=VARIANTS[variant]()).fit(train)
    prepared = prepare(features, train).cache()
    fitted = (make_estimator(name) if debug else make_search(name)).fit(prepared)
    model = fitted if debug else fitted.bestModel
    print(f"{name} {variant} : {({p: model.getOrDefault(p) for p in ESTIMATORS[name][2]})}")
    return features, model, prepared

def score(predictions: DataFrame, label: str, subset: str, duration: float) -> dict:
    bias = predictions.agg(F.avg(F.col("prediction") - F.col("popularity"))).first()[0]
    metrics = {**evaluate(predictions), "bias": round(bias, 4)}
    print(subset, metrics)
    return {"model": label, "split": subset, "train_seconds": duration, **metrics}

def test_subsets(data: DataFrame):
    for split in TEST_SPLITS:
        rows = data.filter(F.col("split") == split)
        yield split, rows
        yield f"{split}_wikidata", rows.filter(F.col("wikidata_id").isNotNull())
        yield f"{split}_popular", rows.filter(F.col("popularity") >= POPULAR_THRESHOLD)

def run_combined(spark: SparkSession, cfg: dict, name: str) -> None:
    data = add_artist_history(read_split(spark, cfg)).cache()
    train = data.filter(F.col("split") == "train")
    label = f"{name}_combined"

    start = time.time()
    fitted = {}
    for variant in ("enriched", "history"):
        features, model, prepared = fit_model(train, name, variant)
        prepared.unpersist()
        fitted[variant] = (features, model)
        save_model(cfg, f"{label}/{variant}", features, model)
    duration = round(time.time() - start, 1)
    print(f"{label} : entraînement {duration} s")

    def predict(variant: str, rows: DataFrame) -> DataFrame:
        features, model = fitted[variant]
        prepared = prepare(features, rows, ID_COLUMNS + ["wikidata_id"])
        return model.transform(prepared).drop("features")

    test = data.filter(F.col("split") != "train")
    predictions = predict("history", test.filter(F.col("artist_missing") == 0)).unionByName(
        predict("enriched", test.filter(F.col("artist_missing") == 1))
    ).cache()

    results = [score(rows, label, subset, duration) for subset, rows in test_subsets(predictions)]
    save_rows(spark, cfg, "results", label, results)
    path = str(Path(cfg["paths"]["gold"]) / "predictions" / label)
    predictions.drop("wikidata_id").write.mode("overwrite").parquet(path)
    predictions.unpersist()
    data.unpersist()