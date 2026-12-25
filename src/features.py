from pyspark.ml.feature import Imputer, OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

HISTORY_FOLDS = 10
HISTORY_FEATURES = ["artist_mean_popularity", "artist_missing", "artist_track_count"]
MEDIAN_COLUMNS = ["danceability", "speechiness", "valence", "tempo"]
MODE_COLUMNS = ["time_signature"]
CATEGORICAL_COLUMNS = ["genre", "key", "time_signature"]
NUMERIC_FEATURES = [
    "year", "danceability", "energy", "loudness", "mode", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "log_duration",
]


def feature_stages() -> list:
    indexed = [f"{c}_index" for c in CATEGORICAL_COLUMNS]
    encoded = [f"{c}_vector" for c in CATEGORICAL_COLUMNS]
    return [
        SQLTransformer(statement="SELECT *, ln(duration_ms) AS log_duration FROM __THIS__"),
        Imputer(inputCols=MEDIAN_COLUMNS, outputCols=MEDIAN_COLUMNS, strategy="median"),
        Imputer(inputCols=MODE_COLUMNS, outputCols=MODE_COLUMNS, strategy="mode"),
        StringIndexer(inputCols=CATEGORICAL_COLUMNS, outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded),
        VectorAssembler(inputCols=NUMERIC_FEATURES + encoded, outputCol="features"),
    ]


def enriched_stages() -> list:
    *stages, assembler = feature_stages()
    categories = ["country", "artist_kind"]
    indexed = [f"{c}_index" for c in categories]
    encoded = [f"{c}_vector" for c in categories]
    assembler.setInputCols(
        assembler.getInputCols() + ["start_year_imputed", "start_year_missing"] + encoded
    )
    return stages + [
        SQLTransformer(statement=(
            "SELECT *, coalesce(artist_country, 'unknown') AS country, "
            "coalesce(artist_type, 'unknown') AS artist_kind, "
            "cast(artist_start_year AS double) AS start_year, "
            "cast(artist_start_year IS NULL AS int) AS start_year_missing FROM __THIS__"
        )),
        Imputer(inputCols=["start_year"], outputCols=["start_year_imputed"], strategy="median"),
        StringIndexer(inputCols=categories, outputCols=indexed, handleInvalid="keep"),
        OneHotEncoder(inputCols=indexed, outputCols=encoded),
        assembler,
    ]


def add_artist_history(data: DataFrame) -> DataFrame:
    title = F.xxhash64("artist_name", F.lower("track_name"))
    fold = F.when(F.col("split") == "train", F.pmod(title, F.lit(HISTORY_FOLDS)))
    data = data.withColumn("fold", fold)

    train = data.filter(F.col("split") == "train")
    per_fold = train.groupBy("artist_name", "fold").agg(
        F.sum("popularity").alias("fold_sum"), F.count("*").alias("fold_count")
    )
    per_artist = per_fold.groupBy("artist_name").agg(
        F.sum("fold_sum").alias("artist_sum"), F.sum("fold_count").alias("artist_count")
    )
    train_mean = train.agg(F.avg("popularity")).first()[0]

    others = F.coalesce("artist_count", F.lit(0)) - F.coalesce("fold_count", F.lit(0))
    others_sum = F.coalesce("artist_sum", F.lit(0)) - F.coalesce("fold_sum", F.lit(0))
    return (
        data.join(per_artist, "artist_name", "left")
        .join(per_fold, ["artist_name", "fold"], "left")
        .withColumn("artist_track_count", others)
        .withColumn("artist_missing", (others == 0).cast("int"))
        .withColumn("artist_mean_popularity",
                    F.when(others > 0, others_sum / others).otherwise(F.lit(train_mean)))
        .drop("fold", "fold_sum", "fold_count", "artist_sum", "artist_count")
    )


def history_stages() -> list:
    stages = enriched_stages()
    assembler = stages[-1]
    assembler.setInputCols(assembler.getInputCols() + HISTORY_FEATURES)
    return stages