from pyspark.ml.feature import Imputer, OneHotEncoder, SQLTransformer, StringIndexer, VectorAssembler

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

# enrichissement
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