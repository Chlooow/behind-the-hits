import shutil
import json
import time
from pathlib import Path

# pour l'ingestion de l'enrichissement
import dlt
import requests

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

# pour l'ingestion de l'enrichissement
ENDPOINT = "https://query.wikidata.org/sparql"
HEADERS = {
    "User-Agent": "behind-the-hits/1.0 (university project)",
    "Accept": "application/sparql-results+json",
}
TOP_ARTISTS = 10_000
BATCH_SIZE = 50
LOAD_SIZE = 500
EXCLUDED = ["Traditional", "Various Artists"]
SCHEMA = {
    "name": {"data_type": "text"},
    "item": {"data_type": "text"},
    "artist_type": {"data_type": "text"},
    "country": {"data_type": "text"},
    "start_year": {"data_type": "bigint"},
}

QUERY = """
SELECT DISTINCT ?name ?item ?type ?country ?date WHERE {
  VALUES ?label { %s }
  ?item rdfs:label ?label .
  {
    ?item wdt:P31 wd:Q5 ; wdt:P106/wdt:P279* wd:Q639669 .
    BIND("solo" AS ?type)
    OPTIONAL { ?item wdt:P27 ?place . ?place rdfs:label ?country . FILTER(LANG(?country) = "en") }
    OPTIONAL { ?item wdt:P569 ?date }
  } UNION {
    ?item wdt:P31/wdt:P279* wd:Q215380 .
    BIND("group" AS ?type)
    OPTIONAL { ?item wdt:P495 ?place . ?place rdfs:label ?country . FILTER(LANG(?country) = "en") }
    OPTIONAL { ?item wdt:P571 ?date }
  }
  BIND(STR(?label) AS ?name)
}
"""

# QUERY = """
# SELECT ?name ?item ?type ?country ?date WHERE {
#   VALUES ?label { %s }
#   ?item rdfs:label ?label .
#   {
#     ?item wdt:P31 wd:Q5 ; wdt:P106/wdt:P279* wd:Q639669 .
#     BIND("solo" AS ?type)
#     OPTIONAL { ?item wdt:P27 ?place }
#     OPTIONAL { ?item wdt:P569 ?date }
#   } UNION {
#     ?item wdt:P31/wdt:P279* wd:Q215380 .
#     BIND("group" AS ?type)
#     OPTIONAL { ?item wdt:P495 ?place }
#     OPTIONAL { ?item wdt:P571 ?date }
#   }
#   OPTIONAL { ?place rdfs:label ?country . FILTER(LANG(?country) = "en") }
#   BIND(STR(?label) AS ?name)
# }
# """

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

# -------------

# ingestion enrichissement

def raw_dir(cfg: dict) -> Path:
    return Path(cfg["paths"]["raw"]) / "wikidata"


def top_artists(spark: SparkSession, cfg: dict) -> list[str]:
    silver = spark.read.parquet(str(Path(cfg["paths"]["silver"]) / "spotify"))
    rows = (
        silver.filter(F.col("artist_name").isNotNull() & ~F.col("artist_name").isin(EXCLUDED))
        .groupBy("artist_name")
        .count()
        .orderBy(F.desc("count"), "artist_name")
        .limit(TOP_ARTISTS)
        .collect()
    )
    return [row["artist_name"] for row in rows]


def build_query(names: list[str]) -> str:
    labels = " ".join(
        f"{json.dumps(name, ensure_ascii=False)}@{lang}" for name in names for lang in ("en", "mul")
    )
    return QUERY % labels


def fetch(names: list[str], attempts: int = 4) -> list[dict]:
    for attempt in range(attempts):
        try:
            response = requests.post(
                ENDPOINT, data={"query": build_query(names)}, headers=HEADERS, timeout=90
            )
            response.raise_for_status()
            return response.json()["results"]["bindings"]
        except (requests.RequestException, ValueError) as error:
            if attempt == attempts - 1:
                raise
            print(f"nouvelle tentative après erreur : {error}")
            time.sleep(15 * (attempt + 1))


def parse(binding: dict) -> dict:
    value = lambda key: binding.get(key, {}).get("value")
    date = value("date")
    year = int(date[:4]) if date and date[:4].isdigit() else None
    return {
        "name": value("name"),
        "item": value("item"),
        "artist_type": value("type"),
        "country": value("country"),
        "start_year": year,
    }


@dlt.resource(name="artists", write_disposition="append", columns=SCHEMA)
def artists(names: list[str]):
    done = dlt.current.resource_state().setdefault("done", {})
    for start in range(0, len(names), BATCH_SIZE):
        batch = [name for name in names[start:start + BATCH_SIZE] if name not in done]
        if not batch:
            continue
        yield [parse(binding) for binding in fetch(batch)]
        done.update(dict.fromkeys(batch, True))
        time.sleep(1)


def collect_wikidata(spark: SparkSession, cfg: dict) -> None:
    names = top_artists(spark, cfg)
    folder = raw_dir(cfg).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    pipeline = dlt.pipeline(
        pipeline_name="wikidata",
        pipelines_dir=str(folder / "_state"),
        destination=dlt.destinations.filesystem(bucket_url=folder.as_uri()),
        dataset_name="wikidata",
    )
    for start in range(0, len(names), LOAD_SIZE):
        chunk = names[start:start + LOAD_SIZE]
        pipeline.run(artists(chunk), loader_file_format="parquet")
        print(f"{start + len(chunk)}/{len(names)} artistes traités")