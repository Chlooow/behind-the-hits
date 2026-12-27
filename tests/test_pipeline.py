import unittest
import os
import sys

os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from src.features import HISTORY_FEATURES, add_artist_history
from src.split import assign_split


class PipelineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = SparkSession.builder.master("local[2]").appName("tests").getOrCreate()
        cls.tracks = cls.spark.range(2000).select(
            F.concat(F.lit("track_"), "id").alias("track_id"),
            F.concat(F.lit("artist_"), F.col("id") % 100).alias("artist_name"),
            F.concat(F.lit("title_"), "id").alias("track_name"),
            (F.col("id") % 90).cast("int").alias("popularity"),
        )

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def splits(self, data):
        return {row.track_id: row.split for row in assign_split(data).collect()}

    def history(self, data):
        rows = add_artist_history(data).select("track_id", *HISTORY_FEATURES).collect()
        return {row.track_id: tuple(row)[1:] for row in rows}

    def test_split_is_reproducible(self):
        self.assertEqual(self.splits(self.tracks), self.splits(self.tracks.repartition(7)))

    def test_unknown_artists_are_absent_from_train(self):
        split = assign_split(self.tracks)
        train = split.filter(F.col("split") == "train").select("artist_name").distinct()
        unknown = split.filter(F.col("split") == "test_unknown").select("artist_name").distinct()
        self.assertGreater(unknown.count(), 0)
        self.assertEqual(train.intersect(unknown).count(), 0)

    def test_history_ignores_test_popularity(self):
        split = assign_split(self.tracks)
        altered = split.withColumn(
            "popularity",
            F.when(F.col("split") == "train", F.col("popularity")).otherwise(F.lit(100)),
        )
        self.assertEqual(self.history(split), self.history(altered))


if __name__ == "__main__":
    unittest.main()