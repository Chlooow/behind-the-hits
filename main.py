import argparse

from src.config import load_config
from src.split import build_split

# config de spark
from src.spark import get_spark
# pour load les données via kaggle
from src.ingestion import build_bronze, download_raw # inspect_corrupt
# nettoyage
from src.preprocessing import build_silver


STEPS = {"download": lambda spark, cfg: download_raw(cfg),
         "bronze": build_bronze,
        #  "inspect": inspect_corrupt,
        "silver": build_silver,
        "split": build_split,
}

def main() -> None:
    parser = argparse.ArgumentParser(description="Behind the Hits pipeline")
    parser.add_argument("--steps", default="check", help="étapes séparées par des virgules")
    args = parser.parse_args()

    cfg = load_config()
    spark = get_spark(cfg)
    for step in args.steps.split(","):
        if step == "check":
            print(f"Spark {spark.version} OK, master={spark.sparkContext.master}")
        elif step in STEPS:
            STEPS[step](spark, cfg)
        else:
            raise SystemExit(f"Étape inconnue : {step}")
    spark.stop()


if __name__ == "__main__":
    main()