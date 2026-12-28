import argparse

from src.config import load_config
from src.split import build_split

# config de spark
from src.spark import get_spark
# pour load les données via kaggle et l'enchissement
from src.ingestion import build_bronze, download_raw, collect_wikidata # inspect_corrupt
# nettoyage
from src.preprocessing import build_silver, build_enriched
# base
from src.baseline import run_baseline
# nos models de prediction
from src.models import run_curves, run_model, run_combined, run_bootstrap, run_extra
# dashboard databricks
from src.dashboard import export_dashboard

MODELS = ["linear", "rf", "gbt"]

STEPS = {
    "download": lambda spark, cfg: download_raw(cfg),
    "bronze": build_bronze,
    "silver": build_silver,
    "split": build_split,
    "baseline": run_baseline,
    **{name: lambda spark, cfg, n=name: run_model(spark, cfg, n) for name in MODELS},
    **{f"{name}_debug": lambda spark, cfg, n=name: run_model(spark, cfg, n, debug=True)
       for name in MODELS},
    "curves": run_curves,
    "wikidata": collect_wikidata,
    "enrich": build_enriched,
    # **{f"{name}_enriched": lambda spark, cfg, n=name: run_model(spark, cfg, n, enriched=True)
    #    for name in MODELS},
    **{f"{name}_{variant}": lambda spark, cfg, n=name, v=variant: run_model(spark, cfg, n, variant=v)
       for name in MODELS for variant in ("enriched", "history")},
    **{f"{name}_combined": lambda spark, cfg, n=name: run_combined(spark, cfg, n) for name in MODELS},
    "dashboard": export_dashboard,
    "bootstrap": run_bootstrap,
    "extra": run_extra,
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