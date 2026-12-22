import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def load_config(path: str = "configs/config.toml") -> dict:
    with open(ROOT / path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["paths"] = {k: str(ROOT / v) for k, v in cfg["paths"].items()}
    return cfg