from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from pyspark.sql import DataFrame

from src.config import ROOT

FIGURES_DIR = ROOT / "reports" / "figures"

def bar_chart(agg: DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str) -> Figure:
    rows = agg.collect()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(r[x]) for r in rows], [r[y] for r in rows])
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    fig.tight_layout()
    return fig

def save_figure(fig: Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150)
    return path