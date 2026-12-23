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

def grouped_bar_chart(agg: DataFrame, category: str, values: list[str], title: str) -> Figure:
    rows = agg.collect()
    width = 0.8 / len(rows)
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, r in enumerate(rows):
        ax.bar([k + i * width for k in range(len(values))], [r[v] for v in values],
               width, label=f"{r[category]} (n={r['morceaux']})")
    ax.set_xticks([k + 0.4 - width / 2 for k in range(len(values))], values, rotation=30)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig

def heatmap(matrix, labels: list[str], title: str) -> Figure:
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    fig.tight_layout()
    return fig

def curve_chart(rows: list[dict], test_splits: list[str], name: str) -> Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    for serie in ["train", *test_splits]:
        ax.plot([r["fraction"] * 100 for r in rows], [r[serie] for r in rows],
                marker="o", label=serie)
    ax.set(title=f"Courbe d'apprentissage : {name}", xlabel="Part du train (%)", ylabel="RMSE")
    ax.legend()
    fig.tight_layout()
    return fig

def save_figure(fig: Figure, name: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"{name}.png"
    fig.savefig(path, dpi=150)
    return path