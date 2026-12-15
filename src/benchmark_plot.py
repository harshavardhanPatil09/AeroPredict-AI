"""Plot the frozen endpoint predictions against full test references."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_endpoints(folder: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4))
    for ax, subset, name, title in zip(axes, ("FD001", "FD002"), ("XGBoost", "regime"),
                                      ("XGBoost", "Condition-specific CNN-GRU")):
        with (folder / f"{subset}.csv").open() as file:
            rows = list(csv.DictReader(file))
        actual = np.array([int(row["actual"]) for row in rows])
        pred = np.array([float(row[name]) for row in rows])
        limit = max(actual.max(), pred.max()) + 8
        ax.plot([0, limit], [0, limit], "--", color="#63718a", label="Perfect estimate")
        ax.axhline(125, color="#dc8128", lw=1.3, label="Training target cap")
        ax.scatter(actual, pred, color="#147d83", s=19, alpha=.68, edgecolors="none")
        ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="Actual remaining cycles",
               ylabel="Predicted cycles", title=f"{subset}  /  {title}  ({len(rows)} engines)")
        ax.set_aspect("equal")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.13)
    fig.suptitle("AeroPredict   /   Held-out test engines", color="#132d51", weight="bold", size=16)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=(0,.07,1,.98))
    fig.savefig(folder / "endpoints.png", dpi=130)
    plt.close(fig)
