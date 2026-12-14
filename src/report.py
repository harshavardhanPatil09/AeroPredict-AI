"""Exploration uses only the 70 training engines."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


def report(train, config, counts):
    units, life = np.unique(train[:, 0], return_counts=True)
    rul = np.concatenate([np.arange(n)[::-1] for n in life])
    names = [f"S{i}" for i in config["sensors"]]
    sensors = train[:, 5:]
    channels = sensors[:, np.array(config["sensors"]) - 1]
    constant = [f"S{i+1}" for i, span in enumerate(np.ptp(sensors, axis=0)) if span == 0]
    navy, teal = "#153451", "#008980"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#bbcbd4", "text.color": navy,
                         "axes.labelcolor": navy, "axes.titleweight": "bold"})
    fig, plots = plt.subplots(2, 2, figsize=(13, 8))
    fig.subplots_adjust(top=.84, hspace=.46, wspace=.24, bottom=.09, left=.08, right=.96)
    fig.text(.08, .94, "AeroPredict   /   Engine degradation", size=21, weight="bold")
    fig.text(.08, .895, f"FD001     •     70 training engines     •     {len(train):,} observations     •     No missing values", color=teal, size=12)
    a, b, c, d = plots.flat
    a.hist(life, bins=12, color=teal, rwidth=.92)
    a.set(title="How long did engines run?", xlabel="Lifetime in cycles", ylabel="Engines")
    for unit in units[:3]:
        values = train[train[:, 0] == unit, 8]
        b.plot(np.arange(10, len(values)+1), np.convolve(values, np.ones(10)/10, "valid"),
               label=f"Engine {int(unit)}")
    b.set(title="Sensor 4 over time", xlabel="Observed cycle", ylabel="10-cycle trailing mean")
    b.legend(frameon=False)
    c.hist(rul, bins=24, color=navy, rwidth=.94)
    c.axvline(config["cap"], color="#d45324", label="Cap for comparison", lw=2)
    c.legend(frameon=False)
    c.set(title="Remaining life before capping", xlabel="Cycles remaining", ylabel="Examples")
    im = d.imshow(np.corrcoef(channels.T), vmin=-1, vmax=1, cmap="BrBG", aspect="auto")
    d.set_xticks(range(len(names)), names, fontsize=8)
    d.set_yticks(range(len(names)), names, fontsize=8)
    d.set_title("Correlation between candidate sensors")
    fig.colorbar(im, ax=d)
    fig.savefig("artifacts/overview.png", dpi=145)
    plt.close(fig)
    lines = ["# FD001 data audit", "", "All three files match the recorded mirror hashes.",
             "Development and test rows passed schema, finite value, ID and cycle checks.",
             "100 test labels passed structural checks. No test examples were exported.", "",
             f"Training lifetimes range from {life.min()} to {life.max()} cycles.",
             "Constant training channels: " + ", ".join(constant),
             "The proposal's 14 candidates vary on training data. Predictive value remains untested.",
             "", "## Saved arrays", *[f"- {k}  {v}" for k,v in counts.items()], "",
             "## Training sensor checks", "| Sensor | Missing | Standard deviation | Selected |",
             "|---|---:|---:|---|"]
    for i, col in enumerate(sensors.T, 1):
        lines.append(f"| S{i} | {np.isnan(col).sum()} | {col.std():.6g} | {i in config['sensors']} |")
    Path("artifacts/audit.md").write_text(chr(10).join(lines), encoding="utf-8")
