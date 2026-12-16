"""Build the research summary from completed experiment CSVs without training."""
import json
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.benchmark_inference import records
from src.experiment_data import CFG, ROOT


def values(rows, metric):
    return [float(r[metric]) for r in rows]


def avg(rows, key):
    return mean(values(rows, key))


def spread(rows, key):
    numbers = values(rows, key)
    return f"{mean(numbers):.2f} ± {stdev(numbers):.2f}"


def select(rows, subset, run=None):
    group = [r for r in rows if r["subset"] == subset and (run is None or r["run"] == run)]
    if sorted(int(row["seed"]) for row in group) != sorted(CFG["seeds"]):
        raise ValueError(f"Missing or duplicate runs for {subset} {run}")
    return group


def main():
    search, ablations, seeds, targets, speeds, engines = [
        records(name) for name in ("search","ablation","seeds","targets","inference","engine_metrics")]
    best = json.loads((ROOT / "best_parameters.json").read_text())
    if len(search) != CFG["trials"] or len(ablations) != 14:
        raise ValueError("Incomplete experiments")
    winner = min(search, key=lambda row: float(row["rmse"]))
    if not all(str(v) == winner[k] for k,v in best.items()):
        raise ValueError("Search configuration mismatch")
    lines = ["# AeroPredict development experiments", "",
             "These are validation trajectory scores in cycles. No official test rows were used for selection.",
             "The training sampler uses every fifth endpoint for FD001/003 and every twelfth for FD002/004.",
             "Each history still uses consecutive readings. Validation includes every cycle.",
             "Seeds 42, 123 and 456 change initialization and training order. Engine assignments are fixed.",
             "± indicates sample standard deviation across seeds. It does not measure uncertainty across new fleets.", "",
             "## Selected hybrid", "",
             f"Optuna selected {winner['run']} by full FD001 validation RMSE ({float(winner['rmse']):.2f}) "
             f"from {len(search)} trials of up to six epochs each, with capped training labels.",
             f"Window {best['window']}, GRU width {best['hidden']}, {best['filters']} filters per path, "
             f"kernels {best['kernel']} and {best['kernel']+2}, batch {best['batch']}, "
             f"learning rate {best['lr']:.6f}, dropout {best['dropout']:.3f}.",
             "The selected configuration was retrained separately for each subset, for up to 12 epochs. "
             "The same validation engines select the checkpoint and supply these scores.", "",
             "| Dataset | Train / validation / reserved | Windows scored | Full RMSE | Capped RMSE | Full MAE | Equal-engine MAE |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s, counts in CFG["subsets"].items():
        group = select(seeds,s)
        for r in group:
            units = [u for u in engines if u["subset"] == s and u["seed"] == r["seed"]]
            assert len(units) == counts[1]
            np.testing.assert_allclose(avg(units,"mae"), float(r["macro_mae"]), atol=.0001)
        lines.append(f"| {s} | {' / '.join(map(str,counts[:3]))} | {group[0]['validation_windows']} | "
                     f"{spread(group,'rmse')} | {spread(group,'capped_rmse')} | {avg(group,'mae'):.2f} | {avg(group,'macro_mae'):.2f} |")
    lines.extend(["", "## Paired target comparison", "",
                  "The 30-cycle reference hybrid is identical across each pair except for its training labels. "
                  "Full and capped columns use different references for the same predictions. The capped reference is min(RUL, 125).", "",
                  "| Dataset | Capped training, full RMSE | Uncapped training, full RMSE | Capped training, capped RMSE | Uncapped training, capped RMSE |",
                  "|---|---:|---:|---:|---:|"])
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),sharey=True)
    for s in CFG["subsets"]:
        cap, full = select(targets,s,"cap"), select(targets,s,"full")
        lines.append(f"| {s} | {spread(cap,'rmse')} | {spread(full,'rmse')} | {spread(cap,'capped_rmse')} | {spread(full,'capped_rmse')} |")
    for ax, key, title in zip(axes, ["rmse","capped_rmse"], ["Full remaining life","Reference capped at 125 cycles"]):
        for j, (run,color,label) in enumerate([("cap","#245483","Capped training"),("full","#008574","Uncapped training")]):
            groups = [select(targets,s,run) for s in CFG["subsets"]]
            y = np.arange(len(groups)) + (j-.5)*.35
            bars = ax.barh(y,[avg(g,key) for g in groups],height=.31,color=color,label=label)
            ax.bar_label(bars,fmt="%.1f",padding=3,fontsize=9)
        ax.set_yticks(range(4),list(CFG["subsets"]))
        ax.margins(x=.2)
        ax.set_title(title)
        ax.set_xlabel("Mean validation RMSE in cycles")
        ax.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2,frameon=False)
    fig.tight_layout(rect=(0,.09,1,1))
    fig.savefig(ROOT / "targets.png", dpi=140)
    plt.close(fig)
    lines.extend(["", "![Comparison by target](targets.png)", "", "## Controlled comparisons", "",
                  "Seed 42 only. Compare each row with its subset reference, except gru_only versus cnn_gru which isolates convolution. "
                  "S4 outage replaces that standardized channel with zero. Sensor dropout randomly masks whole channels during training.", "",
                  "| Dataset | Variant | Full RMSE | Capped RMSE | Full RMSE without S4 |",
                  "|---|---|---:|---:|---:|"])
    for r in ablations:
        lines.append(f"| {r['subset']} | {r['run']} | {float(r['rmse']):.2f} | {float(r['capped_rmse']):.2f} | {float(r['offline_s4_rmse']):.2f} |")
    lines.extend(["", "## CPU cost of selected checkpoints", "",
                  "Single-thread CPU inference, one window, 10 warmups and 100 timed passes per checkpoint. "
                  "Values are averaged across seeds. Timing excludes preprocessing and HTTP. RSS includes the full Python process and data. "
                  "Training time includes validation and may reflect concurrent jobs.", "",
                  "| Subset | Parameters | Checkpoint KiB | Training seconds | Median ms | P95 ms | RSS MiB |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for s in CFG["subsets"]:
        g = select(speeds,s)
        lines.append(f"| {s} | {g[0]['parameters']} | {avg(g,'file_bytes')/1024:.1f} | {avg(g,'training_seconds'):.1f} | "
                     f"{avg(g,'median_ms'):.2f} | {avg(g,'p95_ms'):.2f} | {avg(g,'process_rss_mib'):.1f} |")
    lines.extend(["", "The auxiliary quantiles in the CSVs are uncalibrated and use the corresponding training target. "
                  "The dashboard still uses its original calibrated checkpoint. No deployment selection is made here."])
    (ROOT / "report.md").write_text(chr(10).join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
