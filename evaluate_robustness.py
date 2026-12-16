"""Reproduce FD001 validation with consistent faults across overlapping windows."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.evaluation import interval_metrics, metrics
from src.uncertainty import ROOT, bounds, encode, endpoints, load_split, restore


def scenarios(data, meta):
    x = torch.from_numpy(data["X"])
    yield "Clean", x
    rng = np.random.default_rng(meta["seed"] + 1000)
    # Every physical reading receives one noise draw, shared by all its windows.
    index = np.arange(len(x))[:, None] + np.arange(1-x.size(1), 1)
    index = np.where(data["mask"], index, 0)
    uniform = rng.random((len(x), x.size(2)))
    for rate in (.1, .3):
        yield f"Random loss {rate:.0%}", x.masked_fill(torch.from_numpy(uniform[index] < rate), torch.nan)
    failed = x.clone()
    failed[:, :, meta["sensors"].index(4)] = torch.nan
    yield "S4 offline", failed
    block = (data["cycle"][index] - 1) % 50 >= 40
    yield "10 cycles offline per 50", x.masked_fill(torch.from_numpy(block[..., None]), torch.nan)
    noise = rng.normal(0, .2, uniform.shape).astype("float32")
    yield "Noise (0.2 SD)", x + torch.from_numpy(noise[index])


def summarize(y, pred):
    low, median, high = pred.T
    scores = metrics(y, median)
    interval = interval_metrics(y, low, high)
    return [scores["RMSE"], scores["MAE"], 100*interval["coverage"], interval["width"]]


def main():
    torch.set_num_threads(2)
    model, meta = restore()
    data = load_split("validation")
    split = json.loads(Path("data/splits/fd001.json").read_text())
    np.testing.assert_array_equal(np.unique(data["engine"]), split["validation"])
    if set(data["engine"]) & set(meta["calibration_engines"]):
        raise ValueError("Calibration overlap")
    idx = endpoints(data, meta["seed"] + 2)
    mask = torch.from_numpy(data["mask"])
    y = data["capped"]
    summary = []
    with (ROOT / "predictions.csv").open("w", newline="") as f, torch.no_grad():
        writer = csv.writer(f)
        writer.writerow(["scenario", "engine", "cycle", "sampled_endpoint", "target", "low", "median", "high"])
        selected = np.isin(np.arange(len(y)), idx)
        for name, x in scenarios(data, meta):
            raw = torch.cat([model(encode(a, b), b) for a,b in zip(x.split(256), mask.split(256))]).numpy()
            pred = bounds(raw, meta["margin"], meta["cap"])
            if not np.isfinite(pred).all() or (np.diff(pred, axis=1) < 0).any():
                raise ValueError("Invalid interval")
            if name == "Clean":
                clean = pred
                initial = summarize(y, raw)
            writer.writerows(zip([name]*len(y), data["engine"], data["cycle"], selected, y, *pred.T))
            summary.append((name, summarize(y, pred), summarize(y[idx], pred[idx])))
    lines = ["# FD001 reliability study", "",
             f"Target: remaining cycles capped at {meta['cap']}. Nominal coverage: 90%.",
             f"Symmetric correction before clipping: {meta['margin']:.2f} cycles. Clean raw coverage: {initial[2]:.1f}%.",
             "With 15 calibration engines the conformal rank is 15, so the largest sampled miss sets the margin.",
             "These intervals describe the capped target. Distribution shifts can change coverage."]
    for i, title in [(1, "All validation cycles"), (2, "One sampled cycle per validation engine")]:
        lines.extend(["", "## " + title, "", "| Condition | RMSE | MAE | Coverage | Mean width |",
                      "|---|---:|---:|---:|---:|"])
        for row in summary:
            rmse, mae, coverage, width = row[i]
            lines.append(f"| {row[0]} | {rmse:.2f} | {mae:.2f} | {coverage:.1f}% | {width:.2f} |")
    lines.extend(["", "All-cycle results weight longer engines more heavily. Sampled endpoints follow the calibration sampling rule.",
                  "Each outage affects all channels for the last ten cycles of each 50-cycle block. Noise is in training standard deviations."])
    (ROOT / "report.md").write_text(chr(10).join(lines))
    unit = np.min(data["engine"])
    use = data["engine"] == unit
    t = data["cycle"][use]
    lo, mid, hi = clean[use].T
    fig, (a,b) = plt.subplots(1,2,figsize=(12,4.6), gridspec_kw={"width_ratios":[1.4,1]})
    a.fill_between(t, lo, hi, color="#a5ddd5", label="90% nominal interval")
    a.plot(t, mid, color="#00756b", label="Median")
    a.plot(t, y[use], "--", color="#172b46", label="Capped reference")
    a.set(title=f"Engine {unit:03d}  /  Clean history", xlabel="Observed cycle", ylabel="Remaining cycles")
    a.legend(frameon=False, fontsize=9, loc="lower left")
    bars = b.barh([s[0] for s in summary], [s[1][1] for s in summary], color=["#00756b"]+["#365478"]*5)
    b.bar_label(bars, fmt="%.2f", padding=4)
    b.set(title="Error under sensor faults", xlabel="Mean absolute error in cycles")
    b.invert_yaxis()
    b.margins(x=.2)
    for ax in (a,b):
        ax.spines[["top","right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "reliability.png", dpi=135)
    plt.close(fig)
    print(chr(10).join(lines))


if __name__ == "__main__":
    main()
