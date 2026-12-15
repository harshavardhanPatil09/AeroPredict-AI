"""Run a reproducible FD001 development search without reading test files."""
import csv
import json
import optuna
import torch
from src.experiment_data import CFG, ROOT, development_files, prepare, source
from src.experiments import train


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(1)
    development_files()
    for subset in CFG["subsets"]:
        _, parts = prepare(subset)
        print(subset, len(source(subset)), {k:len(v) for k,v in parts.items()}, flush=True)
    records = []
    def objective(trial):
        p = dict(CFG["base"])
        p.update(lr=trial.suggest_float("lr", .0001, .005, log=True),
                 dropout=trial.suggest_float("dropout", .1, .5))
        for key, choices in dict(hidden=[32,64,128], batch=[32,64,128], window=[15,30,50],
                                 filters=[16,32,64], kernel=[3,5,7]).items():
            p[key] = trial.suggest_categorical(key, choices)
        row = train("FD001", p, 42, f"trial_{trial.number}", search=True)
        records.append(row)
        write_csv(ROOT / "search.csv", records)
        return row["rmse"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4))
    study.enqueue_trial({k:CFG["base"][k] for k in ("lr","dropout","hidden","batch","window","filters","kernel")})
    study.optimize(objective, n_trials=CFG["trials"])
    best = {**CFG["base"], **study.best_params}
    (ROOT / "best_parameters.json").write_text(json.dumps(best, indent=2))
    print(best)


if __name__ == "__main__":
    main()
