"""Run the main, supplementary, semi-synthetic or random-forest simulations."""
import argparse
import os

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from conformal import evaluate, fit_stage, predict
from designs import main_grid, supplement_grid
from dgp import make
from forests import SETTINGS, estimator, nuisance, second_stage
from models import Design, Fit, fit_mu, fit_p, scale_train
from textlaw import ROOT, rng_for


def partitions(n, rep, algorithm):
    rows = rng_for(rep, 100 + n).permutation(n)
    if algorithm == 1:
        cut = int(.4 * n)
        return rows[:cut], rows[:0], rows[cut:]
    cut = n // 3
    return rows[:cut], rows[cut:2*cut], rows[2*cut:]


def feature_design(data, scenario, train, cache, arrays, rep):
    def embedding(tag):
        path = cache / tag
        if scenario.domain == "brighten":
            path = path / "brighten" / "profiles.npy"
        else:
            path = path / "synthetic" / f"{rep:04d}.npy"
        if path not in arrays:
            arrays[path] = np.load(path, allow_pickle=False)
        return arrays[path][data["eidx"]]
    return Design(data["x"], train, {k: partial(embedding, k) for k in ("minilm", "apple")},
                  availability=data["available"])


def stage_design(design, method, data):
    if method == "oracle":
        return np.column_stack((design.base, scale_train(data["oracle_score"][:, None], design.tr)))
    return design.design(method)


def evaluate_group(data, design, scenario, specs, algorithm, rep, forest):
    train, middle, cal = partitions(scenario.n, rep, algorithm)
    test = np.arange(scenario.n, len(data["a"]))
    arms = data["a"][test] if algorithm == 1 else data["aux"][test]
    outcomes, probabilities, stages = {}, {}, {}
    rows = []
    for spec in specs.itertuples():
        if forest:
            settings = SETTINGS[algorithm]
            fit = estimator(rep)
            if spec.y == "oracle":
                mu, probability = Fit(data["mu"]), Fit(data["p"])
                x = stage_design(design, "oracle", data)
                x[:, 0] = x[:, 0].astype(np.float32)
            else:
                x = np.ascontiguousarray(design.design(spec.y), dtype=np.float32)
                mu, probability = nuisance(fit, x, data, train, settings)
            stage = second_stage(fit, x, data, middle, mu, settings) if algorithm == 2 else None
        else:
            if spec.y not in outcomes:
                outcomes[spec.y] = fit_mu(design, spec.y, data["a"], data["obs"], data["yobs"], data["mu"])
            if spec.r not in probabilities:
                probabilities[spec.r] = fit_p(design, spec.r, data["a"], data["obs"], data["p"])
            mu, probability = outcomes[spec.y], probabilities[spec.r]
            key = (spec.y, spec.stage)
            if algorithm == 2 and key not in stages:
                stages[key] = fit_stage(mu, data["a"], data["obs"], data["yobs"], middle,
                                        stage_design(design, spec.stage, data))
            stage = stages.get(key)
        interval = predict(algorithm, mu, probability, stage, data["a"], data["obs"],
                           data["yobs"], cal, test, arms, spec.cap, spec.alpha)
        metrics = evaluate(interval, algorithm, (spec.d0, spec.d1), data, test,
                           mu.value, probability.value, spec.cap)
        for arm in (0, 1):
            count = int((data["a"][test] == arm).sum())
            metrics[f"test_n{arm}"] = count
            metrics[f"hits{arm}"] = round(metrics[f"coverage{arm}"] * count)
        rows.append(dict(rep=rep, id=spec.id, n=scenario.n, missing=scenario.miss[0],
                         info=scenario.info, floor=scenario.floor, **metrics))
    return rows


def replicate(rep, study, cache):
    populations, grid = supplement_grid() if study == "supplement" else main_grid()
    if study != "supplement":
        section = "Brighten" if study == "brighten" else "Main"
        grid = grid.loc[grid.sections == section]
    arrays, designs, rows = {}, {}, []
    for name, group in grid.groupby("scenario", sort=False):
        scenario = populations[name]
        data = make(scenario, rep)
        for algorithm, specs in group.groupby("alg", sort=False):
            key = (scenario.domain, scenario.n, algorithm)
            if key not in designs:
                train, _, _ = partitions(scenario.n, rep, algorithm)
                designs[key] = feature_design(data, scenario, train, cache, arrays, rep)
            rows.extend(evaluate_group(data, designs[key], scenario, specs, algorithm, rep, study == "forest"))
    return pd.DataFrame(rows).merge(grid, on="id", validate="one_to_one")


def summarize(frame):
    keys = ["id", "sections", "scenario", "n", "missing", "info", "floor",
            "alg", "y", "r", "stage", "d0", "d1", "cap", "alpha"]
    grouped = frame.groupby(keys, sort=False)
    summary = grouped[["coverage", "infinite", "positive", "negative", "outcome_mse",
                       "brier", "ipw_mae", "ess", "ess0", "ess1"]].mean()
    summary["norm_length"] = grouped.norm_length.median()
    summary["pooled_finite_coverage"] = grouped.finite_hits.sum() / grouped.finite_n.sum()
    for a in (0, 1):
        summary[f"coverage{a}"] = grouped[f"hits{a}"].sum() / grouped[f"test_n{a}"].sum()
    return summary.reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=["main", "brighten", "supplement", "forest"])
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=ROOT/"cache")
    parser.add_argument("--output", type=Path, default=ROOT/"output/simulation")
    args = parser.parse_args()
    if args.replicates < 1 or args.workers < 1:
        parser.error("Replicates and workers must be positive.")
    job = partial(replicate, study=args.study, cache=args.cache)
    folder = args.output / args.study
    folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool, TemporaryDirectory(dir=folder) as tmp:
        tmp = Path(tmp)
        for i, result in enumerate(pool.map(job, range(args.replicates)), 1):
            result.to_csv(tmp/f"{i:05d}.csv.gz", index=False)
            if i == 1 or i % 25 == 0:
                print(f"Completed {i}/{args.replicates} replicates", flush=True)
        frame = pd.concat([pd.read_csv(f, float_precision="round_trip")
                           for f in sorted(tmp.glob("*.csv.gz"))], ignore_index=True)
        frame.to_csv(tmp/"replicates.csv.gz", index=False)
        summarize(frame).to_csv(tmp/"summary.csv", index=False)
        if args.study in ("main", "forest"):
            from figures import figures
            figures(frame, tmp)
        for name in ("replicates.csv.gz", "summary.csv", "algorithm_1.pdf", "algorithm_1.png",
                     "algorithm_2.pdf", "algorithm_2.png"):
            file = tmp/name
            if file.exists():
                file.replace(folder/name)


if __name__ == "__main__":
    main()
