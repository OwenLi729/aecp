import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from . import cardi, cip
from .beliefs import fit, random_queries, trajectory
from .data import FILES, prepare, sample
from .methods import METHODS, calibrate, coins_counts, raw_prediction_sets
from .metrics import compare
from .plotting import plot_label_coverage, plot_metrics


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(
    data="data/ddxplus",
    output="results/ddxplus",
    train_size=100000,
    calibration_size=2000,
    test_size=490,
    budget=10,
    alpha=0.1,
    seed=0,
    simulations=200,
    regularization_c=None,
):
    config = dict(locals())
    root, output = Path(data), Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("output directory must be empty")
    if (
        min(train_size, test_size, budget) < 1
        or calibration_size < 2
        or simulations < 8
        or not 0 < alpha < 1
        or seed < 0
    ):
        raise ValueError("invalid sizes, alpha, seed or search settings (need >=8 simulations)")
    conditions, questions = prepare(root)
    if budget >= len(questions):
        raise ValueError("budget exceeds available questions")
    classes = [v["condition_name"] for v in conditions.values()]
    severity = cardi.clinical_risk.binary_consequence_weights(classes, conditions, 2)
    associated = np.array(
        [
            [q in v["symptoms"] or q in v["antecedents"] for q in questions]
            for v in conditions.values()
        ]
    )
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(7)]
    train, cal, test = [
        sample(root, split, count, conditions, questions, rng)
        for split, count, rng in zip(
            ("train", "validate", "test"), (train_size, calibration_size, test_size), streams
        )
    ]
    print("Fitting structured beliefs", flush=True)
    with threadpool_limits(limits=1):
        model = fit(train, regularization_c=regularization_c)
        safety = fit(train, safety=True)
    cal_q = random_queries(cal, budget, streams[3])
    test_q = random_queries(test, budget, streams[4])
    p = trajectory(model, cal, cal_q)
    test_p = trajectory(model, test, test_q)
    marks = streams[5].random(p.shape[:2])
    test_marks = streams[5].random(test_p.shape[:2])
    summary, conditional = [], []
    traces = {
        "train": train.indices,
        "validate": cal.indices,
        "test": test.indices,
        "calibration_queries": cal_q,
        "random_queries": test_q,
        "labels": test.labels,
    }

    def record(name, masks, queries, raw=None):
        rows, by_label = compare(name, masks, test.labels, classes, queries, raw)
        summary.extend(rows)
        conditional.extend(by_label)
        traces[name] = masks
        print(name, rows[-1], flush=True)

    for method in (*METHODS, "COINS"):
        result = calibrate(method, 1 - p, cal.labels, alpha, tie_breakers=marks)
        raw = raw_prediction_sets(result, 1 - test_p, tie_breakers=test_marks)
        traces[method + "_raw"] = raw
        record(method, np.logical_and.accumulate(raw, axis=1), test_q, raw)

    cutoffs = cip.thresholds(p, cal.labels, alpha)
    masks, queries = cip.predict(model, test, cutoffs, alpha, train_size)
    traces["cip_queries"] = queries
    record("C-IP", masks, queries)

    tau, correction = cardi.calibrate(p, trajectory(safety, cal, cal_q), cal, severity, alpha)
    planner = cardi.Planner(
        model, safety, severity, associated, tau, correction, simulations, questions
    )
    masks, queries = planner.predict(test, streams[6])
    traces["cardi_queries"] = queries
    record("CaRDI", masks, queries)
    config.update(
        classes=classes,
        questions=questions,
        files=FILES,
        coins_counts=coins_counts(len(p), budget + 1, alpha),
        cip_thresholds=cutoffs.tolist(),
        cardi_thresholds=tau.tolist(),
        cardi_corrections=correction.tolist(),
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "run.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    np.savez_compressed(output / "traces.npz", **traces)
    write_csv(output / "summary.csv", summary)
    write_csv(output / "label_coverage.csv", conditional)
    plot_metrics(summary, output, alpha)
    plot_label_coverage(conditional, output)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the DDXPlus comparison with fixed official splits."
    )
    parser.add_argument("--data", default="data/ddxplus")
    parser.add_argument("--output", default="results/ddxplus")
    for key, value in {
        "train_size": 100000,
        "calibration_size": 2000,
        "test_size": 490,
        "budget": 10,
        "seed": 0,
        "simulations": 200,
    }.items():
        parser.add_argument("--" + key.replace("_", "-"), type=int, default=value)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--regularization-c", type=float, help="use logistic intake with this C")
    run_experiment(**vars(parser.parse_args()))
