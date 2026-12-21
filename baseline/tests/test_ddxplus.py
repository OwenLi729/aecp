import csv
import io
from zipfile import ZipFile

import numpy as np
import pytest

from baseline import cardi, cip, experiment
from baseline.beliefs import fit, trajectory
from baseline.data import sample
from baseline.methods import calibrate, coins_counts, predict_sequence
from baseline.metrics import compare


@pytest.mark.parametrize("n,alpha", [(9, 0.2), (40, 0.35), (7, 0.98)])
def test_coins_matches_augmented_exclusion_with_ties(n, alpha):
    rng = np.random.default_rng(1)
    scores = rng.integers(3, size=(n + 1, 4, 2))
    marks = rng.random((n + 1, 4))
    counts = coins_counts(n, 4, alpha)
    assert sum(counts) == int(alpha * (n + 1))
    excluded = 0
    for test in range(n + 1):
        cal = np.arange(n + 1) != test
        fitted = calibrate("COINS", scores[cal], np.zeros(n, int), alpha, tie_breakers=marks[cal])
        masks = predict_sequence(fitted, scores[[test]], marks[[test]])[0]
        for k in range(2):
            active = list(range(n + 1))
            for t, count in enumerate(counts):
                active.sort(key=lambda i: (scores[i, t, k if i == test else 0], marks[i, t]))
                active = active[: len(active) - count]
                assert masks[t, k] == (test in active)
        excluded += int(not masks[-1, 0])
    assert excluded == sum(counts)


def test_conditional_reentry_and_absent_class():
    masks = np.array([[[0, 1], [1, 0]]], bool)
    summary, conditional = compare("x", masks, np.array([0]), ["a", "b"], np.array([[1]]))
    assert summary[1]["miscoverage"] == 0
    assert summary[1]["cumulative_miscoverage"] == 1
    assert conditional[2]["coverage"] == 1 and conditional[2]["cumulative_coverage"] == 0
    assert conditional[3]["coverage"] is None


def test_cip_bound_handles_empty_full_and_partial_sets():
    post = np.array([[[0.6, 0.4], [0.5, 0.5]], [[0.9, 0.1], [0.8, 0.2]]])
    joint = post / 2
    np.testing.assert_allclose(cip.bound(post, joint, 0.7, 0.1, 99), [0.1, 0])
    np.testing.assert_allclose(cip.bound(post, joint, 0, 0.1, 99), [0.91, 0.91])


def test_cardi_thresholds_and_loss():
    s = np.tile([0.94, 0.06], (1000, 1))
    assert cardi.select_threshold(s, s, 0.1) == 0.94
    assert cardi.select_threshold(s[:10], s[:10], 0.1) == 0
    mask = cardi.protected(np.array([0.9, 0.1]), np.array([0.05, 0.95]), 0.5)
    assert mask.all()
    assert cardi.omission(
        np.array([0.5, 0.5]), np.array([True, False]), np.array([1, 2])
    ) == pytest.approx(2 / 3)


def test_archive_loader_and_runner(tmp_path, monkeypatch):
    questions = ["E_1", "E_2", "E_3"]
    conditions = {
        k: {
            "condition_name": k,
            "severity": i + 2,
            "symptoms": {"E_2": {}},
            "antecedents": {"E_3": {}},
        }
        for i, k in enumerate("AB")
    }
    rows = io.StringIO()
    writer = csv.writer(rows)
    writer.writerow(
        ["AGE", "SEX", "INITIAL_EVIDENCE", "EVIDENCES", "PATHOLOGY", "DIFFERENTIAL_DIAGNOSIS"]
    )
    for i in range(60):
        label = "AB"[i % 2]
        writer.writerow(
            [35, "F", "E_1", ["E_1", questions[1 + i % 2], "E_4_@_V_1"], label, [[label, 0.99]]]
        )
    for split in ["train", "test", "validate"]:
        with ZipFile(tmp_path / f"release_{split}_patients.zip", "w") as z:
            z.writestr("patients", rows.getvalue())
    monkeypatch.setattr(experiment, "prepare", lambda root: (conditions, questions))
    monkeypatch.setattr(experiment, "plot_metrics", lambda *args: None)
    monkeypatch.setattr(experiment, "plot_label_coverage", lambda *args: None)
    runs = [
        experiment.run_experiment(tmp_path, tmp_path / name, 60, 40, 20, 2, simulations=10)
        for name in ["a", "b"]
    ]
    assert runs[0] == runs[1]
    assert {r["method"] for r in runs[0]} == {"Naive", "Bonferroni", "COINS", "C-IP", "CaRDI"}
    with np.load(tmp_path / "a/traces.npz") as traces:
        for key in ["random_queries", "cip_queries", "cardi_queries"]:
            for q in traces[key]:
                valid = q[q >= 0]
                assert 0 not in valid and len(valid) == len(set(valid))
        assert not (traces["COINS"] & ~traces["Bonferroni"]).any()
    train = sample(tmp_path, "train", 60, conditions, questions, np.random.default_rng(1))
    p = trajectory(fit(train, regularization_c=0.1), train, np.ones((60, 1), int))
    np.testing.assert_allclose(p.sum(axis=-1), 1)
    assert (p[np.arange(60), 1, train.labels] > 0.9).all()


def test_cardi_batched_risk_matches_authors_scalar_helpers():
    rng = np.random.default_rng(16)
    d, s = rng.dirichlet(np.ones(5), size=(2, 8, 2))
    severity = np.array([1, 2, 2, 1, 1])
    planner = cardi.Planner(None, None, severity, None, [0.23], [0.1], 8, [])
    masks = cardi.protected(d, s, 0.23)
    batched = np.minimum(1, cardi.estimate(d, s, masks, severity) + 0.1)
    for idx in np.ndindex(batched.shape):
        assert planner.risk(d[idx], s[idx], 0) == pytest.approx(batched[idx])
