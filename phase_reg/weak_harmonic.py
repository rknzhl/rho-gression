"""Distinguish the two halves of a cycle with a weak first harmonic."""

import numpy as np
import pandas as pd
from scipy.special import ellipe, ellipeinc

from .metrics import circular_error
from .model import TAU, calibrate, windows
from .baselines import decode

PERIOD, WINDOW, CYCLES = 48, 12, 3
REPEATS, TEST_WINDOWS, NOISE = 96, 128, 0.1
RATIOS = (0, .0625, .125, .1875, .25, .375, .5, .625, .75, .875,
          1, 1.25, 1.5, 1.75, 2, 2.5, 3, 4, 6, 8)
METHODS = ("curve", "nearest_huber", "linear_template")
STEP = TAU / PERIOD


def signal(angle, amplitude):
    return np.stack((np.cos(2 * angle), np.sin(2 * angle), amplitude * np.cos(angle)), axis=-1)


def arc_phase(angle, amplitude):
    # Speed along the clean curve is 2 sqrt(1 + (ε sin θ / 2)²).
    parameter = -(amplitude / 2) ** 2
    return (np.pi / 2) * ellipeinc(angle, parameter) / ellipe(parameter)


def trial(seed, ratio):
    # Use the same noise and angles for every amplitude in this trial.
    rng = np.random.default_rng(np.random.SeedSequence([20261124, 141, seed]))
    amplitude = NOISE * ratio
    train_angles = STEP * np.arange(1 - WINDOW, PERIOD + 1)
    clean = signal(train_angles, amplitude)
    training = clean + NOISE * rng.standard_normal((CYCLES, *clean.shape))

    # Estimate the shared arc-length labels from three calibration cycles with known starts.
    profile = training[:, WINDOW - 1:].mean(axis=0)
    calibration = calibrate(profile, [(0, PERIOD)])
    knots = calibration["phase"][:PERIOD]
    assert np.isfinite(knots).all() and np.all(np.diff(knots) > 0)
    anchors = np.concatenate([windows(turn[:-1], WINDOW) for turn in training])
    labels = np.tile(knots, CYCLES)
    ends = np.arange(len(labels))
    cycles = [(k * PERIOD, (k + 1) * PERIOD - 1) for k in range(CYCLES)]

    angles = rng.uniform(0, TAU, size=TEST_WINDOWS)
    clean_test = signal(angles[:, None] + STEP * np.arange(1 - WINDOW, 1), amplitude)
    test = clean_test + NOISE * rng.standard_normal(clean_test.shape)
    query = test.transpose(0, 2, 1).reshape(TEST_WINDOWS, -1)
    predictions, _, _ = decode(anchors, query, labels, ends, cycles, knots=knots)
    target = arc_phase(angles, amplitude)
    rows = []
    for method in METHODS:
        error = circular_error(predictions[method], target)
        assert np.isfinite(error).all()
        rows.append((seed, ratio, method, int((np.abs(error) > np.pi / 2).sum()), len(error)))
    return rows


def summarize(trials):
    rng = np.random.default_rng(20261125)
    draws = rng.integers(REPEATS, size=(5000, REPEATS))
    records = []
    for (ratio, method), group in trials.groupby(["ratio", "method"]):
        group = group.sort_values("seed")
        rates = (100 * group.large / group.windows).to_numpy()
        low, high = np.quantile(rates[draws].mean(axis=1), [0.025, 0.975])
        records.append((ratio, method, group.windows.sum(), group.large.sum(), rates.mean(), low, high))
    return pd.DataFrame(records, columns=("ratio", "method", "windows", "large", "percent", "low", "high"))

def simulate():
    rows = [row for ratio in RATIOS for seed in range(REPEATS) for row in trial(seed, ratio)]
    return pd.DataFrame(rows, columns=["seed", "ratio", "method", "large", "windows"])
