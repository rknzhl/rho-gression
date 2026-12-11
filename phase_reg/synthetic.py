"""Synthetic signals with known arc-length phase."""

import numpy as np
import pandas as pd
from scipy.special import ellipe, ellipeinc

from .io import save_prediction
from .metrics import circular_error, error_row, error_table, representation
from .model import PHASE_GRID, TAU, PhaseRegressor, calibrate, costs, windows


def ellipse(seed, pace, noise):
    """Return a noisy three-dimensional ellipse and its clean ground-truth phase."""
    sample = np.arange(1201)
    cycle = sample // 100
    u = sample / 100 - cycle
    calibration_warp = np.array([0.0, 0.2, -0.15, 0.1])
    test_warp = {"constant": 0.0, "warped": 0.35}[pace]
    warp = np.where(cycle < 4, calibration_warp[np.minimum(cycle, 3)], test_warp)
    angle = TAU * cycle + TAU * u + warp * np.sin(TAU * u)
    clean = np.column_stack([1.2 * np.cos(angle), 0.8 * np.sin(angle), 9.81 + 0.2 * np.cos(angle)])

    # The squared semiaxis lengths are 1.48 and 0.64.
    m = 1 - 0.64 / 1.48
    arc = ellipeinc(angle + np.pi / 2, m) - ellipeinc(np.pi / 2, m)
    phase = TAU * arc / (4 * ellipe(m))
    values = clean + noise * np.random.default_rng(seed).standard_normal(clean.shape)
    return values, phase % TAU


def ellipse_trials(seeds, noise_levels, window=25):
    """Estimate phase from magnitude and from three channels at constant and varying speeds."""
    cycles = [(start, start + 100) for start in range(0, 400, 100)]
    split = cycles[-1][1] + 1
    rows, arrays, example = [], {}, None
    for noise in noise_levels:
        for seed in seeds:
            uniform = ellipse(seed, "constant", noise)
            train = uniform[0][:split]
            labels = calibrate(train, cycles)
            models = {kind: PhaseRegressor.fit(representation(train, kind), labels, window)
                      for kind in ("norm", "XYZ")}
            for pace, (signal, phase) in (("constant", uniform), ("warped", ellipse(seed, "warped", noise))):
                target = phase[split:]
                predictions = {}
                for kind, model in models.items():
                    context = representation(signal[split - window + 1:], kind)
                    pred = model.predict(context, max_loss=2, update=True)
                    error = circular_error(pred["phase"], target)
                    key = f"syn_s{seed}_n{int(100 * noise):02d}_{pace}_{kind}"
                    save_prediction(arrays, key, pred, truth=target, error=error)
                    rows.append(dict(seed=seed, noise=noise, pace=pace, input=kind, **error_row(error)))
                    predictions[kind] = dict(prediction=pred, truth=target, time=np.arange(split, len(phase)))
                if example is None and pace == "warped":
                    example = (train, phase[:split], models["XYZ"], predictions)
    return error_table(rows, ["seed", "noise", "pace", "input"]), arrays, example


def ellipse_noise_windows(seeds, noise_levels, window=25):
    """Count estimates as test noise increases with fixed ellipse calibration."""
    cycles = [(start, start + 100) for start in range(0, 400, 100)]
    split = cycles[-1][1] + 1
    totals = np.zeros(len(noise_levels), dtype=int)
    counts = np.zeros(len(noise_levels), dtype=int)
    for seed in seeds:
        train = ellipse(seed, "constant", 0.02)[0][:split]
        model = PhaseRegressor.fit(train, calibrate(train, cycles), window)
        for i, noise in enumerate(noise_levels):
            test = ellipse(seed, "warped", noise)[0][split:]
            context = np.vstack((train[split - window + 1:], test))
            phase = model.predict(context, max_loss=2, update=True)["phase"]
            totals[i] += phase.size
            counts[i] += np.isfinite(phase).sum()
    return pd.DataFrame({"Noise SD": noise_levels, "Estimated windows": counts, "Total windows": totals})


def circle(angle, offset):
    return np.column_stack((offset + np.cos(angle), np.sin(angle), np.full(len(angle), 9.81)))


def circle_trial(seed):
    """Use the same noise for every offset and both input representations."""
    cal_rng, test_rng, phase_rng = [
        np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(3)
    ]
    start = phase_rng.uniform(0, TAU)
    step = TAU / 100
    window = 25
    time = np.arange(1 - window, 800)
    sample = np.arange(0, 800, 4)
    target = (start + step * sample) % TAU
    cal_noise = cal_rng.standard_normal((401, 3))
    test_noise = test_rng.standard_normal((len(time), 3))
    cycles = [(i, i + 100) for i in range(0, 400, 100)]
    events = []

    for offset in (0.0, 0.75):
        calibration = circle(step * np.arange(401), offset) + 0.02 * cal_noise
        test = circle(start + step * time, offset) + 0.02 * test_noise
        labels = calibrate(calibration, cycles)
        for kind in ("norm", "XYZ"):
            model = PhaseRegressor.fit(representation(calibration, kind), labels, window, 0.01)
            query = windows(representation(test, kind), window)[sample]
            points = model.project(query)
            loss = costs(points, model.curve, model.sigma) / model.tau
            phase = PHASE_GRID[loss.argmin(axis=1)]
            events.append(pd.DataFrame({
                "offset": offset,
                "input": kind,
                "squared_error": circular_error(phase, target) ** 2,
            }))

    return pd.concat(events, ignore_index=True)
