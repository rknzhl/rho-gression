"""Compare seven phase estimators under two calibration protocols."""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from ..baselines import WindowBaselines, acf_period, cycle_template
from ..metrics import circular_error
from ..model import PHASE_GRID, TAU, PhaseRegressor, costs, fit_coordinates, phase_curve, windows
from .signals import calibration_for_cycles, make_case, make_data


METHODS = ("phase_regression", "nearest", "circular", "ridge", "linear_template", "acf", "smooth_linear")
DIRECT = {"Ближайшее окно": "nearest", "Круговая регрессия": "circular", "Ridge-регрессия": "ridge"}
PERIODS = {"fixed": (48,) * 6, "mixed": (24,) * 3 + (72,) * 3}
DIMENSIONS = (1, 2, 4, 8, 24)
NOISE = (0., .05, .10, .15, .20, .30)
WINDOW = 8


class FourierComparison:
    """Share calibration across methods and test noise levels."""

    def __init__(self, train, cal, times, dimensions):
        known = cal["known_cycles"]
        period = acf_period(train, known)
        self.acf = TAU * (((times - known[-1][1]) / period) % 1.)
        self.model = None
        self.direct = None
        self.curves = {}
        labels = cal["phase"][WINDOW - 1:]
        rows = np.isfinite(labels)
        if len(cal["cycles"]) >= 2:
            model = PhaseRegressor.fit(train, cal, WINDOW, dimensions=dimensions)
            self.model = model
            linear = cycle_template(model.anchors, model.labels, np.flatnonzero(rows) + WINDOW - 1, cal["cycles"])
            smooth = phase_curve(linear, PHASE_GRID, PHASE_GRID, model.h)
            self.curves = dict(phase_regression=model.curve, linear_template=linear, smooth_linear=smooth)
            self.smooth = replace(model, curve=smooth)
            self.center, self.basis = model.center, model.basis
            self.direct = WindowBaselines(model.anchors, model.labels)
            self.acf = np.remainder(TAU * (times - known[-1][1]) / period, TAU)
        elif rows.sum() >= 2:
            center, basis, coords = fit_coordinates(windows(train, WINDOW))
            self.center, self.basis = center, basis[:dimensions]
            self.direct = WindowBaselines(coords[rows, :dimensions], labels[rows])

    def window_predictions(self, context):
        if self.direct is None:
            return None, {}
        raw = windows(context, WINDOW)
        points = (raw - self.center) @ self.basis.T if self.model is None else self.model.project(raw)
        return points, self.direct.predict(points)

    def predict(self, context):
        predictions = {name: np.full(len(self.acf), np.nan) for name in METHODS}
        predictions["acf"] = self.acf
        points, direct = self.window_predictions(context)
        for name, phase in direct.items():
            predictions[DIRECT[name]] = phase
        if self.model is not None:
            for name, model in (("phase_regression", self.model), ("smooth_linear", self.smooth)):
                predictions[name] = model.predict(context, max_loss=2.)["phase"]
            loss = costs(points, self.curves["linear_template"], self.model.sigma)
            predictions["linear_template"] = PHASE_GRID[loss.argmin(axis=1)]
        return np.stack([predictions[name] for name in METHODS])

    def approximation(self, clean, target):
        raw = windows(clean, WINDOW)
        denominator = rmse(raw - raw.mean(axis=0))
        errors = {}
        for name, curve in self.curves.items():
            signal = curve @ self.basis + self.center
            estimate = np.column_stack([np.interp(target, PHASE_GRID, x, period=TAU) for x in signal.T])
            errors[name] = rmse(raw - estimate) / denominator
        return errors


def rmse(error):
    return np.sqrt(np.mean(error ** 2)) if error.size else np.nan


def rotation_for_shape(index):
    rng = np.random.default_rng(np.random.SeedSequence([815303, index]))
    rotation, triangular = np.linalg.qr(rng.standard_normal((3, 3)))
    rotation *= np.sign(np.diag(triangular))
    rotation[:, -1] *= np.linalg.det(rotation)
    return rotation


def evaluate_shape(case):
    index, order, coefficients = case
    rotation = rotation_for_shape(index)
    rows, primary = [], []
    for protocol, periods in PERIODS.items():
        train, cal, clean, noise, target, times = make_case(coefficients, order, index, periods)
        rotated_train = train @ rotation.T
        rotated_cal = calibration_for_cycles(rotated_train, cal["known_cycles"])
        for dimension in DIMENSIONS:
            comparison = FourierComparison(train, cal, times, dimension)
            rotated_model = FourierComparison(rotated_train, rotated_cal, times, dimension)
            approximation = comparison.approximation(clean, target)
            for level in (NOISE if dimension == 24 else (.15,)):
                context = clean + level * noise
                phases = comparison.predict(context)
                found = np.isfinite(phases)
                common = found.all(axis=0)
                errors = circular_error(phases, target)
                if dimension == 24 and level == .15:
                    primary.append(phases)
                rotated_phase = rotated_model.predict(context @ rotation.T)
                rotated_found = np.isfinite(rotated_phase)
                for j, method in enumerate(METHODS):
                    row = dict(shape_id=index, order=order, protocol=protocol, p=dimension, noise=level,
                               method=method, common_n=common.sum(), own_n=found[j].sum(), test_n=len(target),
                               rmse_common=rmse(errors[j, common]), approx=approximation.get(method, np.nan))
                    present = found[j] & rotated_found[j]
                    delta = circular_error(phases[j, present], rotated_phase[j, present])
                    row["rotation_common"] = int(present.sum())
                    row["rotation_max"] = np.abs(delta).max() if delta.size else np.nan
                    row["rotation_changed"] = np.count_nonzero(found[j] != rotated_found[j])
                    rows.append(row)

    paired = np.isfinite(primary).all(axis=(0, 1))
    errors = circular_error(np.asarray(primary)[:, :, paired], target[paired])
    main_rows = [row for row in rows if row["p"] == 24 and row["noise"] == .15]
    for row, error in zip(main_rows, errors.reshape(2 * len(METHODS), paired.sum())):
        row["rmse_paired"] = rmse(error)
        row["paired_n"] = paired.sum()
    return rows


def run(workers=1):
    coefficients, orders, _, _ = make_data()
    cases = zip(range(len(orders)), orders, coefficients)
    if workers == 1:
        return pd.DataFrame(row for case in cases for row in evaluate_shape(case))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return pd.DataFrame(row for batch in pool.map(evaluate_shape, cases, chunksize=4) for row in batch)


def article_table(scores):
    primary = scores.query("p == 24 and noise == 0.15")
    paired = primary.pivot(index=["shape_id", "method"], columns="protocol", values="rmse_paired")
    approximation = primary.pivot(index=["shape_id", "method"], columns="protocol", values="approx").dropna()
    table = paired.groupby("method").median().join(
        100 * approximation.groupby("method").median(), rsuffix="_approx_pct")
    for field, dimension, noise in (("p=2", 2, .15), ("noise=30%", 24, .30)):
        selected = scores[(scores.protocol == "mixed") & (scores.p == dimension) & (scores.noise == noise)]
        table[field] = selected.groupby("method").rmse_common.median()
    return table.loc[list(METHODS)]
