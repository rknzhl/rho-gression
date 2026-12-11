"""Compare fixed-weight ρ-gression and nearest window on the same test data."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from ..metrics import circular_error
from .experiment import FourierComparison, PERIODS, WINDOW, rotation_for_shape
from .signals import ORDERS, calibration_for_cycles, coefficients, make_case, make_data, period_query


def predict(comparison, signal):
    """Use a 4:1:1 loss weight ratio and a curve loss threshold of 2."""
    size = len(signal) - WINDOW + 1
    _, direct = comparison.window_predictions(signal)
    rho = np.full(size, np.nan)
    nearest = direct.get("Ближайшее окно", rho)
    if comparison.model is not None:
        rho = comparison.model.predict(signal, backward_weight=.25, neighbor_weight=.25,
                                       max_loss=2.)["phase"]
    return rho, nearest


def score(rho, nearest, target):
    common = np.isfinite(rho) & np.isfinite(nearest) & np.isfinite(target)
    return dict(total=len(target), common=int(common.sum()),
                rho_found=int(np.isfinite(rho).sum()), nearest_found=int(np.isfinite(nearest).sum()),
                rho_sse=np.sum(circular_error(rho[common], target[common]) ** 2),
                nearest_sse=np.sum(circular_error(nearest[common], target[common]) ** 2))


def compare_case(case):
    experiment, sample, order, seed, coef = case
    rows = []
    for protocol, periods in PERIODS.items():
        if experiment == "tempo" and protocol == "mixed":
            continue
        train, cal, clean, noise, target, times = make_case(coef, order, seed, periods)
        model = FourierComparison(train, cal, times, dimensions=24)
        if experiment == "tempo":
            for period in (32, 48, 64):
                signal, phase = period_query(coef, order, seed, period)
                row = score(*predict(model, signal), phase)
                rows.append(dict(experiment=experiment, shapes=sample, calibration=protocol, test_period=period, **row))
            continue
        signal = clean + .15 * noise
        phases = predict(model, signal)
        row = score(*phases, target)

        rotation = rotation_for_shape(seed)
        rotated = train @ rotation.T
        rotated_cal = calibration_for_cycles(rotated, cal["known_cycles"])
        rotated_model = FourierComparison(rotated, rotated_cal, times, dimensions=24)
        rotated_phases = predict(rotated_model, signal @ rotation.T)
        for name, before, after in zip(("rho", "nearest"), phases, rotated_phases):
            common = np.isfinite(before) & np.isfinite(after)
            change = np.abs(circular_error(before[common], after[common]))
            row[name + "_rotation_max"] = change.max() if change.size else np.nan
            row[name + "_mask_changes"] = np.count_nonzero(np.isfinite(before) != np.isfinite(after))
        rows.append(dict(experiment=experiment, shapes=sample, calibration=protocol, test_period=48, **row))
    return rows


def tables(records):
    main = records[records.experiment == "calibration"]
    both = main.assign(calibration="both")
    groups = ["experiment", "shapes", "calibration", "test_period"]
    counts = ["common", "total", "rho_found", "nearest_found", "rho_sse", "nearest_sse"]
    summary = pd.concat([records, both]).groupby(groups, sort=False)[counts].sum().reset_index()
    for name in ("rho", "nearest"):
        summary[name + "_rmse"] = np.sqrt(summary.pop(name + "_sse") / summary.common)
        summary[name + "_coverage"] = summary.pop(name + "_found") / summary.total
    rotation = main.groupby(["shapes", "calibration"], sort=False).agg(
        rho_rotation_max=("rho_rotation_max", "max"), nearest_rotation_max=("nearest_rotation_max", "max"),
        rho_mask_changes=("rho_mask_changes", "sum"), nearest_mask_changes=("nearest_mask_changes", "sum"),
    ).reset_index()
    rotation = rotation.astype({"rho_mask_changes": int, "nearest_mask_changes": int})
    columns = ["shapes", "calibration", "test_period", "common", "total",
               "rho_rmse", "nearest_rmse", "rho_coverage", "nearest_coverage"]
    return (summary.loc[summary.experiment == "calibration", columns].reset_index(drop=True),
            summary.loc[summary.experiment == "tempo", columns].reset_index(drop=True), rotation)


def run(workers=1):
    """Test 720 original series, 128 held-out series, and 64 with a period shift."""
    coefs, orders, _, _ = make_data()
    cases = [("calibration", len(orders), order, seed, coef)
             for seed, (order, coef) in enumerate(zip(orders, coefs))]
    for experiment, per_order, base_seed in (("calibration", 32, 5100000), ("tempo", 16, 6100000)):
        for group, order in enumerate(ORDERS):
            for i in range(per_order):
                seed = base_seed + 1000 * group + i
                cases.append((experiment, per_order * len(ORDERS), order, seed, coefficients(order, seed)))
    if workers == 1:
        batches = map(compare_case, cases)
        return tables(pd.DataFrame(row for batch in batches for row in batch))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        batches = pool.map(compare_case, cases, chunksize=4)
        return tables(pd.DataFrame(row for batch in batches for row in batch))
