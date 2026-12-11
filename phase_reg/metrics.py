"""Compare phase estimates using circular error in radians."""

import numpy as np
import pandas as pd

def representation(values, kind):
    """Use acceleration magnitude minus gravity, or all three components."""
    if kind == "norm":
        return (np.linalg.norm(values, axis=1) - 9.81)[:, None]
    return values


def circular_error(estimate, target):
    """Return the signed error along the shortest arc in radians."""
    difference = estimate - target
    return np.arctan2(np.sin(difference), np.cos(difference))


def error_row(error):
    found = np.isfinite(error)
    return dict(squared_error=float(np.sum(error[found] ** 2)), found=int(found.sum()), total=len(error))


def error_table(rows, keys):
    """Summarize circular RMSE and the fraction of windows with an estimate."""
    columns = ["squared_error", "found", "total"]
    table = pd.DataFrame(rows).groupby(keys, sort=False)[columns].sum().reset_index()
    table["RMSE, рад"] = np.sqrt(table.pop("squared_error") / table["found"])
    table["Оценено, %"] = 100 * table["found"] / table["total"]
    return table


def paired_rmse(data, first, second):
    """Compare RMSE on common reference events and bootstrap by record."""
    paired = data.dropna(subset=["target", first, second])
    errors = circular_error(paired[[first, second]].to_numpy(), paired.target.to_numpy()[:, None])
    sums = pd.DataFrame(errors ** 2, columns=["a", "b"]).assign(unit=paired.unit.to_numpy(), n=1)
    blocks = sums.groupby("unit")[["a", "b", "n"]].sum().to_numpy()
    sse_a, sse_b, count = blocks.sum(axis=0)
    rmse = np.sqrt(np.array([sse_a, sse_b]) / count)
    draws = np.random.default_rng(1729).integers(len(blocks), size=(10000, len(blocks)))
    boot = blocks[draws].sum(axis=1)
    differences = np.sqrt(boot[:, 0] / boot[:, 2]) - np.sqrt(boot[:, 1] / boot[:, 2])
    low, high = np.quantile(differences, [0.025, 0.975])
    return dict(
        first=first, second=second, events=len(data), references=data.target.notna().sum(),
        pairs=len(paired), records=len(blocks), rmse_a=rmse[0], rmse_b=rmse[1],
        difference=rmse[0] - rmse[1], ci_low=low, ci_high=high,
    )
