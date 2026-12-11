"""Paths to experiment data and results."""

import os
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
FIGURES = OUT / "figures"
PREDICTIONS = OUT / "predictions"


def prepare():
    """Create output directories and limit numerical libraries to one thread."""
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = "1"
    threadpool_limits(limits=1)
    FIGURES.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)


def save_table(name, frame):
    frame.to_csv(OUT / f"{name}.csv", index=False)
    return frame


def save_prediction(target, key, prediction, **reference):
    """Collect phase estimates, curve update indices, and references for one recording."""
    for field in ("phase", "query_update_indices", "calibration_update_indices"):
        target[f"{key}__{field}"] = prediction[field]
    for field, values in reference.items():
        target[f"{key}__{field}"] = np.asarray(values)
