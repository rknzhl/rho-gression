"""Estimate phase from one or more signal channels."""

from .baselines import WindowBaselines
from .model import PhaseRegressor, calibrate

__all__ = ["PhaseRegressor", "WindowBaselines", "calibrate"]
