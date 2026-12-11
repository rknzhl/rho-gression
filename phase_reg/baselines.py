"""Nearest-window, circular regression, and ridge baselines on shared calibration windows."""

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.distance import cdist

from .model import PHASE_GRID, TAU, PhaseCurve, costs, fit_coordinates, phase_curve, residual_scales


def _angle(vectors):
    phase = np.arctan2(vectors[:, 1], vectors[:, 0]) % TAU
    phase[np.linalg.norm(vectors, axis=1) <= 64 * np.finfo(float).eps] = np.nan
    return phase


class WindowBaselines:
    """Fit three baselines on shared windows with phase labels in radians."""

    def __init__(self, windows, phase, *, bandwidth=0.03, ridge=0.0001):
        self.center = windows.mean(axis=0)
        centered = windows - self.center
        self.scale = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        self.windows = centered / self.scale
        self.phase = phase
        self.bandwidth = bandwidth
        self.targets = np.column_stack([np.cos(phase), np.sin(phase)])
        self.mean = self.targets.mean(axis=0)
        u, singular, vt = np.linalg.svd(self.windows, full_matrices=False)
        factors = singular / (singular ** 2 + len(windows) * ridge)
        self.coefficients = vt.T @ (factors[:, None] * (u.T @ (self.targets - self.mean)))

    def predict(self, windows):
        query = (windows - self.center) / self.scale
        distance = cdist(query, self.windows, "sqeuclidean")
        weights = np.exp(-(distance - distance.min(axis=1, keepdims=True)) / (2 * self.bandwidth ** 2))
        weights /= weights.sum(axis=1, keepdims=True)
        return {
            "Ближайшее окно": self.phase[distance.argmin(axis=1)],
            "Круговая регрессия": _angle(weights @ self.targets),
            "Ridge-регрессия": _angle(query @ self.coefficients + self.mean),
        }


def fixed_predictions(model, query, *, return_cost=False):
    """Use the same Huber loss for the curve, one window per grid point, and all windows."""
    points = model.project(query)
    labels = model.labels
    distances = np.abs((PHASE_GRID[:, None] - labels + np.pi) % TAU - np.pi)
    representatives = distances.argmin(axis=1)
    anchor_cost = costs(points, model.anchors, model.sigma) / model.tau
    curve_cost = costs(points, model.curve, model.sigma) / model.tau
    predictions = {
        "curve": PHASE_GRID[curve_cost.argmin(axis=1)],
        "single_grid": PHASE_GRID[anchor_cost[:, representatives].argmin(axis=1)],
        "nearest_huber": labels[anchor_cost.argmin(axis=1)],
    }
    return (predictions, curve_cost) if return_cost else predictions


def linear_template(anchors, knots):
    """Interpolate each calibration cycle by phase, then average the cycles."""
    knots = np.atleast_2d(knots)
    turns = anchors.reshape(-1, knots.shape[1], anchors.shape[-1])
    curves = []
    for points, phases in zip(turns, np.broadcast_to(knots, turns.shape[:2])):
        phase, group, counts = np.unique(phases, return_inverse=True, return_counts=True)
        values = np.zeros((len(phase), points.shape[1]))
        np.add.at(values, group, points)
        values /= counts[:, None]
        curves.append(np.column_stack([np.interp(PHASE_GRID, phase, y, period=TAU) for y in values.T]))
    return np.mean(curves, axis=0)


def decode(training, testing, labels, endpoints, cycles, *, knots=None):
    """Compare methods on the same windows with a shared Huber loss scale."""
    center, basis, anchors = fit_coordinates(training)
    sigma, tau = residual_scales(anchors, labels, endpoints, cycles, 0.01)
    model = PhaseCurve(center=center, basis=basis, anchors=anchors, labels=labels,
                 sigma=sigma, tau=tau, curve=phase_curve(anchors, labels, PHASE_GRID, 0.01))
    phases, loss = fixed_predictions(model, testing, return_cost=True)
    if knots is not None:
        template = linear_template(anchors, knots)
        phases["linear_template"] = PHASE_GRID[costs(model.project(testing), template, sigma).argmin(axis=1)]
    return phases, loss, model


def acf_period(values, cycles):
    """Estimate the period from the summed channel autocorrelations on the calibration interval."""
    values = values - values.mean(axis=0)
    typical = np.median([end - start for start, end in cycles])
    lags = np.arange(max(1, int(np.ceil(.5 * typical))),
                     min(len(values) - 1, int(np.floor(1.5 * typical))) + 1)
    correlations = np.full(len(lags), np.nan)
    for i, lag in enumerate(lags):
        left, right = values[:-lag], values[lag:]
        scale = np.linalg.norm(left) * np.linalg.norm(right)
        if scale > 0:
            correlations[i] = np.sum(left * right) / scale
    if not np.isfinite(correlations).any():
        return np.nan
    return lags[np.nanargmax(correlations)]


def cycle_template(anchors, labels, endpoints, cycles):
    """Interpolate each cycle linearly in phase, then average the cycles."""
    curves = []
    for start, end in cycles:
        valid = (endpoints >= start) & (endpoints < end)
        times, phase, points = endpoints[valid], labels[valid], anchors[valid]
        if len(points) < 2:
            continue
        # Early windows are missing from the first cycle.
        # Use the other calibration cycles for those phases.
        if times[0] == start and times[-1] == end - 1:
            phase = np.r_[phase, phase[0] + TAU]
            points = np.vstack((points, points[0]))
        curves.append(interp1d(phase, points, axis=0, bounds_error=False,
                               fill_value=np.nan)(PHASE_GRID))
    if not curves:
        raise ValueError("No calibration windows for the linear template")
    result = np.nanmean(curves, axis=0)
    if not np.isfinite(result).all():
        raise ValueError("The linear template does not cover the phase grid")
    return result
