"""Calibrate phase by arc length, fit a phase curve, and estimate phase over time."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist, pdist
from scipy.special import huber, softmax

TAU = 2 * np.pi
PHASE_GRID = TAU * np.arange(360) / 360


def _channels(values):
    """Return a samples-by-channels matrix."""
    values = np.asarray(values, dtype=float)
    return values[:, None] if values.ndim == 1 else values


def design(parameter, harmonics):
    """Build the Fourier design matrix for time measured in cycles."""
    angle = TAU * np.asarray(parameter)
    columns = [np.ones(len(angle))]
    for k in range(1, harmonics + 1):
        columns.extend((np.cos(k * angle), np.sin(k * angle)))
    return np.column_stack(columns)


def calibrate(values, cycles, *, harmonics=3, ridge=0.001, curve_points=512, closure=0.25):
    """Label complete cycles by arc length after smoothing. Label samples in [start, end)."""
    values = _channels(values)
    phase = np.full(len(values), np.nan)
    accepted = []
    grid = np.linspace(0, 1, curve_points + 1)
    grid_design = design(grid, harmonics)
    penalty = np.r_[0.0, np.repeat(np.arange(1, harmonics + 1, dtype=float) ** 4, 2)]

    for start, end in cycles:
        cycle = values[start:end + 1]
        if end - start < 2 * harmonics + 1 or not np.isfinite(cycle).all():
            continue
        tolerance = 128 * np.finfo(float).eps * max(1.0, np.abs(cycle).max())
        if np.ptp(cycle, axis=0).max() <= tolerance:
            continue

        center = cycle.mean(axis=0)
        matrix = design(np.linspace(0, 1, len(cycle)), harmonics)
        matrix = np.vstack([matrix, np.diag(np.sqrt(len(cycle) * ridge * penalty))])
        target = np.vstack([cycle - center, np.zeros((len(penalty), cycle.shape[1]))])
        coefficients = np.linalg.lstsq(matrix, target, rcond=None)[0]
        curve = np.einsum("nh,hq->nq", grid_design, coefficients) + center
        curve[-1] = curve[0]
        centered = curve[:-1] - curve[:-1].mean(axis=0)
        radius = np.sqrt(np.mean(np.sum(centered ** 2, axis=1)))
        segments = np.linalg.norm(np.diff(curve, axis=0), axis=1)
        length = segments.sum()
        if radius <= tolerance or length <= tolerance:
            continue
        if np.linalg.norm(cycle[-1] - cycle[0]) / (2 * radius) > closure:
            continue

        arc = TAU * np.r_[0.0, np.cumsum(segments)] / length
        arc[-1] = TAU
        sample_times = np.arange(end - start) / (end - start)
        phase[start:end] = np.minimum(np.interp(sample_times, grid, arc), np.nextafter(TAU, 0.0))
        accepted.append((int(start), int(end)))

    if not accepted:
        raise ValueError("Нет пригодных калибровочных циклов")
    return dict(phase=phase, cycles=accepted)


def windows(values, window):
    """Return one row per window, with consecutive samples grouped by channel."""
    blocks = np.lib.stride_tricks.sliding_window_view(_channels(values), window, axis=0)
    return blocks.reshape(len(blocks), -1).copy()


def phase_weights(grid, phases, h):
    distance = (1 - np.cos(np.asarray(grid)[:, None] - phases[None, :])) / 2
    return softmax(-(distance / h) ** 2, axis=1)


def phase_curve(points, phases, grid, h):
    """Estimate mean window coordinates at each grid phase by kernel regression."""
    return np.einsum("ij,jk->ik", phase_weights(grid, phases, h), points)


def huber_loss(residuals):
    """Sum the Huber loss over standardized residual coordinates."""
    return huber(1.0, residuals).sum(axis=-1)


def costs(points, curve, sigma):
    """Compute Huber loss for each pair of a window and a curve point."""
    result = np.empty((len(points), len(curve)))
    for start in range(0, len(points), 16):
        rows = slice(start, start + 16)
        residuals = (points[rows, None, :] - curve[None, :, :]) / sigma
        result[rows] = huber_loss(residuals)
    return result


def residual_scales(anchors, labels, endpoints, cycles, h):
    """Estimate coordinate scales and the 95th percentile of loss on held-out cycles."""
    if len(cycles) < 2:
        raise ValueError("Нужно не менее двух калибровочных циклов")
    group = np.full(len(endpoints), -1, dtype=int)
    for k, (start, end) in enumerate(cycles):
        group[(endpoints >= start) & (endpoints <= end)] = k

    residual = np.full_like(anchors, np.nan)
    for k in np.unique(group):
        test, train = group == k, group != k
        if train.sum() >= 2:
            residual[test] = anchors[test] - phase_curve(anchors[train], labels[train], labels[test], h)
    residual = residual[np.isfinite(residual).all(axis=1)]
    if not len(residual):
        raise ValueError("Not enough windows for leave-one-cycle-out calibration")

    variance = (residual ** 2).mean(axis=0)
    mean_variance = variance.mean()
    radius2 = np.mean((anchors - anchors.mean(axis=0)) ** 2)
    if not np.isfinite(mean_variance) or mean_variance <= 64 * np.finfo(float).eps * radius2:
        raise ValueError("Zero calibration residual scale")
    sigma = np.sqrt(0.5 * mean_variance + 0.5 * np.maximum(variance, 1e-12 * radius2))
    tau = float(np.quantile(huber_loss(residual / sigma), 0.95))
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("Zero calibration loss scale")
    return sigma, tau


def fit_coordinates(matrix):
    """Return the mean, SSA/MSSA basis, and calibration window coordinates."""
    center = matrix.mean(axis=0)
    centered = matrix - center
    _, _, basis = np.linalg.svd(centered, full_matrices=False)
    pivots = np.argmax(np.abs(basis), axis=1)
    basis *= np.sign(basis[np.arange(len(basis)), pivots])[:, None]
    coordinates = np.einsum("ij,kj->ik", centered, basis)
    return center, basis, coordinates


@dataclass
class PhaseCurve:
    """Store the phase curve in SSA/MSSA coordinates and the Huber loss scales."""

    center: np.ndarray
    basis: np.ndarray
    anchors: np.ndarray
    labels: np.ndarray
    sigma: np.ndarray
    tau: float
    curve: np.ndarray

    def project(self, matrix):
        return np.einsum("nd,pd->np", matrix - self.center, self.basis)


@dataclass
class PhaseRegressor(PhaseCurve):
    """Estimate phase from one or more synchronized channels."""

    window: int
    h: float
    calibration_coordinates: np.ndarray
    start: int
    positions: np.ndarray
    distance_scale: float

    @classmethod
    def fit(cls, values, calibration, window, h=0.01, *, dimensions=None):
        """Fit the SSA/MSSA basis and mean phase curve on calibration windows."""
        matrix = windows(values, window)
        center, basis, coordinates = fit_coordinates(matrix)
        if dimensions is not None:
            if not 1 <= dimensions <= len(basis):
                raise ValueError("Requested dimension is outside the range of the calibration basis")
            basis, coordinates = basis[:dimensions], coordinates[:, :dimensions]
        window_phases = calibration["phase"][window - 1:]
        rows = np.flatnonzero(np.isfinite(window_phases))
        if len(rows) < 2:
            raise ValueError("Not enough calibration windows")
        labels = window_phases[rows]
        anchors = coordinates[rows]
        endpoints = rows + window - 1
        sigma, tau = residual_scales(anchors, labels, endpoints, calibration["cycles"], h)
        return cls(
            window=window, h=h, center=center, basis=basis, calibration_coordinates=coordinates,
            start=int(rows[0]), positions=rows - rows[0], anchors=anchors, labels=labels,
            sigma=sigma, tau=tau, curve=phase_curve(anchors, labels, PHASE_GRID, h),
            distance_scale=float(np.median(pdist(anchors))),
        )

    def predict(self, context, *, backward_weight=1., neighbor_weight=1., radius_fraction=.1,
                max_loss=None, update=False, reset=False):
        """Estimate phase from a context that starts window - 1 samples before the first estimate.

        backward_weight penalizes backward phase changes. neighbor_weight penalizes
        disagreement with nearby windows. The neighborhood radius is radius_fraction
        times the median distance between calibration windows. max_loss limits the
        normalized Huber loss after the first window. Set reset=True to start an
        independent episode with no phase history.
        """
        query = self.project(windows(context, self.window))
        points = query if reset else np.vstack([self.calibration_coordinates[self.start:], query])
        calibration_count = len(points) - len(query)
        curve = self.curve
        fixed_costs = None if update else costs(points, curve, self.sigma)
        radius = radius_fraction * self.distance_scale
        phases = np.full(len(points), np.nan)
        fixed = np.zeros(len(points), dtype=bool)
        if not reset:
            fixed[self.positions] = True
        threshold = np.inf if max_loss is None else max_loss * self.tau
        updates = []
        previous = None

        for i, point in enumerate(points):
            if update:
                loss = costs(point[None, :], curve, self.sigma)[0]
            else:
                loss = fixed_costs[i]
            allowed = (i == 0) | (loss <= threshold)
            candidates = PHASE_GRID[allowed]
            if not len(candidates):
                continue

            total = loss[allowed] / self.tau
            if i:
                step = previous - candidates
                backward = (1 - np.cos(step)) / 2 * (step >= np.pi / 12)
                total = total + backward_weight * backward
            if i and neighbor_weight:
                distances = cdist(point[None, :], points[:i])[0]
                near = phases[:i][(distances < radius) & np.isfinite(phases[:i])]
                # Keep the terms in the neighbor penalty that depend on the candidate phase.
                neighbor_loss = -0.5 * (
                    np.cos(candidates) * np.cos(near).sum()
                    + np.sin(candidates) * np.sin(near).sum()
                )
                total = total + neighbor_weight * neighbor_loss
            phase = candidates[total.argmin()]
            phases[i] = phase

            if update and i and abs(phase - previous) > 7 * np.pi / 4:
                accepted = np.isfinite(phases[:i + 1]) & ~fixed[:i + 1]
                pool = np.vstack([self.anchors, points[:i + 1][accepted]])
                labels = np.r_[self.labels, phases[:i + 1][accepted]]
                curve = phase_curve(pool, labels, PHASE_GRID, self.h)
                updates.append(i)
            previous = phase

        updates = np.asarray(updates, dtype=int)
        return dict(
            phase=phases[calibration_count:], coordinates=query, curve=curve,
            calibration_phase=phases[:calibration_count],
            query_update_indices=updates[updates >= calibration_count] - calibration_count,
            calibration_update_indices=updates[updates < calibration_count],
        )
