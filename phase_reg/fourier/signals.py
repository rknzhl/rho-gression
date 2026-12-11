"""Generate calibration and test data from Fourier coefficients on the unit sphere."""

import numpy as np

from phase_reg.model import TAU, calibrate


_GAUSS_NODES, _GAUSS_WEIGHTS = np.polynomial.legendre.leggauss(8)


def _arc_phase(angles, harmonics, cosine, sine):
    """Return the normalized arc length from zero to each angle."""
    # Include the test angles in the integration grid. Refine it until the
    # integral converges, including where the curve moves slowly.
    previous = None
    for intervals in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384):
        grid = np.union1d(np.linspace(0., TAU, intervals + 1), angles)
        half = .5 * np.diff(grid)
        nodes = grid[:-1, None] + half[:, None] * (1. + _GAUSS_NODES)
        theta = nodes.reshape(-1, 1) * harmonics
        velocity = (np.cos(theta) @ (harmonics[:, None] * sine)
                    - np.sin(theta) @ (harmonics[:, None] * cosine))
        speed = np.linalg.norm(velocity, axis=1).reshape(nodes.shape)
        arc = np.r_[0., np.cumsum(half * (speed @ _GAUSS_WEIGHTS))]
        phase = TAU * arc[np.searchsorted(grid, angles)] / arc[-1]
        if previous is not None and np.max(np.abs(phase - previous)) < 1e-11:
            return phase
        previous = phase
    raise ArithmeticError("Arc length integration did not converge to 1e-11 rad")


def calibration_for_cycles(signal, cycles):
    try:
        calibration = calibrate(signal, cycles, harmonics=4)
    except ValueError as error:
        if error.args != ("Нет пригодных калибровочных циклов",):
            raise
        calibration = dict(cycles=[], phase=np.full(len(signal), np.nan))
    calibration["known_cycles"] = cycles
    return calibration


def make_case(coefficients, order, index, periods):
    """Make a calibration recording and six test cycles with known phase."""
    coefficients = np.asarray(coefficients, dtype=float)
    if order not in (1, 2, 4, 8) or coefficients.shape != (8, 2, 3):
        raise ValueError("Expected coefficients of shape (8, 2, 3) and order 1, 2, 4, or 8")
    unit_norm = np.isclose(np.linalg.norm(coefficients), 1., rtol=0., atol=1e-12)
    if np.any(coefficients[order:]) or not unit_norm:
        raise ValueError("Expected unit-norm coefficients for the given order")
    lengths = np.sort(np.asarray(periods))
    if (not np.array_equal(lengths, [24, 24, 24, 72, 72, 72])
            and not np.array_equal(lengths, [48] * 6)):
        raise ValueError("Expected three periods of 24 and three of 72, or six periods of 48")
    streams = np.random.SeedSequence([20261124, 4781, int(order), int(index)]).spawn(4)
    order_rng, train_rng, test_rng, offset_rng = map(np.random.default_rng, streams)
    lengths = order_rng.permutation(lengths.astype(int))
    boundaries = np.r_[0, np.cumsum(lengths)]
    cycles = list(zip(boundaries[:-1].tolist(), boundaries[1:].tolist()))

    # Parseval's identity gives a mean square of ||c||²/6 over one cycle and three channels.
    # Multiply by sqrt(6) for unit RMS. Calibration noise has standard deviation 0.15 per channel.
    cosine, sine = np.moveaxis(np.sqrt(6.) * coefficients[:order], 1, 0)
    harmonics = np.arange(1, order + 1)

    def sample(angles):
        theta = angles[:, None] * harmonics
        return np.cos(theta) @ cosine + np.sin(theta) @ sine

    train_angles = np.concatenate([TAU * np.arange(length) / length for length in lengths])
    train = sample(np.r_[train_angles, 0.])
    train += .15 * train_rng.standard_normal(train.shape)
    calibration = calibration_for_cycles(train, cycles)

    # Start the test segment with an independent offset of less than one sample.
    offset = max(offset_rng.random(), np.finfo(float).eps)
    test_angles = TAU * (np.arange(48) + offset) / 48
    clean_context = np.tile(sample(test_angles), (6, 1))
    target = np.tile(_arc_phase(test_angles, harmonics, cosine, sine), 6)
    times = boundaries[-1] + (np.arange(len(clean_context)) + offset)
    unit_noise = test_rng.standard_normal(clean_context.shape)
    return train, calibration, clean_context, unit_noise, target[7:], times[7:]


ORDERS = (1, 2, 4, 8)
FORMS = 180


def make_data():
    """Return coefficients indexed by series, harmonic, cosine/sine, and channel, plus PCA coordinates."""
    orders = np.repeat(ORDERS, FORMS)
    coefficients = np.zeros((len(orders), max(ORDERS), 2, 3))
    for r in ORDERS:
        rng = np.random.default_rng(np.random.SeedSequence([20261124, FORMS, r]))
        sample = rng.normal(size=(FORMS, r, 2, 3))
        norms = np.linalg.norm(sample.reshape(FORMS, -1), axis=1)
        coefficients[orders == r, :r] = sample / norms[:, None, None, None]

    matrix = coefficients.reshape(len(orders), -1)
    centered = matrix - matrix.mean(axis=0)
    _, singular, axes = np.linalg.svd(centered, full_matrices=False)
    axes = axes[:3].copy()
    # Fix the axis signs so different SVD implementations give the same plot orientation.
    pivots = np.argmax(np.abs(axes), axis=1)
    axes *= np.sign(axes[np.arange(3), pivots])[:, None]
    return coefficients, orders, centered @ axes.T, singular[:3] ** 2 / sum(singular ** 2)


def coefficients(r, seed):
    """Draw an independent coefficient vector on the unit sphere."""
    rng = np.random.default_rng(np.random.SeedSequence([20261204, 104729, r, seed]))
    v = np.zeros((8, 2, 3))
    v[:r] = rng.normal(size=(r, 2, 3))
    return v / np.linalg.norm(v)


def period_query(coef, order, seed, period, *, n=384, window=8, noise_level=.15):
    """Generate n test windows at the given cycle length."""
    streams = np.random.SeedSequence([20261124, 4781, order, seed]).spawn(4)
    offset = max(np.random.default_rng(streams[3]).random(), np.finfo(float).eps) / 48
    angles = TAU * ((np.arange(period) / period + offset) % 1.)
    harmonics = np.arange(1, order + 1)
    cosine, sine = np.moveaxis(np.sqrt(6.) * coef[:order], 1, 0)
    theta = angles[:, None] * harmonics
    ix = np.arange(n + window - 1) % period
    clean = (np.cos(theta) @ cosine + np.sin(theta) @ sine)[ix]
    target = _arc_phase(angles, harmonics, cosine, sine)[ix[window - 1:]]
    noise = np.random.default_rng(streams[2]).standard_normal(clean.shape)
    return clean + noise_level * noise, target
