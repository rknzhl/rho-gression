"""Accelerometer recordings and calibration cycle boundaries."""

from collections import defaultdict
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import butter, correlate, find_peaks, sosfilt, sosfilt_zi

from .metrics import representation
from .model import PhaseRegressor, calibrate


def detect_cycles(values, warmup=0):
    """Find cycles between peaks in acceleration magnitude."""
    magnitude = np.linalg.norm(values, axis=1)[warmup:]
    centered = magnitude - magnitude.mean()
    if not np.isfinite(centered).all() or np.dot(centered, centered) <= 0:
        raise ValueError("The signal is constant or contains non-finite values")

    acf = correlate(centered, centered, mode="full", method="fft")[len(centered) - 1:]
    acf /= acf[0]
    first, last = 15, min(150, len(centered) // 2)
    candidates = first + find_peaks(acf[first:last + 1])[0]
    if not len(candidates):
        raise ValueError("No calibration period found")
    period = candidates[np.argmax(acf[candidates])]
    if acf[period] < .15:
        raise ValueError("The autocorrelation peak is too weak")

    prominence = .25 * np.subtract(*np.percentile(magnitude, [90, 10]))
    peaks = warmup + find_peaks(magnitude, distance=max(1, int(.55 * period)),
                                prominence=prominence)[0]
    cycles = [(a, b) for a, b in zip(peaks, peaks[1:]) if .6 * period <= b - a <= 1.5 * period]
    if len(cycles) < 2:
        raise ValueError("Too few complete cycles")
    return cycles


def median_period(cycles):
    return int(np.rint(np.median([end - start for start, end in cycles])))


def accelerometer_records(data):
    """Filter three recordings at 10 Hz and resample them to 50 Hz."""
    files = {
        "Ходьба": data / "motion/long_walk_100_acc.csv",
        "Велосипед": data / "motion/bike _accm.csv",
        "Приседания": data / "motion/squats_accm.csv",
    }
    for title, path in files.items():
        raw = pd.read_csv(path, sep=";", decimal=",", float_precision="round_trip").to_numpy()
        raw = raw[np.flatnonzero(np.any(raw != 0, axis=1))[0]:]
        if np.any(np.diff(raw[:, 0]) < 0):
            raise ValueError(f"Timestamps are out of order in {path}")
        stamps, starts, counts = np.unique(raw[:, 0], return_index=True, return_counts=True)
        xyz = np.add.reduceat(raw[:, 1:], starts, axis=0) / counts[:, None]
        elapsed = stamps - stamps[0]
        grid = np.arange(int(np.floor(elapsed[-1] * 500)) + 1) / 500
        previous = np.searchsorted(elapsed, grid, side="right") - 1
        samples = xyz[previous]
        sos = butter(4, 10, fs=500, output="sos")
        initial = sosfilt_zi(sos)[:, :, None] * samples[0]
        filtered = sosfilt(sos, samples, axis=0, zi=initial)[0][::10]
        time = grid[::10] + stamps[0]
        keep = (time >= 14.347) & (time <= min(32.8507, elapsed[-1] + stamps[0]))
        time = time[keep] - time[keep][0]
        calibration_end = int(min(20, max(6, .4 * time[-1])) * 50)
        yield path.stem.replace(" ", "_"), title, filtered[keep], time, calibration_end


def _gesture_intervals(path):
    """Read trial numbers, gesture types, and episode boundaries from C-MHAD."""
    with ZipFile(path) as archive:
        sheet = ElementTree.fromstring(archive.read("xl/worksheets/sheet1.xml"))
    by_trial = defaultdict(list)
    for row in sheet.findall("{*}sheetData/{*}row")[1:]:
        index = row.attrib["r"]
        trial, action, start, end = [
            float(row.findtext(f"{{*}}c[@r='{col}{index}']/{{*}}v"))
            for col in "ABCD"
        ]
        if not 0 <= start < end <= 120:
            raise ValueError(f"Invalid episode boundaries in {path}")
        by_trial[int(trial)].append((start, end, int(action)))
    for trial, episodes in by_trial.items():
        episodes.sort(key=lambda interval: interval[0])
        by_trial[trial] = [(number, start, end) for number, (start, end, action)
                           in enumerate(episodes) if action == 3]
    return by_trial


def cmhad_subjects(data):
    """Align each 120-second recording with its gesture annotations."""
    time = np.arange(6001) / 50
    for subject in range(1, 13):
        folder = data / "cmhad/smart_tv" / f"Subject{subject}"
        intervals = _gesture_intervals(folder / f"ActionOfInterestTVSubject{subject}.xlsx")
        trials = []
        for trial in range(1, 11):
            if (subject, trial) in ((1, 1), (8, 1)):
                continue
            path = folder / f"inertial_sub{subject}_tv{trial}.csv"
            raw = np.loadtxt(path, delimiter=",", quotechar='"', skiprows=3, usecols=(0, 1, 2, 3))
            step = np.median(np.diff(raw[:, 0]))
            slots = (raw[:, 0] - raw[0, 0]) / step
            rounded = np.rint(slots).astype(int)
            prefix = len(time) - 1 - rounded[-1]
            if (not 19.5 <= step <= 20.5 or not 0 <= prefix <= 100
                    or np.max(np.abs(slots - rounded)) > .05 or np.any(np.diff(rounded) <= 0)):
                raise ValueError(f"Could not align timestamps in {path}")
            xyz = np.full((len(time), 3), np.nan)
            xyz[prefix + rounded] = raw[:, 1:]
            trials.append((trial, xyz, time, intervals[trial]))
        yield subject, trials


def gesture_window(xyz, time, start, end, window=1):
    """Add samples before the gesture to complete the first window."""
    first, stop = np.searchsorted(time, [start, end])
    left = first - window + 1
    if first == stop or left < 0 or not np.isfinite(xyz[left:stop]).all():
        raise ValueError("Пропуски в эпизоде или его предыстории")
    return xyz[left:stop], time[first:stop]


def gesture_calibration(trials):
    """Use the first eligible gesture from the first five trials."""
    for trial, xyz, time, episodes in trials:
        if trial > 5:
            break
        for _, start, end in episodes:
            try:
                values, _ = gesture_window(xyz, time, start, end)
                geometry = calibrate(values, detect_cycles(values))
                if len(geometry["cycles"]) < 2:
                    continue
                window = median_period(geometry["cycles"])
                context, _ = gesture_window(xyz, time, start, end, window)
            except ValueError:
                continue
            prefix = window - 1
            aligned = dict(phase=np.r_[np.full(prefix, np.nan), geometry["phase"]],
                           cycles=[(a + prefix, b + prefix) for a, b in geometry["cycles"]])
            return context, aligned, window
    return None


def fit_motion(values, geometry, window):
    return {kind: PhaseRegressor.fit(representation(values, kind), geometry, window, h=.01)
            for kind in ("norm", "XYZ")}


def predict_motion(models, context, time, *, reset=False):
    pair = {}
    for kind, model in models.items():
        prediction = model.predict(representation(context, kind), backward_weight=1., neighbor_weight=1., radius_fraction=.1,
                             max_loss=2., update=True, reset=reset)
        pair[kind] = dict(prediction=prediction, time=time)
    return pair
