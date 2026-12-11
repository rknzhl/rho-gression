"""Compute the ECG noise and dimension results for Table 9."""

import zlib

import numpy as np
import pandas as pd

from . import ecg
from .metrics import circular_error
from .model import PhaseRegressor, calibrate


def _records(data, dataset, units):
    if dataset == "LUDB":
        for unit in units:
            yield unit, ecg.read_ecg(data / "ludb/1.0.1", int(unit)), slice(0, 625), 625, 1250, 4
    else:
        with ecg.QTDatabase(data / "qtdb/qt-database-1.0.0.zip") as archive:
            for unit in units:
                record = archive.read(unit)
                start = record["split_raw"] // 2
                stop = min(len(record["values"]), start + 20 * ecg.FS)
                yield unit, record, record["cal_slice"], start, stop, 2


def _paper_predictions(data, dataset, peaks, leads):
    groups = {unit: rows for unit, rows in peaks.groupby(peaks.unit.astype(str), sort=False)}
    for unit, record, cal_slice, start, stop, stride in _records(data, dataset, groups):
        values = record["values"]
        cal = values[cal_slice]
        cycles = record["cycles"] if dataset == "LUDB" else record["cal_cycles"]
        geometry = calibrate(cal, cycles, harmonics=20, ridge=1e-8)
        period = np.median([b - a for a, b in geometry["cycles"]])
        if dataset == "LUDB":
            period = np.rint(period)
        width = max(2, int(np.rint(0.5 * period)))
        context_start = cal_slice.stop - width + 1
        rng = np.random.default_rng([20261204, zlib.crc32(f"{dataset}/{unit}".encode())])
        noise = rng.standard_normal((stop - start, values.shape[1])) * cal.std(axis=0)
        selected = groups[unit]
        indices = selected.sample_raw.to_numpy(dtype=int) // stride - cal_slice.stop
        predictions = {"target": selected.target.to_numpy()}
        for lead, channels in leads.items():
            training = cal[:, channels]
            clean = values[context_start:stop, channels]
            noisy = clean.copy()
            noisy[start - context_start:] += 0.30 * noise[:, channels]
            predictions[f"{lead}__full_clean"] = selected[f"{lead}__sequential"].to_numpy()
            for method, dimensions, context in (("p2_clean", 2, clean), ("full_noise30", None, noisy)):
                try:
                    model = PhaseRegressor.fit(training, geometry, width, 0.0002, dimensions=dimensions)
                except ValueError:
                    predictions[f"{lead}__{method}"] = np.full(len(selected), np.nan)
                    continue
                phase = model.predict(context, **ecg.ECG_SETTINGS)["phase"]
                predictions[f"{lead}__{method}"] = phase[indices]
        yield pd.DataFrame(predictions)


def paper_sensitivity(data, ludb, qt):
    """Compare full coordinates, two coordinates, and 30% added noise."""
    rows = []
    for dataset, events, leads, methods in (
        ("LUDB", ludb, ecg.LUDB_LEADS, ecg.LUDB_PAPER_METHODS),
        ("QTDB", qt.loc[qt.early], ecg.QT_LEADS, ecg.QT_PAPER_METHODS),
    ):
        peaks = ecg.common_events(events, leads, methods.values())
        if peaks.empty:
            raise ValueError(f"No common ECG peaks in {dataset}")
        common = pd.concat(_paper_predictions(data, dataset, peaks, leads), ignore_index=True).dropna()
        for lead in leads:
            row = {"Dataset": dataset, "Leads": lead, "Common peaks": len(common)}
            for method, heading in (("full_clean", "Full coordinates"), ("p2_clean", "Two coordinates"),
                                    ("full_noise30", "Full coordinates with noise")):
                error = circular_error(common[f"{lead}__{method}"], common.target)
                row[heading] = np.sqrt(np.mean(error ** 2))
            rows.append(row)
    return pd.DataFrame(rows)
