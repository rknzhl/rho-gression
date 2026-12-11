"""Read LUDB and QT ECG signals and compare phase estimates at marked peaks."""

from hashlib import sha256
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

from .io import PREDICTIONS, save_prediction, save_table
from .model import TAU, PhaseRegressor, calibrate, costs, windows
from .baselines import WindowBaselines
from .metrics import circular_error, paired_rmse


ECG_SETTINGS = dict(backward_weight=0.003, neighbor_weight=0.01, radius_fraction=0.1, max_loss=None, update=False)
LUDB_LEADS = {"II": [1], "12": list(range(12))}
QT_LEADS = {"first": [0], "both": [0, 1]}
LUDB_PAPER_METHODS = {
    "ρ-gression": "sequential",
    "Nearest window (Euclidean)": "Ближайшее окно",
    "Nearest window (Huber)": "nearest_huber",
    "Circular regression": "Круговая регрессия",
    "Ridge regression": "Ridge-регрессия",
}
QT_PAPER_METHODS = {"ρ-gression": "sequential", "Nearest window (Huber)": "nearest_huber"}


ECG_IDS = [186,97,8,71,50,194,81,146,183,153,56,176,13,23,188,173,10,142,113,162,
           123,4,163,14,139,196,157,40,179,121,181,82,45,96,110,93,141,83,135,151,
           47,107,21,150,87,177,132,116,171,197,145,130,48,6,166,98,189,19,36,79,
           85,136,192,155,144,200,18,78,191,119,154,178,167,7,152,147,62,53,106,95,
           118,68,198,161,164,187,55,35,3,30,9,158,115,15,16,24,184,185,112,92]
PEAK_TYPES = {1:'QRS',24:'P',27:'T'}


def causal_filter(values, order, cutoff, fs, step):
    if not np.isfinite(values).all():
        raise ValueError('The signal contains missing samples')
    sos = butter(order, cutoff, fs=fs, output='sos')
    zi = sosfilt_zi(sos)[:,:,None]*values[0][None,None,:]
    return sosfilt(sos, values, axis=0, zi=zi)[0][::step].copy()


PREFIX = 'qt-database-1.0.0/'
MANIFEST_SHA256 = '50ddae2c0515df6f9711a098ba0cb7f4e35b6b25642f905bd423f7f390d18497'
RAW_FS, FS = 250, 125
CAL_SECONDS, GUARD_SECONDS = 8, 2
# WFDB beat code families (ecgcodes.h). B, A, V and Q occur alongside N.
BEAT_CODES = frozenset(range(1, 14)) | {25, 30, 34, 35, 38, 41}
QT_PEAK_TYPES = {**dict.fromkeys(BEAT_CODES, 'QRS'), 24: 'P', 27: 'T'}


def _annotations(data, n_samples):
    """Decode native (sample, code, num) with MIT SKIP, AUX and sticky NUM."""
    events = []
    offset = sample = number = 0
    while offset + 2 <= len(data):
        low, high = data[offset:offset + 2]
        offset += 2
        code, interval = high >> 2, low + ((high & 3) << 8)
        if code == 0 and interval == 0:
            return events
        if code == 59:  # WFDB stores the high 16-bit word first.
            if offset + 4 > len(data):
                raise ValueError('Truncated WFDB SKIP')
            high_word = int.from_bytes(data[offset:offset + 2], 'little', signed=True)
            low_word = int.from_bytes(data[offset + 2:offset + 4], 'little')
            sample += (high_word << 16) + low_word
            offset += 4
        elif code == 60:  # NUM applies to this annotation and following ones.
            number = (low ^ 128) - 128
            if not events:
                raise ValueError('WFDB NUM precedes its annotation')
            events[-1] = (*events[-1][:2], number)
        elif code == 63:
            offset += interval + interval % 2
        elif code not in (61, 62):  # SUB and CHN do not alter time or NUM.
            sample += interval
            if not 0 <= sample < n_samples or (events and sample < events[-1][0]):
                raise ValueError('WFDB annotation out of range or out of order')
            events.append((sample, code, number))
    raise ValueError('Missing WFDB annotation end marker')


def _signals(record_id, header, packed):
    lines = [line.strip() for line in header.decode('latin1').splitlines()
             if line.strip() and not line.lstrip().startswith('#')]
    name, channels, frequencies, n_samples = lines[0].split()[:4]
    n_samples = int(n_samples)
    if (name != record_id or channels != '2' or float(frequencies.split('/')[0]) != RAW_FS
            or len(lines) != 3 or len(packed) != 3 * n_samples):
        raise ValueError(f'{record_id}: unexpected signal layout')

    # Format 212 stores a pair of signed 12-bit samples in three bytes.
    triples = np.frombuffer(packed, dtype=np.uint8).reshape(-1, 3).astype(np.int16)
    digital = np.column_stack((triples[:, 0] | ((triples[:, 1] & 15) << 8),
                               triples[:, 2] | ((triples[:, 1] & 240) << 4)))
    digital = (digital ^ 2048) - 2048
    if np.any(digital == -2048):
        raise ValueError(f'{record_id}: missing WFDB signal samples')
    sums = digital.sum(axis=0, dtype=np.int64) & 65535
    gains, baselines = [], []
    for ch, line in enumerate(lines[1:]):
        filename, fmt, scale, _, zero, first, checksum, _, lead = line.split(maxsplit=8)
        if (filename != name + '.dat' or fmt != '212' or int(first) != digital[0, ch]
                or (int(checksum) & 65535) != sums[ch]):
            raise ValueError(f'{record_id}: format, initial value or checksum mismatch in {lead}')
        match = re.fullmatch(r'([^(/]+)(?:\((-?\d+)\))?(?:/mV)?', scale)
        if match is None:
            raise ValueError(f'{record_id}: unsupported physical units or gain {scale}')
        gain = float(match[1])
        if gain < 0 or not np.isfinite(gain):
            raise ValueError(f'{record_id}: invalid gain {gain}')
        gains.append(200. if gain == 0 else gain)
        baselines.append(int(zero if match[2] is None else match[2]))
    return (digital.astype(float) - baselines) / gains


def _calibration_cycles(annotations, start, stop):
    """A missing or duplicated QRS fiducial breaks onset-to-onset cycles."""
    cycles = []
    left = None
    beats = 0
    for sample, code, number in annotations:
        if sample >= stop:
            break
        if sample < start:
            continue
        if code == 39 and number == 1:
            if left is not None and beats == 1 and left // 2 < sample // 2:
                cycles.append(((left - start) // 2, (sample - start) // 2))
            left, beats = sample, 0
        elif code in BEAT_CODES:
            beats += 1
    return cycles


class QTDatabase:
    """Open the release ZIP with `with QTDatabase(path) as db:` and iterate db.ids."""

    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.archive = ZipFile(self.path)
        try:
            manifest = self.archive.read(PREFIX + 'SHA256SUMS.txt')
            if sha256(manifest).hexdigest() != MANIFEST_SHA256:
                raise ValueError('Unexpected QT Database 1.0.0 checksum manifest')
            self.checksums = {}
            for line in manifest.decode('ascii').splitlines():
                digest, filename = line.split(maxsplit=1)
                self.checksums[filename] = digest
            self.ids = tuple(self._read('RECORDS').decode('ascii').splitlines())
            if len(self.ids) != 105 or len(set(self.ids)) != 105:
                raise ValueError('Expected the 105 distinct records in QT Database 1.0.0')
        except Exception:
            self.archive.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.archive.close()

    def _read(self, filename):
        data = self.archive.read(PREFIX + filename)
        if sha256(data).hexdigest() != self.checksums[filename]:
            raise ValueError(f'SHA-256 mismatch for {filename}')
        return data

    def read(self, record_id):
        """Read a single record. Amplitudes for zero header gains assume 200 ADU/mV."""
        if record_id not in self.ids:
            raise KeyError(record_id)
        raw = _signals(
            record_id, self._read(record_id + '.hea'), self._read(record_id + '.dat'))
        manual = _annotations(self._read(record_id + '.q1c'), len(raw))
        auto = _annotations(self._read(record_id + '.pu0'), len(raw))
        first = next(s for s, code, _ in manual if code == 39 or code in QT_PEAK_TYPES)
        start = 2 * (first // 2)
        stop = start + CAL_SECONDS * RAW_FS
        split = stop + GUARD_SECONDS * RAW_FS
        if stop > len(raw):
            raise ValueError(f'{record_id}: fixed calibration extends past the recording')
        peaks = [(s, QT_PEAK_TYPES[code]) for s, code, _ in manual if code in QT_PEAK_TYPES]
        values = causal_filter(raw, 6, 40, RAW_FS, 2)
        if values.shape != ((len(raw) + 1) // 2, 2):
            raise ValueError('Unexpected number of filtered ECG samples')
        return dict(id=record_id, values=values, cal_slice=slice(start // 2, stop // 2),
                    cal_cycles=_calibration_cycles(auto, start, stop), split_raw=split,
                    cal_events=[(s, k) for s, k in peaks if start <= s < stop],
                    test_events=[(s, k) for s, k in peaks if s >= split])


def read_ecg(root, patient):
    stem = Path(root)/'data'/str(patient)
    lines = stem.with_suffix('.hea').read_text().splitlines()
    if lines[0].split()[1:4] != ['12','500','5000']:
        raise ValueError('Expected a LUDB record with 12 leads, 500 Hz, and 5000 samples')
    fields = [line.split() for line in lines[1:13]]
    if any(f[1]!='16' or not f[2].endswith('/mV') for f in fields):
        raise ValueError('Unsupported LUDB format')
    scales = [re.fullmatch(r'([^(/]+)(?:\(([^)]+)\))?/mV',f[2]).groups() for f in fields]
    gain = np.array([float(g) for g,b in scales])
    baseline = np.array([float(b) if b is not None else float(f[4]) for (g,b),f in zip(scales,fields)])
    raw = np.fromfile(stem.parent/fields[0][0],dtype='<i2').reshape(5000,12)
    values = (raw.astype(float)-baseline)/gain
    values[raw==-32768] = np.nan
    events = [(sample, code) for sample, code, _ in
              _annotations(stem.with_suffix('.ii').read_bytes(), len(values))]
    onsets, pending = [], None
    for stamp, code in events:
        if stamp>=2500:
            break
        if code==39:
            pending = stamp
        elif code in PEAK_TYPES:
            if code==1:
                onsets.append(pending)
            pending = None
        elif code==40:
            pending = None
    cycles = [(a//4,b//4) for a,b in zip(onsets[:-1],onsets[1:])
              if a is not None and b is not None and 0<=a//4<b//4<625]
    return dict(raw=values, values=causal_filter(values,6,40,500,4), events=events, cycles=cycles, ncal=625)


def _peak_phases(calibration_peaks, phase, kinds):
    """Compute the mean calibration phase for each peak type."""
    targets = {}
    for kind in kinds:
        sample = [i for i, k in calibration_peaks if k == kind]
        values = phase[sample]
        values = values[np.isfinite(values)]
        direction = np.mean(np.exp(1j * values)) if len(values) else 0j
        targets[kind] = np.angle(direction) % TAU if abs(direction) > 64 * np.finfo(float).eps else np.nan
    return targets


def ecg_reference(events, phase):
    peaks = [(s, PEAK_TYPES[c]) for s, c in events if c in PEAK_TYPES]
    targets = _peak_phases([(s // 4, k) for s, k in peaks if s < 2500], phase, PEAK_TYPES.values())
    test = [(s // 4 - 625, k) for s, k in peaks if 2500 <= s < 5000]
    return (np.array([i for i, k in test], int), np.array([k for i, k in test]),
            np.array([targets[k] for i, k in test]))


def _nearest_huber(model, query):
    loss = costs(model.project(query), model.anchors, model.sigma) / model.tau
    return model.labels[loss.argmin(axis=1)]


def run_ludb(path):
    """Estimate phases at annotated peaks and save the traces for the ECG figure."""
    all_events, exclusions = [], []
    predictions = {}
    example = None
    for patient in ECG_IDS:
        record = read_ecg(path, patient)
        cal = record["values"][:625]
        peaks = [(s, PEAK_TYPES[c]) for s, c in record["events"] if 2500 <= s < 5000 and c in PEAK_TYPES]
        events = pd.DataFrame(peaks, columns=["sample_raw", "kind"])
        events["unit"] = str(patient)
        events["target"] = np.nan
        all_events.append(events)
        try:
            geometry = calibrate(cal, record["cycles"], harmonics=20, ridge=1e-8)
            indices, kinds, targets = ecg_reference(record["events"], geometry["phase"])
            events["target"] = targets
            period = np.rint(np.median([b - a for a, b in geometry["cycles"]]))
            width = max(2, int(np.rint(0.5 * period)))
            models = {lead: PhaseRegressor.fit(cal[:, ch], geometry, width, 0.0002) for lead, ch in LUDB_LEADS.items()}
        except ValueError as error:
            exclusions.append({"patient": patient, "reason": str(error)})
            continue

        traces = {}
        for lead, channels in LUDB_LEADS.items():
            model = models[lead]
            context = record["values"][625 - width + 1:, channels]
            result = model.predict(context, **ECG_SETTINGS)
            reference_windows = windows(cal[:, channels], width)[model.positions + model.start]
            query = windows(context, width)
            event_phase = result["phase"][indices]
            error = np.angle(np.exp(1j * (event_phase - targets)))
            key = f"ecg_p{patient}_{lead}"
            save_prediction(predictions, key, result, event_indices=indices, event_types=kinds,
                            reference_phase=targets, error=error)
            events[f"{lead}__sequential"] = event_phase
            for method, phases in WindowBaselines(reference_windows, model.labels).predict(query[indices]).items():
                events[f"{lead}__{method}"] = phases
            events[f"{lead}__nearest_huber"] = _nearest_huber(model, query[indices])
            traces[lead] = dict(prediction=result, time=np.arange(625, 1250) / 125)
        if example is None:
            example = dict(pair=traces, raw=record["raw"], event_time=events.sample_raw.to_numpy() / 500,
                           indices=indices, kinds=kinds, targets=targets)
    save_table("ecg_excluded", pd.DataFrame(exclusions))
    np.savez_compressed(PREDICTIONS / "ludb.npz", **predictions)
    return pd.concat(all_events, ignore_index=True), example


def common_events(events, leads, methods):
    columns = [f"{lead}__{method}" for lead in leads for method in methods]
    return events.dropna(subset=["target", *columns])


def qt_targets(record, geometry, event_types):
    start = record["cal_slice"].start
    peaks = [(s // 2 - start, kind) for s, kind in record["cal_events"]]
    return event_types.map(_peak_phases(peaks, geometry["phase"], ("P", "T")))


def qt_predictions(record):
    events = [(stamp, k) for stamp, k in record['test_events'] if k in ('P', 'T')]
    frame = pd.DataFrame(events, columns=['sample_raw', 'kind'])
    frame['unit'] = record['id']
    frame['target'] = np.nan
    frame['early'] = frame['sample_raw'] < record['split_raw'] + 20*RAW_FS
    cal = record['values'][record['cal_slice']]
    end = record['cal_slice'].stop
    reasons = {}
    try:
        geometry = calibrate(cal, record['cal_cycles'], harmonics=20, ridge=1e-8)
    except ValueError as error:
        return frame, {'calibration': str(error)}
    frame['target'] = qt_targets(record, geometry, frame['kind'])
    period = np.median([right - left for left, right in geometry['cycles']])
    width = max(2, int(np.rint(0.5 * period)))
    early = frame['early']
    samples = frame.loc[early, 'sample_raw'].to_numpy(dtype=int) // 2
    for name, channels in QT_LEADS.items():
        try:
            model = PhaseRegressor.fit(cal[:,channels], geometry, width, .0002)
        except ValueError as error:
            reasons[name] = str(error)
            continue
        values = record['values'][:,channels]
        query = values[samples[:,None] + np.arange(1-width,1)].transpose(0,2,1)
        query = query.reshape(len(samples), width*len(channels))
        frame.loc[early, f"{name}__nearest_huber"] = _nearest_huber(model, query)
        stop = min(len(values), record['split_raw']//2 + 20*FS)
        context = values[end-width+1:stop]
        sequence = model.predict(context, **ECG_SETTINGS)['phase']
        frame.loc[early, f"{name}__sequential"] = sequence[samples - end]
    return frame, reasons


def run_qt(path):
    frames, coverage = [], []
    with QTDatabase(path) as database:
        for record_id in database.ids:
            events, reasons = qt_predictions(database.read(record_id))
            frames.append(events)
            coverage.append(dict(unit=record_id, events=len(events), **reasons))
    return pd.concat(frames, ignore_index=True), pd.DataFrame(coverage)


def _paper_scores(common, leads, methods):
    scores = {}
    for lead, heading in leads.items():
        scores[heading] = [
            np.sqrt(np.mean(circular_error(common[f"{lead}__{method}"], common.target) ** 2))
            for method in methods.values()
        ]
    return pd.DataFrame(scores, index=pd.Index(list(methods), name="Method"))


def ludb_paper_errors(events):
    """Return LUDB phase errors and the paired interval for the Huber baseline."""
    common = common_events(events, LUDB_LEADS, LUDB_PAPER_METHODS.values())
    scores = _paper_scores(common, {"II": "Lead II", "12": "12 leads"}, LUDB_PAPER_METHODS)
    interval = paired_rmse(common, "12__sequential", "12__nearest_huber")
    return len(common), scores, interval


def qt_paper_errors(events):
    """Return the common peak count and phase RMSE for the paper's QT comparison."""
    common = common_events(events.loc[events.early], QT_LEADS, QT_PAPER_METHODS.values())
    scores = _paper_scores(common, {"first": "First lead", "both": "Both leads"}, QT_PAPER_METHODS)
    return len(common), scores
