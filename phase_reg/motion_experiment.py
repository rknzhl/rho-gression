"""Estimate phase in the accelerometer trials and test axis rotations."""

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .io import OUT, ROOT, save_prediction
from .metrics import circular_error
from .model import calibrate
from .motion import (accelerometer_records, cmhad_subjects, detect_cycles,
                     fit_motion, gesture_calibration, gesture_window,
                     median_period, predict_motion)

ANGLE = 60.
AXIS = np.array([1., 2., 3.]) / np.sqrt(14.)
ROT = Rotation.from_rotvec(AXIS * np.deg2rad(ANGLE)).as_matrix()
ROTATION_AXES = {"oblique": (1, 2, 3), "x": (1, 0, 0), "z": (0, 0, 1)}
ROTATION_ANGLES = (15, 30, 60, 90)
MODES = ("original", "rotated_query", "rotated_refit")
KINDS = ("norm", "XYZ")


def turn(x):
    return x @ ROT.T


def local_fit(x, split):
    values = x[:split]
    calibration = None
    try:
        cycles = detect_cycles(values, warmup=100)
        calibration = values, calibrate(values, cycles), median_period(cycles)
        return calibration, fit_motion(*calibration), ""
    except ValueError as error:
        return calibration, None, str(error)


def compare_geometry(a, b):
    va, ga, w = a
    vb, gb, w2 = b
    # A change of calibration episode, window or accepted cycles would make
    # this a different control. Do not silently reuse the old phase labels.
    np.testing.assert_allclose(vb, turn(va), rtol=1e-13, atol=1e-13)
    assert w == w2 and ga["cycles"] == gb["cycles"]
    np.testing.assert_array_equal(np.isfinite(ga["phase"]), np.isfinite(gb["phase"]))
    return dict(window=w, accepted_cycles=len(ga["cycles"]),
                max_arc_phase_change_rad=np.nanmax(np.abs(ga["phase"] - gb["phase"])))


def test_rotations(title, models, samples, time, reference):
    rows = []
    norm = reference["norm"]["prediction"]["phase"]
    found = np.isfinite(norm)
    for name, direction in ROTATION_AXES.items():
        axis = np.asarray(direction, dtype=float)
        axis /= np.linalg.norm(axis)
        for angle in ROTATION_ANGLES:
            rotation = Rotation.from_rotvec(axis * np.deg2rad(angle)).as_matrix()
            pair = predict_motion(models, samples @ rotation.T, time, reset=False)
            rotated_norm = pair["norm"]["prediction"]["phase"]
            components = pair["XYZ"]["prediction"]["phase"]
            norm_unchanged = (np.array_equal(found, np.isfinite(rotated_norm))
                              and np.all(np.abs(circular_error(norm[found], rotated_norm[found])) < 1e-10))
            rows.append({"Movement": title, "Axis": name, "Angle": angle,
                         "Norm unchanged": norm_unchanged,
                         "Component estimates": np.isfinite(components).sum()})
    return rows


def run(out=OUT):
    """Estimate phases and measure coverage before and after rotation."""
    data = ROOT / "data"
    out.mkdir(parents=True, exist_ok=True)
    predictions, frames, calibration_rows, gaps = {}, [], [], []
    gallery, rotations = [], []
    gesture_example = None

    def evaluate(dataset, record, key, trial, episode, t, ctx, fit, reset, status):
        fields = dict(dataset=dataset, record=record, trial=trial, episode=episode,
                      time_s=t, status=status)
        original_pair = None
        for mode in MODES:
            if ctx is not None:
                models = fit[1] if mode == "rotated_refit" else fit[0]
                samples = ctx if mode == "original" else turn(ctx)
                pair = predict_motion(models, samples, t, reset=reset)
                if mode == "original":
                    original_pair = pair
                    for kind, result in pair.items():
                        save_prediction(predictions, f"{key}_{kind}", result["prediction"], time=t)
            for kind in KINDS:
                phases = np.full(len(t), np.nan) if ctx is None else pair[kind]["prediction"]["phase"]
                assert len(phases) == len(t)
                fields[f"{mode}_{kind}"] = phases
        frames.append(pd.DataFrame(fields))
        return original_pair

    for name, title, x, t, split in accelerometer_records(data):
        original, model, reason = local_fit(x, split)
        rotated, rotated_model, rotated_reason = local_fit(turn(x), split)
        assert reason == rotated_reason and (original is None) == (rotated is None)
        cal = compare_geometry(original, rotated) if original is not None else dict(accepted_cycles=np.nan)
        status = "no_calibration" if model is None else "processed"
        calibration_rows.append(dict(dataset="local", record=title, status=status, reason=reason, **cal))
        models = model, rotated_model
        ctx = x[split - original[2] + 1:] if model is not None else None
        pair = evaluate("local", title, f"local_{name}", 0, 0, t[split:], ctx, models, False, status)
        if pair is not None:
            gallery.append((title, pair, x[split:], t[split:]))
            rotations.extend(test_rotations(title, model, ctx, t[split:], pair))

    for subject, trials in cmhad_subjects(data):
        record = f"S{subject:02d}"
        trials_r = [(i, turn(x), t, episodes) for i, x, t, episodes in trials]
        orig, rot = gesture_calibration(trials), gesture_calibration(trials_r)
        assert (orig is None) == (rot is None)
        models = None
        cal = dict(accepted_cycles=np.nan)
        if orig is not None:
            cal = compare_geometry(orig, rot)
            models = tuple(fit_motion(*a) for a in (orig, rot))
        calibration_rows.append(dict(dataset="cmhad", record=record,
                                     status="no_calibration" if orig is None else "processed",
                                     reason="no eligible calibration episode" if orig is None else "", **cal))
        for trial, x, t, episodes in trials:
            if trial < 6:
                continue
            for episode, start, end in episodes:
                times = t[(t >= start) & (t < end)]
                ctx = None
                status = "no_calibration"
                if models is not None:
                    try:
                        ctx, t2 = gesture_window(x, t, start, end, orig[2])
                        np.testing.assert_array_equal(t2, times)
                        status = "processed"
                    except ValueError as error:
                        gaps.append(dict(subject=subject, trial=trial, episode=episode, reason=str(error)))
                        status = "unavailable_context"
                pair = evaluate("cmhad", record, f"cmhad_s{subject}_t{trial}_e{episode}",
                                trial, episode, times, ctx, models, True, status)
                if pair is not None and gesture_example is None:
                    gesture_example = ("Взмахи рукой", pair, ctx[orig[2] - 1:], times)

    all_windows = pd.concat(frames, ignore_index=True)
    cal_df = pd.DataFrame(calibration_rows)
    coverage = summarize(all_windows, cal_df, out)
    path = out / "predictions/motion.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **predictions)
    for name, table in primary_tables(cal_df, coverage, gaps).items():
        table.to_csv(out / f"{name}.csv", index=False)
    rotations = pd.DataFrame(rotations)
    rotations.to_csv(out / "motion_rotation.csv", index=False)
    if gesture_example is not None:
        gallery.append(gesture_example)
    return gallery, coverage, rotations


def primary_tables(cal, coverage, gaps):
    original = coverage[coverage["mode"] == "original"].set_index(["dataset", "group"])
    accel, excluded, gestures = [], [], []
    for row in cal.itertuples():
        result = original.loc[row.dataset, row.record]
        if row.dataset == "local":
            if row.status == "processed":
                for kind in KINDS:
                    accel.append(dict(record=row.record, input=kind, found=result[kind + "_found"],
                                      total=result.windows))
            else:
                excluded.append(dict(record=row.record, reason=row.reason))
        elif row.status == "processed":
            gestures.append(dict(subject=int(row.record[1:]), cycles=int(row.accepted_cycles),
                                 norm_found=result.norm_found, XYZ_found=result.XYZ_found, total=result.windows))
    return {
        "accelerometer": pd.DataFrame(accel, columns=["record", "input", "found", "total"]),
        "accelerometer_excluded": pd.DataFrame(excluded, columns=["record", "reason"]),
        "cmhad": pd.DataFrame(gestures, columns=["subject", "cycles", "norm_found", "XYZ_found", "total"]),
        "cmhad_excluded": pd.DataFrame(gaps, columns=["subject", "trial", "episode", "reason"]),
    }


def rotation_table(coverage):
    """Count windows with phase estimates before and after rotation."""
    rows = []
    for dataset, group, title in (("local", "Ходьба", "Ходьба"),
                                  ("local", "Приседания", "Приседания"),
                                  ("cmhad", "calibrated", "Взмахи рукой")):
        block = coverage[(coverage.dataset == dataset) & (coverage.group == group)].set_index("mode")
        for kind in KINDS:
            counts = block[kind + "_found"]
            rows.append((title, "Норма" if kind == "norm" else "XYZ", block.loc["original", "windows"],
                         counts["original"], counts["rotated_query"], counts["rotated_refit"]))
    return pd.DataFrame(rows, columns=["Движение", "Вход", "Всего окон", "Без поворота",
                                      "Поворот на проверке", "Поворот с калибровкой"])


def summarize(df, cal, out):
    rows = []
    for dataset, all_rows in df.groupby("dataset", sort=False):
        eligible = cal[(cal.dataset == dataset) & (cal.status == "processed")].record
        groups = [("all", all_rows), ("calibrated", all_rows[all_rows.record.isin(eligible)])]
        groups += list(all_rows.groupby("record", sort=False))
        for group, g in groups:
            counts = dict(dataset=dataset, group=group, records=g.record.nunique(),
                          episodes=len(g[["record","trial","episode"]].drop_duplicates()),
                          windows=len(g), no_calibration=(g.status == "no_calibration").sum(),
                          unavailable_context=(g.status == "unavailable_context").sum(),
                          processed=(g.status == "processed").sum())
            for mode in MODES:
                norm = np.isfinite(g[mode + "_norm"])
                xyz = np.isfinite(g[mode + "_XYZ"])
                rows.append(dict(**counts, mode=mode, norm_found=norm.sum(),
                                 XYZ_found=xyz.sum(), common=(norm & xyz).sum(),
                                 norm_coverage_pct=100*norm.mean(),
                                 XYZ_coverage_pct=100*xyz.mean()))
    summary = pd.DataFrame(rows)
    summary.to_csv(out/"motion_coverage.csv", index=False)
    return summary
