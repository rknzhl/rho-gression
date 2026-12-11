"""Plot signals, phase curves, and phase estimates."""

import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from .io import FIGURES

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 10,
    "axes.linewidth": 0.7,
})

PHASE_TICKS = [0, np.pi / 2, np.pi, 3 * np.pi / 2, 2 * np.pi]
PHASE_LABELS = [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"]
INPUT_NAMES = {"norm": "Norm", "XYZ": "Components", "II": "Lead II", "12": "12 leads"}
MOTION_NAMES = {"Ходьба": "Walking", "Велосипед": "Cycling",
                "Приседания": "Squats", "Взмахи рукой": "Arm waving"}


def phase_space(axis, example, title):
    """Plot windows in the first three coordinates and overlay the phase curve."""
    prediction = example["prediction"]
    points = np.asarray(prediction["coordinates"])[:, :3]
    curve = np.asarray(prediction["curve"])[:, :3]
    phase = np.asarray(prediction["phase"])
    if points.shape[1] < 3 or curve.shape[1] < 3:
        raise ValueError("A 3D trajectory needs at least three coordinates")

    found = np.isfinite(phase)
    axis.scatter(*points[~found].T, color=".72", s=4, alpha=0.65, depthshade=False)
    colored = axis.scatter(
        *points[found].T, c=phase[found], cmap="rainbow", vmin=0, vmax=2 * np.pi,
        s=5, depthshade=False,
    )
    axis.plot(*np.vstack([curve, curve[:1]]).T, color="darkorange", lw=1.5)
    axis.set(title=title, xlabel="PC1", ylabel="PC2", zlabel="PC3")
    axis.view_init(20, 135)
    axis.set_box_aspect(None, zoom=0.85)
    axis.grid(False)
    for direction in (axis.xaxis, axis.yaxis, axis.zaxis):
        direction.pane.set_facecolor("white")
        direction.pane.set_edgecolor("black")
        direction.pane.set_alpha(1)
        direction.set_major_locator(MaxNLocator(nbins=3))
        direction.labelpad = 1
    axis.tick_params(labelsize=8, pad=0)
    return colored, bool((~found).any())


def space_legend(figure, axes, colored, missing, pad=0.12):
    colorbar = figure.colorbar(colored, ax=axes, shrink=0.7, pad=pad, ticks=PHASE_TICKS)
    colorbar.ax.set_yticklabels(PHASE_LABELS)
    colorbar.set_label("Phase")
    handles = [Line2D([], [], color="darkorange", lw=1.5, label="Phase curve")]
    if missing:
        handles.append(Line2D([], [], color=".72", marker="o", ls="", ms=4, label="No estimate"))
    figure.legend(handles=handles, loc="outside lower center", frameon=False, ncol=2)


def plot_motion(rows):
    figure = plt.figure(figsize=(8, 2.9 * len(rows)), layout="constrained")
    axes = []
    missing = False
    for row, (title, pair) in enumerate(rows):
        title = MOTION_NAMES.get(title, title)
        for column, key in enumerate(("norm", "XYZ")):
            axis = figure.add_subplot(len(rows), 2, 2 * row + column + 1, projection="3d")
            axes.append(axis)
            colored, absent = phase_space(axis, pair[key], f"{title}: {INPUT_NAMES[key]}".strip(": "))
            missing |= absent
    space_legend(figure, axes, colored, missing)
    return figure


def phase_line(axis, time, phase, label, color):
    phase = np.asarray(phase, dtype=float).copy()
    wraps = np.r_[False, np.abs(np.diff(phase)) > np.pi]
    phase[wraps] = np.nan
    axis.plot(time, phase, label=label, color=color, lw=1)
    axis.set(ylim=(0, 2 * np.pi), yticks=PHASE_TICKS, yticklabels=PHASE_LABELS, ylabel="Phase")


def plot_calibration(signal, target, model):
    fig = plt.figure(figsize=(8, 3.5), layout="constrained")
    axis = fig.add_subplot(1, 2, 1)
    for channel, label in enumerate(("X", "Y", "Z")):
        axis.plot(np.arange(len(signal)), signal[:, channel], lw=0.7, label=label)
    axis.set(xlabel="Sample", ylabel="Signal")
    axis.legend(frameon=False, ncol=3)

    space = fig.add_subplot(1, 2, 2, projection="3d")
    calibration_curve = dict(
        coordinates=model.calibration_coordinates, curve=model.curve, phase=target[model.window - 1:]
    )
    colored, missing = phase_space(space, {"prediction": calibration_curve}, "")
    space_legend(fig, [space], colored, missing)
    return fig


def plot_synthetic(pair):
    figure, axes = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True, layout="constrained")
    reference = pair["XYZ"]
    phase_line(axes[0], reference["time"], reference["truth"], "Reference phase", ".4")
    for key, color in [("norm", "darkorange"), ("XYZ", "tab:blue")]:
        item = pair[key]
        estimate = np.asarray(item["prediction"]["phase"])
        truth = np.asarray(item["truth"])
        phase_line(axes[0], item["time"], estimate, INPUT_NAMES[key], color)
        error = np.angle(np.exp(1j * (estimate - truth)))
        axes[1].plot(item["time"], error, color=color, lw=1)
    axes[0].legend(frameon=False, ncol=3)
    axes[1].axhline(0, color=".7", lw=0.6)
    axes[1].set(xlabel="Sample", ylabel="Error (rad)")
    return figure


def plot_ecg(pair, raw_time, raw_II, event_times, event_labels, reference):
    figure = plt.figure(figsize=(8, 6.2), layout="constrained")
    signal_axis = figure.add_subplot(2, 2, 1)
    phase_axis = figure.add_subplot(2, 2, 2)
    signal_axis.plot(raw_time, raw_II, color=".25", lw=0.7)
    labels = np.asarray(event_labels)
    event_times = np.asarray(event_times)
    for label in dict.fromkeys(labels):
        stamps = event_times[labels == label]
        signal_axis.scatter(stamps, np.interp(stamps, raw_time, raw_II), s=14, label=label, zorder=3)
    signal_axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=8, ncol=3)
    signal_axis.set(xlabel="Time (s)", ylabel="Lead II (mV)")

    axes = []
    missing = False
    for column, (key, color) in enumerate([("II", "darkorange"), ("12", "tab:blue")]):
        example = pair[key]
        phase_line(phase_axis, example["time"], example["prediction"]["phase"], INPUT_NAMES[key], color)
        axis = figure.add_subplot(2, 2, column + 3, projection="3d")
        axes.append(axis)
        colored, absent = phase_space(axis, example, INPUT_NAMES[key])
        missing |= absent
    indices, targets = reference
    phase_axis.scatter(
        np.asarray(pair["II"]["time"])[indices], targets, marker="x", s=22,
        color=".25", label="Reference phase", zorder=4,
    )
    phase_axis.set_xlabel("Time (s)")
    phase_axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=7, ncol=2)
    space_legend(figure, axes, colored, missing, pad=0.08)
    return figure


def plot_gallery(cases, kind):
    """Show one motion per row, with its signal, trajectory, and phase estimates."""
    if not cases:
        raise ValueError("No recordings to plot")
    figure = plt.figure(figsize=(10, 2.65 * len(cases)), layout="constrained")
    axes = []
    missing = False
    for row, (title, pair, values, time) in enumerate(cases):
        values = np.asarray(values)
        time = np.asarray(time)
        if len(values) != len(time) or len(time) != len(pair[kind]["prediction"]["phase"]):
            raise ValueError("The signal, times, and phase estimates must align")
        signal_axis = figure.add_subplot(len(cases), 3, 3 * row + 1)
        if kind == "norm":
            signal_axis.plot(time, np.linalg.norm(values, axis=1) - 9.81, color=".2", lw=0.7)
        else:
            channels = [("X", "tab:red"), ("Y", "tab:blue"), ("Z", "tab:green")]
            for channel, (label, color) in enumerate(channels):
                signal_axis.plot(time, values[:, channel], color=color, lw=0.7, label=label)
            if row == 0:
                signal_axis.legend(frameon=False, ncol=3, fontsize=8)
        signal_axis.set(title=MOTION_NAMES.get(title, title), xlabel="Time (s)", ylabel="m/s²")
        signal_axis.spines[["top", "right"]].set_visible(False)
        for column, heading in [(1, "Trajectory and phase curve"), (2, "Estimated phase")]:
            axis = figure.add_subplot(len(cases), 3, 3 * row + column + 1, projection="3d")
            axes.append(axis)
            colored, absent = phase_space(axis, pair[kind], heading if row == 0 else "")
            missing |= absent
            if column == 1:
                colored.set_array(None)
                colored.set_color("tab:blue")
    space_legend(figure, axes, colored, missing)
    return figure


def plot_cmhad(pair):
    figure, axis = plt.subplots(figsize=(7.4, 3), layout="constrained")
    for kind, color in [("norm", "darkorange"), ("XYZ", "tab:blue")]:
        item = pair[kind]
        axis.scatter(item["time"], item["prediction"]["phase"], s=9, color=color, label=INPUT_NAMES[kind])
    axis.set(xlabel="Time (s)", ylabel="Phase (rad)", ylim=(0, 2 * np.pi),
             yticks=PHASE_TICKS, yticklabels=PHASE_LABELS)
    axis.legend(frameon=False, ncol=2)
    axis.spines[["top", "right"]].set_visible(False)
    return figure


def save_figure(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    figure.savefig(FIGURES / f"{name}.png", dpi=180, bbox_inches="tight")
    display(figure)
    plt.close(figure)


def plot_weak_harmonic(table):
    """Measured fraction of large phase errors at each amplitude-to-noise ratio."""
    methods = [
        ("curve", r"$\rho$-gression", "darkorange", "-", "o"),
        ("linear_template", "Lin-template", ".30", "--", "s"),
        ("nearest_huber", "Nearest window", ".50", ":", "^"),
    ]
    with plt.rc_context({"font.family": "serif", "font.serif": ["STIXGeneral"],
                         "mathtext.fontset": "stix", "font.size": 9,
                         "axes.labelsize": 9, "xtick.labelsize": 8.5,
                         "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
                         "pdf.fonttype": 42, "axes.linewidth": .65}):
        fig, ax = plt.subplots(figsize=(4.45, 1.85), layout="constrained")
        for i, (key, label, color, style, marker) in enumerate(methods):
            rows = table.loc[table.method == key].sort_values("ratio")
            ax.plot(rows.ratio, rows.percent, label=label, color=color,
                    ls=style, lw=1.25, marker=marker, ms=3.2 if i == 0 else 3.5,
                    mfc=color if i == 0 else "white", mew=.7, zorder=4-i)
        ax.set_xscale("symlog", base=2, linthresh=.25, linscale=1)
        ticks = [0, .25, .5, 1, 2, 4, 8]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set(xlabel=r"Amplitude-to-noise ratio  $\varepsilon/\sigma$",
               ylabel=r"Errors $>\pi/2$ (%)", yticks=[0, 25, 50], ylim=(-2.5, 53))
        ax.margins(x=.018)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=2.8, width=.6, pad=2)
        ax.legend(loc="upper right", frameon=False, borderaxespad=.05,
                  handlelength=2.2, labelspacing=.22, handletextpad=.5)
        return fig
