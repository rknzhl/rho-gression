"""Plot the Fourier coefficients and selected three-channel cycles."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d import proj3d

from .signals import make_data, ORDERS

def draw(output_dir):
    coefficients, orders, points, explained = make_data()
    examples = [np.flatnonzero(orders == r)[0] for r in ORDERS]
    series_styles = [("#355b8c", "o"), ("#aa5634", "v"), ("#518575", "s"), ("#766091", "^")]
    channel_styles = [("#333333", "-"), ("#31749b", "--"), ("#a4583d", "-.")]
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                         "font.size": 10, "axes.linewidth": .65, "pdf.fonttype": 42})

    fig = plt.figure(figsize=(9.3, 4.95), facecolor="white")
    fig.text(.235, .937, "Fourier coefficients", ha="center", fontsize=13)
    fig.text(.742, .937, "Example cycles", ha="center", fontsize=13)
    cloud = fig.add_axes([.015, .17, .47, .72], projection="3d")
    cloud.set_proj_type("ortho")
    cloud.view_init(elev=19, azim=-53)
    cloud.set_box_aspect((1, 1, .9))
    cap = np.ceil(np.abs(points).max() * 10) / 10
    for component, axis in enumerate((cloud.xaxis, cloud.yaxis, cloud.zaxis)):
        axis.set_pane_color((1, 1, 1, 1))
        axis._axinfo["grid"].update(color=(.84, .84, .84, 1), linewidth=.45)
        axis._axinfo["tick"].update(inward_factor=0, outward_factor=.13)
        axis.set_ticks([-.6, 0, .6], labels=["−0.6", "0", "0.6"])
        percent = f"{explained[component]:.1%}"
        axis.set_label_text(f"PC{component + 1} ({percent})")
    cloud.set(xlim=(-cap, cap), ylim=(-cap, cap), zlim=(-cap, cap))
    cloud.tick_params(pad=-2, labelsize=8)

    handles = []
    for r, (color, marker) in zip(ORDERS, series_styles):
        cloud.scatter(*points[orders == r].T, c=color, marker=marker, s=9,
                      alpha=.46, linewidths=0, depthshade=False)
        handles.append(Line2D([], [], marker=marker, ls="none", mfc=color, mec="none",
                              markersize=5.5, label=rf"$r={r}$"))
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.243, .112), frameon=False,
               ncol=4, columnspacing=1, handlelength=1, handletextpad=.25)

    fig.canvas.draw()
    offsets = [(-12, 9), (10, 12), (13, -11), (-13, -8)]
    for index, letter, offset in zip(examples, "ABCD", offsets):
        x, y, _ = proj3d.proj_transform(*points[index], cloud.get_proj())
        cloud.add_artist(Line2D([x], [y], marker="o", ls="none", markersize=4.7,
                                markerfacecolor="none", markeredgecolor="black",
                                markeredgewidth=.9, transform=cloud.transData, zorder=25))
        cloud.annotate(letter, (x, y), xytext=offset, textcoords="offset points",
                       ha="center", va="center", fontsize=10, fontweight="bold", zorder=30,
                       path_effects=[patheffects.withStroke(linewidth=2.5, foreground="white")],
                       arrowprops={"arrowstyle": "-", "lw": .6, "shrinkA": 2,
                                   "shrinkB": 2, "color": "#383838"})

    cycle = np.linspace(0., 1., 401)
    angles = 2 * np.pi * cycle[:, None] * np.arange(1, max(ORDERS) + 1)
    waves = (np.cos(angles) @ coefficients[examples, :, 0, :]
             + np.sin(angles) @ coefficients[examples, :, 1, :])
    limit = max(1., np.ceil(2 * np.abs(waves).max()) / 2)
    for row, (r, letter, wave) in enumerate(zip(ORDERS, "ABCD", waves)):
        axis = fig.add_axes([.562, .722 - row * .189, .411, .143])
        axis.axhline(0, color="#dedede", lw=.5)
        for channel, (color, style) in enumerate(channel_styles):
            axis.plot(cycle, wave[:, channel], lw=1, ls=style, color=color)
        axis.set(xlim=(0, 1), ylim=(-limit, limit))
        axis.set_yticks([-1, 0, 1], ["−1", "0", "1"])
        axis.set_xticks([0, .25, .5, .75, 1], ["0", "", "0.5", "", "1"])
        axis.tick_params(axis="both", labelsize=8, width=.5, length=2.7, pad=2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#999999")
        axis.text(.015, .95, rf"{letter}   $r={r}$", va="top", transform=axis.transAxes,
                  fontsize=9.5, bbox=dict(facecolor="white", edgecolor="none", pad=.1, alpha=.9))
        if row + 1 < len(ORDERS):
            axis.tick_params(axis="x", labelbottom=False)
        else:
            axis.set_xlabel("Cycle fraction", labelpad=2)
    legend = [Line2D([], [], ls=style, color=color, lw=1.15, label=f"Channel {i + 1}")
              for i, (color, style) in enumerate(channel_styles)]
    fig.legend(handles=legend, ncol=3, loc="center", bbox_to_anchor=(.765, .897),
               frameon=False, handlelength=1.9, handletextpad=.35, columnspacing=1.35,
               fontsize=9)
    output_dir.mkdir(exist_ok=True, parents=True)
    fig.savefig(output_dir / "fourier_series.pdf", bbox_inches="tight", pad_inches=.085,
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(output_dir / "fourier_series.png", bbox_inches="tight", pad_inches=.085, dpi=185)
    plt.close(fig)
