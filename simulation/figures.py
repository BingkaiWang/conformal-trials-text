"""Coverage and normalized interval length across simulated trials."""
from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "biostat-manuscript-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
import numpy as np


METHODS = (
    ("structured", "Structured-only", "#38556F"),
    ("pc5", "Embedding (5 PCs)", "#007C78"),
    ("oracle", "Oracle", "#AD4D27"),
)
TEXT = (("strong", "Strongly informative text"),
        ("moderate", "Moderately informative text"),
        ("none", "Uninformative text"))
GROUPS = ((200, .30), (500, .30), (200, .60), (500, .60))
FINITE_LIMIT = 16
METHOD_OFFSET = .25
BOX_WIDTH = .185
INK, SPINE, GRID = "#252E33", "#727C81", "#E1E5E7"


@dataclass
class Cell:
    coverage_box: dict
    length_box: dict
def quartile(ordered, probability):
    """Linearly interpolated empirical quantile on the extended real line."""
    index = (len(ordered) - 1) * probability
    left, right = int(np.floor(index)), int(np.ceil(index))
    a, b = ordered[left], ordered[right]
    if left == right or a == b:
        return a
    if np.isposinf(b):
        return np.inf
    return a + (index - left) * (b - a)


def tukey(values):
    ordered = np.sort(np.asarray(values, dtype=float))
    assert len(ordered) and not np.isnan(ordered).any()
    q1, median, q3 = (quartile(ordered, p) for p in (.25, .5, .75))
    if np.isfinite(q3):
        fence = 1.5 * (q3 - q1)
        lo = min(q1, ordered[ordered >= q1 - fence][0])
        hi = max(q3, ordered[ordered <= q3 + fence][-1])
    else:
        lo, hi = ordered[0], ordered[-1]
    return dict(q1=q1, med=median, q3=q3, whislo=lo, whishi=hi,
                fliers=ordered[(ordered < lo) | (ordered > hi)])


def configure_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": INK,
        "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": SPINE, "axes.linewidth": .60, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "savefig.transparent": False, "pdf.fonttype": 42, "pdf.use14corefonts": False,
        "legend.frameon": False, "axes.unicode_minus": False,
    })


def data_axis(ax, *, label_y):
    ax.set_xlim(-.52, 3.52)
    ax.set_xticks(range(4), [f"{n}\n{rate:.0%}" for n, rate in GROUPS])
    ax.tick_params(axis="both", length=2.2, width=.55, pad=2.8, labelsize=7.9)
    ax.tick_params(axis="y", labelleft=label_y)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.42)


def panel_letter(ax, letter):
    ax.text(-.045, 1.032, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=10, fontweight="bold", clip_on=False)


def method_handles():
    return [Line2D([], [], linestyle="none", marker="s", markersize=6.0, color=color,
                   markeredgewidth=0, label=label) for _, label, color in METHODS]


def boxplot(ax, box, position, color, finite_limit=None, *, show_outliers=True):
    visible = box
    if finite_limit is not None:
        # Draw the full-data Tukey summary on an axis that ends at the display limit.
        visible = {key: np.minimum(value, finite_limit) for key, value in box.items()}
    # A light median stroke can erase a box whose IQR is narrower than the stroke.
    axis_height_pt = ax.get_position().height * ax.figure.get_figheight() * 72
    axis_range = np.diff(ax.get_ylim()).item()
    box_height_pt = (visible["q3"] - visible["q1"]) * axis_height_pt / axis_range
    median_color = "white"
    if box_height_pt < 1.4:
        median_color = color if box_height_pt == 0 else tuple(.58 * channel for channel in to_rgb(color))
    ax.bxp([visible], positions=[position], widths=BOX_WIDTH, patch_artist=True, manage_ticks=False,
           showfliers=show_outliers,
           boxprops={"facecolor": color, "edgecolor": color, "linewidth": .70},
           medianprops={"color": median_color, "linewidth": .92, "solid_capstyle": "butt"},
           whiskerprops={"color": color, "linewidth": .69},
           capprops={"color": color, "linewidth": .72},
           flierprops={"marker": ".", "markersize": 2.0, "markerfacecolor": color,
                       "markeredgewidth": 0, "alpha": .47, "clip_on": finite_limit is None})


def export_figure(fig, destination, stem):
    for ext in ("pdf", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(destination / f"{stem}.{ext}", format=ext, dpi=600,
                    bbox_inches="tight", pad_inches=.055, metadata=metadata)
    plt.close(fig)


def main_figure(cells, algorithm, destination, *, show_outliers=False):
    fig = plt.figure(figsize=(7.32, 4.75))
    layout = fig.add_gridspec(2, 3, left=.096, right=.989, top=.843, bottom=.147,
                              height_ratios=(1, 1.34), wspace=.16, hspace=.49)
    fig.legend(handles=method_handles(), loc="upper center", bbox_to_anchor=(.53, .997),
               ncol=3, fontsize=8.8, handlelength=.9, handletextpad=.36, columnspacing=2.25)
    for col, (info, title) in enumerate(TEXT):
        coverage = fig.add_subplot(layout[0, col])
        length = fig.add_subplot(layout[1, col])
        data_axis(coverage, label_y=(col == 0))
        data_axis(length, label_y=(col == 0))
        coverage.set_title(title, x=.525, fontsize=9.25, pad=6.8)
        panel_letter(coverage, "ABC"[col])
        panel_letter(length, "DEF"[col])
        coverage.set_ylim(.59, 1.022)
        coverage.set_yticks([.6, .7, .8, .9, 1.0], ["0.60", "0.70", "0.80", "0.90", "1.00"])
        coverage.axhline(.90, linestyle=(0, (3.5, 2.5)), color="#3D4449", linewidth=.78, zorder=1.55)
        length.set_ylim(0, FINITE_LIMIT)
        length.set_yticks([0, 4, 8, 12, 16])
        if col == 0:
            coverage.set_ylabel("Marginal ITE coverage", fontsize=9.1, labelpad=5)
            length.set_ylabel("Median length / SD of Y(A)", fontsize=9.1, labelpad=6)
        for j, (n, rate) in enumerate(GROUPS):
            for k, (method, _, color) in enumerate(METHODS):
                c = cells[(algorithm, info, n, rate, method)]
                x = j + (k - 1) * METHOD_OFFSET
                boxplot(coverage, c.coverage_box, x, color, show_outliers=show_outliers)
                boxplot(length, c.length_box, x, color, FINITE_LIMIT, show_outliers=show_outliers)
    fig.supxlabel("Trial size and percentage of missing outcomes", x=.54, y=.018, fontsize=9.4)
    export_figure(fig, destination, f"algorithm_{algorithm}")

def figures(records, destination):
    configure_style()
    cells = {}
    for key, rows in records.groupby(["alg", "info", "n", "missing", "y"]):
        cells[key] = Cell(tukey(rows.coverage), tukey(rows.norm_length))
    for alg in (1, 2):
        main_figure(cells, alg, destination)
