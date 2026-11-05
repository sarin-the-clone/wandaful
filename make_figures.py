# make_figures.py
# Description: Manuscript figures on the 148 spectra: the workflow scheme, the three concentration grids of raw spectra, and examples of where peak alignment is problematic.
#              The grids keep the layout and colours of the figure sent to Wanda on 2025-08-22, with compound names and larger labels.
#              Sizes assume the figures are reduced to about 18 cm wide in print.
#              The alignment example fits its reference peaks on all 148 spectra for illustration; model runs fit them on training data only.
#              The prediction figures keep the layout and colours of the first draft, for the main design: repeated 5-fold without alignment.
#              The error curves show error against PLS components or epochs.
#              They need the saved results of run_predictions.py and run_tuning_curves.py.
#              The error curves are drawn on one scale for both models, once both runs are finished.
# Usage: python make_figures.py [--data PATH]

import argparse
import json
import os
import re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.io import loadmat

from modeling import NthDerivative
from peak_alignment import PeakAligner, load_potentials, local_peaks
from shared import KFOLD, held_out_sets, load_spectra, pooled_predictions, score

OUTPUT_DIR = "./Output/Figures"
PREDICTIONS = "./Output/Predictions/held_out_predictions.npz"
TUNING_CURVES = "./Output/Tuning curves"
LEARNING_CURVES = "./Output/Learning curves"
MODELS = ["PLSR-SVR", "ANN"]
TUNING_AXES = {"PLSR-SVR": ("Number of PLS components", [1, 5, 10, 15], 8, "components"), "ANN": ("Epochs", [1, 50, 100, 150], 0, "epochs")}
MAIN_SETUP = f"none|{KFOLD}"
TICK_SIZE, LABEL_SIZE, TITLE_SIZE = 15, 17, 18
COMPOUNDS = ["DCF", "UA", "AA"]
BIN_EDGES = [-0.5, 0.05, 5, 40, 95, 101]
LEVEL_LABELS = {"DCF": ["0", "1", "10–25", "≈50", "100"], "UA": ["0", "2", "10–25", "≈50", "100"], "AA": ["0", "2", "10–25", "≈50", "100"]}
COLOUR_LABELS = ["0", "1–2", "10–25", "≈50", "100"]
LINE_COLOURS = plt.get_cmap("viridis", 5).colors
COLOURBAR_COLOURS = ["#381050", "#495286", "#5f8d8b", "#8dc370", "#f1e75a"]
LINE_ALPHA = 0.7
GRIDS = [("DCF", "UA", "AA"), ("DCF", "AA", "UA"), ("UA", "AA", "DCF")]
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, SECONDARY, MUTED, BASELINE, SURFACE, BAND = "#0b0b0b", "#52514e", "#898781", "#c3c2b7", "#fcfcfb", "#b7b6ad"
POTENTIAL_LABEL = "Potential / V"
CURRENT_LABEL = "Current / µA"
ALIGNMENT_CASES = [
    ("A. Peak outside the window", "DCF 100 + AA 100 µM", (100, 0, 100), "The 0.56 V peak is not moved"),
    ("B. Absent compound", "UA 100 + AA 100 µM, no DCF", (0, 100, 100), "Pulled to DCF's reference"),
    ("C. Wrong reference", "DCF 1 + UA 100 + AA 2 µM", (1, 100, 2), "Away from UA's reference"),
    ("D. Replicates pushed apart", "Pure UA, 2 µM", (0, 2, 0), "Replicates end further apart"),
]
NOTE_SIZE, AXIS_LABEL_SIZE, PANEL_TITLE_SIZE = 12.5, 15, 15
SCHEME_TITLE, SCHEME_BODY, SCHEME_SMALL = 16, 14.5, 13
TRAINING, HELD_OUT, LEFT_OUT = CATEGORICAL
ANALYTE_COLOURS = {"DCF": "#0072b2", "UA": "#e69f00", "AA": "#009e73"}
FOLD_TINTS = {TRAINING: "#d7e6f8", HELD_OUT: "#fbdfd3", LEFT_OUT: "#d0efe3"}


def spectrum_labels(path, rows):
    data = loadmat(path)
    labels = [str(s).strip() for s in list(data["Xtr"][0, 0]["label"][0, 0]) + list(data["Xts"][0, 0]["label"][0, 0])]
    return [re.sub(r"\s+", "", labels[i]) for i in rows]


def save(fig, name):
    """Through a temporary file, because rewriting a file in place can leave stray bytes on a network share."""
    path = os.path.join(OUTPUT_DIR, f"{name}.png")
    fig.savefig(path + ".tmp", format="png", dpi=300, facecolor="white", bbox_inches="tight")
    os.replace(path + ".tmp", path)
    plt.close(fig)


def draw_grid(ax, X, Y, x_scaled, y_max, column, row, colour):
    """One axes holding a 5 by 5 table of boxes: spectra sit on each box's lower edge, all on one current scale."""
    levels = np.digitize(Y, BIN_EDGES) - 1
    c_index, r_index, k_index = COMPOUNDS.index(column), COMPOUNDS.index(row), COMPOUNDS.index(colour)
    for line in range(6):
        ax.axvline(line, color="0.75", linewidth=1.0, zorder=1)
        ax.axhline(line, color="0.75", linewidth=1.0, zorder=1)
    for i in np.argsort(levels[:, k_index], kind="stable"):
        ax.plot(levels[i, c_index] + x_scaled, levels[i, r_index] + X[i] / y_max, color=LINE_COLOURS[levels[i, k_index]], alpha=LINE_ALPHA, linewidth=1.5, zorder=2)
    ax.set_xlim(-0.25, 5.25)
    ax.set_ylim(-0.24, 5.04)
    ax.set_xticks(np.arange(5) + 0.5)
    ax.set_xticklabels(LEVEL_LABELS[column], fontsize=20)
    ax.set_yticks(np.arange(5) + 0.5)
    ax.set_yticklabels(LEVEL_LABELS[row], fontsize=20, rotation=90, va="center")
    ax.tick_params(length=6)
    ax.set_xlabel(f"[{column}] / µM", fontsize=22)
    ax.set_ylabel(f"[{row}] / µM", fontsize=22, labelpad=8)
    ax.set_title(f"{column} × {row} (Color = {colour})", fontsize=24, pad=12)


def spectra_grids(X, Y, v):
    """The three grids side by side with one shared colour bar, as in the 2025-08-22 figure."""
    x_scaled = (v - v[0]) / (v[-1] - v[0])
    y_max = X.max() * 1.25
    fig = plt.figure(figsize=(20, 10.25), facecolor="white")
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 0.045], left=0.045, right=0.925, top=0.93, bottom=0.11, wspace=0.27)
    for j, (column, row, colour) in enumerate(GRIDS):
        draw_grid(fig.add_subplot(grid[0, j]), X, Y, x_scaled, y_max, column, row, colour)
    bar_axes = fig.add_subplot(grid[0, 3])
    mappable = ScalarMappable(norm=BoundaryNorm(np.arange(6), 5), cmap=ListedColormap(COLOURBAR_COLOURS))
    bar = fig.colorbar(mappable, cax=bar_axes, ticks=np.arange(5) + 0.5)
    bar.ax.set_yticklabels(COLOUR_LABELS, fontsize=20)
    bar.ax.tick_params(length=6)
    bar.set_label("Concentration of the color compound / µM", fontsize=22, labelpad=12)
    save(fig, "Spectra grids")


def main_peak(spectrum, v, rel_prominence):
    index, prominences = local_peaks(spectrum, rel_prominence)
    return float(v[index[np.argmax(prominences)]]) if index.size else float("nan")


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=SECONDARY, labelsize=14, length=3, color=BASELINE)


def alignment_axes(ax, v, aligner):
    """The shared look of an alignment panel: detection windows, reference peaks and the potential axis."""
    r_dcf, near = aligner.references_[0], aligner.references_[1:]
    style_axes(ax)
    ax.axvspan(near.min() - aligner.window, near.max() + aligner.window, color=BAND, alpha=0.22, linewidth=0, zorder=0)
    ax.axvspan(r_dcf - aligner.window, r_dcf + aligner.window, color=BAND, alpha=0.22, linewidth=0, zorder=0)
    for reference in aligner.references_:
        ax.axvline(reference, color=MUTED, linewidth=0.7, zorder=1)
    ax.text(0.5 * (near.min() - aligner.window + r_dcf - aligner.window), 0.975, "UA, AA", transform=ax.get_xaxis_transform(), fontsize=NOTE_SIZE - 0.5, color=SECONDARY, ha="center", va="top")
    ax.text(0.5 * (near.max() + aligner.window + r_dcf + aligner.window), 0.975, "DCF", transform=ax.get_xaxis_transform(), fontsize=NOTE_SIZE - 0.5, color=SECONDARY, ha="center", va="top")
    ax.set_xlim(v[0], v[-1])
    ax.set_xticks([0.2, 0.4, 0.6])


def alignment_examples(X, Y, v, labels, aligner):
    """Before, after and the shift applied for cases where alignment is problematic."""
    A = aligner.transform(X)
    peak_list = lambda data, rows_here: ", ".join(f"{main_peak(data[i], v, aligner.rel_prominence):.2f}" for i in rows_here)
    fig = plt.figure(figsize=(15, 10.8), facecolor=SURFACE)
    grid = fig.add_gridspec(3, 4, height_ratios=[3, 3, 1.5], hspace=0.2, wspace=0.27, left=0.075, right=0.985, top=0.925, bottom=0.215)
    for j, (title, subtitle, composition, note) in enumerate(ALIGNMENT_CASES):
        rows_here = np.flatnonzero(np.all(np.isclose(Y, composition), axis=1))
        top = max(X[rows_here].max(), A[rows_here].max()) * 1.36
        for r, (data, name) in enumerate([(X, "Before alignment"), (A, "After alignment")]):
            ax = fig.add_subplot(grid[r, j])
            alignment_axes(ax, v, aligner)
            for k, i in enumerate(rows_here):
                ax.plot(v, data[i], color=CATEGORICAL[k % 3], linewidth=1.8, label=labels[i], solid_capstyle="round", zorder=3)
            ax.set_ylim(0, top)
            ax.tick_params(labelbottom=False)
            ax.text(0.99, 0.87, f"Main peak: {peak_list(data, rows_here)} V", transform=ax.transAxes, fontsize=NOTE_SIZE, color=INK, ha="right", va="top")
            if j == 0:
                ax.set_ylabel(f"{name}\n{CURRENT_LABEL}", fontsize=AXIS_LABEL_SIZE, color=SECONDARY)
            if r == 0:
                ax.set_title(f"{title}\n{subtitle}", fontsize=PANEL_TITLE_SIZE, color=INK, loc="left")
                handles, names = ax.get_legend_handles_labels()
        ax = fig.add_subplot(grid[2, j])
        alignment_axes(ax, v, aligner)
        ax.axhline(0, color=BASELINE, linewidth=0.8)
        for k, i in enumerate(rows_here):
            ax.plot(v, 1000 * aligner.shift_field(X[i]), color=CATEGORICAL[k % 3], linewidth=1.8, solid_capstyle="round")
        ax.set_ylim(-110, 110)
        ax.set_yticks([-100, 0, 100])
        for text in ax.texts:
            text.set_visible(False)
        ax.text(0.02, 0.04, note, transform=ax.transAxes, fontsize=NOTE_SIZE, color=INK, va="bottom")
        ax.set_xlabel(POTENTIAL_LABEL, fontsize=AXIS_LABEL_SIZE, color=SECONDARY)
        if j == 0:
            ax.set_ylabel("Shift applied / mV", fontsize=AXIS_LABEL_SIZE, color=SECONDARY)
        ax.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.42), ncol=3, frameon=False, fontsize=NOTE_SIZE, labelcolor=SECONDARY, handlelength=1.1, columnspacing=0.8, handletextpad=0.4)
    ref = aligner.references_
    fig.text(0.012, 0.012, f"Thin lines: reference peaks from the pure compounds, DCF {ref[0]:.3f} V, UA {ref[1]:.2f} V, AA {ref[2]:.3f} V. Shaded: detection windows of ±{aligner.window:.2f} V. Gaussian width {aligner.sigma:.2f} V.\nA matched peak has full influence up to {1000 * aligner.fade_start:.0f} mV from its reference, fading to none at the window edge. These settings belong to this recreation of the procedure.\nA positive shift moves the signal towards lower potential. References are fitted on all 148 spectra here, and on training spectra only in the model runs.", fontsize=NOTE_SIZE, color=SECONDARY)
    save(fig, "Peak alignment problems")


def alignment_steps(X, Y, v, labels, aligner):
    """How the alignment works, on two replicates of pure AA whose peaks lie on either side of the reference.
    Each compound has its own colour, and the two AA replicates are a dark and a light shade of the AA colour."""
    rows = np.flatnonzero(np.all(np.isclose(Y, (0, 0, 100)), axis=1))
    aligned = aligner.transform(X[rows])
    shades = ["#005a41", "#2fbf8f"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.9), facecolor="white")
    # Reference peaks from the pure compounds
    ax = axes[0]
    style_axes(ax)
    for k, compound in enumerate(COMPOUNDS):
        for i in np.flatnonzero(np.isclose(Y[:, k], 100) & ((Y > 0).sum(axis=1) == 1)):
            ax.plot(v, X[i], color=ANALYTE_COLOURS[compound], linewidth=1.6, label=f"{compound} {aligner.references_[k]:.3f} V")
        ax.axvline(aligner.references_[k], ymax=0.76, color=ANALYTE_COLOURS[compound], linewidth=1.0, zorder=1)
    handles, names = ax.get_legend_handles_labels()
    unique = dict(zip(names, handles))
    ax.legend(unique.values(), unique.keys(), loc="upper right", frameon=False, fontsize=NOTE_SIZE, labelcolor="linecolor", handlelength=1.1, handletextpad=0.5, borderaxespad=0.1)
    ax.set_ylim(0, X[np.isclose(Y[:, 0], 100) & ((Y > 0).sum(axis=1) == 1)].max() * 1.6)
    ax.set_title("A. Reference peaks", fontsize=PANEL_TITLE_SIZE, color=INK, loc="left")
    ax.set_ylabel(CURRENT_LABEL, fontsize=AXIS_LABEL_SIZE, color=SECONDARY)
    ax.set_xticks([0.2, 0.4, 0.6])
    ax.set_xlim(v[0], v[-1])
    # The most prominent peak in the window is matched to the reference.
    # The most prominent peak in each window is matched to that window's reference. The UA and AA windows almost coincide,
    # so the same peak is matched to both: the method cannot tell which compound a peak belongs to.
    def reference_lines(ax, top=1.0):
        """Coloured reference lines in place of the grey ones drawn by alignment_axes."""
        for line in list(ax.lines):
            line.remove()
        for k, compound in enumerate(COMPOUNDS):
            ax.axvline(aligner.references_[k], ymax=top, color=ANALYTE_COLOURS[compound], linewidth=1.0, zorder=2)
    ax = axes[1]
    alignment_axes(ax, v, aligner)
    reference_lines(ax, top=0.62)
    reference = aligner.references_[2]
    top = X[rows].max() * 1.75
    lines, names = [], []
    for k, i in enumerate(rows):
        lines += ax.plot(v, X[i], color=shades[k], linewidth=1.8, zorder=3)
        index, prominences = local_peaks(X[i], aligner.rel_prominence)
        peak = v[index[np.argmax(prominences)]]
        height = np.interp(peak, v, X[i])
        ax.scatter([peak], [height], color=shades[k], s=45, zorder=5)
        ax.add_patch(FancyArrowPatch((peak, height + 0.06 * top), (reference, height + 0.06 * top), arrowstyle="-|>", mutation_scale=13, linewidth=1.5, color=shades[k], shrinkA=0, shrinkB=0, zorder=5))
        shifts = 1000 * aligner.peak_shifts(X[i])
        names.append(f"{labels[i]}: UA {shifts[1]:+.0f}, AA {shifts[2]:+.0f} mV".replace("-", "−"))
    ax.legend(lines, names, title="Peak minus reference", title_fontsize=NOTE_SIZE, loc="upper right", bbox_to_anchor=(1.0, 0.93), frameon=False, fontsize=NOTE_SIZE, labelcolor=INK, handlelength=1.1, handletextpad=0.5, borderaxespad=0.1)
    ax.set_ylim(0, top)
    ax.set_title("B. Peaks matched in the window", fontsize=PANEL_TITLE_SIZE, color=INK, loc="left")
    # The shifts become a smooth shift along the axis.
    ax = axes[2]
    alignment_axes(ax, v, aligner)
    reference_lines(ax)
    for text in ax.texts:
        text.set_visible(False)
    ax.axhline(0, color=BASELINE, linewidth=0.8)
    for k, i in enumerate(rows):
        ax.plot(v, 1000 * aligner.shift_field(X[i]), color=shades[k], linewidth=1.8, zorder=3)
    ax.set_ylim(-70, 70)
    ax.set_ylabel("Shift applied / mV", fontsize=AXIS_LABEL_SIZE, color=SECONDARY, labelpad=2)
    ax.set_title("C. Smooth shift", fontsize=PANEL_TITLE_SIZE, color=INK, loc="left")
    # The profile is resampled.
    ax = axes[3]
    alignment_axes(ax, v, aligner)
    reference_lines(ax)
    for k, i in enumerate(rows):
        ax.plot(v, X[i], color=shades[k], linewidth=1.1, linestyle=(0, (3, 2)), zorder=2)
        ax.plot(v, aligned[k], color=shades[k], linewidth=1.9, zorder=3)
    ax.text(0.98, 0.86, "Dashed: before\nSolid: after", transform=ax.transAxes, fontsize=NOTE_SIZE, color=INK, ha="right", va="top")
    ax.set_ylim(0, top)
    ax.set_title("D. Aligned profiles", fontsize=PANEL_TITLE_SIZE, color=INK, loc="left")
    for ax in axes:
        ax.set_xlabel(POTENTIAL_LABEL, fontsize=AXIS_LABEL_SIZE, color=SECONDARY)
    fig.tight_layout()
    save(fig, "Peak alignment steps")


def extra_samples_figure(Y):
    """Test error of PLSR-SVR against the number of training compositions, with UA split by AA level; each composition is held out in turn."""
    paths = [os.path.join(LEARNING_CURVES, name) for name in ["PLSR-SVR.json", "PLSR-SVR UA by AA level.json"]]
    if not all(os.path.exists(path) for path in paths):
        return
    with open(paths[0]) as f:
        curve = json.load(f)
    with open(paths[1]) as f:
        by_aa = json.load(f)["rmse"]
    sizes, draws = curve["compositions"], range(curve["draws"])
    held_out = np.array([[curve["runs"][f"{d}|{size}"]["held_out_rmse"] for size in sizes] for d in draws])
    pairs = held_out_sets(Y)
    baseline = score(Y, pooled_predictions(Y, pairs, [np.tile(Y[tr].mean(axis=0), (len(ts), 1)) for tr, ts in pairs]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), sharey=True, facecolor="white")
    def line(ax, values, label, colour, marker):
        values = np.asarray(values)
        ax.plot(sizes, values.mean(axis=0), color=colour, marker=marker, markersize=8, linewidth=1.3, label=label)
        ax.fill_between(sizes, values.mean(axis=0) - values.std(axis=0), values.mean(axis=0) + values.std(axis=0), color=colour, alpha=0.18, linewidth=0)
    for k, (ax, compound) in enumerate(zip(axes, COMPOUNDS)):
        ax.axhline(baseline[k], color=SECONDARY, linestyle=(0, (5, 3)), linewidth=1.1, zorder=1)
        line(ax, held_out[:, :, k], "All profiles", "#ff7f0e", "s")
        ax.set_title(f"{'ABC'[k]}. {compound}", fontsize=TITLE_SIZE, loc="left")
        ax.set_xlabel("Compositions in the training set", fontsize=LABEL_SIZE)
        ax.set_xticks([10, 20, 30, 40, 47])
        ax.set_ylim(0, 58)
        ax.tick_params(labelsize=TICK_SIZE)
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel("Test RMSE / µM", fontsize=LABEL_SIZE)
    axes[0].text(47, baseline[0] + 1.2, "Always predicting the mean", fontsize=TICK_SIZE - 1, color=SECONDARY, ha="right", va="bottom")
    line(axes[1], [[by_aa[str(size)]["aa_10_or_more"][d] for size in sizes] for d in draws], "AA of 10 µM or more", "#2ca02c", "^")
    line(axes[1], [[by_aa[str(size)]["aa_2_or_less"][d] for size in sizes] for d in draws], "AA of 2 µM or less", "#1f77b4", "o")
    axes[1].legend(loc="lower left", frameon=False, fontsize=TICK_SIZE - 1)
    fig.tight_layout()
    save(fig, "Extra samples PLSR-SVR")


def scheme_box(ax, x, y, w, h, title, lines, top=False):
    """A labelled box; with top, the title sits at the top to leave room below."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.1", linewidth=1.4, edgecolor=BAND, facecolor="white", zorder=2))
    ax.text(x + w / 2, y + h - 2.6 if top else y + h / 2 + 1.9, title, ha="center", va="center", fontsize=SCHEME_TITLE - 0.5, fontweight="bold", color=INK, zorder=3)
    ax.text(x + w / 2, y + h - 5.0 if top else y + h / 2 - 1.5, lines, ha="center", va="top" if top else "center", fontsize=SCHEME_BODY - 0.5, color=SECONDARY, linespacing=1.25, zorder=3)


def scheme_step(ax, x, y, w, h, title, lines, edge):
    """One step of a cross-validation round."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", linewidth=1.5, edgecolor=edge, facecolor="white", zorder=2))
    ax.text(x + w / 2, y + h - 2.3, title, ha="center", va="center", fontsize=SCHEME_BODY, fontweight="bold", color=INK, zorder=3)
    ax.text(x + w / 2, y + h - 4.3, lines, ha="center", va="top", fontsize=SCHEME_SMALL, color=SECONDARY, linespacing=1.2, zorder=3)


def scheme_arrow(ax, start, end):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=17, linewidth=1.6, color=SECONDARY, shrinkA=0, shrinkB=0, zorder=4))


def scheme_thumbnail(ax, position, v, curves):
    """Small example profiles in neutral lines, because the colours mean something else in panel C."""
    inset = ax.inset_axes(position, transform=ax.transData)
    for curve, colour in zip(curves, [INK, SECONDARY, MUTED]):
        inset.plot(v, curve, color=colour, linewidth=1.5)
    inset.set_xticks([])
    inset.set_yticks([])
    for side in ["top", "right"]:
        inset.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        inset.spines[side].set_color(MUTED)
    inset.patch.set_alpha(0)


def fold_grid(ax, x, y_top, labels, colour, cell, label_width, height=4.4, gap=0.9):
    """One row per round, with a different fold set aside in each."""
    for r, label in enumerate(labels):
        y = y_top - r * (height + gap) - height
        ax.text(x + label_width - 1.0, y + height / 2, label, ha="right", va="center", fontsize=SCHEME_SMALL, color=SECONDARY)
        for c in range(len(labels)):
            aside = c == r
            ax.add_patch(Rectangle((x + label_width + c * cell, y), cell - 0.45, height, facecolor=FOLD_TINTS[colour if aside else TRAINING], edgecolor=colour if aside else TRAINING, linewidth=1.8 if aside else 0.9, zorder=3))


def workflow_scheme(X, Y, v):
    """Scheme 1: the data, the model and the nested cross-validation, with the numbers of the main design."""
    rows = [np.flatnonzero(np.all(np.isclose(Y, composition), axis=1))[0] for composition in [(100, 0, 0), (0, 100, 0), (0, 0, 100)]]
    D = NthDerivative(n=1).transform(X).astype(float)
    fig, ax = plt.subplots(figsize=(15, 13.1), facecolor="white")
    ax.set_xlim(0, 150)
    ax.set_ylim(0, 131)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    # Data
    ax.text(1, 128.6, "A. Data", fontsize=SCHEME_TITLE + 1, fontweight="bold", color=INK, va="center")
    y, h = 103, 23
    scheme_box(ax, 1, y, 33, h, "Measurement", "Bare screen-printed\nelectrode\nDPV in 1 M KCl\n0 to 0.7 V", top=True)
    scheme_box(ax, 40, y, 33, h, "48 compositions", "DCF, UA and AA\n15 single-compound\n20 binary\n13 ternary", top=True)
    scheme_box(ax, 79, y, 33, h, "148 DPV profiles", "2 to 7 per composition\n0.05 to 0.70 V, 66 points", top=True)
    scheme_box(ax, 118, y, 31, h, "Pre-processing", "First derivative\nAutoscaling on training data", top=True)
    scheme_thumbnail(ax, [83, y + 1.4, 25, 10.5], v, X[rows])
    scheme_thumbnail(ax, [122, y + 1.4, 23, 10.5], v, D[rows])
    for a, b in [(34, 40), (73, 79), (112, 118)]:
        scheme_arrow(ax, (a + 0.3, y + h / 2), (b - 0.3, y + h / 2))
    # Model
    ax.text(1, 95.6, "B. Model", fontsize=SCHEME_TITLE + 1, fontweight="bold", color=INK, va="center")
    y2, h2 = 77, 15
    ax.plot([133.5, 133.5, 24.5, 24.5], [y, 97.5, 97.5, 95.5], color=SECONDARY, linewidth=1.6, zorder=1, solid_capstyle="round")
    scheme_arrow(ax, (24.5, 96), (24.5, y2 + h2))
    scheme_box(ax, 1, y2, 47, h2, "PLSR", "Latent variables for the three\nconcentrations; number selected in C")
    scheme_box(ax, 54, y2, 47, h2, "SVR with RBF kernel", "One model per compound\nFixed settings")
    scheme_box(ax, 107, y2, 42, h2, "Predicted concentrations", "DCF, UA and AA\nLimited to 0 to 100 μM")
    scheme_arrow(ax, (48.3, y2 + h2 / 2), (53.7, y2 + h2 / 2))
    scheme_arrow(ax, (101.3, y2 + h2 / 2), (106.7, y2 + h2 / 2))
    scheme_arrow(ax, (128, y2 - 0.2), (128, 69.2))
    # Validation
    ax.text(1, 72.2, "C. Validation: nested group-wise cross-validation", fontsize=SCHEME_TITLE + 1, fontweight="bold", color=INK, va="center")
    ax.add_patch(FancyBboxPatch((1, 14), 148, 55, boxstyle="round,pad=0,rounding_size=1.5", linewidth=1.5, edgecolor=MUTED, facecolor="#f7f7f5", linestyle=(0, (5, 3)), zorder=0))
    ax.text(3.5, 66.0, "Whole procedure repeated with 10 random fold assignments", fontsize=SCHEME_BODY, fontstyle="italic", color=INK, va="center")
    outer_x, inner_x, grid_top, grid_low = 3.5, 58, 49.5, 49.5 - 5 * 4.4 - 4 * 0.9
    ax.text(outer_x, 60.6, "Outer cross-validation", fontsize=SCHEME_TITLE - 0.5, fontweight="bold", color=INK, va="center")
    ax.text(outer_x, 54.6, "Estimates performance on new compositions.\nFive outer folds of 9 or 10 compositions.", fontsize=SCHEME_SMALL, color=SECONDARY, va="center", linespacing=1.3)
    fold_grid(ax, outer_x, grid_top, [f"Round {i}" for i in range(1, 6)], HELD_OUT, cell=7.0, label_width=11)
    ax.text(inner_x, 60.6, "Inner cross-validation", fontsize=SCHEME_TITLE - 0.5, fontweight="bold", color=INK, va="center")
    ax.text(inner_x, 54.6, "Selects the number of PLS components, 1 to 15,\non each round's training data only.\nFive inner folds of 7 or 8 compositions.", fontsize=SCHEME_SMALL, color=SECONDARY, va="center", linespacing=1.3)
    fold_grid(ax, inner_x, grid_top, [f"Inner {i}" for i in range(1, 6)], LEFT_OUT, cell=5.6, label_width=8.5)
    # The inner folds divide the training folds of a round.
    outer_right, inner_right = outer_x + 11 + 35, inner_x + 8.5 + 28
    dashes = dict(color=MUTED, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1)
    ax.add_patch(Rectangle((inner_x - 0.8, grid_low - 0.9), inner_right - inner_x + 1.4, grid_top - grid_low + 1.8, facecolor="none", edgecolor=MUTED, linewidth=1.0, linestyle=(0, (3, 2)), zorder=1))
    ax.plot([outer_right, inner_x - 0.8], [grid_top, grid_top + 0.9], **dashes)
    ax.plot([outer_right, inner_x - 0.8], [grid_top - 4.4, grid_low - 0.9], **dashes)
    for colour, label, x in [(TRAINING, "Training folds", 3.5), (HELD_OUT, "Held-out fold (test data)", 34.5), (LEFT_OUT, "Inner fold left out", 77.5)]:
        ax.add_patch(Rectangle((x, 16.8), 3.4, 2.8, facecolor=FOLD_TINTS[colour], edgecolor=colour, linewidth=1.5, zorder=3))
        ax.text(x + 4.4, 18.2, label, fontsize=SCHEME_SMALL, color=SECONDARY, va="center")
    # The steps of each round, then the result outside the repeated procedure.
    x3, w3 = 112, 35
    ax.text(x3, 66.9, "In each round", fontsize=SCHEME_BODY, fontstyle="italic", color=INK, va="center")
    steps = [(53.5, 11.0, "Lowest mean RMSE", "gives the number of\ncomponents", LEFT_OUT), (40.5, 11.0, "Final model", "fitted on all training\ndata of the round", TRAINING), (30.5, 8.0, "Prediction", "of the held-out fold", HELD_OUT), (16.0, 12.5, "After five rounds", "every profile predicted\nonce: one RMSE per\ncompound", BAND)]
    for y3, h3, title, lines, edge in steps:
        scheme_step(ax, x3, y3, w3, h3, title, lines, edge)
    for upper, lower in zip(steps[:-1], steps[1:]):
        scheme_arrow(ax, (x3 + w3 / 2, upper[0] - 0.2), (x3 + w3 / 2, lower[0] + lower[1] + 0.2))
    middle = 0.5 * (grid_top + grid_low)
    ax.plot([inner_right + 0.7, 106.5, 106.5, 110], [middle, middle, 59, 59], color=SECONDARY, linewidth=1.6, zorder=1, solid_joinstyle="round")
    scheme_arrow(ax, (109.5, 59), (x3 - 0.2, 59))
    ax.add_patch(FancyBboxPatch((x3 - 28, 1.5), w3 + 28, 9.5, boxstyle="round,pad=0,rounding_size=1.0", linewidth=1.8, edgecolor=INK, facecolor="white", zorder=2))
    ax.text(x3 - 28 + (w3 + 28) / 2, 8.1, "Reported result", ha="center", va="center", fontsize=SCHEME_BODY, fontweight="bold", color=INK, zorder=3)
    ax.text(x3 - 28 + (w3 + 28) / 2, 4.4, "RMSE per compound: mean ± SD over the 10 fold assignments", ha="center", va="center", fontsize=SCHEME_SMALL, color=SECONDARY, zorder=3)
    scheme_arrow(ax, (x3 + w3 / 2, 15.8), (x3 + w3 / 2, 11.2))
    save(fig, "Workflow scheme")


def prediction_figure(Y, P, residual_limits, name):
    """True against predicted and residuals per level, as in the manuscript's Figure 4, with the predictions of every fold assignment.
    The RMSE in each title is the mean over the assignments, as reported; 50, 50.5 and 51 µM form one level, as in the spectra grids."""
    fig, axes = plt.subplots(3, 2, figsize=(12.5, 14), facecolor="white")
    true, predicted = np.tile(Y, (len(P), 1)), P.reshape(-1, Y.shape[1])
    for k, compound in enumerate(COMPOUNDS):
        residuals = true[:, k] - predicted[:, k]
        merged = np.where((true[:, k] > 40) & (true[:, k] < 95), 50.0, true[:, k])
        levels = np.unique(merged)
        reported = np.mean(np.sqrt(np.mean((Y[:, k] - P[:, :, k]) ** 2, axis=1)))
        ax = axes[k, 0]
        ax.scatter(true[:, k], predicted[:, k], alpha=0.12, s=40)
        ax.plot([0, 100], [0, 100], color="gray", linestyle="--", linewidth=1.2)
        ax.set_xlabel(f"True {compound} / µM", fontsize=LABEL_SIZE)
        ax.set_ylabel(f"Predicted {compound} / µM", fontsize=LABEL_SIZE)
        ax.set_title(f"{compound}: true vs predicted", fontsize=TITLE_SIZE)
        ax = axes[k, 1]
        ax.boxplot([residuals[merged == level] for level in levels], positions=np.arange(len(levels)), patch_artist=True, flierprops=dict(markersize=7))
        ax.axhline(0, color="k", linestyle="--", linewidth=1)
        ax.set_xticks(np.arange(len(levels)))
        ax.set_xticklabels(["≈50" if level == 50 else f"{level:g}" for level in levels])
        ax.set_ylim(-residual_limits[k], residual_limits[k])
        ax.set_xlabel(f"True {compound} / µM", fontsize=LABEL_SIZE)
        ax.set_ylabel("True − predicted / µM", fontsize=LABEL_SIZE)
        ax.set_title(f"{compound}: residuals, RMSE {reported:.1f} µM", fontsize=TITLE_SIZE)
        for ax in axes[k]:
            ax.tick_params(labelsize=TICK_SIZE)
            ax.grid(True, alpha=0.3)
    fig.tight_layout()
    save(fig, name)


def draw_curve(ax, x, train, held_out, xticks, markersize):
    """Mean and SD over the folds, in the colours and markers of the manuscript's Figure 5."""
    ax.plot(x, train.mean(0), label="Training RMSE", marker="o", markersize=markersize, linewidth=1.2)
    ax.fill_between(x, train.mean(0) - train.std(0), train.mean(0) + train.std(0), alpha=0.2)
    ax.plot(x, held_out.mean(0), label="CV RMSE", marker="s", markersize=markersize, linewidth=1.2)
    ax.fill_between(x, held_out.mean(0) - held_out.std(0), held_out.mean(0) + held_out.std(0), alpha=0.2)
    ax.set_xticks(xticks)
    ax.tick_params(labelsize=TICK_SIZE)
    ax.grid(True, alpha=0.3)


def load_tuning_curve(model):
    """The PLS components or epochs, then training and held-out RMSE as folds by settings by compounds; None until the run is finished."""
    path = os.path.join(TUNING_CURVES, f"{model}.npz")
    if not os.path.exists(path):
        return None
    with np.load(path) as curve:
        return curve["x"], curve["train"], curve["held_out"]


def common_top(curves):
    """One upper limit for both models, so that their figures can be compared directly."""
    return 1.05 * max(max((train.mean(0) + train.std(0)).max(), (held_out.mean(0) + held_out.std(0)).max()) for _, train, held_out in curves)


def median_chosen(model):
    """The median number of components or epochs chosen by the inner folds in the main result."""
    with open(os.path.join("./Output", model, "results.json")) as f:
        result = json.load(f)[KFOLD]
    return int(np.median(result["chosen_components" if model == "PLSR-SVR" else "chosen_epochs"]))


def curve_figure(x, train, held_out, top, name, xlabel, xticks, markersize, unit, chosen):
    """Panel A averages the compounds, as in the manuscript's Figure 5; panels B to D show each compound on the same scale.
    A dashed line marks the median setting chosen in the main result, which is one setting because the model uses one for all compounds."""
    fig = plt.figure(figsize=(15, 11.5), facecolor="white")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.1, 1])
    panels = [(fig.add_subplot(grid[0, :]), "Mean of the three compounds", train.mean(2), held_out.mean(2))]
    panels += [(fig.add_subplot(grid[1, k]), compound, train[:, :, k], held_out[:, :, k]) for k, compound in enumerate(COMPOUNDS)]
    for letter, (ax, title, panel_train, panel_held_out) in zip("ABCD", panels):
        draw_curve(ax, x, panel_train, panel_held_out, xticks, markersize)
        ax.axvline(chosen, color="0.35", linestyle="--", linewidth=1.2, label=f"Median chosen in the main result: {chosen} {unit}")
        ax.set_ylim(0, top)
        ax.set_title(f"{letter}. {title}", fontsize=TITLE_SIZE, loc="left")
        ax.set_xlabel(xlabel, fontsize=LABEL_SIZE)
        if letter in "AB":
            ax.set_ylabel("RMSE / µM", fontsize=LABEL_SIZE)
    panels[0][0].legend(fontsize=TICK_SIZE)
    fig.tight_layout()
    save(fig, name)


def main():
    parser = argparse.ArgumentParser(description="Figures of the raw spectra, of peak alignment and of model performance.")
    parser.add_argument("--data", type=str, default="./DatasetWanda.mat", help="Path to DatasetWanda.mat")
    args = parser.parse_args()
    #
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    X, Y, rows = load_spectra(args.data)
    X = X.astype(float)
    v = load_potentials(args.data)
    labels = spectrum_labels(args.data, rows)
    workflow_scheme(X, Y, v)
    spectra_grids(X, Y, v)
    aligner = PeakAligner(v).fit(X, Y)
    alignment_steps(X, Y, v, labels, aligner)
    alignment_examples(X, Y, v, labels, aligner)
    extra_samples_figure(Y)
    #
    predictions = np.load(PREDICTIONS)
    if not np.array_equal(predictions["Y"], Y):
        raise ValueError("The saved predictions do not cover these spectra.")
    clipped = {model: np.clip(predictions[f"{model}|{MAIN_SETUP}"], 0.0, 100.0) for model in MODELS}
    limits = [1.06 * max(np.abs(Y[:, k] - P[:, :, k]).max() for P in clipped.values()) for k in range(len(COMPOUNDS))]
    for model, P in clipped.items():
        prediction_figure(Y, P, limits, f"Predictions {model}")
    #
    tuning = {model: load_tuning_curve(model) for model in MODELS}
    if all(curve is not None for curve in tuning.values()):
        top = common_top(tuning.values())
        for model, (x, train, held_out) in tuning.items():
            xlabel, xticks, markersize, unit = TUNING_AXES[model]
            curve_figure(x, train, held_out, top, f"Error curve {model}", xlabel, xticks, markersize, unit, median_chosen(model))
        print("Error curves made for both models")
    print("Saved to", OUTPUT_DIR)


if __name__ == "__main__":
    main()
