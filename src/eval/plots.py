"""Matplotlib figures for the ControlNet fine-tuning notebook."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import confusion_matrix


INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])


def use_style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": INK,
            "axes.titlelocation": "left",
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "lines.linewidth": 2,
            "legend.frameon": False,
        }
    )


def plot_training(train_log, validation_log):
    """Training loss, mean validation loss, and validation loss by noise level."""
    figure, axes = plt.subplots(1, 3, figsize=(16, 4), constrained_layout=True)

    window = max(1, len(train_log) // 20)
    smoothed = train_log["loss"].rolling(window, min_periods=1).mean()
    axes[0].plot(train_log["step"], train_log["loss"], color=BLUE, alpha=0.25, linewidth=1)
    axes[0].plot(train_log["step"], smoothed, color=BLUE)
    axes[0].set_title(f"Loss di training (media mobile su {window} step)")

    mean_loss = validation_log.groupby("step")["loss"].mean()
    axes[1].plot(mean_loss.index, mean_loss, color=ORANGE, marker="o")
    axes[1].set_title("Loss di validation (rumore e timestep fissi)")

    # Relative change, because the loss differs by an order of magnitude across t.
    table = validation_log.pivot(index="step", columns="timestep", values="loss")
    relative = table / table.iloc[0] - 1
    colors = LinearSegmentedColormap.from_list("t", ["#84b9f3", "#0e3d7e"])(
        np.linspace(0, 1, len(relative.columns))
    )
    for color, timestep in zip(colors, relative.columns):
        axes[2].plot(
            relative.index, relative[timestep], color=color, marker="o", label=f"t={timestep}"
        )
    axes[2].axhline(0, color=MUTED, linewidth=1)
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    axes[2].set_title("Variazione della loss di validation per timestep")
    axes[2].legend(title="poco rumore → molto rumore", ncols=2, fontsize=8, title_fontsize=8)
    for axis in axes:
        axis.set_xlabel("step")
    return figure


def plot_checkpoint_metrics(summary, steps, reference=None, reference_label=""):
    """Small multiples: one panel per metric, checkpoints on the x axis.

    ``steps`` maps the rows of ``summary`` to training steps; ``reference`` is
    the row drawn as a dashed line.
    """
    panels = [
        ("lpips", "LPIPS ↓", False),
        ("ssim", "SSIM ↑", False),
        ("kid", "KID ↓", False),
        ("iou", "IoU della sagoma ↑", False),
        ("correct", "Accuratezza CLIP ↑", True),
        ("has_border", "Immagini con bordo grigio ↓", True),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    rows = summary.loc[list(steps)]
    x = list(steps.values())
    for axis, (metric, title, is_percentage) in zip(axes.flat, panels):
        axis.fill_between(
            x, rows[f"{metric}_low"], rows[f"{metric}_high"], color=BLUE, alpha=0.15, linewidth=0
        )
        axis.plot(x, rows[metric], color=BLUE, marker="o")
        if reference is not None:
            axis.axhline(summary.loc[reference, metric], color=ORANGE, linestyle="--")
        axis.set_title(title)
        axis.set_xticks(x)
        if is_percentage:
            axis.set_ylim(-0.05, 1.05)
            axis.yaxis.set_major_formatter(PercentFormatter(1))
    for axis in axes[-1]:
        axis.set_xlabel("step")
    if reference is not None:
        axes[0, 0].plot([], [], color=ORANGE, linestyle="--", label=reference_label)
        axes[0, 0].plot([], [], color=BLUE, marker="o", label="ControlNet su playblast RGB")
        figure.legend(
            *axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=2
        )
    return figure


def plot_confusion_matrices(scores_by_title, labels, names=None):
    """Side-by-side confusion matrices: color is the row share, text the count."""
    names = names or list(labels)
    size = max(4.0, 0.5 * len(labels) + 1.5)
    figure, axes = plt.subplots(
        1,
        len(scores_by_title),
        figsize=(size * len(scores_by_title), size),
        constrained_layout=True,
        squeeze=False,
    )
    for column, (title, scores) in enumerate(scores_by_title.items()):
        axis = axes[0, column]
        counts = confusion_matrix(
            scores["true_class"], scores["predicted_class"], labels=list(labels)
        )
        share = counts / counts.sum(axis=1, keepdims=True).clip(min=1)
        axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for (i, j), count in np.ndenumerate(counts):
            if count:
                color = "white" if share[i, j] > 0.55 else INK
                axis.text(j, i, count, ha="center", va="center", color=color, fontsize=9)
        axis.set_xticks(range(len(labels)), names, rotation=45, ha="right")
        axis.set_yticks(range(len(labels)), names if column == 0 else [])
        axis.grid(False)
        axis.tick_params(length=0)
        axis.set_xlabel("classe predetta da CLIP")
        accuracy = np.trace(counts) / max(1, counts.sum())
        axis.set_title(f"{title}\naccuratezza {accuracy:.0%}")
    axes[0, 0].set_ylabel("classe vera")
    return figure


def plot_class_comparison(scores_by_label, metrics, class_names):
    """Per-class means for two models: one panel per metric."""
    colors = (BLUE, ORANGE)
    if len(scores_by_label) > len(colors):
        raise ValueError("Compare at most two models at a time.")
    figure, axes = plt.subplots(
        1, len(metrics), figsize=(5 * len(metrics), 4), constrained_layout=True, squeeze=False
    )
    height = 0.36
    y = np.arange(len(class_names))
    for axis, (metric, title) in zip(axes[0], metrics.items()):
        for index, (label, scores) in enumerate(scores_by_label.items()):
            means = scores.groupby("true_class")[metric].mean().reindex(list(class_names))
            offset = (index - (len(scores_by_label) - 1) / 2) * (height + 0.04)
            axis.barh(y + offset, means, height, color=colors[index], label=label)
        axis.set_title(title)
        axis.set_yticks(y, class_names.values() if axis is axes[0, 0] else [])
        axis.invert_yaxis()
        axis.grid(axis="y", visible=False)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper left", ncols=2)
    return figure


def plot_gallery(rows, column_titles):
    """Grid of images. Each row is (label, list of RGB arrays)."""
    columns = len(column_titles)
    figure, axes = plt.subplots(
        len(rows),
        columns,
        figsize=(2.6 * columns, 2.75 * len(rows)),
        constrained_layout=True,
        squeeze=False,
    )
    for i, (label, images) in enumerate(rows):
        for j, image in enumerate(images):
            axis = axes[i, j]
            axis.imshow(image)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.grid(False)
            axis.spines[:].set_visible(False)
            if i == 0:
                axis.set_title(column_titles[j], fontsize=10)
        axes[i, 0].set_ylabel(label, color=INK, fontsize=9)
    return figure
