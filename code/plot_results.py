"""Draw the manuscript's data panels from the packaged figure sources."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reproduce_results import DATASETS, read_csv, read_json


COLORS = ("#5C70AA", "#D38EAA", "#69A6A1", "#D5AE65", "#A6B3C0")


def save(fig, output, name):
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def overview_waveforms(output):
    fig, axes = plt.subplots(3, 2, figsize=(7, 3.5), sharex=True, layout="constrained")
    for column, state in enumerate(("before", "after")):
        header, *rows = read_csv(f"figures/Fig1_{state}.csv")
        values = np.array(rows, dtype=float)
        axes[0, column].set_title(f"{state.capitalize()} correction")
        for i, (ax, color) in enumerate(zip(axes[:, column], COLORS, strict=False)):
            ax.plot(values[:, 0], values[:, 2*i+1], color=color, linestyle="--" if column == 0 else "-")
            ax.plot(values[:, 0], values[:, 2*i+2], color=color, alpha=.65)
            ax.set_ylabel(header[2*i+1].split()[0])
        axes[-1, column].set_xlabel("Normalized time")
    save(fig, output, "Fig1_waveform_panels")


def waveform_example(output):
    _, *rows = read_csv("figures/Fig3_waveforms.csv")
    values = np.array(rows, dtype=float)
    fig, axes = plt.subplots(3, 1, figsize=(7, 4.5), sharex=True, layout="constrained")
    for i, ax in enumerate(axes):
        for j, (label, color, linestyle) in enumerate(zip(
                ("Original", "Before JORA", "After JORA"), COLORS, ("-", "--", "-"), strict=False)):
            ax.plot(values[:, 0], values[:, 1 + i + 3*j], color=color, linestyle=linestyle, label=label)
        ax.set_ylabel(f"{'xyz'[i]} (m/s²)")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    axes[-1].set_xlabel("Time (s)")
    save(fig, output, "Fig3_waveform_panels")


def confusion_panel(ax, record, labels, annotate):
    image = ax.imshow(record["percent"], vmin=0, vmax=100, cmap="Blues")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels,
           yticklabels=labels, xlabel="Predicted class", ylabel="True class", title=record["name"])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for row, values in enumerate(record["percent"]):
        for col, value in enumerate(values):
            if annotate or value >= 1:
                ax.text(col, row, f"{value:.0f}", ha="center", va="center", size=6,
                        color="white" if value > 55 else "#253543")
    return image


def matrices(output):
    records = read_json("figures/Fig4_matrices.json")
    fig, axes = plt.subplots(2, 3, figsize=(10.7, 7.3), layout="constrained")
    for ax, record in zip(axes.flat, records):
        image = confusion_panel(ax, record, record["labels"], True)
    axes.flat[-1].axis("off")
    fig.colorbar(image, ax=list(axes.flat), label="Percentage of true class")
    save(fig, output, "Fig4")
    real = read_json("figures/Fig7_matrix.json")
    by_id = dict(real["activity_labels"])
    labels = [by_id[i] for i in real["labels"]]
    fig, ax = plt.subplots(figsize=(15, 14), layout="constrained")
    image = confusion_panel(ax, real, labels, False)
    ax.tick_params(labelsize=7)
    fig.colorbar(image, ax=ax, shrink=.72, label="Percentage of true class")
    save(fig, output, "Fig7")


def radar(output):
    _, *rows = read_csv("figures/Fig5_radar.csv")
    ticks = np.linspace(0, 2*np.pi, len(rows), endpoint=False)
    closed = np.r_[ticks, ticks[0]]
    fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": "polar"}, layout="constrained")
    ax.set(theta_offset=np.pi/2, theta_direction=-1)
    ax.set_xticks(ticks, [r[1].replace(" + ", "\n+ ") for r in rows])
    ax.set_ylim(0, 100)
    for name, color, values in zip(DATASETS, COLORS, zip(*(r[2:] for r in rows)), strict=True):
        points = np.asarray(values, dtype=float) * 100
        ax.plot(closed, np.r_[points, points[0]], color=color, marker="o", label=name)
    ax.legend(loc="upper left", bbox_to_anchor=(1.15, 1.05))
    save(fig, output, "Fig5")


def comparisons(output):
    _, *rows = read_csv("figures/Fig6_comparison.csv")
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 6), layout="constrained")
    for ax, dataset in zip(axes.flat, (*DATASETS, "REALDISP"), strict=True):
        entries = [r for r in rows if r[0] == dataset]
        positions = np.arange(len(entries))
        for metric, offset, normal, jora, index in (
            ("Accuracy", -.14, "#A9CBE3", "#E8A49A", 3),
            ("Macro-F1", .14, "#D7E7EF", "#F0C6AA", 4),
        ):
            ax.bar(positions + offset, [100*float(r[index]) for r in entries], .23,
                   color=[jora if r[1] == "JORA" else normal for r in entries], label=metric)
        ax.set(title=dataset, xticks=positions, xticklabels=[r[1] for r in entries], ylim=(0, 130))
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend(fontsize=7, loc="upper left")
    fig.supylabel("Classification score (%)")
    save(fig, output, "Fig6")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=True)
    for plot in (overview_waveforms, waveform_example, matrices, radar, comparisons):
        plot(out)
    print("Created six PDF plots.")


if __name__ == "__main__":
    main()
