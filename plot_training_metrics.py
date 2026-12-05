"""Plot the scalar metrics from a Lightning CSVLogger run."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


AXES = {
    "tokens": (("tokens_seen", "val_at_tokens", "token_seen"), "Training tokens seen"),
    "updates": (("logical_updates", "val_at_update"), "Paired optimizer updates"),
    "step": (("step",), "Lightning log step"),
}
METADATA = {"epoch", "step", "val_at_tokens", "val_at_update"}
LABELS = {
    "train_loss": "Training",
    "train_loss_step": "Training per step",
    "train_loss_epoch": "Training per epoch",
    "val_loss": "Fixed validation",
    "grad_clipped": "Clipped this update",
    "clipping_frequency": "Cumulative clipping frequency",
    "nonfinite_loss": "Nonfinite loss",
    "nonfinite_grad_norm": "Nonfinite gradient norm",
    "update_skipped": "Update skipped",
    "perf/peak_allocated_gib": "Allocated",
    "perf/peak_reserved_gib": "Reserved",
}
COLORS = ("#006b82", "#b54708", "#5c4099", "#34744a")
STYLES = ("-", "--", ":", "-.")


def read_metrics(path):
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as source:
        for record in csv.DictReader(source):
            row = {}
            for name, value in record.items():
                if not name or not value:
                    continue
                try:
                    number = float(value)
                except ValueError:
                    continue
                if math.isfinite(number):
                    row[name] = number
            rows.append(row)
    return rows


def plot_groups(keys):
    learning_rates = tuple(
        key for key in sorted(keys) if key.startswith(("lr/", "lr_"))
    )
    # Each panel has a title, y-axis label, and the CSV columns it plots.
    return (
        ("loss", "Cross-entropy loss", "tokens", (
            ("Loss", "Nats per token", ("train_loss", "train_loss_step", "train_loss_epoch", "val_loss")),
        )),
        ("validation", "Fixed held-out validation", "tokens", (
            ("Perplexity", "Perplexity", ("val_perplexity",)),
            ("Scored validation targets", "Tokens", ("val_tokens",)),
        )),
        ("learning_rates", "Applied learning rates", "updates", (
            ("Learning rates", "Learning rate", learning_rates),
        )),
        ("gradients", "Gradient clipping", "updates", (
            ("Global norm before clipping", "L2 norm", ("grad_norm_before_clip",)),
            ("Clipped updates", "Percent", ("grad_clipped", "clipping_frequency")),
        )),
        ("progress", "Training progress", "step", (
            ("Cumulative tokens", "Tokens", ("tokens_seen", "token_seen")),
            ("Completed paired updates", "Updates", ("logical_updates",)),
            ("Effective batch size", "Tokens per update", ("tokens_per_update",)),
        )),
        ("numerical_events", "Numerical events", "updates", (
            ("Events per update", "Flag", ("nonfinite_loss", "nonfinite_grad_norm", "update_skipped")),
            ("Cumulative skipped updates", "Updates", ("skipped_updates",)),
        )),
        ("throughput", "Throughput by measurement window", "updates", (
            ("Tokens processed per second", "Tokens per second", ("perf/tokens_per_second",)),
            ("Time per successful update", "Seconds per update", ("perf/seconds_per_update",)),
        )),
        ("gpu_memory", "Peak GPU memory by measurement window", "updates", (
            ("GPU memory", "GiB", ("perf/peak_allocated_gib", "perf/peak_reserved_gib")),
        )),
    )


def choose_axis(rows, columns, preferred_axis):
    observations = [row for row in rows if any(column in row for column in columns)]
    for axis in dict.fromkeys((preferred_axis, "updates", "step")):
        keys, label = AXES[axis]
        if all(any(key in row for key in keys) for row in observations):
            return keys, label
    return (), "CSV row"


def metric_label(name):
    return LABELS.get(name, name.replace("_", " ").replace("/", " / "))


def save_group(rows, keys, group, output_dir):
    filename, title, preferred_axis, panels = group
    panels = [
        (panel_title, units, [column for column in columns if column in keys])
        for panel_title, units, columns in panels
    ]
    panels = [panel for panel in panels if panel[2]]
    if not panels:
        return set()

    plotted = {column for _, _, columns in panels for column in columns}
    axis_keys, axis_label = choose_axis(rows, plotted, preferred_axis)
    fig, axis_grid = plt.subplots(
        len(panels), 1, figsize=(8.5, 1.0 + 2.45 * len(panels)),
        squeeze=False, sharex=True, layout="constrained",
    )
    fig.suptitle(title, x=0.01, ha="left", fontsize=16, fontweight="bold")

    for ax, (panel_title, units, columns) in zip(axis_grid[:, 0], panels):
        for index, column in enumerate(columns):
            points = []
            for row_number, row in enumerate(rows, start=1):
                if column not in row:
                    continue
                x = next((row[key] for key in axis_keys if key in row), row_number)
                y = row[column] * 100 if units == "Percent" else row[column]
                points.append((x, y))
            points.sort(key=lambda point: point[0])
            xs, ys = zip(*points)
            window_metric = column.startswith("perf/")
            ax.plot(
                xs, ys, label=metric_label(column),
                color=COLORS[index % len(COLORS)], linestyle=STYLES[index % len(STYLES)],
                linewidth=2.2 if index == 0 else 1.8,
                marker="o" if not window_metric and (column.startswith("val_") or len(xs) < 5) else None,
                markersize=4, drawstyle="steps-post" if window_metric else "default",
            )

        if len(panels) > 1:
            ax.set_title(panel_title, loc="left", fontsize=11, fontweight="bold")
        ax.set_ylabel(units)
        ax.grid(axis="y", color="#e0e7eb")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if units == "Percent":
            ax.set_ylim(-3, 104)
        elif units == "Flag":
            ax.set_ylim(-0.15, 1.23)
            ax.set_yticks([0, 1])
        if len(columns) > 1:
            ax.legend(loc="best", frameon=False)

    axis_grid[-1, 0].set_xlabel(axis_label)
    path = output_dir / f"{filename}.png"
    fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    print(path)
    return plotted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Path to Lightning's metrics.csv")
    parser.add_argument("--output-dir", type=Path, help="Defaults to plots/ beside the CSV")
    args = parser.parse_args()

    try:
        rows = read_metrics(args.csv)
    except (OSError, UnicodeError, csv.Error) as error:
        parser.error(f"cannot read {args.csv}: {error}")
    keys = {key for row in rows for key in row}
    if not keys - METADATA:
        parser.error(f"no finite numeric metrics in {args.csv}")

    output_dir = args.output_dir or args.csv.parent / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)
    plotted = set()
    for group in plot_groups(keys):
        plotted.update(save_group(rows, keys, group, output_dir))

    remaining = sorted(keys - METADATA - plotted)
    for index in range(0, len(remaining), 4):
        columns = remaining[index : index + 4]
        group = (
            f"other_metrics_{index // 4 + 1}", "Other recorded metrics", "updates",
            tuple((metric_label(column), "Value", (column,)) for column in columns),
        )
        save_group(rows, keys, group, output_dir)


if __name__ == "__main__":
    main()
