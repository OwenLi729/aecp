import os
from pathlib import Path


def plot_metrics(summary, output, alpha):
    os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mpl-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, metric, title in zip(
        axes.flat,
        ["miscoverage", "cumulative_miscoverage", "mean_set_size", "mean_queries"],
        ["Stage miscoverage", "Ever missed by stage", "Mean set size", "Mean questions asked"],
    ):
        for method in dict.fromkeys(r["method"] for r in summary):
            rows = [r for r in summary if r["method"] == method]
            ax.plot([r["stage"] for r in rows], [r[metric] for r in rows], marker=".", label=method)
        if "miscoverage" in metric:
            ax.axhline(alpha, ls=":", color="grey")
            ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_ylim(bottom=0)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5)
    fig.supxlabel("Question budget (0 = intake)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"stage_metrics.{ext}", dpi=160)
    plt.close(fig)


def plot_label_coverage(rows, output):
    """Compare current and uninterrupted coverage at the final budget."""
    import matplotlib.pyplot as plt
    import numpy as np

    final = max(r["stage"] for r in rows)
    by_key = {(r["label"], r["method"]): r for r in rows if r["stage"] == final}
    methods = list(dict.fromkeys(method for _, method in by_key))
    labels = sorted(
        {label for label, _ in by_key}, key=lambda label: (-by_key[label, methods[0]]["n"], label)
    )
    fig, axes = plt.subplots(1, 2, figsize=(13, 13), sharey=True)
    for ax, key, title in zip(
        axes, ["coverage", "cumulative_coverage"], ["Current coverage", "Uninterrupted coverage"]
    ):
        values = np.array(
            [[by_key[label, method][key] for method in methods] for label in labels], dtype=float
        )
        ax.set_facecolor("#dddddd")
        im = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        ax.set_xticks(range(len(methods)), methods, rotation=25, ha="right")
        ax.set_title(title)
    axes[0].set_yticks(
        range(len(labels)),
        [f"{label}  ({by_key[label, methods[0]]['n']})" for label in labels],
        fontsize=9,
    )
    fig.suptitle(f"Coverage by primary diagnosis at stage {final} · Test counts in parentheses")
    fig.tight_layout(rect=(0, 0, 0.95, 0.99))
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.025)
    fig.savefig(output / "label_coverage.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    import csv
    import json

    parser = argparse.ArgumentParser(description="DDXPlus comparison plots.")
    parser.add_argument("--results", type=Path, default=Path("results/ddxplus"))
    folder = parser.parse_args().results

    def read_rows(name):
        with (folder / name).open(newline="") as stream:
            return [
                {
                    k: (
                        v
                        if k in ("method", "label")
                        else int(v)
                        if k in ("stage", "n")
                        else float(v)
                        if v
                        else None
                    )
                    for k, v in row.items()
                }
                for row in csv.DictReader(stream)
            ]

    plot_metrics(
        read_rows("summary.csv"), folder, json.loads((folder / "run.json").read_text())["alpha"]
    )
    plot_label_coverage(read_rows("label_coverage.csv"), folder)
