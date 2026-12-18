"""Run the CPU-only four-condition study and write its data and figure."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.figure import Figure
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.controlled import METHODS, SEEDS, TASKS, by_source, run_fold, summarize
from scripts.check_controlled import check_results

TABLES = ("splits", "folds", "predictions", "summary", "contrasts")


def plot(rows, path):
    fig = Figure(figsize=(11, 4.25), facecolor="white")
    ink, muted = "#172b40", "#526678"
    fig.text(.035, .89, "Does the label survive a rotation?", color=ink, size=19, weight="bold")
    fig.text(.035, .813, "Test accuracy on synthetic images   /   8 splits, 40 test sources per split",
             color=muted, size=11)
    for i, (task, title) in enumerate(zip(TASKS, ("Shape  /  L vs T", "Orientation  /  horizontal vs vertical"))):
        ax = fig.add_axes([.17 + .43 * i, .235, .326, .465])
        ax.set_title(title, loc="left", pad=9, fontsize=11, weight="bold", color=ink)
        ax.set(xlim=(0, 100), ylim=(-.6, 3.6))
        ax.set_xticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks([3, 2, 1, 0], ["RBF", "RBF + D4", "Fidelity", "Fidelity + D4"] if i == 0 else [])
        ax.tick_params(length=0, pad=8, colors=muted, axis="x", labelsize=9)
        ax.tick_params(length=0, pad=13, colors=ink, axis="y", labelsize=11)
        ax.spines[:].set_visible(False)
        ax.grid(axis="x", color="#e0e7ed", linewidth=.9)
        ax.axvline(50, color=muted, ls="--", lw=1)
        ax.axhline(1.5, color="#e0e7ed", lw=.8)
        data = {row["method"]: row for row in rows if row["task"] == task}
        for y, method in zip((3, 2, 1, 0), METHODS):
            item = data[method]
            x = item["estimate"] * 100
            color = "#006e67" if method.endswith("_d4") else "#3b57aa"
            if item["lo95"] != item["hi95"]:
                ax.plot([100 * item["lo95"], 100 * item["hi95"]], [y, y],
                        c=color, lw=2, marker="|", markersize=10, markeredgewidth=1.3,
                        clip_on=False)
            ax.plot(x, y, "o", markeredgecolor="white", markeredgewidth=.8,
                    color=color, ms=6, clip_on=False)
            ax.text(104, y, f"{x:.1f}%", color=color, va="center", weight="bold", size=10)
    fig.text(.035, .055, "Lines show 95% source bootstrap intervals conditional on the fitted models. "
             "The dashed line marks chance.", color=muted, size=10)
    with mpl.rc_context({"svg.hashsalt": "qegk-controls"}):
        fig.savefig(path, metadata={"Date": None, "Title": "D4 pooling on shape and orientation"})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "run",
                        help="Directory for this run (default: run/ in the repository)")
    parser.add_argument("--check", action="store_true",
                        help="Compare all six outputs to the published study")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    published = (ROOT / "outputs" / "controlled").resolve()
    if out.exists() and not out.is_dir():
        parser.error(f"{out} is not a directory. Choose another --out directory.")
    if out == published or (out.exists() and published.exists() and out.samefile(published)):
        parser.error("outputs/controlled holds the published results. Choose another --out directory.")

    # Check all destinations before opening the first CSV, including links across filenames.
    for name in [f"{table}.csv" for table in TABLES] + ["figure.svg"]:
        target = out / name
        if target.is_symlink() or (target.exists() and (
            not target.is_file() or target.stat().st_nlink > 1
        )):
            parser.error(f"Cannot safely replace {target}. Choose another --out directory.")
    args.out = out
    return args


def main(argv=None):
    args = parse_args(argv)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    tables = {name: [] for name in TABLES}
    margins = {}
    for task in TASKS:
        folds = []
        for seed in SEEDS:
            scores = {} if args.check and task == "orientation" else None
            data, predictions, rows = run_fold(task, seed, margins=scores)
            tables["folds"].extend(rows)
            for i in np.unique(data.source, return_index=True)[1]:
                tables["splits"].append(dict(task=task, seed=seed, source=data.source[i],
                                             split=data.split[i]))
            for j, i in enumerate(np.flatnonzero(data.split == "test")):
                if scores is not None:
                    for method in ("rbf_d4", "fidelity_d4"):
                        key = (str(seed), str(data.source[i]), str(data.labels[i]), method)
                        margins[key] = scores[method][j]
                tables["predictions"].append(dict(task=task, seed=seed, source=data.source[i],
                                                  label=data.labels[i],
                                                  **{m: predictions[m][j] for m in METHODS}))
            folds.append(by_source(data, predictions))
        metrics, differences = summarize(task, folds)
        tables["summary"].extend(metrics)
        tables["contrasts"].extend(differences)
        for row in metrics:
            print(f"{task:12} {row['method']:12} {row['estimate']:.2%}")
    for name, records in tables.items():
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    plot(tables["summary"], out / "figure.svg")
    if args.check:
        check_results(out, ROOT / "outputs" / "controlled", margins)


if __name__ == "__main__":
    main()
