"""Check a fresh run without rounding or changing its raw outputs."""

import csv
from math import isfinite

from src.controlled import TOL

ROUND_OFF = 1e-12
POOLED = ("rbf_d4", "fidelity_d4")


def rows(out, reference, name):
    with (out / name).open(newline="") as actual, (reference / name).open(newline="") as expected:
        left, right = csv.DictReader(actual), csv.DictReader(expected)
        if left.fieldnames != right.fieldnames:
            raise ValueError(f"{name}: different columns")
        for line, (got, ref) in enumerate(zip(left, right, strict=True), start=2):
            yield line, got, ref


def check_results(out, reference, margins):
    for name in ("summary.csv", "contrasts.csv", "splits.csv", "figure.svg"):
        if (out / name).read_bytes() != (reference / name).read_bytes():
            raise ValueError(f"{name} differs from the published result")

    largest = 0.0
    for line, got, ref in rows(out, reference, "folds.csv"):
        # The eigensolver's last digits vary across BLAS implementations.
        a, b = float(got.pop("min_eigenvalue")), float(ref.pop("min_eigenvalue"))
        if (got != ref or not all(isfinite(x) and x >= -TOL for x in (a, b))
                or abs(a - b) > ROUND_OFF):
            raise ValueError(f"folds.csv:{line} differs from the published result")
        largest = max(largest, abs(a - b))

    # A tie can change which view is correct, never the score of a source.
    flips = {}
    for line, got, ref in rows(out, reference, "predictions.csv"):
        if ref["task"] == "orientation":
            for method in POOLED:
                pred, expected = got.pop(method), ref.pop(method)
                if pred == expected:
                    continue
                seed, source, label = ref["seed"], ref["source"], ref["label"]
                margin = margins[seed, source, label, method]
                if {pred, expected} != {"0", "1"} or not isfinite(margin) or abs(margin) > ROUND_OFF:
                    raise ValueError(f"predictions.csv:{line} changed outside a tie for {method}")
                if pred != str(int(margin >= 0)):
                    raise ValueError(f"predictions.csv:{line} disagrees with the SVM for {method}")
                flips.setdefault((seed, source, method), []).append((label, pred))
        if got != ref:
            raise ValueError(f"predictions.csv:{line} differs from the published result")
    for key, pair in flips.items():
        if len(pair) != 2 or {v[0] for v in pair} != {"0", "1"} or pair[0][1] != pair[1][1]:
            raise ValueError(f"Unmatched orientation predictions for {key}")
    print(f"Six outputs verified. Max eigenvalue difference: {largest:.3g}. "
          f"Tied orientation pair flips across methods: {len(flips)}.")
