"""CPU checks for the D4 controls, including a circuit-level fidelity check."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from scripts import run_controlled
from scripts.check_controlled import check_results
from src.controlled import (
    METHODS, SEEDS, SIZES, TASKS, TOL, by_source, encode, kernel, run_fold, sample, summarize,
)
from src.features import AngleTransform
from src.groups import d4_orbit


class TestOutputDirectory(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(run_controlled, "ROOT", self.root))
        self.published = self.root / "outputs" / "controlled"
        self.published.mkdir(parents=True)
        self.reference = self.published / "summary.csv"
        self.reference.write_text("original")

    def assert_refused(self, path):
        with patch.object(run_controlled, "run_fold") as fold:
            with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit) as exc:
                run_controlled.main(["--out", str(path)])
            fold.assert_not_called()
        self.assertEqual(exc.exception.code, 2)
        self.assertIn("Choose another --out", err.getvalue())
        self.assertEqual(self.reference.read_text(), "original")

    def test_default_and_custom_runs(self):
        self.assertEqual(run_controlled.parse_args([]).out, self.root / "run")
        other = self.root / "other"
        other.mkdir()
        (other / "summary.csv").write_text("previous run")
        self.assertEqual(run_controlled.parse_args(["--out", str(other)]).out, other)

    def test_reject_published_directory_and_alias(self):
        self.assert_refused(self.published)
        alias = self.root / "alias"
        alias.symlink_to(self.published, target_is_directory=True)
        self.assert_refused(alias)

    def test_reject_linked_figure_before_writing_tables(self):
        for kind in ("symlink", "hardlink"):
            with self.subTest(kind=kind):
                out = self.root / kind
                out.mkdir()
                figure = out / "figure.svg"
                if kind == "symlink":
                    figure.symlink_to(self.reference)
                else:
                    figure.hardlink_to(self.reference)
                self.assert_refused(out)
                self.assertFalse((out / "splits.csv").exists())


class TestReproduction(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.ref, self.out = root / "reference", root / "run"
        self.margins = {("0", "8", label, "rbf_d4"): 1e-15 for label in ("0", "1")}
        for folder in (self.ref, self.out):
            folder.mkdir()
            for name in ("summary.csv", "contrasts.csv", "splits.csv", "figure.svg"):
                (folder / name).write_text("unchanged")
            (folder / "folds.csv").write_text("min_eigenvalue,selected_C\n-6e-15,0.1\n")
            (folder / "predictions.csv").write_text(
                "task,seed,source,label,rbf,rbf_d4,fidelity,fidelity_d4\n"
                "orientation,0,8,0,0,0,1,1\norientation,0,8,1,1,0,0,1\n")

    def test_roundoff_and_complete_tied_pair(self):
        (self.out / "folds.csv").write_text("min_eigenvalue,selected_C\n-4e-15,0.1\n")
        path = self.out / "predictions.csv"
        path.write_text(path.read_text().replace("0,0,1,1\n", "0,1,1,1\n")
                        .replace("1,0,0,1\n", "1,1,0,1\n"))
        with redirect_stdout(StringIO()) as report:
            check_results(self.out, self.ref, self.margins)
        self.assertIn("pair flips across methods: 1", report.getvalue())
        self.margins["0", "8", "0", "rbf_d4"] = -1e-15
        with self.assertRaisesRegex(ValueError, "disagrees with the SVM"):
            check_results(self.out, self.ref, self.margins)
        for margin in (1e-6, float("nan")):
            self.margins["0", "8", "0", "rbf_d4"] = margin
            with self.assertRaisesRegex(ValueError, "outside a tie"):
                check_results(self.out, self.ref, self.margins)

    def test_reject_changed_selection_eigenvalue_or_prediction(self):
        for name, old, new in (("folds.csv", "0.1", "1.0"),
                               ("folds.csv", "-6e-15", "1e-10"),
                               ("folds.csv", "-6e-15", "nan"),
                               ("predictions.csv", "0,0,1,1\n", "0,1,1,1\n"),
                               ("predictions.csv", "0,0,1,1\n", "1,0,1,1\n"),
                               ("predictions.csv", "orientation", "shape"),
                               ("summary.csv", "unchanged", "changed")):
            with self.subTest(name=name, new=new):
                path = self.out / name
                original = (self.ref / name).read_text()
                path.write_text(original.replace(old, new, 1))
                with self.assertRaises(ValueError):
                    check_results(self.out, self.ref, self.margins)
                path.write_text(original)


class TestControls(unittest.TestCase):
    def test_disjoint_splits_and_view_pairs(self):
        for task in TASKS:
            for seed in SEEDS:
                data = sample(task, seed)
                seen = set()
                for name, size in SIZES.items():
                    mask = data.split == name
                    ids, counts = np.unique(data.source[mask], return_counts=True)
                    self.assertEqual(len(ids), size)
                    self.assertFalse(seen.intersection(ids))
                    seen.update(ids)
                    self.assertTrue(np.all(counts == (1 if task == "shape" else 2)))
                    self.assertEqual(data.labels[mask].mean(), .5)
                self.assertEqual(len(seen), sum(SIZES.values()))
                if task == "orientation":
                    np.testing.assert_array_equal(data.images[1::2],
                                                  np.rot90(data.images[::2], axes=(1, 2)))
                    np.testing.assert_array_equal(data.labels[1::2], 1 - data.labels[::2])

    def test_fidelity_matches_explicit_cx_chain(self):
        def simulate(theta):
            state = np.array([1.0])
            for t in theta:
                state = np.kron([np.cos(t / 2), np.sin(t / 2)], state)
            indices = np.arange(len(state))
            for q in range(len(theta) - 1):
                indices ^= ((indices >> q) & 1) << (q + 1)
            final = np.empty_like(state)
            final[indices] = state
            return final

        angles = np.random.default_rng(1).uniform(0, np.pi, size=(5, 8, 4))
        states = np.stack([[simulate(a) for a in row] for row in angles])
        overlap = np.einsum("igu,jhu->ijgh", states, states) ** 2
        np.testing.assert_allclose(kernel(angles, angles, "fidelity"), overlap[:, :, 0, 0],
                                   atol=1e-12, rtol=0)
        np.testing.assert_allclose(kernel(angles, angles, "fidelity_d4"), overlap.mean((2, 3)),
                                   atol=1e-12, rtol=0)

    def test_d4_invariance_both_arguments_and_psd(self):
        x = sample("shape", 1).images[:10]
        transform = AngleTransform.fit(x[:6], 4, seed=8)
        z = encode(transform, x)
        views = encode(transform, d4_orbit(x[7]))
        for method in METHODS:
            gram = kernel(z, z, method)
            self.assertGreaterEqual(np.linalg.eigvalsh(gram).min(), -TOL)
            np.testing.assert_allclose(gram, gram.T, atol=TOL, rtol=0)
            if method.endswith("_d4"):
                expected = np.repeat(gram[[7]], 8, axis=0)
                np.testing.assert_allclose(kernel(views, z, method), expected, atol=TOL, rtol=0)
                np.testing.assert_allclose(kernel(z, views, method), expected.T, atol=TOL, rtol=0)

    def test_source_bootstrap_keeps_pairs_and_method_correlations(self):
        data, pred, rows = run_fold("orientation", 0)
        self.assertEqual(len(rows), 4)
        scores, strata = by_source(data, pred)
        np.testing.assert_array_equal(scores[:, [1, 3]], 0.5)
        # Identical columns must have a degenerate zero interval when paired.
        scores[:, 2] = scores[:, 0]
        metrics, diffs = summarize("orientation", [(scores, strata)], draws=100)
        for name in ("estimate", "lo95", "hi95"):
            self.assertEqual(metrics[1][name], .5)
            self.assertEqual(diffs[2][name], 0.)


if __name__ == "__main__":
    unittest.main()
