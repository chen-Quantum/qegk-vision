"""CPU checks for the D4 controls, including a circuit-level fidelity check."""

import unittest

import numpy as np

from src.controlled import (
    METHODS, SEEDS, SIZES, TASKS, TOL, by_source, encode, kernel, run_fold, sample, summarize,
)
from src.features import AngleTransform
from src.groups import d4_orbit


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
