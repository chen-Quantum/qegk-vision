import numpy as np

from scripts.run_symmetry_audit import (
    average_orbits, draw_split, fit_angles, numerical_controls, ry_fidelity,
)
from src.groups import d4_orbit


def test_common_post_unitary_cancels_but_rzz_can_change_fidelity():
    result = numerical_controls()
    assert max(result["cx_max_error_by_depth"].values()) < 1e-12
    assert result["vectorized_ring_max_error_vs_qiskit"] < 1e-12
    assert result["ring_vs_local_max_kernel_change"] > 1e-3


def test_holdout_transform_is_independent_of_other_test_examples():
    train, test = draw_split(11)
    transform = fit_angles(train.X, 6, 11)
    assert np.allclose(transform(test.X[:1]), transform(test.X[:8])[:1], atol=1e-12)


def test_double_orbit_kernel_is_invariant_in_each_argument_and_psd():
    train, test = draw_split(10)
    transform = fit_angles(train.X, 6, 10)
    a, b = test.X[0], test.X[1]
    orbit = lambda x: transform(np.stack(d4_orbit(x)))
    oa, ob = orbit(a), orbit(b)
    expected = ry_fidelity(oa, ob).mean()
    for image in d4_orbit(a):
        assert np.isclose(ry_fidelity(orbit(image), ob).mean(), expected, atol=1e-12)
    for image in d4_orbit(b):
        assert np.isclose(ry_fidelity(oa, orbit(image)).mean(), expected, atol=1e-12)
    orbits = np.concatenate([orbit(x) for x in test.X[:12]])
    gram = average_orbits(ry_fidelity(orbits, orbits), 12, 12)
    assert np.array_equal(gram.shape, (12, 12))
    assert np.linalg.eigvalsh(gram).min() > -1e-12
