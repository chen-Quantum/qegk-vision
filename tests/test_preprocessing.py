"""Regression tests on the original 8/4 synthetic split, no downloads."""
from unittest.mock import patch

import numpy as np
import pytest

from src import experiments
from src.features import AngleTransform, images_to_angles
from src.groups import make_group
from src.kernels import group_kernel_matrix, quantum_kernel
from src.quantum_states import states


def example():
    images = np.random.default_rng(42).random((12, 8, 8))
    return images[:8], images[8:]


def test_batch_regression_and_saved_parameters(tmp_path):
    train, test = example()
    encoder = AngleTransform.fit(train, 4, 0)
    filename = tmp_path / "parameters.npz"
    encoder.save(filename)
    restored = AngleTransform.load(filename)
    reference = encoder.transform(test)
    assert np.ptp(reference, axis=0).max() > 0.1  # exclude trivial constant output
    separate = np.vstack([restored.transform(x[None]) for x in test])
    np.testing.assert_allclose(separate, reference, atol=1e-6, rtol=0)
    order = [2, 3, 1, 0]
    extended = np.concatenate([test[order], 100 * train])
    np.testing.assert_allclose(restored.transform(extended)[:4], reference[order],
                               atol=1e-6, rtol=0)
    # Negative control: fitting a new scaler for each singleton loses all signal.
    legacy = np.vstack([images_to_angles(x[None], 4, 0)[1] for x in test])
    np.testing.assert_array_equal(legacy, np.zeros_like(reference))
    assert np.max(abs(images_to_angles(test, 4, 0)[1] - legacy)) > 3.14


def test_outliers_and_degenerate_directions():
    fit = AngleTransform.fit_raw(np.array([[0.0], [1.0]]), 1)
    angles = fit.transform_raw(np.array([[-1.0], [2.0]]))[1]
    np.testing.assert_allclose(np.sort(angles.ravel()), [0, np.pi])
    constant = AngleTransform.fit(np.ones((3, 8, 8)), 4)
    np.testing.assert_array_equal(constant.transform(example()[1]), np.zeros((4, 4)))
    with pytest.raises(ValueError):
        AngleTransform.fit_raw(np.zeros((2, 2)), 3)
    with pytest.raises(ValueError):
        fit.transform_raw(np.array([[np.inf]]))


@pytest.mark.parametrize("group_name", ["Identity", "C4", "D4"])
def test_kernel_rows_and_group_invariance(group_name):
    train, test = example()
    encoder = AngleTransform.fit(train, 4, 0)
    group = make_group(group_name)

    def encode(images):
        return experiments._orbit_states(images, group, encoder)

    reference = encode(train)
    gram = group_kernel_matrix(reference)
    assert np.linalg.eigvalsh(gram).min() >= -1e-10
    batch = group_kernel_matrix(encode(test), reference)
    np.testing.assert_allclose(group_kernel_matrix(encode(test[2:3]), reference)[0],
                               batch[2], atol=1e-10, rtol=0)
    for view in group.orbit(test[2]):
        row = group_kernel_matrix(encode(view[None]), reference)[0]
        np.testing.assert_allclose(row, batch[2], atol=1e-10, rtol=0)


@pytest.mark.parametrize("family", ["classification", "anomaly"])
def test_runner_uses_training_fit_only(family):
    train, test = example()
    with patch.object(AngleTransform, "fit", wraps=AngleTransform.fit) as fit:
        if family == "classification":
            experiments._run_classification_methods(
                train, np.arange(8) % 2, test, np.arange(4) % 2,
                4, ["entangled_cx"], "D4", [], 0)
        else:
            experiments._run_anomaly_methods(
                train, test, np.arange(4) % 2, 4, ["entangled_cx"], [], 0)
    assert fit.call_count == 1
    np.testing.assert_array_equal(fit.call_args.args[0], train)


@pytest.mark.parametrize("indices", [[2], [0, 1, 2, 3], [2, 3, 1, 0], [0, 4, 1, 2, 3]],
                         ids=["single", "batch", "reordered", "outlier-inserted"])
def test_kernel_rows_delivered_to_models(indices):
    from src.controlled import encode, kernel

    train, test = example()
    pool = np.concatenate([test, 100 * train[:1]])
    images = pool[indices]
    labels = np.asarray(indices) % 2
    # Compute the analytic reference once on the full pool, then select rows.
    encoder = AngleTransform.fit(train, 4, 0)
    a, b = encode(encoder, train), encode(encoder, pool)

    def check(train_gram, test_rows, method):
        np.testing.assert_allclose(train_gram, kernel(a, a, method), atol=1e-10, rtol=0)
        np.testing.assert_allclose(test_rows, kernel(b, a, method)[indices], atol=1e-10, rtol=0)

    # Intercept the matrices before scoring. A singleton has no meaningful AUC.
    with patch.object(experiments, "svm_with_kernel") as classify:
        experiments._run_classification_methods(
            train, np.arange(len(train)) % 2, images, labels,
            4, ["entangled_cx"], "D4", [], 0)
    plain, pooled = classify.call_args_list
    check(plain.args[0], plain.args[2], "fidelity")
    check(pooled.args[0], pooled.args[2], "fidelity_d4")

    with patch.object(experiments, "kernel_anomaly") as detect:
        experiments._run_anomaly_methods(train, images, labels, 4, ["entangled_cx"], [], 0)
    detect.assert_called_once()
    check(detect.call_args.args[0], detect.call_args.args[1], "fidelity")


def test_analytic_fidelity_matches_qiskit_at_all_fixed_depths():
    train, test = example()
    encoder = AngleTransform.fit(train, 4, 0)
    a, b = encoder.transform(test), encoder.transform(train)
    exact = np.prod(np.cos((a[:, None] - b[None]) / 2) ** 2, axis=-1)
    for depth in (0, 1, 2):
        gram = quantum_kernel(states(a, entanglement_depth=depth),
                              states(b, entanglement_depth=depth))
        np.testing.assert_allclose(gram, exact, atol=1e-12, rtol=0)


def test_both_control_kernels_against_qiskit():
    from src.controlled import encode, kernel

    train, test = example()
    encoder = AngleTransform.fit(train, 4, 0)
    a, b = encode(encoder, test), encode(encoder, train)
    qa, qb = (experiments._orbit_states(x, make_group("D4"), encoder)
              for x in (test, train))
    np.testing.assert_allclose(kernel(a, b, "fidelity_d4"), group_kernel_matrix(qa, qb),
                               atol=1e-12, rtol=0)
    exact = quantum_kernel([row[0] for row in qa], [row[0] for row in qb])
    np.testing.assert_allclose(kernel(a, b, "fidelity"), exact, atol=1e-12, rtol=0)
