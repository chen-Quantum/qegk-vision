"""Matched, inductive synthetic benchmark; run as python -m scripts.run_symmetry_audit."""
import argparse
import json
from pathlib import Path

import numpy as np
import qiskit
import sklearn
from qiskit.quantum_info import Statevector
from sklearn.metrics.pairwise import euclidean_distances, rbf_kernel
from sklearn.svm import SVC

from src.datasets import d4_shapes
from src.feature_maps import build_circuit
from src.features import stack_features
from src.groups import d4_orbit

SEEDS = tuple(range(12))
WIDTH = 6
TRAIN, TEST, NOISE = 24, 96, 0.22


def fit_angles(train, width, seed):
    """Fit only to training originals; each transform is batch independent."""
    raw = stack_features(train).astype(float)
    mu, std = raw.mean(0), raw.std(0)
    std = np.where(std < 1e-12, 1.0, std)
    projection = np.linalg.qr(np.random.default_rng(seed).normal(
        size=(raw.shape[1], width)), mode="reduced")[0]
    reference = ((raw - mu) / std) @ projection
    origin = reference.min(0)
    span = np.where(np.ptp(reference, axis=0) < 1e-12, 1.0, np.ptp(reference, axis=0))
    def transform(images):
        x = ((stack_features(images).astype(float) - mu) / std) @ projection
        return np.pi * np.clip((x - origin) / span, 0, 1)
    return transform


def ry_fidelity(a, b):
    return np.prod(np.cos((a[:, None, :] - b[None, :, :]) / 2) ** 2, axis=-1)


def phase_states(theta, interacting):
    """Vectorized little-endian statevectors; RY, local RZ, optionally ring RZZ."""
    theta = np.asarray(theta, dtype=float)
    q = theta.shape[1]
    bits = (np.arange(2**q)[:, None] >> np.arange(q)) & 1
    z = 1 - 2 * bits
    amplitude = np.prod(np.where(bits[None, :, :],
        np.sin(theta[:, None, :] / 2), np.cos(theta[:, None, :] / 2)), axis=2)
    phase = (theta**2 / np.pi) @ z.T
    if interacting:
        edges = [(i, i + 1) for i in range(q - 1)]
        if q >= 3:
            edges.append((q - 1, 0))
        for i, j in edges:
            phase += np.outer(theta[:, i] * theta[:, j] / np.pi, z[:, i] * z[:, j])
    return amplitude * np.exp(-0.5j * phase)


def fidelity(a, b):
    return np.abs(a.conj() @ b.T) ** 2


def average_orbits(k, n, m, g=8):
    return k.reshape(n, g, m, g).mean(axis=(1, 3))


def numerical_controls():
    rng = np.random.default_rng(182)
    angles = rng.uniform(0, np.pi, (48, WIDTH))
    expected = ry_fidelity(angles, angles)
    errors = {}
    for depth in (0, 1, 2):
        states = np.stack([Statevector.from_instruction(build_circuit(
            x, "entangled_cx", entanglement_depth=depth)).data for x in angles])
        errors[str(depth)] = float(np.max(np.abs(fidelity(states, states) - expected)))
    ring = phase_states(angles, True)
    reference = np.stack([Statevector.from_instruction(build_circuit(
        x, "rzz_ring")).data for x in angles])
    ring_error = float(np.max(np.abs(ring - reference)))
    local_gap = float(np.max(np.abs(fidelity(ring, ring)
                                   - fidelity(phase_states(angles, False), phase_states(angles, False)))))
    assert max(errors.values()) < 1e-12 and ring_error < 1e-12 and local_gap > 1e-3
    return {"angle_vectors": len(angles), "cx_max_error_by_depth": errors,
            "vectorized_ring_max_error_vs_qiskit": ring_error,
            "ring_vs_local_max_kernel_change": local_gap}


def draw_split(seed):
    train = d4_shapes(n=TRAIN, seed=10_000 + seed, noise=NOISE, add_random_d4=False)
    test = d4_shapes(n=TEST, seed=20_000 + seed, noise=NOISE, add_random_d4=True)
    return train, test


def measure(seed):
    train, test = draw_split(seed)
    transform = fit_angles(train.X, WIDTH, seed)
    train_x = transform(np.concatenate([d4_orbit(x) for x in train.X]))
    test_x = transform(np.concatenate([d4_orbit(x) for x in test.X]))
    distances = euclidean_distances(train_x[::8], squared=True)
    nonzero = distances[np.triu_indices_from(distances, k=1)]
    nonzero = nonzero[nonzero > 1e-10]
    gamma = 1 / max(float(np.median(nonzero)), 1e-10) if len(nonzero) else 1.
    kernels = {}
    for name, kernel in (("separable", ry_fidelity), ("rbf", lambda a,b: rbf_kernel(a,b,gamma=gamma))):
        kernels[name] = kernel(train_x, train_x), kernel(test_x, train_x)
    for name, use_zz in (("local_phase", False), ("rzz_ring", True)):
        a, b = phase_states(train_x, use_zz), phase_states(test_x, use_zz)
        kernels[name] = fidelity(a, a), fidelity(b, a)
    row = {"seed": seed}
    for name, (train_k, test_k) in kernels.items():
        for mode in ("plain", "d4"):
            if mode == "plain":
                tr, te = train_k[::8, ::8], test_k[::8, ::8]
            else:
                tr = average_orbits(train_k, TRAIN, TRAIN)
                te = average_orbits(test_k, TEST, TRAIN)
            model = SVC(kernel="precomputed", C=1, class_weight="balanced").fit(tr, train.y)
            row[name + "_" + mode] = float(model.score(te, test.y))
    return row


def summarize(rows):
    names = [k for k in rows[0] if k != "seed"]
    return {k: {"mean_accuracy": float(np.mean([r[k] for r in rows])),
                "seed_sd": float(np.std([r[k] for r in rows], ddof=1))} for k in names}


def paired(rows, a, b):
    d = np.array([r[a] - r[b] for r in rows])
    boot = np.random.default_rng(83).choice(d, (20000, len(d)), replace=True).mean(1)
    return {"mean_delta": float(d.mean()), "seed_bootstrap_95": np.quantile(boot,[.025,.975]).tolist(),
            "wins": int(np.sum(d > 1e-12)), "ties": int(np.sum(np.abs(d) <= 1e-12))}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("outputs/symmetry_audit.json"))
    args = p.parse_args()
    check = numerical_controls()
    rows = [measure(s) for s in SEEDS]
    result = {"protocol": {"seeds": list(SEEDS), "width": WIDTH, "train": TRAIN, "test": TEST,
                           "noise_sd": NOISE, "train_orientation": "canonical",
                           "test_orientation": "uniform D4", "svc_C": 1,
                           "numpy": np.__version__, "qiskit": qiskit.__version__,
                           "sklearn": sklearn.__version__},
              "checks": check, "summary": summarize(rows), "paired": {
                  "d4_vs_plain_separable": paired(rows,"separable_d4","separable_plain"),
                  "rzz_vs_local_d4": paired(rows,"rzz_ring_d4","local_phase_d4"),
                  "rzz_vs_rbf_d4": paired(rows,"rzz_ring_d4","rbf_d4")}, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:result[k] for k in ("checks","summary","paired")}, indent=2))


if __name__ == "__main__":
    main()
