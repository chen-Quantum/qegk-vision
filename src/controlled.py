"""A paired D4 control experiment. See docs/controlled.md for the protocol."""

from dataclasses import dataclass

import numpy as np
from sklearn.svm import SVC

from .features import AngleTransform
from .groups import d4_orbit

TASKS = ("shape", "orientation")
SEEDS = range(8)
SIZES = {"train": 32, "validation": 16, "test": 40}
METHODS = ("rbf", "rbf_d4", "fidelity", "fidelity_d4")
C_GRID = (0.1, 1.0, 10.0)
TOL = 1e-9


@dataclass
class Sample:
    images: np.ndarray
    labels: np.ndarray
    source: np.ndarray
    split: np.ndarray
    projection_seed: int


def sample(task, seed):
    """Partition source IDs before making any views. IDs are local to a fold."""
    streams = np.random.SeedSequence([seed, TASKS.index(task)]).spawn(3)
    rng, partition, project = map(np.random.default_rng, streams)
    n = sum(SIZES.values())
    ids = np.arange(n)
    if task == "shape":
        # Parity of ID encodes the class. Interleave shuffled classes to stratify.
        order = np.column_stack([partition.permutation(ids[i::2]) for i in (0, 1)]).ravel()
    else:
        order = partition.permutation(ids)
    split = np.empty(n, dtype="U10")
    split[order] = np.repeat(list(SIZES), list(SIZES.values()))

    templates = np.zeros((3, 8, 8))
    templates[0, 1:7, 1] = templates[0, 6, 1:7] = 1  # L
    templates[1, 1, 1:7] = templates[1, 1:7, 4] = 1  # T
    templates[2, 3:5, 1:7] = 1                       # horizontal
    noise = rng.normal(0, 0.12, size=(n, 8, 8))
    if task == "shape":
        y = ids % 2
        noisy = np.clip(templates[y] + noise, 0, 1)
        images = np.stack([d4_orbit(x)[rng.integers(8)] for x in noisy])
    else:
        bars = np.clip(templates[2] + noise, 0, 1)
        rotated = np.rot90(bars, axes=(1, 2))
        images = np.stack([bars, rotated], axis=1).reshape(-1, 8, 8)
        y = np.tile([0, 1], n)
        ids, split = np.repeat(ids, 2), np.repeat(split, 2)
    return Sample(images, y, ids, split, int(project.integers(2**32)))


def encode(transform, images):
    """Keep the original view first for the unpooled condition."""
    views = np.stack([v for x in images for v in d4_orbit(x)])
    return transform.transform(views).reshape(len(images), 8, -1)


def kernel(a, b, method):
    """Input shape (observations, D4 views, angles). Output (len(a), len(b))."""
    if method not in METHODS:
        raise ValueError(method)
    if method.endswith("_d4"):
        # A permutation of the same orbit must give the same summation order.
        a, b = [np.stack([row[np.lexsort(row.T)] for row in arr]) for arr in (a, b)]
    else:
        a, b = a[:, :1], b[:, :1]
    diff = a[:, None, :, None, :] - b[None, :, None, :, :]
    if method.startswith("rbf"):
        values = np.exp(-0.25 * (diff ** 2).sum(axis=-1))
    else:
        # The common CX chain cancels between the bra and the ket.
        values = np.prod(np.cos(0.5 * diff) ** 2, axis=-1)
    return values.mean(axis=(2, 3))


def run_fold(task, seed, *, margins=None):
    """Optionally record the selected models' test margins for reproduction checks."""
    data = sample(task, seed)
    tr, val, te = (data.split == part for part in SIZES)
    transform = AngleTransform.fit(data.images[tr], n_qubits=4, seed=data.projection_seed)
    z = encode(transform, data.images)
    predictions, rows = {}, []
    for method in METHODS:
        k = kernel(z, z[tr], method)
        smallest = np.linalg.eigvalsh(k[tr])[0]
        if not (smallest >= -TOL and np.allclose(k[tr], k[tr].T, atol=TOL, rtol=0)):
            raise ArithmeticError(f"Invalid training Gram matrix: {method}, {task}, {seed}")
        models = [SVC(C=c, kernel="precomputed").fit(k[tr], data.labels[tr]) for c in C_GRID]
        scores = [model.score(k[val], data.labels[val]) for model in models]
        index = int(np.argmax(scores))  # first maximum, ascending C
        pred = predictions[method] = models[index].predict(k[te])
        if margins is not None:
            margins[method] = models[index].decision_function(k[te])
        rows.append(dict(task=task, seed=seed, projection_seed=data.projection_seed,
                         method=method, min_eigenvalue=f"{smallest:.8g}",
                         **{f"val_C{c:g}": s for c, s in zip(C_GRID, scores)},
                         selected_C=C_GRID[index], test_accuracy=np.mean(pred == data.labels[te])))
    return data, predictions, rows


def by_source(data, predictions):
    """One row per test source, one column per method, plus resampling strata."""
    te = data.split == "test"
    labels = data.labels[te]
    outcomes = np.column_stack([predictions[m] == labels for m in METHODS])
    groups = data.source[te]
    ids = np.unique(groups)
    scores = np.stack([outcomes[groups == i].mean(axis=0) for i in ids])
    if len(ids) == len(groups):
        return scores, np.array([labels[groups == i][0] for i in ids])
    # Every orientation source is a pair with one example of each class.
    if not np.all(scores[:, [1, 3]] == 0.5):
        raise ArithmeticError("D4 views in a matched pair received different predictions")
    return scores, np.zeros(len(ids), dtype=int)


def summarize(task, folds, draws=5000):
    """Paired source bootstrap conditional on all fits, stratified within folds."""
    rng = np.random.default_rng(20261215 + TASKS.index(task))
    boot = np.zeros((draws, len(METHODS)))
    for scores, strata in folds:
        for value in np.unique(strata):
            block = scores[strata == value]
            idx = rng.integers(len(block), size=(draws, len(block)))
            boot += block[idx].sum(axis=1) / len(scores)
    boot /= len(folds)
    points = np.stack([s.mean(axis=0) for s, _ in folds]).mean(axis=0)

    def interval(point, samples):
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return dict(estimate=round(float(point), 8), lo95=round(float(lo), 8),
                    hi95=round(float(hi), 8))

    metrics = [dict(task=task, method=m, **interval(points[i], boot[:, i]))
               for i, m in enumerate(METHODS)]
    differences = [dict(task=task, first=METHODS[i], second=METHODS[j],
                        **interval(points[i] - points[j], boot[:, i] - boot[:, j]))
                   for i, j in ((1, 0), (3, 2), (2, 0), (3, 1))]
    return metrics, differences
