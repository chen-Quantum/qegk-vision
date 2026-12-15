"""Compact feature extractors. Goal is to compress a small image (typically
4x4 to 16x16) into an `n_qubits`-dimensional real vector that can be passed
to either a quantum feature map or a classical kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Tuple

import numpy as np
from scipy import ndimage

from . import SEED


# -----------------------------------------------------------------------
# Individual descriptors
# -----------------------------------------------------------------------

def lowres_gray(img: np.ndarray, size: int = 4) -> np.ndarray:
    """Average-pool an image to `size x size`, flatten."""
    if img.ndim == 3:
        img = img.mean(axis=-1)
    H, W = img.shape
    if size >= min(H, W):
        return img.astype(np.float32).flatten()
    bh, bw = H // size, W // size
    if bh == 0 or bw == 0:
        ys = np.linspace(0, H - 1, size).astype(int)
        xs = np.linspace(0, W - 1, size).astype(int)
        return img[np.ix_(ys, xs)].astype(np.float32).flatten()
    trimmed = img[: bh * size, : bw * size]
    return trimmed.reshape(size, bh, size, bw).mean(axis=(1, 3)).astype(np.float32).flatten()


def sobel_features(img: np.ndarray, bins: int = 4) -> np.ndarray:
    """Histogram of Sobel-magnitude responses."""
    if img.ndim == 3:
        img = img.mean(axis=-1)
    gx = ndimage.sobel(img.astype(np.float64), axis=1)
    gy = ndimage.sobel(img.astype(np.float64), axis=0)
    mag = np.sqrt(gx * gx + gy * gy)
    hi = max(mag.max(), 1e-6)
    h, _ = np.histogram(mag, bins=bins, range=(0, hi))
    h = h.astype(np.float32)
    s = h.sum()
    return h / s if s > 0 else h


def quadrant_stats(img: np.ndarray) -> np.ndarray:
    """Per-quadrant mean. Returns 4 numbers (TL, TR, BL, BR)."""
    if img.ndim == 3:
        img = img.mean(axis=-1)
    H, W = img.shape
    mh, mw = H // 2, W // 2
    return np.asarray([
        img[:mh, :mw].mean(),
        img[:mh, mw:].mean(),
        img[mh:, :mw].mean(),
        img[mh:, mw:].mean(),
    ], dtype=np.float32)


def patch_correlations(img: np.ndarray) -> np.ndarray:
    """Quick texture descriptor: correlation of adjacent rows and columns."""
    if img.ndim == 3:
        img = img.mean(axis=-1)
    a = img.astype(np.float64)
    # np.corrcoef divides by zero on constant inputs - silence that.
    with np.errstate(divide="ignore", invalid="ignore"):
        rows = np.corrcoef(a[:-1].flatten(), a[1:].flatten())[0, 1]
        cols = np.corrcoef(a[:, :-1].flatten(), a[:, 1:].flatten())[0, 1]
    rows = 0.0 if np.isnan(rows) else float(rows)
    cols = 0.0 if np.isnan(cols) else float(cols)
    return np.asarray([rows, cols], dtype=np.float32)


# -----------------------------------------------------------------------
# Combined extractor
# -----------------------------------------------------------------------

def raw_features(img: np.ndarray, lowres_size: int = 4, edge_bins: int = 4) -> np.ndarray:
    """Concatenate all descriptors into a single feature vector."""
    return np.concatenate([
        lowres_gray(img, size=lowres_size),
        sobel_features(img, bins=edge_bins),
        quadrant_stats(img),
        patch_correlations(img),
    ])


def stack_features(images: Iterable[np.ndarray], **kw) -> np.ndarray:
    return np.stack([raw_features(img, **kw) for img in images], axis=0)


# -----------------------------------------------------------------------
# Reduction to qubit dimension
# -----------------------------------------------------------------------

def _orthonormal(rng: np.random.Generator, d_in: int, d_out: int) -> np.ndarray:
    a = rng.standard_normal((d_in, d_out))
    q, _ = np.linalg.qr(a)
    return q[:, :d_out]


@dataclass(frozen=True)
class AngleTransform:
    """Training statistics for the image-to-circuit map, reusable at inference."""

    mean: np.ndarray
    scale: np.ndarray
    projection: np.ndarray
    low: np.ndarray
    high: np.ndarray

    @classmethod
    def fit(cls, images: np.ndarray, n_qubits: int, seed: int = SEED) -> AngleTransform:
        return cls.fit_raw(stack_features(images), n_qubits, seed)

    @classmethod
    def fit_raw(cls, raw: np.ndarray, n_qubits: int, seed: int = SEED) -> AngleTransform:
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 2 or not len(raw) or not np.isfinite(raw).all():
            raise ValueError("Expected a non-empty finite training matrix")
        if not 1 <= n_qubits <= raw.shape[1]:
            raise ValueError("n_qubits must be between 1 and the descriptor width")
        mu, sigma = raw.mean(axis=0), raw.std(axis=0)
        scale = np.where(sigma < 1e-12, 1.0, sigma)
        projection = _orthonormal(np.random.default_rng(seed), raw.shape[1], n_qubits)
        z = ((raw - mu) / scale) @ projection
        return cls(mu, scale, projection, z.min(axis=0), z.max(axis=0))

    def transform_raw(self, raw: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] != self.mean.size or not np.isfinite(raw).all():
            raise ValueError("Expected finite rows with the fitted descriptor width")
        z = ((raw - self.mean) / self.scale) @ self.projection
        span = self.high - self.low
        # A constant training projection carries no learned range. Lock it to zero.
        unit = np.divide(z - self.low, span, out=np.zeros_like(z), where=span >= 1e-12)
        return z, np.pi * np.clip(unit, 0.0, 1.0)

    def transform(self, images: np.ndarray) -> np.ndarray:
        """Map any batch using only the fitted statistics. Angles are in radians."""
        return self.transform_raw(stack_features(images))[1]

    def save(self, path) -> None:
        """Persist numeric parameters, including the actual projection, to an NPZ."""
        np.savez(path, mean=self.mean, scale=self.scale, projection=self.projection,
                 low=self.low, high=self.high)

    @classmethod
    def load(cls, path) -> AngleTransform:
        with np.load(path, allow_pickle=False) as data:
            return cls(**{key: data[key] for key in
                          ("mean", "scale", "projection", "low", "high")})


def reduce_to_qubits(raw: np.ndarray, n_qubits: int,
                      seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Fit and encode one training set. Use AngleTransform for held-out inputs."""
    transform = AngleTransform.fit_raw(raw, n_qubits, seed)
    reduced, angles = transform.transform_raw(raw)
    return reduced.astype(np.float32), angles.astype(np.float32)


def images_to_angles(images: np.ndarray, n_qubits: int,
                      seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    """Fit and encode one training set, e.g. for illustrations. Never refit on test."""
    return reduce_to_qubits(stack_features(images), n_qubits=n_qubits, seed=seed)
