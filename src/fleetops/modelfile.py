"""Model bundle: safetensors weights plus JSON metadata, run with NumPy (no PyTorch on the edge).

safetensors only holds arrays, so loading a bundle cannot run code. Shapes and values are checked
before the model is used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from safetensors import safe_open
from safetensors.numpy import save_file

META_KEY = "fleetops"
Array = NDArray[np.float32]


class BundleError(Exception):
    """The file is not a valid model bundle."""


class InputRejected(ValueError):
    """The input does not fit the model's features (bad input, not a model failure)."""


class BundleMeta(BaseModel):
    features: list[str]
    feature_min: list[float]
    feature_max: list[float]
    hidden_sizes: list[int]
    threshold: float = Field(ge=0, le=1)


class MlpModel:
    """standardise -> [Linear -> ReLU]* -> Linear -> sigmoid"""

    def __init__(self, meta: BundleMeta, tensors: Mapping[str, Array]) -> None:
        self.meta = meta
        n = len(meta.features)
        sizes = [n, *meta.hidden_sizes, 1]
        try:
            self.mean, self.std = tensors["norm.mean"], tensors["norm.std"]
            self.weights = [tensors[f"layers.{i}.weight"] for i in range(len(sizes) - 1)]
            self.biases = [tensors[f"layers.{i}.bias"] for i in range(len(sizes) - 1)]
        except KeyError as exc:
            raise BundleError(f"missing tensor {exc}") from exc
        for i, (w, b) in enumerate(zip(self.weights, self.biases, strict=True)):
            if w.shape != (sizes[i + 1], sizes[i]) or b.shape != (sizes[i + 1],):
                raise BundleError(f"layer {i} has unexpected shape {w.shape}")
        if self.mean.shape != (n,) or self.std.shape != (n,) or np.any(self.std <= 0):
            raise BundleError("bad normalisation tensors")
        if not all(np.all(np.isfinite(t)) for t in tensors.values()):
            raise BundleError("non-finite weights")
        lo, hi = np.array(meta.feature_min), np.array(meta.feature_max)
        self.lo, self.hi = lo - (hi - lo), hi + (hi - lo)  # generous: catches unit mix-ups, not outliers

    def scores(self, x: Array) -> Array:
        h = (np.atleast_2d(x).astype(np.float64) - self.mean) / self.std  # float64: same scores on x86 and ARM
        for w, b in zip(self.weights[:-1], self.biases[:-1], strict=True):
            h = np.maximum(h @ w.T + b, 0.0)
        logits = h @ self.weights[-1].T + self.biases[-1]
        return (1.0 / (1.0 + np.exp(-logits[:, 0]))).astype(np.float32)

    def predict(self, features: list[float]) -> tuple[float, bool]:
        x = np.asarray(features, dtype=np.float64)
        if x.shape != (len(self.meta.features),) or not np.all(np.isfinite(x)):
            raise InputRejected(f"expected {len(self.meta.features)} finite numbers")
        if np.any((x < self.lo) | (x > self.hi)):
            raise InputRejected("a feature is outside the plausible range")
        score = float(self.scores(x.astype(np.float32))[0])
        return score, score >= self.meta.threshold


def save_bundle(path: Path, tensors: Mapping[str, Array], meta: BundleMeta) -> None:
    arrays = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in tensors.items()}
    save_file(arrays, str(path), metadata={META_KEY: meta.model_dump_json()})


def load_bundle(path: Path) -> MlpModel:
    try:
        with safe_open(str(path), framework="numpy") as fh:
            meta = BundleMeta.model_validate_json((fh.metadata() or {})[META_KEY])
            tensors = {k: fh.get_tensor(k).astype(np.float32) for k in fh.keys()}  # noqa: SIM118
    except Exception as exc:  # safetensors raises its own error types for malformed files
        raise BundleError(f"invalid bundle: {exc}") from exc
    return MlpModel(meta, tensors)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()
