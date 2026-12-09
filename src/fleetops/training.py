"""PyTorch training of the anomaly MLP and its evaluation on the fixed benchmark.

Training runs on the control plane only. The exported bundle is plain arrays that the edge runs with NumPy.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from pydantic import BaseModel, Field
from torch import nn

from fleetops.drift import build_reference
from fleetops.hydraulic import BENCHMARK_SEED, FEATURES, benchmark_arrays, training_arrays
from fleetops.modelfile import Array, BundleMeta, MlpModel

SUITE = "hydraulic-benchmark-v1"
THRESHOLD_POLICY = "model-own-threshold"


class TrainParams(BaseModel):
    n_samples: int = Field(default=6000, ge=200)  # cap on training cycles; small values make weaker models
    hidden_sizes: list[int] = Field(default_factory=lambda: [16, 8], min_length=1, max_length=4)
    epochs: int = Field(default=40, ge=1, le=200)
    learning_rate: float = Field(default=0.01, gt=0, le=1)
    batch_size: int = Field(default=128, ge=8)
    seed: int = Field(default=42, ge=0)


@dataclass(frozen=True)
class TrainingResult:
    tensors: dict[str, Array]
    meta: BundleMeta
    metrics: dict[str, float]
    evaluation: dict[str, Any]
    reference: dict[str, Any]  # training distribution, for drift checks


def _prf(y: NDArray[np.int64], pred: NDArray[np.bool_]) -> tuple[float, float, float]:
    tp = float(np.sum(pred & (y == 1)))
    fp = float(np.sum(pred & (y == 0)))
    fn = float(np.sum(~pred & (y == 1)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def _roc_auc(y: NDArray[np.int64], s: NDArray[np.floating]) -> float:
    pos, neg = s[y == 1], s[y == 0]
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def train_model(params: TrainParams) -> TrainingResult:
    if params.seed == BENCHMARK_SEED:
        raise ValueError("seed is reserved for the benchmark split")
    random.seed(params.seed)
    np.random.seed(params.seed)
    torch.manual_seed(params.seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)

    x64, y_all = training_arrays()
    if params.n_samples < len(x64):
        keep = np.random.RandomState(params.seed).choice(len(x64), size=params.n_samples, replace=False)
        x64, y_all = x64[keep], y_all[keep]
    # float64 throughout: float32 sums round differently on x86 and ARM, which gave a different model in CI
    x_all = x64
    perm = np.random.default_rng(params.seed).permutation(len(x_all))
    n_train, n_val = int(0.7 * len(x_all)), int(0.15 * len(x_all))
    tr, va, te = np.split(perm, [n_train, n_train + n_val])
    mean = x_all[tr].mean(axis=0)
    std = np.maximum(x_all[tr].std(axis=0), 1e-6)

    def norm(a: NDArray[np.float64]) -> torch.Tensor:
        return torch.from_numpy((a - mean) / std)

    layers: list[nn.Module] = []
    prev = len(FEATURES)
    for h in params.hidden_sizes:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    net = nn.Sequential(*layers, nn.Linear(prev, 1)).double()
    pos_weight = torch.tensor([(1 - y_all[tr].mean()) / max(y_all[tr].mean(), 1e-6)], dtype=torch.float64)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.Adam(net.parameters(), lr=params.learning_rate)
    x_tr, y_tr = norm(x_all[tr]), torch.from_numpy(y_all[tr]).double().unsqueeze(1)
    gen = torch.Generator().manual_seed(params.seed)
    for _ in range(params.epochs):
        net.train()
        order = torch.randperm(len(x_tr), generator=gen)
        for i in range(0, len(order), params.batch_size):
            idx = order[i : i + params.batch_size]
            opt.zero_grad()
            loss_fn(net(x_tr[idx]), y_tr[idx]).backward()
            opt.step()
    net.eval()

    def scores(idx: NDArray[np.int64]) -> NDArray[np.float64]:
        with torch.no_grad():
            return torch.sigmoid(net(norm(x_all[idx]))).numpy()[:, 0]

    # decision threshold: best F1 on the validation split
    s_val, s_te = scores(va), scores(te)
    grid = np.linspace(0.05, 0.99, 95)
    threshold = float(grid[int(np.argmax([_prf(y_all[va], s_val >= t)[2] for t in grid]))])
    p, r, f1 = _prf(y_all[te], s_te >= threshold)
    metrics = {"test_precision": p, "test_recall": r, "test_f1": f1, "test_roc_auc": _roc_auc(y_all[te], s_te)}

    tensors: dict[str, Array] = {"norm.mean": mean.astype(np.float32), "norm.std": std.astype(np.float32)}
    for i, layer in enumerate(m for m in net if isinstance(m, nn.Linear)):
        tensors[f"layers.{i}.weight"] = layer.weight.detach().numpy().astype(np.float32)
        tensors[f"layers.{i}.bias"] = layer.bias.detach().numpy().astype(np.float32)
    meta = BundleMeta(
        features=FEATURES,
        feature_min=[float(v) for v in x_all.min(axis=0)],
        feature_max=[float(v) for v in x_all.max(axis=0)],
        hidden_sizes=params.hidden_sizes,
        threshold=threshold,
    )
    bench, evaluation = run_benchmark(MlpModel(meta, tensors))
    reference = build_reference(FEATURES, x_all[tr])
    return TrainingResult(tensors, meta, {**metrics, **bench}, evaluation, reference)


def run_benchmark(model: MlpModel) -> tuple[dict[str, float], dict[str, Any]]:
    """Score a model on the fixed hold-out with its own threshold. The evaluation metadata says exactly what
    was measured, so the quality gate only ever compares models scored on the same data."""
    x, y = benchmark_arrays()
    s = model.scores(x.astype(np.float32))
    pred = s >= model.meta.threshold
    precision, recall, f1 = _prf(y, pred)
    metrics = {
        "bench_precision": precision,
        "bench_recall": recall,
        "bench_f1": f1,
        "bench_roc_auc": _roc_auc(y, s),
        "bench_false_positive_rate": float(np.sum(pred & (y == 0))) / float(np.sum(y == 0)),
    }
    evaluation = {
        "suite": SUITE,
        "dataset_fingerprint": hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest(),
        "threshold_policy": THRESHOLD_POLICY,
        "n_samples": len(y),
        "anomaly_fraction": round(float(y.mean()), 4),
    }
    return metrics, evaluation
