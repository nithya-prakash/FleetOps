"""Input drift: Population Stability Index plus a chi-square test, per feature.

The reference is 10 quantile bins of each feature in the training data. Recent edge inputs are put in the
same bins. Big windows make the chi-square test reject for tiny, harmless shifts, so a feature is flagged
only when the effect size (PSI) and the test agree:

    ALERT: PSI >= 0.25 and p < 0.01      WARN: PSI >= 0.10 and p < 0.01      else OK

Drift means the inputs changed. It does not by itself mean the model is wrong.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

N_BINS = 10
EPS = 1e-4
PSI_WARN, PSI_ALERT, P_VALUE = 0.10, 0.25, 0.01


def _bin_counts(values: NDArray[np.float64], edges: NDArray[np.float64]) -> NDArray[np.int64]:
    return np.bincount(np.searchsorted(edges, values, side="right"), minlength=len(edges) + 1)


def build_reference(names: Sequence[str], x: NDArray[np.float64]) -> dict[str, Any]:
    qs = np.linspace(0, 1, N_BINS + 1)[1:-1]
    features = {}
    for i, name in enumerate(names):
        edges = np.unique(np.quantile(x[:, i], qs))
        counts = _bin_counts(x[:, i], edges)
        features[name] = {
            "bin_edges": edges.tolist(),
            "bin_proportions": (counts / len(x)).tolist(),
            "mean": float(x[:, i].mean()),
        }
    return {"n_samples": len(x), "features": features}


def psi(ref: NDArray[np.float64], cur: NDArray[np.float64]) -> float:
    r, c = np.clip(ref, EPS, None), np.clip(cur, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))


def evaluate_drift(
    reference: dict[str, Any], names: Sequence[str], x: NDArray[np.float64], min_samples: int = 100
) -> tuple[str, list[dict[str, Any]]]:
    """Return ``(overall status, per-feature results)``; INSUFFICIENT_DATA below ``min_samples``."""
    from scipy.stats import chisquare  # control plane only; keeps scipy out of the edge image

    if len(x) < min_samples:
        return "INSUFFICIENT_DATA", []
    results = []
    for i, name in enumerate(names):
        ref = reference["features"][name]
        counts = _bin_counts(x[:, i], np.asarray(ref["bin_edges"]))
        ref_props = np.asarray(ref["bin_proportions"])
        value = psi(ref_props, counts / len(x))
        expected = np.clip(ref_props, EPS, None)
        p = float(chisquare(counts, expected / expected.sum() * len(x)).pvalue)
        status = "OK"
        if p < P_VALUE and value >= PSI_ALERT:
            status = "ALERT"
        elif p < P_VALUE and value >= PSI_WARN:
            status = "WARN"
        results.append(
            {
                "feature": name,
                "psi": round(value, 4),
                "p_value": p,
                "status": status,
                "reference_mean": ref["mean"],
                "current_mean": float(x[:, i].mean()),
            }
        )
    statuses = {r["status"] for r in results}
    overall = "ALERT" if "ALERT" in statuses else "WARN" if "WARN" in statuses else "OK"
    return overall, results


def labelled_quality(anomaly: Sequence[bool], label: Sequence[bool | None]) -> dict[str, Any]:
    """Precision and recall on the samples that came with ground truth, if any did."""
    pairs = [(a, bool(lbl)) for a, lbl in zip(anomaly, label, strict=True) if lbl is not None]
    if not pairs:
        return {"measured": False}
    tp = sum(a and lbl for a, lbl in pairs)
    fp = sum(a and not lbl for a, lbl in pairs)
    fn = sum(lbl and not a for a, lbl in pairs)
    return {
        "measured": True,
        "labelled_samples": len(pairs),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
    }
