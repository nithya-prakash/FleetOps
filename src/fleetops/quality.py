"""Quality gate: check a candidate model against fixed limits and against the model(s) it would replace.

* Higher is better for precision, recall, F1 and ROC-AUC; lower is better for the false-positive rate.
* Two models are compared only if they were scored on the same benchmark (same suite, data fingerprint
  and threshold policy). Otherwise the gate fails instead of comparing unlike numbers.
* A missing metric fails. A healthy container is not evidence of a good model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, model_validator

from fleetops.messages import Strict

HIGHER_IS_BETTER = {"bench_precision", "bench_recall", "bench_f1", "bench_roc_auc"}
LOWER_IS_BETTER = {"bench_false_positive_rate"}
SAME_BENCHMARK_KEYS = ("suite", "dataset_fingerprint", "threshold_policy")
EPS = 1e-12


class MetricRule(Strict):
    """``min`` for higher-is-better metrics, ``max`` for lower-is-better, ``max_regression`` vs the incumbent."""

    min: float | None = None
    max: float | None = None
    max_regression: float | None = None

    @model_validator(mode="after")
    def _has_a_bound(self) -> MetricRule:
        if self.min is None and self.max is None and self.max_regression is None:
            raise ValueError("a metric rule needs min, max or max_regression")
        return self


class QualityGate(Strict):
    metrics: dict[str, MetricRule]
    require_baseline: bool = False  # fail instead of skipping regression checks when nothing is running yet

    @model_validator(mode="after")
    def _check_metrics(self) -> QualityGate:
        for name, rule in self.metrics.items():
            if name not in HIGHER_IS_BETTER | LOWER_IS_BETTER:
                raise ValueError(f"unknown metric {name!r}")
            if name in HIGHER_IS_BETTER and rule.max is not None:
                raise ValueError(f"{name} is higher-is-better: use 'min'")
            if name in LOWER_IS_BETTER and rule.min is not None:
                raise ValueError(f"{name} is lower-is-better: use 'max'")
        return self


@dataclass(frozen=True)
class Evidence:
    version: int
    metrics: dict[str, Any]
    evaluation: dict[str, Any] = field(default_factory=dict)


class GateReport(BaseModel):
    passed: bool
    failures: list[str]
    compared_against: list[int]
    skipped: list[str]


def _number(value: Any) -> float | None:
    ok = isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    return float(value) if ok else None


def evaluate_gate(gate: QualityGate, candidate: Evidence, baselines: list[Evidence]) -> GateReport:
    failures: list[str] = []
    skipped: list[str] = []
    if any(r.max_regression is not None for r in gate.metrics.values()) and not baselines:
        if gate.require_baseline:
            failures.append("no running model to compare against (require_baseline is set)")
        else:
            skipped.append("no running model: regression checks skipped, fixed limits still enforced")
    for name, rule in gate.metrics.items():
        higher = name in HIGHER_IS_BETTER
        value = _number(candidate.metrics.get(name))
        if value is None:
            failures.append(f"v{candidate.version} has no usable {name}")
            continue
        if rule.min is not None and value < rule.min - EPS:
            failures.append(f"{name} {value:.4f} is below the minimum {rule.min:.4f}")
        if rule.max is not None and value > rule.max + EPS:
            failures.append(f"{name} {value:.4f} is above the maximum {rule.max:.4f}")
        if rule.max_regression is None:
            continue
        for base in baselines:
            differs = [k for k in SAME_BENCHMARK_KEYS if base.evaluation.get(k, "?") != candidate.evaluation.get(k)]
            base_value = _number(base.metrics.get(name))
            if differs:
                failures.append(f"cannot compare {name} with v{base.version}: {', '.join(differs)} differ")
                continue
            if base_value is None:
                failures.append(f"v{base.version} has no usable {name}")
                continue
            limit = base_value - rule.max_regression if higher else base_value + rule.max_regression
            if (higher and value < limit - EPS) or (not higher and value > limit + EPS):
                failures.append(
                    f"{name} regressed: {value:.4f} vs v{base.version} {base_value:.4f} (limit {limit:.4f})"
                )
    return GateReport(
        passed=not failures, failures=failures, compared_against=[b.version for b in baselines], skipped=skipped
    )
