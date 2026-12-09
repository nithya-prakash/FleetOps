"""Training, the model bundle and the quality gate."""

from __future__ import annotations

from pathlib import Path

import pytest

from fleetops.modelfile import BundleError, InputRejected, MlpModel, load_bundle, save_bundle
from fleetops.quality import Evidence, QualityGate, evaluate_gate
from fleetops.training import TrainingResult, TrainParams


def test_benchmark_numbers_match_the_readme(models: dict[int, tuple[TrainParams, TrainingResult]]) -> None:
    v1, v2 = models[1][1].metrics, models[2][1].metrics
    assert models[1][1].evaluation["n_samples"] == 662
    assert [round(v1[k], 3) for k in ("bench_precision", "bench_recall", "bench_f1", "bench_roc_auc")] == [
        0.883,
        0.823,
        0.852,
        0.949,
    ]
    assert round(v1["bench_false_positive_rate"], 3) == 0.054
    assert [round(v2[k], 3) for k in ("bench_precision", "bench_recall", "bench_false_positive_rate")] == [
        0.811,
        0.918,
        0.106,
    ]


def test_bundle_round_trip_and_tampering(tmp_path: Path, models: dict[int, tuple[TrainParams, TrainingResult]]) -> None:
    result = models[1][1]
    path = tmp_path / "m.safetensors"
    save_bundle(path, result.tensors, result.meta)
    model = load_bundle(path)
    original = MlpModel(result.meta, result.tensors)
    row = [160.0, 45.0, 6.5, 0.6, 2500.0]
    assert model.predict(row) == original.predict(row)

    with pytest.raises(InputRejected):
        model.predict([160.0, 45.0, 6.5, 0.6])  # one feature short
    with pytest.raises(InputRejected):
        model.predict([1600.0, 45.0, 6.5, 0.6, 2500.0])  # pressure in the wrong unit

    broken = dict(result.tensors)
    broken["layers.0.weight"] = broken["layers.0.weight"][:, :3]
    with pytest.raises(BundleError):
        MlpModel(result.meta, broken)
    path.write_bytes(b"not a safetensors file")
    with pytest.raises(BundleError):
        load_bundle(path)


SAME = {"suite": "s", "dataset_fingerprint": "f", "threshold_policy": "p"}


def test_quality_gate_rules() -> None:
    v1 = Evidence(1, {"bench_f1": 0.85, "bench_false_positive_rate": 0.05}, SAME)
    worse = Evidence(2, {"bench_f1": 0.80, "bench_false_positive_rate": 0.10}, SAME)
    gate = QualityGate.model_validate(
        {"metrics": {"bench_f1": {"min": 0.7, "max_regression": 0.02}, "bench_false_positive_rate": {"max": 0.08}}}
    )

    report = evaluate_gate(gate, worse, [v1])
    assert not report.passed
    assert len(report.failures) == 2  # F1 regressed and false-positive rate above its maximum
    assert evaluate_gate(gate, v1, []).skipped  # nothing running yet: only fixed limits apply

    other_data = Evidence(1, v1.metrics, {**SAME, "dataset_fingerprint": "other"})
    assert "dataset_fingerprint" in evaluate_gate(gate, v1, [other_data]).failures[0]
    assert "no usable bench_f1" in evaluate_gate(gate, Evidence(3, {}, SAME), []).failures[0]

    with pytest.raises(ValueError, match="higher-is-better"):
        QualityGate.model_validate({"metrics": {"bench_f1": {"max": 0.9}}})
