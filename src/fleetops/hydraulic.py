"""Real sensor data for training, the fixed benchmark and the edge replay.

Source: "Condition monitoring of hydraulic systems" (Helwig, Pignanelli and Schuetze, ZeMA gGmbH / Saarland
University, UCI Machine Learning Repository, https://doi.org/10.24432/C5CW21, CC BY 4.0). A lab test rig
repeated a 60 s load cycle 2,205 times while four components were set to known conditions.
``resources/hydraulic_cycles.csv`` holds one row per cycle (the mean of five physical sensors) plus the
condition labels; ``scripts/prepare_hydraulic_data.py`` rebuilds it from the original download.

"Anomaly" means a severe internal pump leak or a valve close to total failure. Faults were applied on
purpose, so the fault rate (about a third of cycles) says nothing about a real production line.
NumPy only: the edge agents import this module to replay the cycles.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

RESOURCE = Path(__file__).parent / "resources" / "hydraulic_cycles.csv"
FEATURES = ["pressure_bar", "temperature_c", "flow_l_min", "vibration_mm_s", "motor_power_w"]
PUMP_SEVERE_LEAK = 2  # pump_leakage: 0 none, 1 weak, 2 severe
VALVE_NEAR_FAILURE = 73  # valve_condition %: 100 optimal ... 73 close to total failure
COOLER_NEAR_FAILURE = 3  # cooler_condition %: 100 full efficiency ... 3 close to total failure
BENCHMARK_SEED = 20_240_601
BENCHMARK_FRACTION = 0.30


@lru_cache(maxsize=1)
def load_cycles() -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Return ``(features, label, cooler_condition)`` for all recorded cycles."""
    with RESOURCE.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    x = np.array([[float(r[name]) for name in FEATURES] for r in rows], dtype=np.float64)
    pump = np.array([int(r["pump_leakage"]) for r in rows])
    valve = np.array([int(r["valve_condition"]) for r in rows])
    cooler = np.array([int(r["cooler_condition"]) for r in rows], dtype=np.int64)
    label = ((pump == PUMP_SEVERE_LEAK) | (valve == VALVE_NEAR_FAILURE)).astype(np.int64)
    return x, label, cooler


@lru_cache(maxsize=1)
def benchmark_mask() -> NDArray[np.bool_]:
    """Fixed, stratified 30% hold-out that training never sees (same for every model, so scores compare)."""
    _, label, _ = load_cycles()
    rng = np.random.default_rng(BENCHMARK_SEED)
    mask = np.zeros(len(label), dtype=bool)
    for value in (0, 1):
        idx = np.flatnonzero(label == value)
        mask[rng.choice(idx, size=round(len(idx) * BENCHMARK_FRACTION), replace=False)] = True
    return mask


def benchmark_arrays() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    x, label, _ = load_cycles()
    return x[benchmark_mask()], label[benchmark_mask()]


def training_arrays() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    x, label, _ = load_cycles()
    return x[~benchmark_mask()], label[~benchmark_mask()]


def stream_pool(scenario: str) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Cycles an edge device replays. ``drift``: only cycles recorded with the cooler near total failure,
    a real change of operating regime that shifts every sensor."""
    x, label, cooler = load_cycles()
    keep = cooler == COOLER_NEAR_FAILURE if scenario == "drift" else np.ones(len(label), dtype=bool)
    return x[keep], label[keep]
