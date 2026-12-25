# FleetOps

Deploy, monitor and roll back ML models on a fleet of edge devices: canary rollouts with automatic rollback, a quality gate before any device is touched, inference that keeps running when the network drops, and drift checks per device. Python, FastAPI, MQTT (Mosquitto), SQLite, PyTorch for training, NumPy on the edge, Prometheus.

[![CI](https://github.com/nithya-prakash/FleetOps/actions/workflows/ci.yml/badge.svg)](https://github.com/nithya-prakash/FleetOps/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License MIT](https://img.shields.io/badge/license-MIT-green)

## What it does
- **Canary rollouts.** A new model goes to one device first. The control plane watches that device's own inference statistics (error rate, p95 latency, number of inferences) and only then moves on to the next batch.
- **Automatic rollback.** If a device fails its health check, does not answer, or rejects the download, the rollout stops. Devices that already switched go back to their previous model, and devices that were never touched stay as they were.
- **Quality gate.** Before a rollout starts, the candidate's benchmark scores are compared with fixed limits and with the model currently running. A worse model is refused before any device sees it.
- **Edge inference that survives outages.** Agents run the model locally with NumPy, keep predicting without a network, buffer the results and send them when the connection is back.
- **Drift checks.** Each device's recent inputs are compared with the model's training data (PSI plus a chi-square test). A drifting device raises an alert; nothing is retrained automatically.
- **Security basics.** Commands are signed per device (HMAC-SHA256). Every device has its own key, broker login and topic ACL. Model files are checked against their SHA-256 before they are used.

## Demo
`make demo` against the Compose stack (Mosquitto, control plane, three edge agents, Prometheus). Shortened output of one real run on a laptop; the devices are simulated containers replaying real sensor recordings.

![Prometheus in the browser while make demo runs, in real time: inferences per device and model version through the v1 rollout, the failed v2 canary and its rollback and the v2 rollout; edge-02's offline buffer filling and draining; v2 traffic on all three devices; drift per device with edge-03 far above the others; the RolloutRolledBack and InputDrift alerts firing](docs/demo.gif)

Prometheus in Chrome while `make demo` runs against this version, in real time with no cuts or speed-up; the queries are typed as the demo goes. The strip at the bottom shows `make demo`'s output as it prints; it was added for the recording and is not part of Prometheus. The buffered-result count and the drift numbers change a little from run to run with timing, so they differ slightly from the text below.

```
[    0s] registering edge-01..03 in group line-a
[    0s] training v1 (seed 1) on the hydraulic rig recordings
         anomaly-detector:1 on the 662-cycle benchmark: precision 0.88, recall 0.82, F1 0.85, false alarms 0.054
[    2s] training v2 (seed 2) on the hydraulic rig recordings
         anomaly-detector:2 on the 662-cycle benchmark: precision 0.81, recall 0.92, F1 0.86, false alarms 0.106
         edge-01, edge-02 and edge-03 online
[    2s] rolling out v1: canary edge-01 first, then the rest
         edge-01  batch 0  ACTIVE
         edge-02  batch 1  ACTIVE
         edge-03  batch 1  ACTIVE
         => COMPLETED: all batches healthy
         active versions: {'edge-01': 1, 'edge-02': 1, 'edge-03': 1}
[   15s] injecting a fault: edge-01 will fail every inference on v2
[   15s] rolling out v2
         edge-01  batch 0  ROLLED_BACK  (health check failed: inference error rate 100% > 5%)
         edge-02  batch 1  CANCELLED
         edge-03  batch 1  CANCELLED
         => ROLLED_BACK: edge-01: health check failed: inference error rate 100% > 5%
         active versions: {'edge-01': 1, 'edge-02': 1, 'edge-03': 1}
         08:13:54  deployment.created                anomaly-detector:2 to line-a, batches [['edge-01'], ['edge-02', 'edge-03']]
         08:13:55  target.active            edge-01
         08:13:56  target.failed            edge-01  health check failed: inference error rate 100% > 5%
         08:13:56  deployment.rolling_back           edge-01: health check failed: inference error rate 100% > 5%
         08:13:56  target.cancelled         edge-02  rollout stopped before this device
         08:13:56  target.rolled_back       edge-01  back on anomaly-detector:1
         08:13:56  deployment.rolled_back            edge-01: health check failed: inference error rate 100% > 5%
[   17s] v2 vs the running v1, strict policy: precision may drop 0.02 at most, false alarms may not rise
         HTTP 422
         blocked: bench_precision regressed: 0.8112 vs v1 0.8829 (limit 0.8629)
         blocked: bench_false_positive_rate regressed: 0.1063 vs v1 0.0543 (limit 0.0543)
         no device touched: {'edge-01': 1, 'edge-02': 1, 'edge-03': 1}
[   17s] v2 under a relaxed policy (more false alarms accepted for more recall): canary, then 50% batches
         edge-01  batch 0  ACTIVE
         edge-02  batch 1  ACTIVE
         edge-03  batch 1  ACTIVE
         => COMPLETED: all batches healthy
         gate passed against v1; active versions: {'edge-01': 2, 'edge-02': 2, 'edge-03': 2}
[   29s] cutting edge-02's network
         control plane: edge-02 offline (no heartbeat)
         edge-02 still predicts locally: score 0.018, anomaly=False, on anomaly-detector:2
         results buffered while offline: 125
         edge-02 online again, buffer delivered
[   95s] drift check: each device's recent inputs vs the training data of the model it runs
         edge-01: OK    384 samples  no feature flagged  live precision 0.79, recall 0.88
         edge-02: OK    357 samples  no feature flagged  live precision 0.68, recall 1.00
         edge-03: ALERT 357 samples  pressure_bar PSI 3.03, temperature_c PSI 4.02, flow_l_min PSI 1.91, vibration_mm_s PSI 3.56, motor_power_w PSI 3.58  live precision 0.73, recall 0.92
[   95s] control-plane metrics (scraped by Prometheus)
         fleetops_rollbacks_total{trigger="automatic"} 1.0
         fleetops_deployments_finished_total{state="COMPLETED"} 2.0
         fleetops_deployments_finished_total{state="ROLLED_BACK"} 1.0
         fleetops_devices_online 3.0
```

## Results
The model is trained and benchmarked on **real recordings** from a lab hydraulic test rig ([UCI, CC BY 4.0](#data)). The devices, network and faults are simulated. Measured on one Apple M4 laptop with Docker Desktop; training runs in float64, so CI on x86 Linux gets the same benchmark numbers.

| What | Result | Reproduce |
|---|---|---|
| Tests | 11 Go tests for `fleetstat`; 25 Python tests: 23 pass in-process (rollout, rollback, gate, edge, drift and API), plus 2 that need a real Mosquitto with the project's ACL (`make test-mqtt`) | `make test`, `make test-mqtt` |
| Anomaly model v1 | precision 0.88, recall 0.82, F1 0.85, ROC-AUC 0.95, false-positive rate 0.054 on 662 held-out rig cycles (33% faulty) | `tests/test_model.py`, `make demo` |
| Anomaly model v2 | precision 0.81, recall 0.92, F1 0.86, ROC-AUC 0.98, false-positive rate 0.106 on the same cycles | same |
| Quality gate | a strict policy blocks v2 (precision 0.072 lower, false alarms doubled); a relaxed one lets it through | `make demo` (gate step) |
| Canary failure | fault injected on edge-01: the v2 canary failed its health check (100% inference errors) and was back on v1 about 1 s after activation; edge-02 and edge-03 never received v2 | `make demo` (failure step) |
| Rollout to 3 devices | canary, then the other two: about 13 s from request to COMPLETED, most of it the 5 s health window per batch | `make demo` |
| `fleetstat` (Go) against the stack during `make demo` | followed all three rollouts with `--wait`: exit 0 for both completed ones, exit 1 with the health-check reason for the rolled-back canary; `devices` showed edge-02 offline during the cut (exit 1) and all online after | [cli/README.md](cli/README.md) |
| Network outage | edge-02 kept predicting without MQTT; 125 results were buffered and delivered after reconnecting | `make demo` (offline step) |
| Drift | edge-03 (failing cooler): ALERT on all five sensors, PSI 1.91 to 4.02; edge-01 and edge-02: OK | `make demo` (drift step), `tests/test_drift.py` |

## Honest reading
The detector is a small MLP on five sensor means from one lab rig. The point of the project is the rollout, rollback and monitoring around it, not the detector. "Anomaly" means a severe pump leak or a valve close to total failure, applied on purpose in the experiment, so the fault rate and the scores say nothing about a real production line. v2 catches more faults than v1 but raises twice as many false alarms, which is the trade-off the quality gate makes visible. Everything ran on one laptop with simulated devices; nothing ran on real edge hardware.

## Quickstart
```bash
make init   # venv from uv.lock, .env from .env.example, broker logins and device keys (needs uv + Docker)
make up     # Mosquitto, control plane, edge-01..03, Prometheus
make demo   # the whole lifecycle; API docs at http://localhost:18000/docs, Prometheus at :19090
make test   # tests (make test-mqtt also runs the real-broker ones)
cd cli && go build -o fleetstat . && FLEETOPS_API_KEY=... ./fleetstat rollout --wait   # see cli/README.md
```
| Variable | Purpose |
|---|---|
| `FLEETOPS_API_KEY` | Bearer key for the management API |
| `FLEETOPS_DEVICE_KEY_MASTER` | every device key is derived from it; devices only ever see their own |
| `FLEETOPS_MQTT_PASSWORD` | the control plane's broker login |

## Architecture
```mermaid
flowchart LR
  OP[Operator] -->|REST + API key| CP[Control plane<br/>FastAPI, rollout engine,<br/>training, drift checks]
  CP --- DB[(SQLite)]
  CP -->|signed commands| MQ[Mosquitto<br/>logins + ACL]
  MQ <-->|heartbeats, acks, predictions| E[Edge agents<br/>NumPy inference]
  E -->|download, SHA-256 checked| CP
  P[Prometheus] -->|scrape| CP & E
```

| File | What is in it |
|---|---|
| `src/fleetops/engine.py` | rollout engine: batches, health checks, timeouts, resends, rollback, quality gate call |
| `src/fleetops/edge.py` | edge agent: command handling, download and staging, local inference, offline buffer, HTTP API |
| `src/fleetops/controlplane.py` | management API, MQTT ingest, model registration, drift runs, background ticker |
| `src/fleetops/messages.py` | MQTT messages and command signing |
| `src/fleetops/bus.py` | MQTT client (paho) and an in-memory broker for tests |
| `src/fleetops/training.py`, `hydraulic.py` | PyTorch training and the fixed benchmark; loading the rig data |
| `src/fleetops/quality.py`, `drift.py` | quality gate; PSI and chi-square drift statistics |
| `cli/` | `fleetstat`: a read-only Go command-line tool for rollout status and device health, with exit codes for scripts |
| `src/fleetops/modelfile.py`, `db.py` | safetensors model bundle run with NumPy; SQLite tables |

**How a rollout works.** Each device in a rollout goes `PENDING → DISTRIBUTING → STAGED → ACTIVE` and is marked verified once its statistics pass the health criteria. `DEPLOY` makes the device download the model, check its SHA-256 and a test prediction, and stage it while the old model keeps serving; `ACTIVATE` switches over. All state is in SQLite and the engine runs every second, so it continues after a restart. Unanswered commands are resent, and a lost acknowledgement is recovered from the next heartbeat. On failure, activated devices get `ROLLBACK` to their previous model, staged ones get `ABORT`, and the rest are cancelled.

## Data
Training, the fixed benchmark and the edge replay use the UCI *Condition monitoring of hydraulic systems* dataset: Helwig, Pignanelli and Schütze (ZeMA gGmbH / Saarland University), [doi:10.24432/C5CW21](https://doi.org/10.24432/C5CW21), licence CC BY 4.0. 2,205 cycles of 60 s were recorded on a test rig while cooler, valve, pump and accumulator were set to known conditions. `src/fleetops/resources/hydraulic_cycles.csv` is a derived file (cycle means of five physical sensors plus the condition labels); `scripts/prepare_hydraulic_data.py` rebuilds it and checks the original's SHA-256. A stratified 30% of cycles (662) is held out as the benchmark and never trained on. Edge agents replay the recorded cycles in their own seeded order; edge-03 replays only cycles recorded while the cooler was close to total failure, a real change of operating regime that moves every sensor.

## Limitations
- One control plane on SQLite: not highly available, and schema changes need a fresh database (`make reset`).
- MQTT runs without TLS inside the Compose network; the credentials are development values.
- Devices, network and faults are simulated; nothing ran on physical edge hardware.
- One small model format (MLP in safetensors). Drift alerts are for review; nothing is retrained automatically.

## Project history
The first version (October 2026, still in the git history) was about 15,000 lines: TLS and mTLS, k3s manifests, Grafana dashboards, an MLflow registry, role-based API keys, and load, soak and recovery tests (for example 1,260 predictions/s per agent and rollouts to 100 simulated devices). In December 2026 it was cut to about 2,700 lines that keep the core: rollout and rollback, edge inference, the quality gate and drift checks. The results above were re-run on this version; the load-test numbers belong to the old one and were not re-measured.

License: [MIT](LICENSE).
