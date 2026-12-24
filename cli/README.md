# fleetstat

A small command-line tool in Go that shows FleetOps rollouts and device health from the control plane's management API. It only reads: it cannot start, change or roll back a rollout. Standard library only, no outside packages.

```
fleetstat devices [--json]               device health: online, last heartbeat, active model
fleetstat rollout [id] [--json]          the newest deployment, or the one with this id
fleetstat rollout [id] --wait            follow it until it ends
          [--interval 2s] [--timeout 10m]
```

| Exit code | `devices` | `rollout` |
|---|---|---|
| 0 | every device online | completed, or still running (without `--wait`) |
| 1 | a device is offline | rolled back or failed |
| 2 | wrong usage, wrong key, unreachable | same, plus unknown id or `--wait` timed out |

So a deploy pipeline can start a rollout and then run `fleetstat rollout --wait`, and a monitor can run `fleetstat devices` and act on exit code 1.

## Result

Run against the real Compose stack (control plane, Mosquitto, three edge agents) while `make demo` went through its lifecycle. `fleetstat` followed each rollout with `--wait --interval 1s` and checked the devices during the network cut:

| Moment in the demo | `fleetstat` reported | Exit |
|---|---|---|
| v1 rollout | canary edge-01 active, then edge-02 and edge-03: `COMPLETED` after 12 s, all three verified | 0 |
| v2 with a fault injected on edge-01 | `ROLLED_BACK` 2 s after it started: edge-01 "health check failed: inference error rate 100% > 5%", edge-02 and edge-03 cancelled | 1 |
| v2 under the relaxed policy | `COMPLETED` after 12 s | 0 |
| edge-02's network cut | `edge-02  OFFLINE  15s ago`, "3 devices: 2 online, 1 offline (edge-02)" | 1 |
| edge-02 back | "3 devices: 3 online" | 0 |

The demo's own log agreed on every outcome. The rolled-back canary, as printed:

```
[  0s] IN_PROGRESS  batch 1/2  edge-01 ACTIVE, edge-02 PENDING, edge-03 PENDING
[  2s] ROLLED_BACK  batch 1/2  edge-01 ROLLED_BACK, edge-02 CANCELLED, edge-03 CANCELLED

deployment 72ac8e7f2b6f  anomaly-detector:2 to line-a, created 2s ago by operator
state      ROLLED_BACK (batch 1/2)
reason     edge-01: health check failed: inference error rate 100% > 5%

DEVICE   BATCH  STATE        VERIFIED  ERROR
edge-01  0      ROLLED_BACK  no        health check failed: inference error rate 100% > 5%
edge-02  1      CANCELLED    no        -
edge-03  1      CANCELLED    no        -
```

Tests: 11 Go tests (`go test ./...`, also with `-race`; 87% of statements covered) against `httptest` fakes of the control plane: the device table and offline exit code, the newest deployment with its reason and errors, ids with a `/` in them, `--wait` through `IN_PROGRESS` → `ROLLING_BACK` → `ROLLED_BACK`, retrying through 503s, the timeout, stopping at once on 404 and 401, an unreachable or non-JSON control plane, usage mistakes, timestamps with and without a zone, and that the API key is never printed.

## Run it

Needs Go 1.26 or newer, and the stack from the main README (`make init && make up`).

```bash
cd cli
go test ./...                     # the tests, against a fake control plane
go build -o fleetstat .
export FLEETOPS_API_KEY=...       # the value in ../.env
./fleetstat devices
./fleetstat rollout --wait
```

| Setting | Default | |
|---|---|---|
| `FLEETOPS_URL` | `http://127.0.0.1:18000` | http or https only |
| `FLEETOPS_API_KEY` | none | the management API key; read from the environment only, never a flag, so it stays out of shell history, and never printed |

## Design choices

- **Waiting that survives a blip.** While `--wait` runs, a control plane that does not answer or answers 5xx (a restart, a network drop) is retried until the timeout, with one "retrying" line. A wrong key or an unknown id stops at once, because waiting cannot fix them.
- **Follow one deployment.** Without an id, `--wait` looks up the newest deployment once and then follows that id, so a newer rollout starting meanwhile does not switch what it reports.
- **Exit codes for scripts.** The state of what was checked (exit 1) is kept apart from problems with the check itself (exit 2).
- **Testable without a network or a clock.** `run` takes its environment, output, clock and sleep as arguments, so the tests replay a rollout step by step against `httptest` servers in milliseconds.
- **`--json` prints the API's own answer**, so scripts get every field, including ones `fleetstat` does not show. With `--wait --json` the progress lines go to stderr and stdout stays pure JSON.

## Limitations

- Read-only: starting a rollout, rolling back and fault injection stay with the API (`make demo` uses it).
- Inference counts, error rates and latency per device are not shown: the management API does not return them. Prometheus has them.
- `--wait` asks the API every 2 seconds by default instead of receiving live updates.
- Tested on macOS (arm64) and in CI on Linux; not built or run on Windows.
