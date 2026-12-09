"""The whole lifecycle against the running Compose stack (`make up` first).

    python scripts/demo.py            # every step, in order
    python scripts/demo.py gate       # one step

bootstrap  register edge-01..03, train v1 and v2 on the rig data, wait until the devices are online
deploy-v1  roll out v1: canary edge-01 first, then the rest
failure    edge-01 is told to fail inference on v2: the v2 rollout stops at the canary and rolls back
gate       a strict quality policy blocks v2 before any device is touched; a relaxed one lets it through
offline    cut edge-02's network: it keeps predicting locally and catches up when the link is back
drift      edge-03 replays cycles recorded with a failing cooler: the drift check flags it
metrics    what Prometheus scrapes from the control plane
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
EDGES = {"edge-01": "http://127.0.0.1:19101", "edge-02": "http://127.0.0.1:19102", "edge-03": "http://127.0.0.1:19103"}
MODEL = "anomaly-detector"
HEALTH = {"observation_seconds": 5, "min_inferences": 15, "ack_timeout_seconds": 60, "health_timeout_seconds": 90}
FINAL = ("COMPLETED", "ROLLED_BACK", "FAILED")
KEY = next(
    line.split("=", 1)[1] for line in (ROOT / ".env").read_text().splitlines() if line.startswith("FLEETOPS_API_KEY=")
)
api = httpx.Client(base_url="http://127.0.0.1:18000", headers={"Authorization": f"Bearer {KEY}"}, timeout=120)
START = time.monotonic()


def say(text: str) -> None:
    print(f"\n[{time.monotonic() - START:5.0f}s] {text}")


def show(text: str) -> None:
    print(f"         {text}")


def wait(what: str, check: Callable[[], Any], timeout: float = 180) -> Any:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := check():
            return result
        time.sleep(1)
    raise SystemExit(f"timed out waiting for {what}")


def edge(device: str, method: str = "GET", path: str = "/healthz", **kw: Any) -> httpx.Response:
    return httpx.request(method, EDGES[device] + path, timeout=10, **kw)


def versions() -> dict[str, int | None]:
    return {d: (edge(d).json()["active"] or {}).get("version") for d in EDGES}


def devices() -> dict[str, dict[str, Any]]:
    return {d["device_id"]: d for d in api.get("/api/v1/devices").json()}


def deploy(version: int, **extra: Any) -> dict[str, Any]:
    body = {"model_name": MODEL, "model_version": version, "group": "line-a", "health": HEALTH, **extra}
    r = api.post("/api/v1/deployments", json=body)
    r.raise_for_status()

    def finished() -> dict[str, Any] | None:
        d: dict[str, Any] = api.get(f"/api/v1/deployments/{r.json()['id']}").json()
        return d if d["state"] in FINAL else None

    final: dict[str, Any] = wait("the rollout", finished)
    for t in final["targets"]:
        show(f"{t['device_id']}  batch {t['batch']}  {t['state']}" + (f"  ({t['error']})" if t["error"] else ""))
    show(f"=> {final['state']}: {final['reason']}")
    return final


def bootstrap() -> None:
    say("registering edge-01..03 in group line-a")
    for d in EDGES:
        api.post("/api/v1/devices", json={"device_id": d, "group": "line-a"}).raise_for_status()
    existing = api.get(f"/api/v1/models/{MODEL}/versions").json()
    for seed in (1, 2):
        if len(existing) >= seed:
            continue
        say(f"training v{seed} (seed {seed}) on the hydraulic rig recordings")
        v = api.post("/api/v1/models/train", json={"model_name": MODEL, "params": {"seed": seed}}).json()
        m = v["metrics"]
        show(
            f"{MODEL}:{v['version']} on the 662-cycle benchmark: precision {m['bench_precision']:.2f}, "
            f"recall {m['bench_recall']:.2f}, F1 {m['bench_f1']:.2f}, false alarms {m['bench_false_positive_rate']:.3f}"
        )
    wait("the devices", lambda: all(d["online"] for d in devices().values()))
    show("edge-01, edge-02 and edge-03 online")


def deploy_v1() -> None:
    say("rolling out v1: canary edge-01 first, then the rest")
    deploy(1)
    show(f"active versions: {versions()}")


def failure() -> None:
    say("injecting a fault: edge-01 will fail every inference on v2")
    api.post("/api/v1/devices/edge-01/faults", json={"fail_inference": [2]}).raise_for_status()
    say("rolling out v2")
    final = deploy(2)
    show(f"active versions: {versions()}")
    for e in api.get("/api/v1/events", params={"deployment_id": final["id"]}).json():
        show(f"{e['at'][11:19]}  {e['action']:<24} {e['device_id'] or '':<8} {e['detail'] or ''}"[:150])
    api.post("/api/v1/devices/edge-01/faults", json={}).raise_for_status()  # clear the fault again


def gate() -> None:
    say("v2 vs the running v1, strict policy: precision may drop 0.02 at most, false alarms may not rise")
    strict = {
        "metrics": {"bench_precision": {"max_regression": 0.02}, "bench_false_positive_rate": {"max_regression": 0}}
    }
    body = {"model_name": MODEL, "model_version": 2, "group": "line-a", "quality_gate": strict}
    r = api.post("/api/v1/deployments", json=body)
    show(f"HTTP {r.status_code}")
    for reason in r.json()["quality"]["failures"]:
        show(f"blocked: {reason}")
    show(f"no device touched: {versions()}")
    say("v2 under a relaxed policy (more false alarms accepted for more recall): canary, then 50% batches")
    relaxed = {
        "metrics": {
            "bench_f1": {"max_regression": 0.02},
            "bench_recall": {"max_regression": 0.15},
            "bench_false_positive_rate": {"max_regression": 0.07},
        }
    }
    final = deploy(2, quality_gate=relaxed, strategy={"canary_count": 1, "batch_percent": 50})
    against = ", ".join(f"v{v}" for v in final["quality"]["compared_against"])
    show(f"gate passed against {against}; active versions: {versions()}")


def offline() -> None:
    say("cutting edge-02's network")
    edge("edge-02", "POST", "/network", json={"enabled": False}).raise_for_status()
    wait("edge-02 offline", lambda: not devices()["edge-02"]["online"], timeout=60)
    show("control plane: edge-02 offline (no heartbeat)")
    r = edge("edge-02", "POST", "/predict", json={"features": [160.6, 35.6, 6.7, 0.58, 2539.0]}).json()
    show(f"edge-02 still predicts locally: score {r['score']:.3f}, anomaly={r['anomaly']}, on {r['model']}")
    time.sleep(10)
    show(f"results buffered while offline: {edge('edge-02').json()['buffered_predictions']}")
    edge("edge-02", "POST", "/network", json={"enabled": True}).raise_for_status()
    wait("edge-02 back", lambda: devices()["edge-02"]["online"] and edge("edge-02").json()["buffered_predictions"] == 0)
    show("edge-02 online again, buffer delivered")


def drift() -> None:
    say("drift check: each device's recent inputs vs the training data of the model it runs")

    def reports() -> list[dict[str, Any]] | None:
        rs = [r for r in api.post("/api/v1/drift/run").json() if r["model"] == f"{MODEL}:2"]
        return rs if len(rs) == 3 and all(r["status"] != "INSUFFICIENT_DATA" for r in rs) else None

    for r in sorted(wait("enough samples", reports, timeout=120), key=lambda r: r["device_id"]):
        flagged = [f"{f['feature']} PSI {f['psi']:.2f}" for f in r["features"] if f["status"] != "OK"]
        q = r["quality"]
        live = f"live precision {q['precision']:.2f}, recall {q['recall']:.2f}" if q.get("measured") else ""
        flagged_text = ", ".join(flagged) or "no feature flagged"
        show(f"{r['device_id']}: {r['status']:<5} {r['samples']} samples  {flagged_text}  {live}")


def metrics() -> None:
    say("control-plane metrics (scraped by Prometheus)")
    for line in httpx.get("http://127.0.0.1:18000/metrics").text.splitlines():
        if line.startswith(
            ("fleetops_rollbacks_total", "fleetops_deployments_finished_total", "fleetops_devices_online")
        ):
            show(line)


STEPS = {"bootstrap": bootstrap, "deploy-v1": deploy_v1, "failure": failure, "gate": gate}
STEPS |= {"offline": offline, "drift": drift, "metrics": metrics}

if __name__ == "__main__":
    for name in sys.argv[1:] or list(STEPS):
        STEPS[name]()
