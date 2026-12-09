"""Write local-development credentials into deploy/secrets/ (gitignored), from the values in .env.

* mosquitto_passwd: broker logins for the control plane and each device (Mosquitto's PBKDF2-SHA512 format)
* <device>.env: the device's own key, derived from FLEETOPS_DEVICE_KEY_MASTER (the device never sees the master)

    python scripts/provision.py [--devices edge-01 edge-02 edge-03]
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import secrets
from pathlib import Path

from fleetops.messages import device_secret

ROOT = Path(__file__).resolve().parent.parent
ITERATIONS = 101  # what Mosquitto's own mosquitto_passwd uses


def mosquitto_hash(password: str) -> str:
    salt = secrets.token_bytes(12)
    digest = hashlib.pbkdf2_hmac("sha512", password.encode(), salt, ITERATIONS)
    return f"$7${ITERATIONS}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"


def read_env(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    values.update({k: v for k, v in os.environ.items() if k.startswith("FLEETOPS_")})
    return values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--devices", nargs="+", default=["edge-01", "edge-02", "edge-03"])
    args = ap.parse_args()
    env = read_env(ROOT / ".env")
    out = ROOT / "deploy" / "secrets"
    out.mkdir(parents=True, exist_ok=True)
    out.chmod(0o700)
    lines = [f"control-plane:{mosquitto_hash(env['FLEETOPS_MQTT_PASSWORD'])}"]
    for device_id in args.devices:
        key = device_secret(env["FLEETOPS_DEVICE_KEY_MASTER"], device_id)
        lines.append(f"{device_id}:{mosquitto_hash(key)}")
        (out / f"{device_id}.env").write_text(f"FLEETOPS_EDGE_DEVICE_SECRET={key}\n")
    (out / "mosquitto_passwd").write_text("\n".join(lines) + "\n")
    print(f"wrote broker logins and {len(args.devices)} device keys to {out}")


if __name__ == "__main__":
    main()
