"""KPI test: sample CPU and memory of the live services every 5 s.

Run: python analysis/kpi/monitor_resources.py --out /path/outside/repo/resources.csv
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import time
from pathlib import Path

SERVICES = {   # app/main.py SERVICES
    "bridge": "app.acquisition.mqtt_bridge",
    "predictor": "app.processing.live_predictor",
    "dashboard": "app.dashboard.live_dashboard",
    "actuation": "app.actuation.soft_actuation",
}
INTERVAL_S = 5


def find_pids() -> dict[str, int]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    pids = {}
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        for name, mod in SERVICES.items():
            if f"-m {mod}" in cmd:
                pids[name] = int(pid)
    return pids


def sample(pid: int) -> tuple[float, float] | None:
    r = subprocess.run(["ps", "-o", "%cpu=,rss=", "-p", str(pid)], capture_output=True, text=True)
    parts = r.stdout.split()
    if len(parts) != 2:
        return None
    return float(parts[0]), float(parts[1]) / 1024.0     # rss in KiB -> MiB


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if Path(__file__).resolve().parents[2] in args.out.resolve().parents:
        raise SystemExit("--out must be outside the repository")
    new = not args.out.exists()
    with open(args.out, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["ts_utc_ms", "process", "pid", "cpu_pct", "rss_mb"])
        print(f"Sampling every {INTERVAL_S} s -> {args.out} (Ctrl-C to stop)", flush=True)
        try:
            while True:
                now = int(time.time() * 1000)
                for name, pid in find_pids().items():
                    s = sample(pid)
                    if s:
                        w.writerow([now, name, pid, s[0], round(s[1], 1)])
                f.flush()
                time.sleep(INTERVAL_S)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
