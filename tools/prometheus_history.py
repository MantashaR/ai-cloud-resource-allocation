"""Fill the local Prometheus with 28 days of history, so the dashboard's
"Live Prometheus" option has something real to read.

What it does
1. Takes REAL traffic: hourly Hindi Wikipedia page views (downloaded fresh from
   the Wikimedia API, or the saved copy in data/ when offline).
2. Turns it into the metrics a Kubernetes website would report, for 3 pods
   (web-1, web-2, web-3) in namespace "default":
     container_cpu_usage_seconds_total   (counter, CPU seconds used)
     container_memory_working_set_bytes  (gauge, memory in bytes)
     http_requests_total                 (counter, requests served)
   one sample per minute. The timestamps are moved so the history ends now
   (Prometheus queries "the last N days").
3. Imports it with Prometheus's own backfill tool:
     promtool tsdb create-blocks-from openmetrics <file> prometheus/data

Run it while Prometheus is stopped:  python tools/prometheus_history.py
"""
import os
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core.india import fetch_wikipedia, load_wikipedia  # noqa: E402

PROM_DIR = os.path.join(ROOT, "prometheus")
DATA_DIR = os.path.join(PROM_DIR, "data")
OM_FILE = os.path.join(PROM_DIR, "_import", "history.om")
PODS = {"web-1": 0.36, "web-2": 0.33, "web-3": 0.31}      # share of traffic per pod
LABELS = 'namespace="default",pod="{pod}",container="web"'


def prometheus_running():
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", 9090)) == 0


def main():
    if prometheus_running():
        sys.exit("Prometheus is running on port 9090. Close its window first, then run this again.")

    try:
        raw = fetch_wikipedia("hi.wikipedia")
        source = "downloaded just now from the Wikimedia API"
    except RuntimeError as exc:
        raw = None
        source = f"saved copy in data/ (download failed: {exc})"
    wl = load_wikipedia(raw=raw)                        # 5-minute steps, Indian time
    print(f"Real traffic: Hindi Wikipedia, {len(wl) / 288:.1f} days, {source}")

    # Indian time -> UTC, then move the whole history so it ends 10 minutes ago
    t_utc = (wl["time"] - pd.Timedelta(hours=5, minutes=30)).dt.tz_localize("UTC")
    end = pd.Timestamp(datetime.now(timezone.utc) - timedelta(minutes=10)).floor("min")
    shift = end - t_utc.iloc[-1]
    df = wl.assign(time=t_utc + shift).set_index("time")[["cpu", "memory", "requests"]]
    df = df.resample("1min").interpolate("linear")      # one sample per minute
    ts = ((df.index - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy()
    print(f"History: {df.index[0]:%d %b %H:%M} to {df.index[-1]:%d %b %H:%M} UTC "
          f"(moved by {shift.days} d {shift.seconds // 3600} h so it ends now), {len(df):,} minutes")

    os.makedirs(os.path.dirname(OM_FILE), exist_ok=True)
    with open(OM_FILE, "w", encoding="utf-8", newline="\n") as f:
        f.write("# TYPE container_cpu_usage_seconds counter\n")
        for pod, share in PODS.items():
            vals = np.cumsum(df["cpu"].to_numpy() * share * 60)         # CPU-seconds used so far
            lab = LABELS.format(pod=pod)
            f.writelines(f"container_cpu_usage_seconds_total{{{lab}}} {v:.3f} {t}\n" for v, t in zip(vals, ts))
        f.write("# TYPE container_memory_working_set_bytes gauge\n")
        for pod, share in PODS.items():
            vals = df["memory"].to_numpy() * share * 1024 ** 3
            lab = LABELS.format(pod=pod)
            f.writelines(f"container_memory_working_set_bytes{{{lab}}} {v:.0f} {t}\n" for v, t in zip(vals, ts))
        f.write("# TYPE http_requests counter\n")
        for pod, share in PODS.items():
            vals = np.cumsum(df["requests"].to_numpy() * share * 60)    # requests served so far
            lab = LABELS.format(pod=pod)
            f.writelines(f"http_requests_total{{{lab}}} {v:.1f} {t}\n" for v, t in zip(vals, ts))
        f.write("# EOF\n")
    print(f"Wrote {OM_FILE} ({os.path.getsize(OM_FILE) / 1e6:.0f} MB)")

    if os.path.isdir(DATA_DIR):
        shutil.rmtree(DATA_DIR)                          # start from a clean Prometheus database
    promtool = os.path.join(PROM_DIR, "promtool.exe" if os.name == "nt" else "promtool")
    # few large blocks: fewer folder renames, which Windows antivirus sometimes blocks
    for attempt in range(3):
        if os.path.isdir(DATA_DIR):
            shutil.rmtree(DATA_DIR)
        done = subprocess.run([promtool, "tsdb", "create-blocks-from", "openmetrics", "-q",
                               "--max-block-duration=240h", OM_FILE, DATA_DIR])
        if done.returncode == 0:
            break
        print(f"promtool failed (attempt {attempt + 1} of 3), retrying ...")
    else:
        sys.exit("Import failed. Close any program using the prometheus folder and run this again.")
    shutil.rmtree(os.path.dirname(OM_FILE))
    print(f"Done: history imported into {DATA_DIR}. Now double-click 'Start Prometheus.bat'.")


if __name__ == "__main__":
    main()
