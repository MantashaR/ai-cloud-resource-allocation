"""Read real CPU, memory and request metrics from a Prometheus server
(for example the one that monitors a Kubernetes cluster)."""
import json
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from .simulator import STEP_MIN


def fetch_range(base_url, query, start, end, token=None, timeout=20):
    """Run a PromQL range query (5-minute steps) and return a time/value frame."""
    url = base_url.rstrip("/") + "/api/v1/query_range?" + urlencode(
        {"query": query, "start": start.timestamp(), "end": end.timestamp(), "step": f"{STEP_MIN * 60}s"})
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    try:
        with urlopen(Request(url, headers=headers), timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError) as exc:
        raise RuntimeError(f"Could not reach Prometheus at {base_url}: {exc}") from exc
    if payload.get("status") != "success":
        raise RuntimeError(payload.get("error") or "Prometheus returned an error")

    frames = [pd.DataFrame({"time": [datetime.fromtimestamp(float(p[0]), timezone.utc).replace(tzinfo=None)
                                     for p in s.get("values", [])],
                            "value": [float(p[1]) for p in s.get("values", [])]})
              for s in payload.get("data", {}).get("result", []) if s.get("values")]
    if not frames:
        return pd.DataFrame(columns=["time", "value"])
    df = pd.concat(frames).groupby("time", as_index=False)["value"].sum()
    return df.set_index("time").resample(f"{STEP_MIN}min").mean().reset_index()


def fetch_workload(base_url, namespace, selector, days=14, token=None):
    """CPU (cores), memory (GiB) and requests/s for the selected pods.

    Only CPU is required. If the app does not export `http_requests_total`,
    or memory is missing, the caller fills them in from CPU.
    """
    sel = f'namespace="{namespace}"' + (f",{selector}" if selector else "")
    end = datetime.now(timezone.utc).replace(second=0, microsecond=0)
    start = end - timedelta(days=days)
    q = {
        "cpu": f"sum(rate(container_cpu_usage_seconds_total{{{sel}}}[5m]))",
        "memory": f"sum(container_memory_working_set_bytes{{{sel}}}) / 1073741824",
        "requests": f"sum(rate(http_requests_total{{{sel}}}[5m]))",
    }
    cpu = fetch_range(base_url, q["cpu"], start, end, token)
    if cpu.empty:
        raise RuntimeError("Prometheus returned no CPU data for these pods. Check the namespace and selector.")
    wl = cpu.rename(columns={"value": "cpu"})
    for key in ("memory", "requests"):
        try:
            part = fetch_range(base_url, q[key], start, end, token)
        except RuntimeError:
            part = pd.DataFrame(columns=["time", "value"])
        if not part.empty:
            wl = wl.merge(part.rename(columns={"value": key}), on="time", how="left")
    return wl.sort_values("time").ffill().bfill().reset_index(drop=True)
