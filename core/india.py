"""Realistic Indian setting for the v5 dashboard.

* Server size, start-up time and prices of a real Kubernetes app in AWS Mumbai.
* Indian traffic events: Diwali sale, IPL match nights, board-exam results day.
* Real internet traffic: hourly Hindi Wikipedia page views (Wikimedia public API),
  saved in data/ so the demo works offline.
"""
import os

import numpy as np
import pandas as pd

from .simulator import STEP_MIN, STEPS_PER_DAY, REQ_PER_VCPU

# ---- one Kubernetes pod = one AWS c6i.large-size VM (2 vCPU, 4 GB) in Mumbai --------
POD_CPU, POD_MEM = 2, 4
PRICE_HR_USD = 0.090        # approx. on-demand price of a 2 vCPU / 4 GB VM in ap-south-1
BOOT_STEPS = 2              # 10 min: Kubernetes adds a new node + image pull + app warm-up
INR_PER_USD = 88            # approximate exchange rate used for display

# multi-cloud prices for the same 2 vCPU / 4 GB server in Indian regions, Rs per hour (approx.)
CLOUDS_IN = {
    "AWS":   {"vm": "c6i.large · Mumbai",              "on_demand": 7.9, "spot": 3.1, "color": "#F59E0B"},
    "Azure": {"vm": "F2s v2 · Central India (Pune)",   "on_demand": 7.5, "spot": 1.8, "color": "#3B82F6"},
    "GCP":   {"vm": "e2-custom 2 vCPU 4 GB · Mumbai",  "on_demand": 5.6, "spot": 1.8, "color": "#10B981"},
}

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
WIKI_FILE = os.path.join(DATA_DIR, "hindi_wikipedia_hourly_views.csv")


def inr(x, dec=0):
    """Indian digit grouping: 1234567 -> Rs 12,34,567."""
    neg = x < 0
    x = abs(float(x))
    whole = int(round(x)) if dec == 0 else int(x)
    s = str(whole)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    if dec:
        s += f"{x - whole:.{dec}f}"[1:]
    return ("-" if neg else "") + "₹" + s


# --------------------------------------------------------------------------
# Indian traffic events
# --------------------------------------------------------------------------
EVENTS = {
    "🪔 Diwali sale (online shop)": "diwali",
    "🏏 IPL match nights (streaming app)": "ipl",
    "📝 Board exam results day (results website)": "results",
}
START = {"diwali": "2026-10-13", "ipl": "2026-04-28", "results": "2026-04-17"}


def _ist_daily(hour, kind):
    """Share of the day's peak traffic, by hour of day in India (IST)."""
    g = lambda c, w: np.exp(-((hour - c) / w) ** 2)
    if kind == "ipl":       # streaming: quiet by day, huge evenings during matches
        return 0.10 + 0.20 * g(13, 3) + 0.35 * g(21, 2.2)
    if kind == "results":   # education site: office/college hours
        return 0.08 + 0.55 * g(11.5, 3) + 0.30 * g(17, 2.5) + 0.15 * g(21, 1.8)
    # shopping: lunch-time browsing and a big after-dinner peak
    return 0.08 + 0.40 * g(13, 2.5) + 0.25 * g(17, 2) + 0.55 * g(21.5, 1.8)


def generate_india(kind="diwali", seed=42, days=28):
    rng = np.random.default_rng(seed)
    n = days * STEPS_PER_DAY
    t = np.arange(n)
    hour = (t % STEPS_PER_DAY) * STEP_MIN / 60
    times = pd.date_range(START[kind], periods=n, freq=f"{STEP_MIN}min")
    dow = times.dayofweek.to_numpy()

    def at(day, hr):
        return day * STEPS_PER_DAY + int(hr * 60 // STEP_MIN)

    shape = _ist_daily(hour, kind)
    if kind == "diwali":
        weekend = np.where(dow >= 5, 1.20, 1.0)      # people shop more at weekends
    elif kind == "results":
        weekend = np.where(dow >= 5, 0.70, 1.0)
    else:
        weekend = np.ones(n)
    traffic = 4 + 36 * shape * weekend * (1 + 0.10 * t / n)
    label = np.array([""] * n, dtype=object)

    if kind == "ipl":
        # one match every evening 19:30-23:00; weekend double-headers at 15:30
        for d in range(days):
            day_dow = times[d * STEPS_PER_DAY].dayofweek
            matches = [(19.5, 3.5, 1.0)] + ([(15.5, 3.5, 0.55)] if day_dow >= 5 else [])
            for hr, dur_h, size in matches:
                s, dur = at(d, hr), int(dur_h * 60 / STEP_MIN)
                if s + dur >= n:
                    continue
                prof = np.ones(dur)
                prof[:3] = np.linspace(0.3, 1, 3)
                mid = dur // 2                        # innings break: everyone opens the app
                prof[mid - 2:mid + 2] *= 1.25
                prof[-6:] *= 1.15                     # last overs
                traffic[s:s + dur] += 26 * size * prof * rng.uniform(0.85, 1.15)
        s = at(days - 2, 19.5)                        # the FINAL: far bigger crowd than usual
        dur = 42
        traffic[s:s + dur] += 30 * np.concatenate([np.linspace(0.4, 1, 6), np.ones(dur - 6)])
        label[s:s + 8] = "Traffic spike"
    elif kind == "diwali":
        for day in (days - 20, days - 19):            # Dussehra sale two weeks earlier (AI learns from it)
            s = at(day, 0)
            traffic[s:s + STEPS_PER_DAY] *= 1.5
            traffic[s:s + 18] += 30 * np.exp(-np.arange(18) / 6)
        for day in (days - 6, days - 5, days - 4):    # 3-day Diwali sale in the test week
            s = at(day, 0)
            traffic[s:s + STEPS_PER_DAY] *= 1.7
        s = at(days - 6, 0)                           # midnight "sale is live" rush
        traffic[s:s + 18] += 45 * np.exp(-np.arange(18) / 6)
        label[s:s + 8] = "Traffic spike"
        s = at(days - 1, 18)                          # Diwali night: everyone is celebrating
        traffic[s:s + 60] *= 0.55
    elif kind == "results":
        s = at(days - 3, 11)                          # results announced at 11:00
        dur = 48
        traffic[s:s + dur] += 75 * np.exp(-np.arange(dur) / 14) * np.concatenate([[0.5], np.ones(dur - 1)])
        label[s:s + 10] = "Traffic spike"

    # sticky noise + short random bursts (notifications, bots, retries)
    noise = np.zeros(n)
    eps = rng.normal(0, 0.9, n)
    for i in range(1, n):
        noise[i] = 0.9 * noise[i - 1] + eps[i]
    traffic = traffic + noise
    for _ in range(days * 2):
        s = rng.integers(0, n - 14)
        dur = int(rng.integers(4, 12))
        traffic[s:s + dur] += rng.uniform(3, 8) * np.hanning(dur)

    # CDN / payment-gateway outage: visitors suddenly vanish for 30 min
    s = at(days - 2, 16)
    traffic[s:s + 6] *= 0.3
    label[s:s + 6] = "Traffic drop"

    traffic = np.clip(traffic, 1.5, None)
    requests = traffic * REQ_PER_VCPU * (1 + rng.normal(0, 0.02, n))
    cpu = traffic.copy()
    s = at(days - 6, 10)                              # stuck cron job / runaway process
    cpu[s:s + 9] += 12
    label[s:s + 9] = "Abnormal CPU"

    cache = 6 * (((t - at(0, 3)) % STEPS_PER_DAY) / STEPS_PER_DAY)
    memory = 5 + 0.9 * traffic + cache + rng.normal(0, 0.4, n)
    s = at(days - 3, 2)                               # memory leak until the 05:00 restart
    memory[s:s + 36] += np.linspace(0, 30, 36)
    label[s:s + 36] = "Memory spike"

    return pd.DataFrame({"time": times, "cpu": cpu.round(2), "requests": requests.round(1),
                         "memory": memory.round(2), "injected": label})


# --------------------------------------------------------------------------
# Real traffic: Hindi Wikipedia hourly page views
# --------------------------------------------------------------------------
WIKI_PROJECTS = {
    "Hindi Wikipedia": "hi.wikipedia",
    "English Wikipedia": "en.wikipedia",
    "Tamil Wikipedia": "ta.wikipedia",
    "Bengali Wikipedia": "bn.wikipedia",
    "Marathi Wikipedia": "mr.wikipedia",
}


def fetch_wikipedia(project="hi.wikipedia", days=28, timeout=90):
    """Download the latest real hourly page views (human users) from the public Wikimedia API.

    Returns a DataFrame with columns time_utc, views. Raises RuntimeError on any problem.
    """
    import json
    from datetime import datetime, timedelta, timezone
    from urllib.request import Request, urlopen

    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0) - timedelta(hours=3)
    start = end - timedelta(days=days)
    url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{project}/all-access/user/hourly/"
           f"{start:%Y%m%d%H}/{end:%Y%m%d%H}")
    try:
        req = Request(url, headers={"User-Agent": "ai-cloud-allocator-student-project/1.0",
                                    "Accept": "application/json"})
        with urlopen(req, timeout=timeout) as resp:
            items = json.loads(resp.read().decode("utf-8")).get("items", [])
    except Exception as exc:                       # no internet, timeout, API down ...
        raise RuntimeError(f"Could not download from Wikimedia: {exc}") from exc
    if len(items) < 10 * 24:
        raise RuntimeError(f"Wikimedia returned only {len(items)} hours of data")
    return pd.DataFrame({"time_utc": pd.to_datetime([x["timestamp"] for x in items], format="%Y%m%d%H"),
                         "views": [int(x["views"]) for x in items]})


def load_wikipedia(seed=42, peak_cpu=55, raw=None):
    """Real hourly page views -> 5-minute workload.

    Wikimedia publishes views per hour (UTC). We convert to Indian time, spread
    each hour smoothly over 5-minute steps (shape-preserving interpolation) with
    small noise, and size the app so the busiest hour needs `peak_cpu` vCPU.
    The day-to-day and hour-to-hour pattern is 100% real.
    """
    if raw is None:
        raw = pd.read_csv(WIKI_FILE, parse_dates=["time_utc"])
    s = raw.set_index(raw["time_utc"] + pd.Timedelta(hours=5, minutes=30))["views"].astype(float)
    s.index.name = "time"
    fine = s.resample(f"{STEP_MIN}min").asfreq()
    fine = fine.interpolate("pchip").ffill().bfill()
    rng = np.random.default_rng(seed)
    noise = np.zeros(len(fine))
    eps = rng.normal(0, 0.015, len(fine))
    for i in range(1, len(fine)):
        noise[i] = 0.8 * noise[i - 1] + eps[i]
    views = fine.to_numpy() * (1 + noise)
    req = views / 3600                                 # page views per second
    cpu = peak_cpu * views / views.max()
    rng2 = np.random.default_rng(seed + 1)
    t = np.arange(len(views))
    cache = 6 * ((t % STEPS_PER_DAY) / STEPS_PER_DAY)
    memory = 5 + 0.9 * cpu + cache + rng2.normal(0, 0.4, len(views))
    return pd.DataFrame({"time": fine.index, "cpu": cpu.round(2), "requests": req.round(1),
                         "memory": memory.round(2), "injected": ""})
