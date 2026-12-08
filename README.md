# ☁️ AI-Driven Intelligent Cloud Resource Allocation and Predictive Autoscaling

A working prototype that allocates cloud resources (Kubernetes pods) using AI:

1. **Predicts** future CPU, memory and request rate (Gradient-Boosted Trees + conformal prediction interval)
2. **Scales before the spike** (predictive autoscaling) instead of waiting for high CPU
3. **Learns the cost vs SLA trade-off** with Reinforcement Learning (Q-learning)
4. **Detects anomalies** such as traffic spikes, runaway CPU and memory leaks (Robust Covariance / MCD)
5. **Explains every decision** ("Scale Up 14 → 19 because predicted CPU is 96%, SLA at risk ...")
6. **What-if simulation** ("what if traffic grows 30%?") without touching the live cluster
7. **Cost optimization**: current vs recommended resources, monthly and yearly savings

## Run it

```bash
pip install -r requirements.txt
streamlit run app_v3.py --server.port 8503
```
Open http://localhost:8503. For the full technical dashboard (8 tabs) run `streamlit run app.py`
instead; it opens at http://localhost:8501.

### Dashboard v4 (new features)

```bash
streamlit run app_v4.py --server.port 8504
```
Open http://localhost:8504. On top of v3 it adds:

| Feature | What it shows |
|---|---|
| 🎬 Live control room | Replays a day minute by minute: fixed servers vs normal autoscaling vs our AI, side by side |
| 🔍 Why the AI predicts | Permutation importance: which clues (yesterday, last week, time of day, recent trend) drive the forecast |
| 🚨 Alert feed | Each anomaly with what the AI did about it and what an engineer should check |
| ☁️ Best cloud | Monthly bill on AWS, Azure and GCP, plus an on-demand base + spot burst plan |
| 🌱 Green AI | Energy and CO₂ per method and per region (Cloud Carbon Footprint method) |
| 📄 PDF report | One-click results report (costs, clouds, carbon, decisions, alerts) |
| 📡 Data sources | Built-in situations, your own CSV, or live metrics from Prometheus / Kubernetes |

Cloud prices and carbon coefficients are approximate public figures and can be edited in the dashboard.

### Dashboard v5 (realistic, Indian setting)

```bash
streamlit run app_v5.py --server.port 8505
```
Open http://localhost:8505. Same pages as v4, made more realistic:

| Change | Details |
|---|---|
| 🌐 Real traffic | Hourly page views of Hindi Wikipedia by real users (9 Nov to 7 Dec 2026, public Wikimedia API, saved in `data/`), in Indian time |
| 🇮🇳 Indian events | Diwali sale (online shop), IPL match nights (streaming app), board-exam results day (results website) |
| 🖥️ Real server size | Pods of 2 vCPU / 4 GB (AWS c6i.large size) that take 10 minutes to start (new node + image pull + warm-up) |
| ₹ Indian prices | All costs in rupees; AWS Mumbai, Azure Central India, Google Cloud Mumbai |

On the real Wikipedia traffic the AI is 12% cheaper than normal autoscaling but slow slightly more often
(2.0% vs 0.2% of the time), because that traffic is smooth. On the event days it is both cheaper and faster.

### Live Prometheus on your own computer (no Docker needed)

The dashboard's **📡 Live Prometheus** option reads CPU, memory and request history from a Prometheus server
with real PromQL queries. To run one locally on Windows:

1. Download Prometheus for Windows (`prometheus-<version>.windows-amd64.zip` from the official
   [releases page](https://github.com/prometheus/prometheus/releases)) and put `prometheus.exe` and
   `promtool.exe` in the `prometheus/` folder.
2. Load 28 days of history: `python tools/prometheus_history.py`. It takes real hourly Hindi Wikipedia traffic,
   turns it into the metrics a Kubernetes website reports (`container_cpu_usage_seconds_total`,
   `container_memory_working_set_bytes`, `http_requests_total` for pods `web-1..3` in namespace `default`),
   moves the timestamps so the history ends now, and imports it with Prometheus's own backfill tool
   (`promtool tsdb create-blocks-from openmetrics`). A new cluster would need weeks to collect this much history.
3. Start it:
   ```bash
   cd prometheus
   prometheus.exe --config.file=prometheus.yml --storage.tsdb.path=data --storage.tsdb.retention.time=90d --web.listen-address=127.0.0.1:9090
   ```
4. In the dashboard pick **📡 Live Prometheus**, keep the defaults (`http://localhost:9090`, `default`,
   `pod=~"web-.*"`, 28 days) and press **Fetch**.

Open http://localhost:9090 and try the query `sum(rate(container_cpu_usage_seconds_total{pod=~"web-.*"}[5m]))`
to see the same data as a Prometheus graph.

## Run with Docker

```bash
docker compose up --build
```
Open http://localhost:8501. To run the full technical dashboard instead of the easy one, set
`APP_FILE: app.py` in `docker-compose.yml`.

## Deploy to Kubernetes

The `k8s/` folder has the manifests:

| File | What it does |
|---|---|
| `namespace.yaml` | Own namespace `ai-cloud-allocator` |
| `deployment.yaml` | Runs the dashboard pod with CPU/memory requests and limits, readiness and liveness probes |
| `service.yaml` | Exposes it on port 8501 (LoadBalancer, sticky sessions for Streamlit) |
| `hpa.yaml` | Standard CPU-based HorizontalPodAutoscaler (1 to 5 pods), the reactive baseline the AI is compared with |

On Docker Desktop with Kubernetes enabled:
```bash
docker build -t ai-cloud-allocator:latest .
kubectl apply -f k8s/
kubectl get pods -n ai-cloud-allocator
```
Then open http://localhost:8501. The HPA needs `metrics-server` installed in the cluster.

## Results (built-in e-commerce scenario, 7 unseen test days)

| Autoscaler | Monthly cost | SLA breaches | Avg CPU utilization |
|---|---|---|---|
| Static (peak provisioning) | $5,328 | 0.4% | 34% |
| Reactive (Kubernetes-HPA style) | $3,263 | 4.3% | 56% |
| AI Forecast | $2,975 | 1.9% | 61% |
| **AI Forecast + RL** | **$2,906** | 2.3% | 62% |

Anomaly detection found 26 of 27 injected anomalies across 9 scenario/seed runs, each with the correct type.

## Project structure

```
app_v5.py            Dashboard v5: v4 made realistic (real traffic, Indian events, real pod size, Rs prices)
app_v4.py            Dashboard v4: v3 + live 3-way replay, alerts, multi-cloud, carbon, PDF report, CSV/Prometheus
app_v3.py            Easy-to-read dashboard: guided pages, Next/Back buttons, dark mode switch
app_v2.py            Earlier version of the easy dashboard
app.py               Full technical dashboard (8 tabs)
Dockerfile           Container image; docker-compose.yml runs it
k8s/                 Kubernetes manifests (Deployment, Service, HPA)
core/simulator.py    Workload generator, Kubernetes-style cluster simulator, latency model, baseline autoscalers
core/ai_models.py    Forecaster, conformal calibration, predictive policy, Q-learning agent, HPA stabilizer
core/anomaly.py      Robust-covariance anomaly detector + validation against injected anomalies
core/pipeline.py     End-to-end experiment, explainable decisions, what-if engine
core/extras.py       Multi-cloud + spot pricing, carbon footprint, PDF report
core/prometheus.py   Reads real CPU / memory / request metrics from Prometheus
core/india.py        v5: Indian events, real-world pod size and Rs prices, real Wikipedia traffic loader
data/                Real hourly Hindi Wikipedia page views (source and licence in data/README.md)
```

## Method

* **Data split:** train forecasters on days 1-14 → calibrate the interval and train RL on days 15-21 →
  test everything on days 22-28, which the models never saw.
* **Cluster model:** new servers (pods) take a few minutes to start and cost money while starting.
  The busier the servers, the slower the website (`response time = 60 ms / (1 - how busy)`).
  A "slow moment" (SLA breach) is when work is dropped, pages are too slow, or memory runs out.
* **Baselines:** static peak provisioning, and a reactive threshold autoscaler (+2 pods above the max
  utilization, −1 pod below 40%, 15-minute cooldown).
* **Your own data:** upload a CSV with a `cpu` column (vCPU per 5 minutes, at least 8 days). `requests` and
  `memory` columns are optional.

## Production mapping

| Prototype | Production |
|---|---|
| Cluster simulator | Kubernetes / AWS EKS |
| Metrics series | Prometheus + CloudWatch |
| Decision engine output | HPA / KEDA / `kubectl scale` / EC2 Auto Scaling |
| Streamlit dashboard | Grafana / React frontend over a FastAPI service |
