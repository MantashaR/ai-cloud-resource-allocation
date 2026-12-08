"""Extra analyses for the v4 dashboard: multi-cloud cost, spot savings,
carbon footprint and a downloadable PDF report.

All prices and energy coefficients are approximate public figures and can be
changed from the dashboard. They are estimates for comparison, not quotes.
"""
import io
from datetime import datetime

import numpy as np
import pandas as pd

from .simulator import STEP_MIN

# --------------------------------------------------------------------------
# Multi-cloud prices: a comparable 4 vCPU / 8 GB Linux VM, USD per hour,
# US region, approximate list prices (on-demand and spot).
# --------------------------------------------------------------------------
CLOUDS = {
    "AWS":   {"vm": "c6i.xlarge",          "on_demand": 0.170, "spot": 0.065, "color": "#F59E0B"},
    "Azure": {"vm": "F4s v2",              "on_demand": 0.169, "spot": 0.036, "color": "#3B82F6"},
    "GCP":   {"vm": "e2-custom (4 vCPU, 8 GB)", "on_demand": 0.110, "spot": 0.035, "color": "#10B981"},
}


def server_hours(df):
    """Server-hours billed in a simulation run (running + starting pods)."""
    return float(df["pods"].sum()) * STEP_MIN / 60


def spot_split(df, base_pct=20):
    """Split the AI's servers into an always-on base (on-demand) and burst (spot).

    The base is the `base_pct` percentile of the pod count: those servers are
    needed almost all the time, so they stay on reliable on-demand VMs. Every
    server above the base only exists during rushes, which the AI predicts, so
    it can be a cheap spot VM. If a spot VM is taken back, the base keeps the
    site running while a replacement starts.
    """
    pods = df["pods"].to_numpy(float)
    base = np.percentile(pods, base_pct)
    on_dem = np.minimum(pods, base)
    burst = pods - on_dem
    h = STEP_MIN / 60
    return float(on_dem.sum() * h), float(burst.sum() * h), float(base)


def cloud_costs(runs, order, names, days, clouds=None, base_pct=20, ai_key=None):
    """Monthly bill of every method on every cloud (+ AI with spot burst)."""
    clouds = clouds or CLOUDS
    month = 30 / days
    rows = []
    for p in order:
        hrs = server_hours(runs[p]) * month
        for c, info in clouds.items():
            rows.append({"Method": names[p], "Cloud": c, "Plan": "On-demand",
                         "Server-hours / month": hrs, "Monthly bill ($)": hrs * info["on_demand"]})
    if ai_key is not None:
        od, burst, base = spot_split(runs[ai_key], base_pct)
        for c, info in clouds.items():
            rows.append({"Method": names[ai_key] + " + spot", "Cloud": c, "Plan": "On-demand base + spot burst",
                         "Server-hours / month": (od + burst) * month,
                         "Monthly bill ($)": (od * info["on_demand"] + burst * info["spot"]) * month})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Carbon footprint (Cloud Carbon Footprint method):
#   power per vCPU = min_W + utilisation * (max_W - min_W)
#   power per GB of memory = 0.392 W, multiplied by the data-centre PUE
#   CO2 = energy (kWh) * grid carbon intensity of the region (kg CO2 / kWh)
# --------------------------------------------------------------------------
VCPU_MIN_W, VCPU_MAX_W, MEM_W_PER_GB, PUE = 0.74, 3.5, 0.392, 1.135
REGIONS = {
    "India (Mumbai)": 0.708,
    "USA (Virginia)": 0.379,
    "Europe (Frankfurt)": 0.338,
    "Sweden (Stockholm)": 0.009,
}
TREE_KG_PER_YEAR = 21.0      # CO2 one mature tree absorbs in a year
CAR_KG_PER_KM = 0.12         # average petrol car
PHONE_KWH = 0.012            # one smartphone full charge


def energy_kwh(df, pod_cpu, pod_mem):
    """Energy used by a run. Idle servers still draw the minimum power."""
    util = df["cpu_util"].clip(0, 1).to_numpy(float)
    run = df["pods_running"].to_numpy(float)
    boot = df["pods_starting"].to_numpy(float)
    w_run = pod_cpu * (VCPU_MIN_W + util * (VCPU_MAX_W - VCPU_MIN_W)) + pod_mem * MEM_W_PER_GB
    w_boot = pod_cpu * VCPU_MIN_W + pod_mem * MEM_W_PER_GB
    watts = (run * w_run + boot * w_boot) * PUE
    return float(watts.sum() * STEP_MIN / 60 / 1000)


def carbon_table(runs, order, names, days, pod_cpu, pod_mem, intensity):
    month = 30 / days
    rows = []
    for p in order:
        kwh = energy_kwh(runs[p], pod_cpu, pod_mem) * month
        rows.append({"key": p, "Method": names[p], "Energy (kWh / month)": kwh,
                     "CO2 (kg / month)": kwh * intensity})
    return pd.DataFrame(rows).set_index("key")


# --------------------------------------------------------------------------
# PDF report
# --------------------------------------------------------------------------
def build_pdf(title, data_name, R, order, names, cloud_df, carbon_df, region, alerts,
              rate=1.0, money=None, cloud_note=None):
    """Return the project report as PDF bytes (uses reportlab).

    rate converts the engine's USD costs into the display currency; money formats an amount
    in that currency. cloud_df is already in the display currency."""
    import re
    money = money or (lambda v: f"${v:,.0f}")
    conv = lambda text: re.sub(r"\$(\d+(?:\.\d+)?)", lambda m: money(float(m.group(1)) * rate)
                               if rate != 1.0 else m.group(0), text)
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                    PageBreak)
    from reportlab.graphics.shapes import Drawing, String
    from reportlab.graphics.charts.barcharts import HorizontalBarChart

    S, C = R["summary"], R["cfg"]
    cost = S["Monthly cost ($)"] * rate
    breach = S["SLA breaches (%)"]
    ai, hpa, static = order[-1], order[1], order[0]

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm, title=title)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#4F46E5"), fontSize=20)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=colors.HexColor("#1F2937"), spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=body, fontSize=8.5, textColor=colors.HexColor("#6B7280"))

    def table(rows, widths=None, head="#4F46E5"):
        t = Table(rows, colWidths=widths, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(head)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F4F6")]),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D1D5DB")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        return t

    el = [Paragraph(title, h1),
          Paragraph(f"Workload: <b>{data_name}</b> &nbsp;|&nbsp; Test period: {R['days']:.0f} unseen days "
                    f"&nbsp;|&nbsp; Generated {datetime.now():%d %b %Y, %I:%M %p}", small),
          Spacer(1, 10)]

    # ---- headline -----------------------------------------------------------
    el.append(Paragraph("1. Key results", h2))
    lines = [
        f"Our AI (forecast + reinforcement learning) costs <b>{money(cost[ai])} per month</b>: "
        f"<b>{100 * (1 - cost[ai] / cost[static]):.0f}% cheaper</b> than fixed servers and "
        f"<b>{100 * (1 - cost[ai] / cost[hpa]):.0f}% cheaper</b> than normal autoscaling (Kubernetes HPA style).",
        f"The website was slow <b>{breach[ai]:.1f}%</b> of the time with our AI, versus "
        f"<b>{breach[hpa]:.1f}%</b> with normal autoscaling.",
        f"Forecast accuracy (CPU, {R['horizon'] * STEP_MIN} min ahead): "
        f"<b>{max(0, 100 - R['forecasts']['cpu']['metrics']['MAPE (%)']):.0f}%</b>.",
    ]
    ae = R["anomaly_eval"]
    if len(ae):
        lines.append(f"Anomaly detection found <b>{int((ae['Detected'] == 'Yes').sum())} of {len(ae)}</b> "
                     f"hidden problems.")
    for ln in lines:
        el.append(Paragraph("&bull; " + ln, body))
    el.append(Spacer(1, 8))
    rows = [["Method", "Monthly bill", "Website slow", "Avg servers", "Avg CPU busy"]]
    for p in order:
        rows.append([names[p], money(cost[p]), f"{breach[p]:.1f}%", f"{S.loc[p, 'Avg pods']:.1f}",
                     f"{S.loc[p, 'Avg CPU util (%)']:.0f}%"])
    el.append(table(rows, [6.2 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm, 2.6 * cm]))

    # bar chart of the monthly bill
    d = Drawing(460, 140)
    bc = HorizontalBarChart()
    bc.x, bc.y, bc.width, bc.height = 150, 10, 290, 115
    bc.data = [[float(cost[p]) for p in order]]
    bc.categoryAxis.categoryNames = [names[p] for p in order]
    bc.categoryAxis.labels.fontSize = 8
    bc.valueAxis.valueMin = 0
    bc.valueAxis.labels.fontSize = 7
    bc.bars[0].fillColor = colors.HexColor("#10B981")
    d.add(bc)
    d.add(String(150, 130, "Monthly server bill", fontSize=9, fillColor=colors.HexColor("#374151")))
    el += [Spacer(1, 6), d]

    # ---- multi-cloud ---------------------------------------------------------
    el.append(Paragraph("2. Multi-cloud cost comparison", h2))
    piv = cloud_df.pivot_table(index="Method", columns="Cloud", values="Monthly bill ($)", sort=False)
    rows = [["Method"] + list(piv.columns)]
    for m, r in piv.iterrows():
        rows.append([m] + [money(v) for v in r.values])
    el.append(table(rows, [7.2 * cm] + [3.2 * cm] * len(piv.columns), head="#0EA5E9"))
    best = cloud_df.loc[cloud_df["Monthly bill ($)"].idxmin()]
    el.append(Paragraph(f"Cheapest option: <b>{best['Method']} on {best['Cloud']}</b> at "
                        f"<b>{money(best['Monthly bill ($)'])} per month</b>. Spot plan: always-needed servers "
                        f"stay on-demand, rush-hour servers run on cheap spot VMs.", body))
    el.append(Paragraph(cloud_note or "Approximate list prices for a 4 vCPU / 8 GB Linux VM; real bills vary by "
                        "region and discounts.", small))

    # ---- carbon --------------------------------------------------------------
    el.append(Paragraph(f"3. Carbon footprint ({region})", h2))
    rows = [["Method", "Energy (kWh / month)", "CO2 (kg / month)"]]
    for _, r in carbon_df.iterrows():
        rows.append([r["Method"], f"{r['Energy (kWh / month)']:,.0f}", f"{r['CO2 (kg / month)']:,.0f}"])
    el.append(table(rows, [7.2 * cm, 4.5 * cm, 4.5 * cm], head="#059669"))
    saved = carbon_df.loc[static, "CO2 (kg / month)"] - carbon_df.loc[ai, "CO2 (kg / month)"]
    el.append(Paragraph(f"Versus fixed servers, our AI avoids about <b>{saved * 12:,.0f} kg of CO2 per year</b>, "
                        f"which is what about <b>{saved * 12 / TREE_KG_PER_YEAR:,.0f} trees</b> absorb in a year.",
                        body))
    el.append(Paragraph("Method: Cloud Carbon Footprint coefficients (0.74 to 3.5 W per vCPU, 0.392 W per GB, "
                        "PUE 1.135) and the region's grid carbon intensity.", small))

    # ---- decisions -----------------------------------------------------------
    el.append(Spacer(1, 6))
    el.append(Paragraph("4. Explainable AI: biggest scaling decisions", h2))
    dec = R["decisions"]
    if len(dec):
        dec = dec.assign(size=(dec["to"] - dec["from"]).abs()).sort_values("size", ascending=False).head(6)
        times = R["wl"]["time"]
        for _, dd in dec.iterrows():
            when = times.iloc[int(dd["t"])].strftime("%a %d %b, %I:%M %p")
            el.append(Paragraph(f"<b>{when}: {dd['action']} {int(dd['from'])} -> {int(dd['to'])} servers</b>", body))
            for reason in dd["reasons"]:
                el.append(Paragraph("&nbsp;&nbsp;&nbsp;- " + conv(reason).replace("->", "to"), small))
            el.append(Spacer(1, 4))

    # ---- alerts --------------------------------------------------------------
    el.append(Paragraph("5. Alerts raised (anomaly detection)", h2))
    if len(alerts):
        rows = [["When", "Problem", "Severity", "What the AI did"]]
        for _, a in alerts.head(10).iterrows():
            rows.append([a["When"], a["Problem"], a["Severity"], Paragraph(a["AI action"], small)])
        el.append(table(rows, [3.6 * cm, 3.0 * cm, 1.8 * cm, 8.0 * cm], head="#DC2626"))
    else:
        el.append(Paragraph("No unusual behaviour was found in the test period.", body))

    # ---- method --------------------------------------------------------------
    el.append(Paragraph("6. How it works", h2))
    for ln in [
        "<b>Predict:</b> Gradient-Boosted Tree forecasters for CPU, memory and requests, with a conformal "
        "safety margin (95% coverage).",
        "<b>Decide:</b> a Q-learning agent picks the target utilisation (how much spare capacity to keep) for "
        "each situation, balancing cost against SLA breaches.",
        "<b>Detect:</b> a Robust Covariance (Minimum Covariance Determinant) model flags unusual traffic, CPU "
        "and memory behaviour.",
        f"<b>Test:</b> {R['days']:.0f} days the AI never saw during training; pods take "
        f"{C['boot_steps'] * STEP_MIN} min to start; SLA = p95 response under {C['max_rt']} ms.",
    ]:
        el.append(Paragraph("&bull; " + ln, body))

    doc.build(el)
    return buf.getvalue()
