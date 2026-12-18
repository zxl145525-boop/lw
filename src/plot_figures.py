# -*- coding: utf-8 -*-
"""Fig.7-14 auto plotting for the Deng2025 reproduction.

Reads machine-readable metrics from outputs/ and renders 8 figures matching
the paper's Fig numbering:
  Fig.7  reward curves (comm vs no-comm), mean +/- std
  Fig.8  production amount and transaction revenue
  Fig.9  inventory level and opportunity cost
  Fig.10 daily transaction trend (30 days)
  Fig.11 Jain fairness boxplots: Static / Random / comm-disabled / comm-enabled
  Fig.12 Market I / II curves
  Fig.13 seven welfare scenarios (bar)
  Fig.14 distributor selection heatmaps (30 days x 2 markets x 2 settings)

Dual backend: matplotlib when available, otherwise a dependency-free SVG
writer so the pipeline always produces output.  Smoke-test data is labelled.
"""
from __future__ import annotations

import json, math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except Exception:
    HAS_MPL = False

LABELS = ["HPB", "MPB", "LPB"]


def load(name, default=None):
    p = OUT / name
    if not p.exists():
        return default
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return default


def series(metrics, key):
    d = metrics.get("daily_metrics", {}) if isinstance(metrics, dict) else {}
    return d.get(key, [])


# ---------------- matplotlib backend ----------------
def _save_mpl(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


def mpl_all(full, figdata, welfare):
    en = full.get("communication_enabled", {}) if full else {}
    dis = full.get("communication_disabled", {}) if full else {}
    base = full.get("baselines", {}) if full else {}

    # Fig.7 reward curves
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for data, label, color in ((en, "communication enabled", "tab:red"),
                               (dis, "communication disabled", "tab:blue")):
        log = data.get("training_log", [])
        xs = [r.get("episode", i) for i, r in enumerate(log)]
        ys = [r.get("reward", 0.0) for r in log]
        if xs:
            ax.plot(xs, ys, label=label, color=color, lw=1.6)
            if len(ys) >= 5:
                import numpy as np
                w = max(3, len(ys) // 10)
                sm = np.convolve(ys, np.ones(w) / w, mode="valid")
                ax.plot(xs[w - 1:], sm, color=color, lw=2.4, alpha=0.85)
    ax.set_xlabel("Episode"); ax.set_ylabel("Average reward")
    ax.set_title("Fig.7 Reward: communication on/off")
    ax.legend(); ax.grid(alpha=0.25)
    _save_mpl(fig, "fig07_reward.png")

    # Fig.8 production & transaction
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in ((axes[0], "production", "Production amount"),
                           (axes[1], "sales", "Transaction volume")):
        for data, label, color in ((en, "comm", "tab:red"), (dis, "no-comm", "tab:blue")):
            ys = series(data, key)
            if ys:
                ax.plot(range(1, len(ys) + 1), ys, label=label, color=color, lw=1.3)
        ax.set_xlabel("Day"); ax.set_ylabel(title); ax.set_title("Fig.8 " + title)
        ax.legend(); ax.grid(alpha=0.25)
    _save_mpl(fig, "fig08_production_sales.png")

    # Fig.9 inventory & opportunity cost
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in ((axes[0], "inventory", "Inventory level"),
                           (axes[1], "opportunity_cost", "Opportunity cost")):
        for data, label, color in ((en, "comm", "tab:red"), (dis, "no-comm", "tab:blue")):
            ys = series(data, key)
            if ys:
                ax.plot(range(1, len(ys) + 1), ys, label=label, color=color, lw=1.3)
        ax.set_xlabel("Day"); ax.set_ylabel(title); ax.set_title("Fig.9 " + title)
        ax.legend(); ax.grid(alpha=0.25)
    _save_mpl(fig, "fig09_inventory_opportunity.png")

    # Fig.10 daily transaction trend
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for data, label, color in ((en, "comm", "tab:red"), (dis, "no-comm", "tab:blue")):
        ys = series(data, "sales")
        if ys:
            ax.plot(range(1, len(ys) + 1), ys, label=label, color=color, lw=1.5)
    ax.set_xlabel("Day"); ax.set_ylabel("Sales")
    ax.set_title("Fig.10 Daily transaction trend"); ax.legend(); ax.grid(alpha=0.25)
    _save_mpl(fig, "fig10_daily_trend.png")

    # Fig.11 fairness boxplots (four methods)
    fig, ax = plt.subplots(figsize=(7, 4.4))
    box = []
    for name in ("static", "random"):
        box.append(base.get(name, {}).get("values", []))
    box.append(en.get("episode_fairness", []))
    box.append(dis.get("episode_fairness", []))
    names = ["Static", "Random", "Comm-disabled", "Comm-enabled"]
    data = [b for b in box if b]
    labels = [n for b, n in zip(box, names) if b]
    if data:
        try:  # matplotlib >= 3.9 renamed `labels` to `tick_labels`
            ax.boxplot(data, tick_labels=labels)
        except TypeError:
            ax.boxplot(data, labels=labels)
    ax.set_ylabel("Jain fairness"); ax.set_title("Fig.11 Fairness: four methods")
    ax.grid(axis="y", alpha=0.25)
    _save_mpl(fig, "fig11_fairness_box.png")

    # Fig.12 market curves
    fig, ax = plt.subplots(figsize=(7, 4.4))
    if figdata:
        for m, color in (("I", "tab:green"), ("II", "tab:orange")):
            ys = figdata.get("market_prices", {}).get(m, [])
            if ys:
                ax.plot(range(1, len(ys) + 1), ys, label=f"Market {m}", color=color, lw=1.6)
    ax.set_xlabel("Day"); ax.set_ylabel("Price")
    ax.set_title("Fig.12 Market I / II"); ax.legend(); ax.grid(alpha=0.25)
    _save_mpl(fig, "fig12_markets.png")

    # Fig.13 welfare scenarios
    fig, ax = plt.subplots(figsize=(8, 4.4))
    if welfare:
        rows = welfare if isinstance(welfare, list) else welfare.get("rows", [])
        ms = sorted({r.get("market", "") for r in rows})
        if ms:
            import numpy as np
            sc = sorted({int(r.get("scenario", 0)) for r in rows})
            x = np.arange(len(sc)); w = 0.35
            for i, m in enumerate(ms):
                vals = []
                for s in sc:
                    r = next((q for q in rows if q.get("market") == m and int(q.get("scenario", 0)) == s), {})
                    vals.append(r.get("welfare_ratio", r.get("welfare_c_rnn", 0.0)))
                ax.bar(x + (i - len(ms) / 2 + 0.5) * w, vals, w, label=f"Market {m}")
            ax.set_xticks(x); ax.set_xticklabels([f"S{s}" for s in sc])
    ax.set_ylabel("Welfare ratio"); ax.set_title("Fig.13 Seven welfare scenarios")
    ax.legend(); ax.grid(axis="y", alpha=0.25)
    _save_mpl(fig, "fig13_welfare.png")

    # Fig.14 selection heatmaps
    if figdata:
        traj = figdata.get("selection_trajectory", {})
        keys = [k for k in ("I_comm", "I_nocomm", "II_comm", "II_nocomm") if k in traj]
        if keys:
            fig, axes = plt.subplots(2, 2, figsize=(11, 5.5))
            for ax, k in zip(axes.ravel(), keys):
                ch = traj[k].get("choices", [])
                if ch:
                    img = [[1.0 if c == tier else 0.0 for c in ch] for tier in range(3)]
                    ax.imshow(img, aspect="auto", cmap="Blues", interpolation="nearest")
                    ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
                    ax.set_title("Fig.14 " + k)
            _save_mpl(fig, "fig14_selection_heatmap.png")
    return True


# ---------------- SVG backend (dependency free) ----------------
def _svg_header(w, h, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">'
            f'<rect width="100%" height="100%" fill="#ffffff"/>'
            f'<text x="16" y="26" font-family="sans-serif" font-size="16" fill="#1f2937">{title}</text>')


def _svg_line(xs, ys, x0, y0, w, h, ymin, ymax, color, label=""):
    if not ys or ymax <= ymin:
        return ""
    pts = []
    n = len(ys)
    for i, y in enumerate(ys):
        px = x0 + (w * i / max(1, n - 1))
        py = y0 + h - h * (float(y) - ymin) / (ymax - ymin)
        pts.append(f"{px:.1f},{py:.1f}")
    return (f'<polyline points="{" ".join(pts)}" fill="none" stroke="{color}" stroke-width="2"/>' +
            (f'<text x="{x0+w+8}" y="{y0+14}" font-family="sans-serif" font-size="11" fill="{color}">{label}</text>' if label else ""))


def svg_all(full, figdata, welfare):
    en = full.get("communication_enabled", {}) if full else {}
    dis = full.get("communication_disabled", {}) if full else {}

    def write(name, title, series_list, ylabel=""):
        s = _svg_header(760, 380, title)
        ys_all = [v for _, v, _ in series_list for v in v]
        ymin = min(ys_all) if ys_all else 0.0
        ymax = max(ys_all) if ys_all else 1.0
        if ymax - ymin < 1e-9: ymax = ymin + 1.0
        s += f'<text x="16" y="46" font-family="sans-serif" font-size="11" fill="#6b7280">{ylabel}</text>'
        s += f'<line x1="60" y1="340" x2="700" y2="340" stroke="#9ca3af"/>'
        s += f'<line x1="60" y1="60" x2="60" y2="340" stroke="#9ca3af"/>'
        for label, ys, color in series_list:
            s += _svg_line(list(range(len(ys))), ys, 60, 60, 640, 280, ymin, ymax, color, label)
        s += "</svg>"
        (FIG / name).write_text(s, encoding="utf-8")

    reward_en = [r.get("reward", 0.0) for r in en.get("training_log", [])]
    reward_dis = [r.get("reward", 0.0) for r in dis.get("training_log", [])]
    write("fig07_reward.svg", "Fig.7 Reward: communication on/off",
          [("comm", reward_en, "#dc2626"), ("no-comm", reward_dis, "#2563eb")], "Average reward")
    write("fig08_production_sales.svg", "Fig.8 Production and sales",
          [("comm sales", series(en, "sales"), "#dc2626"),
           ("no-comm sales", series(dis, "sales"), "#2563eb")], "Transaction volume")
    write("fig09_inventory_opportunity.svg", "Fig.9 Inventory and opportunity cost",
          [("comm inv", series(en, "inventory"), "#dc2626"),
           ("no-comm inv", series(dis, "inventory"), "#2563eb")], "Inventory level")
    write("fig10_daily_trend.svg", "Fig.10 Daily transaction trend",
          [("comm", series(en, "sales"), "#dc2626"),
           ("no-comm", series(dis, "sales"), "#2563eb")], "Sales")
    # Fig.11 fairness as bar of means
    base = full.get("baselines", {}) if full else {}
    means = [base.get("static", {}).get("mean", 0.0), base.get("random", {}).get("mean", 0.0),
             (sum(dis.get("episode_fairness", [])) / max(1, len(dis.get("episode_fairness", [])))),
             (sum(en.get("episode_fairness", [])) / max(1, len(en.get("episode_fairness", []))))]
    s = _svg_header(760, 380, "Fig.11 Fairness: four methods (mean Jain)")
    names = ["Static", "Random", "Comm-dis", "Comm-en"]
    for i, (nm, v) in enumerate(zip(names, means)):
        x = 80 + i * 170; hgt = max(4, float(v) * 260)
        s += f'<rect x="{x}" y="{340-hgt:.1f}" width="90" height="{hgt:.1f}" fill="#4f46e5"/>'
        s += f'<text x="{x}" y="360" font-family="sans-serif" font-size="11" fill="#374151">{nm}</text>'
        s += f'<text x="{x}" y="{334-hgt:.1f}" font-family="sans-serif" font-size="11" fill="#374151">{v:.3f}</text>'
    s += "</svg>"; (FIG / "fig11_fairness_box.svg").write_text(s, encoding="utf-8")
    # Fig.12
    if figdata:
        s = _svg_header(760, 380, "Fig.12 Market I / II")
        for m, color in (("I", "#059669"), ("II", "#ea580c")):
            ys = figdata.get("market_prices", {}).get(m, [])
            vals = [float(v) for v in ys]
            lo, hi = (min(vals), max(vals)) if vals else (0.0, 1.0)
            if hi - lo < 1e-9: hi = lo + 1.0
            s += _svg_line(list(range(len(vals))), vals, 60, 60, 640, 280, lo, hi, color, f"Market {m}")
        s += "</svg>"; (FIG / "fig12_markets.svg").write_text(s, encoding="utf-8")
    # Fig.13
    s = _svg_header(760, 380, "Fig.13 Seven welfare scenarios")
    if welfare:
        rows = welfare if isinstance(welfare, list) else welfare.get("rows", [])
        for i, r in enumerate(rows[:14]):
            v = float(r.get("welfare_ratio", r.get("welfare_c_rnn", 0.0)))
            x = 50 + i * 50; hgt = max(3, v * 260)
            s += f'<rect x="{x}" y="{340-hgt:.1f}" width="34" height="{hgt:.1f}" fill="#0891b2"/>'
            s += f'<text x="{x}" y="358" font-family="sans-serif" font-size="9" fill="#374151">{r.get("market","")}{r.get("scenario","")}</text>'
    s += "</svg>"; (FIG / "fig13_welfare.svg").write_text(s, encoding="utf-8")
    # Fig.14 heatmaps
    if figdata:
        traj = figdata.get("selection_trajectory", {})
        for k, v in traj.items():
            ch = v.get("choices", [])
            cols = ["#93c5fd" if c == 0 else "#60a5fa" if c == 1 else "#1d4ed8" for c in ch]
            s = _svg_header(760, 200, "Fig.14 Selection " + k)
            for i, c in enumerate(cols):
                x = 60 + i * (640 / max(1, len(ch)))
                s += f'<rect x="{x:.1f}" y="70" width="{640/max(1,len(ch)):.1f}" height="60" fill="{c}"/>'
            s += f'<text x="60" y="160" font-family="sans-serif" font-size="11" fill="#374151">HPB / MPB / LPB by day</text></svg>'
            (FIG / f"fig14_{k}.svg").write_text(s, encoding="utf-8")
    return True


def main():
    full = load("full_reproduction_results.json")
    figdata = load("figure_data.json")
    welfare = load("welfare_scenarios.json")
    if not full and not figdata:
        print("[warn] no metrics found; run --mode full first")
    smoke = bool(figdata and figdata.get("is_smoke_placeholder"))
    if HAS_MPL:
        mpl_all(full, figdata, welfare)
        backend = "matplotlib"
    else:
        svg_all(full, figdata, welfare)
        backend = "svg-fallback"
    files = sorted(p.name for p in FIG.iterdir())
    print(json.dumps({"backend": backend, "smoke_placeholder": smoke,
                      "figures": files, "dir": str(FIG)}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
