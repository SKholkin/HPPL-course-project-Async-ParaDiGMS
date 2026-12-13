"""Generate clean benchmark plots (makespan, Gantt timelines, load imbalance) from bench_mp.py JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "sync": "#64748b",
    "static": "#f59e0b",
    "dynamic": "#10b981",
    "fast_step": "#3b82f6",
    "slow_step": "#ef4444",
}


def _load_records(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def _draw_gantt(
    ax: plt.Axes,
    rec: dict[str, Any],
    title: str,
    *,
    color_by_steps: bool = False,
    xmax_s: float | None = None,
    ref_line_s: float | None = None,
) -> None:
    P = rec["num_workers"]
    events = rec["job_events"]
    steps_vals = sorted({e["num_steps"] for e in events}) if events else []
    slow_step = max(steps_vals) if steps_vals else None

    for ev in events:
        wid = ev["worker_id"]
        start_s = ev["start_ms"] / 1000.0
        dur_s = max((ev["end_ms"] - ev["start_ms"]) / 1000.0, 1e-4)
        if color_by_steps and len(steps_vals) > 1:
            color = COLORS["slow_step"] if ev["num_steps"] == slow_step else COLORS["fast_step"]
        else:
            color = COLORS[rec["mode"]]
        ax.barh(
            y=wid,
            width=dur_s,
            left=start_s,
            height=0.62,
            color=color,
            edgecolor="white",
            linewidth=0.8,
            alpha=0.92,
        )

    if ref_line_s is not None:
        ax.axvline(ref_line_s, color="#059669", linestyle="--", linewidth=1.3, alpha=0.85)

    ax.set_yticks(range(P))
    ax.set_yticklabels([f"W{i}" for i in range(P)])
    ax.invert_yaxis()
    ax.set_xlabel("Time (s)")
    ax.set_title(title, fontsize=10, fontweight="bold")
    if xmax_s is not None:
        ax.set_xlim(0, xmax_s * 1.06)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_scenario1_slowdown(records: list[dict[str, Any]], out_dir: Path) -> Path | None:
    s1 = [r for r in records if r["scenario"] == "slowdown"]
    if not s1:
        return None

    sync_rec = next((r for r in s1 if r["mode"] == "sync"), None)
    factors = sorted({r["slowdown_factor"] for r in s1 if r["mode"] != "sync"})
    static_by_f = {r["slowdown_factor"]: r for r in s1 if r["mode"] == "static"}
    dynamic_by_f = {r["slowdown_factor"]: r for r in s1 if r["mode"] == "dynamic"}

    fig = plt.figure(figsize=(13.5, 5.2), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.15, 1.25], hspace=0.42, wspace=0.26)

    # Left panel: Makespan grouped bar chart across slowdown factors
    ax_bar = fig.add_subplot(gs[:, 0])
    x = np.arange(len(factors))
    width = 0.28

    static_vals = [static_by_f[f]["makespan_ms"] / 1000.0 for f in factors]
    dynamic_vals = [dynamic_by_f[f]["makespan_ms"] / 1000.0 for f in factors]

    b1 = ax_bar.bar(x - width / 2, static_vals, width, label="Static MP", color=COLORS["static"])
    b2 = ax_bar.bar(x + width / 2, dynamic_vals, width, label="Dynamic Async MP", color=COLORS["dynamic"])
    if sync_rec is not None:
        sync_s = sync_rec["makespan_ms"] / 1000.0
        ax_bar.axhline(
            sync_s,
            color=COLORS["sync"],
            linestyle="--",
            linewidth=1.6,
            label=f"Sync (1 proc, no slowdown): {sync_s:.2f}s",
        )

    for i, (sv, dv) in enumerate(zip(static_vals, dynamic_vals)):
        speedup = sv / max(dv, 1e-9)
        ax_bar.text(
            x[i] + width / 2,
            dv + max(static_vals) * 0.02,
            f"{dv:.2f}s\n({speedup:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#065f46",
        )
        ax_bar.text(
            x[i] - width / 2,
            sv + max(static_vals) * 0.02,
            f"{sv:.2f}s",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#92400e",
        )

    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"W0 = {f:.0f}x slower" for f in factors])
    ax_bar.set_ylabel("Makespan (seconds, lower is better)")
    ax_bar.set_title("Scenario 1: Makespan Under Worker 0 Slowdown", fontsize=11, fontweight="bold")
    ax_bar.set_ylim(0, max(static_vals + ([sync_rec["makespan_ms"] / 1000.0] if sync_rec else [0])) * 1.25)
    ax_bar.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Right panels: Gantt timelines for worst slowdown factor
    max_f = max(factors)
    st_max = static_by_f[max_f]
    dy_max = dynamic_by_f[max_f]
    xmax_s = max(st_max["makespan_ms"], dy_max["makespan_ms"]) / 1000.0
    dy_end_s = dy_max["makespan_ms"] / 1000.0

    ax_g1 = fig.add_subplot(gs[0, 1])
    _draw_gantt(
        ax_g1,
        st_max,
        f"Static MP (W0={max_f:.0f}x) — Makespan {st_max['makespan_ms']/1000:.2f}s (fast workers idle!)",
        xmax_s=xmax_s,
        ref_line_s=dy_end_s,
    )
    ax_g2 = fig.add_subplot(gs[1, 1])
    _draw_gantt(
        ax_g2,
        dy_max,
        f"Dynamic Async MP (W0={max_f:.0f}x) — Makespan {dy_max['makespan_ms']/1000:.2f}s (jobs={dy_max['per_worker_jobs']})",
        xmax_s=xmax_s,
        ref_line_s=dy_end_s,
    )

    model_name = s1[0]["model"]
    dev_name = s1[0]["device"]
    fig.suptitle(
        f"Track B Scenario 1 (Artificial Slowdown) — {model_name} on {dev_name} (P={st_max['num_workers']}, N={st_max['num_trajs']})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    out_path = out_dir / "scenario1_slowdown.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_scenario2_mixed_steps(records: list[dict[str, Any]], out_dir: Path) -> Path | None:
    s2 = [r for r in records if r["scenario"] == "mixed_steps"]
    if not s2:
        return None

    sync_rec = next((r for r in s2 if r["mode"] == "sync"), None)
    st_rec = next((r for r in s2 if r["mode"] == "static"), None)
    dy_rec = next((r for r in s2 if r["mode"] == "dynamic"), None)
    if st_rec is None or dy_rec is None:
        return None

    fig = plt.figure(figsize=(13.5, 5.2), dpi=180)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.35], hspace=0.42, wspace=0.26)

    ax_bar = fig.add_subplot(gs[:, 0])
    modes = []
    vals = []
    colors = []
    if sync_rec is not None:
        modes.append("Sync\n(1 proc)")
        vals.append(sync_rec["makespan_ms"] / 1000.0)
        colors.append(COLORS["sync"])
    modes.extend(["Static MP", "Dynamic\nAsync MP"])
    vals.extend([st_rec["makespan_ms"] / 1000.0, dy_rec["makespan_ms"] / 1000.0])
    colors.extend([COLORS["static"], COLORS["dynamic"]])

    bars = ax_bar.bar(modes, vals, width=0.5, color=colors)
    dy_s = dy_rec["makespan_ms"] / 1000.0
    for i, (bar, v) in enumerate(zip(bars, vals)):
        if i == len(vals) - 1:
            st_speedup = (st_rec["makespan_ms"] / 1000.0) / max(v, 1e-9)
            lbl = f"{v:.2f}s\n({st_speedup:.2f}x vs Static)"
        else:
            lbl = f"{v:.2f}s"
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(vals) * 0.025,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    t_fast = dy_rec.get("steps_fast", "?")
    t_slow = dy_rec.get("steps_slow", "?")
    ax_bar.set_ylabel("Makespan (seconds, lower is better)")
    ax_bar.set_title(f"Scenario 2: Mixed Steps (T={t_fast} vs T={t_slow})", fontsize=11, fontweight="bold")
    ax_bar.set_ylim(0, max(vals) * 1.25)
    ax_bar.grid(axis="y", linestyle=":", alpha=0.5)
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    xmax_s = max(st_rec["makespan_ms"], dy_rec["makespan_ms"]) / 1000.0
    ax_g1 = fig.add_subplot(gs[0, 1])
    _draw_gantt(
        ax_g1,
        st_rec,
        f"Static MP — Makespan {st_rec['makespan_ms']/1000:.2f}s (imbalance={st_rec['load_imbalance']:.2f}x)",
        color_by_steps=True,
        xmax_s=xmax_s,
        ref_line_s=dy_s,
    )
    ax_g2 = fig.add_subplot(gs[1, 1])
    _draw_gantt(
        ax_g2,
        dy_rec,
        f"Dynamic Async MP — Makespan {dy_rec['makespan_ms']/1000:.2f}s (imbalance={dy_rec['load_imbalance']:.2f}x)",
        color_by_steps=True,
        xmax_s=xmax_s,
        ref_line_s=dy_s,
    )
    p_fast = mpatches.Patch(color=COLORS["fast_step"], label=f"T={t_fast} steps")
    p_slow = mpatches.Patch(color=COLORS["slow_step"], label=f"T={t_slow} steps")
    ax_g1.legend(handles=[p_fast, p_slow], frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5, loc="lower right")

    fig.suptitle(
        f"Track B Scenario 2 (Mixed Inference Steps) — {dy_rec['model']} on {dy_rec['device']} "
        f"(P={dy_rec['num_workers']}, N={dy_rec['num_trajs']})",
        fontsize=12,
        fontweight="bold",
        y=0.99,
    )
    out_path = out_dir / "scenario2_mixed_steps.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_load_imbalance(records: list[dict[str, Any]], out_dir: Path) -> Path | None:
    s1 = [r for r in records if r["scenario"] == "slowdown" and r["mode"] != "sync"]
    s2 = [r for r in records if r["scenario"] == "mixed_steps" and r["mode"] != "sync"]
    pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    if s1:
        max_f = max(r["slowdown_factor"] for r in s1)
        st = next((r for r in s1 if r["mode"] == "static" and r["slowdown_factor"] == max_f), None)
        dy = next((r for r in s1 if r["mode"] == "dynamic" and r["slowdown_factor"] == max_f), None)
        if st and dy:
            pairs.append((f"Scenario 1\n(W0={max_f:.0f}x slow)", st, dy))
    if s2:
        st = next((r for r in s2 if r["mode"] == "static"), None)
        dy = next((r for r in s2 if r["mode"] == "dynamic"), None)
        if st and dy:
            pairs.append(("Scenario 2\n(Mixed Steps)", st, dy))

    if not pairs:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=180)
    x = np.arange(len(pairs))
    w = 0.32

    st_imb = [p[1]["load_imbalance"] for p in pairs]
    dy_imb = [p[2]["load_imbalance"] for p in pairs]

    ax1.bar(x - w / 2, st_imb, w, label="Static MP", color=COLORS["static"])
    ax1.bar(x + w / 2, dy_imb, w, label="Dynamic Async MP", color=COLORS["dynamic"])
    ax1.axhline(1.0, color="#111827", linestyle="--", linewidth=1.2, label="Ideal balance (1.0x)")
    for i, (sv, dv) in enumerate(zip(st_imb, dy_imb)):
        ax1.text(x[i] - w / 2, sv + 0.04, f"{sv:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax1.text(x[i] + w / 2, dv + 0.04, f"{dv:.2f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([p[0] for p in pairs])
    ax1.set_ylabel("Load Imbalance (max / mean worker time)")
    ax1.set_title("Load Imbalance Ratio (lower is better)", fontsize=11, fontweight="bold")
    ax1.set_ylim(0, max(st_imb + dy_imb) * 1.22)
    ax1.legend(frameon=False, fontsize=8.5)
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Right panel: per-worker job counts for the first available pair (Scenario 1 if present)
    label, st_p, dy_p = pairs[0]
    P = st_p["num_workers"]
    wx = np.arange(P)
    ax2.bar(wx - w / 2, st_p["per_worker_jobs"], w, label="Static MP", color=COLORS["static"])
    ax2.bar(wx + w / 2, dy_p["per_worker_jobs"], w, label="Dynamic Async MP", color=COLORS["dynamic"])
    for i, (sj, dj) in enumerate(zip(st_p["per_worker_jobs"], dy_p["per_worker_jobs"])):
        ax2.text(wx[i] - w / 2, sj + 0.12, str(sj), ha="center", va="bottom", fontsize=9)
        ax2.text(wx[i] + w / 2, dj + 0.12, str(dj), ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_xticks(wx)
    ax2.set_xticklabels([f"Worker {i}" for i in range(P)])
    ax2.set_ylabel("Completed Trajectories")
    ax2.set_title(f"Per-Worker Job Distribution — {label.replace(chr(10), ' ')}", fontsize=11, fontweight="bold")
    ax2.legend(frameon=False, fontsize=8.5)
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Track B Load Balancing: Static vs. Dynamic Async Queue", fontsize=12, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = out_dir / "load_imbalance.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Track B MP benchmark results.")
    parser.add_argument("--input", type=str, default="outputs/bench_mp/results.jsonl")
    parser.add_argument("--out-dir", type=str, default="outputs/bench_mp/plots")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(in_path)
    saved = []
    for fn in (plot_scenario1_slowdown, plot_scenario2_mixed_steps, plot_load_imbalance):
        p = fn(records, out_dir)
        if p is not None:
            saved.append(p)
            print(f"Saved plot: {p.resolve()}")
    if not saved:
        print("No matching benchmark records found to plot.")


if __name__ == "__main__":
    main()
