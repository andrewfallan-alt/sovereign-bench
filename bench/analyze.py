#!/usr/bin/env python3
"""Aggregate 24 GB multiplier benchmark JSONs into Markdown tables, CSV, and optional Pareto PNG."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


def load_summaries(paths: list[Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    eval_rows: list[dict[str, Any]] = []
    cliff_runs: list[dict[str, Any]] = []
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        gpu_name = (doc.get("gpu") or {}).get("name", "unknown")
        for run in doc.get("runs", []):
            if run.get("status") != "ok":
                continue
            if "summary" in run:
                row = dict(run["summary"])
                if row.get("avg_sec_per_task") is None:
                    tw = row.get("total_wall_sec")
                    tot = row.get("total")
                    if isinstance(tw, (int, float)) and isinstance(tot, (int, float)) and tot > 0:
                        row["avg_sec_per_task"] = round(tw / tot, 2)
                if row.get("truncated_count") is None and isinstance(run.get("tasks"), list):
                    tasks_list = run["tasks"]
                    tc = sum(1 for t in tasks_list if t.get("truncated") or t.get("finish_reason") == "length")
                    tot_t = row.get("total") or len(tasks_list)
                    row["truncated_count"] = tc
                    row["trunc_rate"] = round(tc / tot_t, 4) if tot_t else 0.0
                row["source_file"] = p.name
                row["gpu"] = gpu_name
                eval_rows.append(row)
            if "context_cliff" in run:
                cliff_runs.append({
                    "preset_id": run["preset_id"],
                    "gpu": gpu_name,
                    "rows": run["context_cliff"],
                })
    return eval_rows, cliff_runs


def fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val}{suffix}"


def _fmt_prefill_decode(row: dict[str, Any]) -> str:
    pm = row.get("total_prompt_ms")
    dm = row.get("total_predicted_ms")
    if not isinstance(pm, (int, float)) and not isinstance(dm, (int, float)):
        return "—"
    p_s = f"{pm / 1000.0:.1f}s" if isinstance(pm, (int, float)) else "—"
    d_s = f"{dm / 1000.0:.1f}s" if isinstance(dm, (int, float)) else "—"
    return f"{p_s} / {d_s}"


def render_markdown(eval_rows: list[dict[str, Any]]) -> str:
    if not eval_rows:
        return "_No completed eval runs found._\n"

    ordered = sorted(
        eval_rows,
        key=lambda r: (
            -(r.get("pass_rate") or 0.0),
            r.get("sec_per_solved_task") if r.get("sec_per_solved_task") is not None else 1e9,
        ),
    )

    show_esc = any(r.get("escalated_count") is not None for r in ordered)
    esc_hdr = " Esc |" if show_esc else ""
    esc_sep = " :---: |" if show_esc else ""

    lines = [
        f"| Preset | Pass | Coding | JSON | LongCtx | Calib | Trunc |{esc_hdr} Total Wall | Avg Sec/Task | Sec / Solved | Tok / Solved | Prefill / Decode | Decode tok/s | Spec Acc | Peak VRAM | Est CU / 100 Solved |",
        f"| :--- | :---: | :---: | :---: | :---: | :---: | :---: |{esc_sep} :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered:
        bc = r.get("by_category") or {}
        cat_str = lambda k: f"{bc[k]['passed']}/{bc[k]['total']}" if k in bc else "—"
        tc = r.get("truncated_count")
        trunc_str = f"{tc}/{r['total']}" if isinstance(tc, int) else "—"
        ec = r.get("escalated_count")
        esc_cell = f" {ec}/{r['total']} |" if (show_esc and isinstance(ec, int)) else (" — |" if show_esc else "")
        avg_sec = r.get("avg_sec_per_task")
        if avg_sec is None and isinstance(r.get("total_wall_sec"), (int, float)) and r.get("total"):
            avg_sec = round(r["total_wall_sec"] / r["total"], 2)
        spec_str = f"{r['spec_acceptance_rate']*100:.1f}%" if r.get("spec_acceptance_rate") is not None else "—"
        vram_str = f"{r['peak_vram_mib']/1024:.1f} GiB" if r.get("peak_vram_mib") is not None else "—"
        lines.append(
            f"| `{r['preset_id']}` | **{r['passed']}/{r['total']}** ({r['pass_rate']*100:.0f}%) "
            f"| {cat_str('coding')} | {cat_str('json')} | {cat_str('longctx')} | {cat_str('calibration')} "
            f"| {trunc_str} |{esc_cell}"
            f" {fmt(r.get('total_wall_sec'), 's')} | {fmt(avg_sec, 's')} "
            f"| **{fmt(r.get('sec_per_solved_task'), 's')}** | {fmt(r.get('tokens_per_solved_task'))} "
            f"| {_fmt_prefill_decode(r)} "
            f"| {fmt(r.get('median_decode_tps'))} | {spec_str} | {vram_str} "
            f"| {fmt(r.get('est_cu_per_100_solved'))} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(eval_rows: list[dict[str, Any]], out_csv: Path) -> None:
    fields = [
        "preset_id", "gpu", "passed", "total", "pass_rate",
        "truncated_count", "trunc_rate",
        "escalated_count", "escalation_rate",
        "tier1_pass_count", "tier2_recovered_count",
        "false_negative_gate_count", "false_positive_escalation_count",
        "total_wall_sec", "avg_sec_per_task", "total_prompt_ms", "total_predicted_ms",
        "sec_per_solved_task", "tokens_per_solved_task",
        "median_decode_tps", "median_prefill_tps", "spec_acceptance_rate",
        "peak_vram_mib", "est_cu_per_100_solved", "est_kwh_per_100_solved_250w", "source_file",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in eval_rows:
            w.writerow(r)


def render_plot(eval_rows: list[dict[str, Any]], cliff_runs: list[dict[str, Any]], out_png: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except Exception:
        return False

    # Exclude partial / budget-capped runs (e.g. 2/2) when full-suite runs (e.g. 24/24) exist
    max_total = max((r.get("total") or 0) for r in eval_rows) if eval_rows else 0
    plot_rows = [
        r for r in eval_rows
        if r.get("sec_per_solved_task") is not None and (max_total <= 4 or (r.get("total") or 0) >= max_total)
    ]

    panels = 2 if cliff_runs else 1
    fig, axes = plt.subplots(1, panels, figsize=(7.6 * panels, 5.6), dpi=180)
    fig.patch.set_facecolor("#ffffff")
    if panels == 1:
        axes = [axes]

    ax = axes[0]
    ax.set_facecolor("#f8fafc")

    # Build display labels (disambiguate cached vs uncached duplicate preset IDs)
    id_counts: dict[str, int] = {}
    for r in plot_rows:
        pid = r["preset_id"]
        id_counts[pid] = id_counts.get(pid, 0) + 1

    points: list[tuple[float, float, str, str]] = []
    for r in plot_rows:
        x = float(r["sec_per_solved_task"])
        y = float(r.get("pass_rate") or 0.0) * 100.0
        pid = r["preset_id"]
        lbl = pid
        if id_counts.get(pid, 0) > 1:
            src = str(r.get("source_file") or "").lower()
            lbl = f"{pid} (cache=T)" if "cached" in src else f"{pid} (cache=F)"
        if pid.startswith("ttc_"):
            color = "#f59e0b"
        elif pid.startswith("muse"):
            color = "#0284c7"
        else:
            color = "#10b981"
        points.append((x, y, lbl, color))

    # Draw Pareto frontier (lower x, higher y is better)
    if points:
        sorted_pts = sorted(points, key=lambda p: (p[0], -p[1]))
        frontier: list[tuple[float, float]] = []
        best_y = -1.0
        for px, py, _lbl, _col in sorted_pts:
            if py > best_y + 1e-6:
                frontier.append((px, py))
                best_y = py
        if len(frontier) >= 2:
            ax.plot(
                [p[0] for p in frontier],
                [p[1] for p in frontier],
                linestyle="--",
                linewidth=1.5,
                color="#64748b",
                alpha=0.75,
                zorder=2,
                label="Pareto frontier",
            )

    for px, py, _lbl, color in points:
        ax.scatter(px, py, s=95, color=color, edgecolors="#0f172a", linewidths=1.1, zorder=4)

    # Collision-free label placement: group points by similar y-band and fan offsets cleanly
    points_by_xy = sorted(points, key=lambda p: (-round(p[1], 1), p[0]))
    placed_boxes: list[tuple[float, float]] = []
    xs_all = [p[0] for p in points] or [10.0, 60.0]
    ys_all = [p[1] for p in points] or [70.0, 100.0]
    x_min, x_max = min(xs_all), max(xs_all)
    y_min, y_max = min(ys_all), max(ys_all)
    x_span = max(x_max - x_min, 10.0)
    y_span = max(y_max - y_min, 10.0)
    ax.set_xlim(max(0.0, x_min - x_span * 0.10), x_max + x_span * 0.34)
    ax.set_ylim(max(0.0, y_min - y_span * 0.16), min(104.5, y_max + y_span * 0.28))

    # Group points into horizontal bands (within 2.0% pass rate)
    bands: list[list[tuple[float, float, str, str]]] = []
    for pt in points_by_xy:
        if not bands or abs(pt[1] - bands[-1][0][1]) > 2.0:
            bands.append([pt])
        else:
            bands[-1].append(pt)

    for band in bands:
        band.sort(key=lambda p: p[0])
        n = len(band)
        if n == 1:
            px, py, lbl, _c = band[0]
            dx = 8 if px < x_max - x_span * 0.18 else -8
            ha = "left" if dx > 0 else "right"
            ax.annotate(
                lbl, (px, py), xytext=(dx, 6), textcoords="offset points",
                fontsize=7.8, ha=ha, va="bottom", color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="#cbd5e1", alpha=0.92),
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7),
                zorder=5,
            )
            continue

        # Fan multi-point bands vertically (above & below) so zero labels overlap
        y_offsets_pts = []
        if n == 2:
            # Put lower-band 2-point labels below so they never collide with the band above
            y_offsets_pts = [-18, -18] if band[0][1] < 85.0 else [16, -20]
        elif n == 3:
            y_offsets_pts = [26, -18, 12]
        else:
            # Alternate well-spaced rows above and below the shared y line
            above = [14 + 17 * i for i in range((n + 1) // 2)]
            below = [-(18 + 17 * i) for i in range(n // 2)]
            # Order from left-most x to right-most x: top-most for leftmost, descending/alternating
            for i in range(n):
                if i % 2 == 0:
                    y_offsets_pts.append(above.pop())
                else:
                    y_offsets_pts.append(below.pop(0))

        for idx, (px, py, lbl, _c) in enumerate(band):
            dy = y_offsets_pts[idx]
            dx = 8 + (idx % 2) * 6
            va = "bottom" if dy > 0 else "top"
            ax.annotate(
                lbl, (px, py), xytext=(dx, dy), textcoords="offset points",
                fontsize=7.5, ha="left", va=va, color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="#cbd5e1", alpha=0.94),
                arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.75, shrinkA=0, shrinkB=4),
                zorder=5,
            )

    legend_handles = [
        Line2D([0], [0], marker="o", color="w", label="Adaptive TTC (Lane 2)", markerfacecolor="#f59e0b", markeredgecolor="#0f172a", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Muse 1.5 + DFlash-2", markerfacecolor="#0284c7", markeredgecolor="#0f172a", markersize=7),
        Line2D([0], [0], marker="o", color="w", label="Qwen 4 35B-A3B", markerfacecolor="#10b981", markeredgecolor="#0f172a", markersize=7),
    ]
    ax.legend(handles=legend_handles, loc="lower left", fontsize=7.8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")
    ax.set_xlabel("Wall-Clock Seconds per Solved Task (lower is faster)", fontsize=9.5)
    ax.set_ylabel("Deterministic Pass Rate (%)", fontsize=9.5)
    ax.set_title("24 GB Single-GPU Compute Multiplier Pareto (Full 24-Task Runs)", fontsize=10.5, fontweight="bold")
    ax.grid(True, alpha=0.35, color="#cbd5e1")

    if cliff_runs:
        ax2 = axes[1]
        ax2.set_facecolor("#f8fafc")
        palette = ["#0284c7", "#f59e0b", "#10b981", "#8b5cf6"]
        for i, run in enumerate(cliff_runs):
            xs = [pt["target_tokens"] / 1000.0 for pt in run["rows"] if pt.get("ok") and pt.get("decode_tps")]
            ys = [pt["decode_tps"] for pt in run["rows"] if pt.get("ok") and pt.get("decode_tps")]
            if xs:
                ax2.plot(xs, ys, marker="o", linewidth=2.0, markersize=6, color=palette[i % len(palette)], label=run["preset_id"])
                for xk, yk in zip(xs, ys):
                    ax2.annotate(f"{yk:.1f}", (xk, yk), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.5, color="#334155")
        ax2.set_xlabel("Context Length (K tokens)", fontsize=9.5)
        ax2.set_ylabel("Decode Speed (tok/s)", fontsize=9.5)
        ax2.set_title("Context-Length Decode Cliff (q8_0 vs q4_0 KV)", fontsize=10.5, fontweight="bold")
        ax2.grid(True, alpha=0.35, color="#cbd5e1")
        ax2.legend(fontsize=8, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1")

    fig.tight_layout(pad=1.6)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description="Analyze 24 GB multiplier benchmark outputs")
    ap.add_argument("inputs", nargs="+", help="One or more bench_results.json files")
    ap.add_argument("--csv", default="", help="Optional output CSV path")
    ap.add_argument("--plot", default="", help="Optional output Pareto PNG path")
    args = ap.parse_args()

    paths = [Path(p) for p in args.inputs]
    eval_rows, cliff_runs = load_summaries(paths)
    print(render_markdown(eval_rows))

    if args.csv and eval_rows:
        write_csv(eval_rows, Path(args.csv))
        print(f"Wrote CSV -> {args.csv}")
    if args.plot and (eval_rows or cliff_runs):
        ok = render_plot(eval_rows, cliff_runs, Path(args.plot))
        print(f"Wrote PNG -> {args.plot}" if ok else "Skipped PNG (matplotlib not installed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
