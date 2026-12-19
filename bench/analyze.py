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

    lines = [
        "| Preset | Pass | Coding | JSON | LongCtx | Calib | Sec / Solved | Tok / Solved | Decode tok/s | Spec Acc | Peak VRAM | Est CU / 100 Solved |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in ordered:
        bc = r.get("by_category") or {}
        cat_str = lambda k: f"{bc[k]['passed']}/{bc[k]['total']}" if k in bc else "—"
        spec_str = f"{r['spec_acceptance_rate']*100:.1f}%" if r.get("spec_acceptance_rate") is not None else "—"
        vram_str = f"{r['peak_vram_mib']/1024:.1f} GiB" if r.get("peak_vram_mib") is not None else "—"
        lines.append(
            f"| `{r['preset_id']}` | **{r['passed']}/{r['total']}** ({r['pass_rate']*100:.0f}%) "
            f"| {cat_str('coding')} | {cat_str('json')} | {cat_str('longctx')} | {cat_str('calibration')} "
            f"| **{fmt(r.get('sec_per_solved_task'), 's')}** | {fmt(r.get('tokens_per_solved_task'))} "
            f"| {fmt(r.get('median_decode_tps'))} | {spec_str} | {vram_str} "
            f"| {fmt(r.get('est_cu_per_100_solved'))} |"
        )
    return "\n".join(lines) + "\n"


def write_csv(eval_rows: list[dict[str, Any]], out_csv: Path) -> None:
    fields = [
        "preset_id", "gpu", "passed", "total", "pass_rate",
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
    except Exception:
        return False

    panels = 2 if cliff_runs else 1
    fig, axes = plt.subplots(1, panels, figsize=(7 * panels, 5.2), dpi=160)
    if panels == 1:
        axes = [axes]

    ax = axes[0]
    for r in eval_rows:
        x = r.get("sec_per_solved_task")
        y = (r.get("pass_rate") or 0.0) * 100.0
        if x is None:
            continue
        color = "#38bdf8" if r["preset_id"].startswith("muse") else "#10b981"
        ax.scatter(x, y, s=90, color=color, edgecolors="#0f172a", zorder=4)
        ax.annotate(r["preset_id"], (x, y), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("Wall-Clock Seconds per Solved Task (lower is faster)")
    ax.set_ylabel("Deterministic Pass Rate (%)")
    ax.set_title("24 GB Single-GPU Compute Multiplier Pareto")
    ax.grid(True, alpha=0.3)

    if cliff_runs:
        ax2 = axes[1]
        for run in cliff_runs:
            xs = [pt["target_tokens"] / 1000.0 for pt in run["rows"] if pt.get("ok") and pt.get("decode_tps")]
            ys = [pt["decode_tps"] for pt in run["rows"] if pt.get("ok") and pt.get("decode_tps")]
            if xs:
                ax2.plot(xs, ys, marker="o", label=run["preset_id"])
        ax2.set_xlabel("Context Length (K tokens)")
        ax2.set_ylabel("Decode Speed (tok/s)")
        ax2.set_title("Context-Length Decode Cliff")
        ax2.grid(True, alpha=0.3)
        ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png)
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
