#!/usr/bin/env python3
"""Honest 2-mode evaluator for Lane 2 (adaptive low -> verify -> escalate).

Evaluates the 24-task deterministic suite through `TTCService` against either:
  - An active OpenAI-compatible `--endpoint` (e.g. live Colab tunnel or local llama-server), OR
  - An auto-managed single `llama-server` (`--manage-server`, default `muse15_dflash_q4kv_med`
    running -c 65536 -ctk q4_0 -ctv q4_0 --spec-type draft-dflash2 with zero weight reload).

Two explicitly separated modes prevent oracle confusion:
  - `unassisted`    (Mode A): Zero grader leakage. Only prompt/schema/truncation/AST gates run.
  - `test_verified` (Mode B): Agentic coding loop. Passes unit tests (`test_code` + `forbid_imports`)
                              into isolated `-I` subprocess verification.

Outputs standard `sovereign-bench` schema_version=1 JSON so `bench/analyze.py` compares
Lane 2 adaptive runs directly alongside Lane 1 fixed baselines.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / "bench", Path("/content/inputs")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from analyze import render_markdown
from graders import grade_response
from presets import PRESETS, discover_model_files, probe_llama_server
from runner import (
    query_gpu_info,
    resolve_max_tokens,
    start_managed_server,
    stop_managed_server,
    wait_for_server,
)
from tasks import EvalTask, build_task_suite
from ttc.proxy import ProxyConfig, TTCService


def summarize_ttc_runs(
    preset_id: str,
    task_results: list[dict[str, Any]],
    est_cu_per_hr: float = 1.5,
    ref_local_watts: float = 250.0,
) -> dict[str, Any]:
    total = len(task_results)
    passed = sum(1 for r in task_results if r["passed"])
    truncated_count = sum(1 for r in task_results if r.get("truncated") or r.get("finish_reason") == "length")
    escalated_count = sum(1 for r in task_results if r.get("escalated"))
    tier1_pass_count = sum(1 for r in task_results if (not r.get("escalated")) and r["passed"])
    tier2_recovered_count = sum(1 for r in task_results if r.get("escalated") and r["passed"] and r.get("tier1_passed_oracle") is False)
    false_neg_count = sum(1 for r in task_results if (not r.get("escalated")) and (not r["passed"]))
    false_pos_count = sum(1 for r in task_results if r.get("escalated") and r.get("tier1_passed_oracle") is True)

    total_wall = sum(r["wall_sec"] for r in task_results)
    total_comp_tok = sum(r["completion_tokens"] or 0 for r in task_results)
    prompt_ms_vals = [r["prompt_ms"] for r in task_results if isinstance(r.get("prompt_ms"), (int, float))]
    pred_ms_vals = [r["predicted_ms"] for r in task_results if isinstance(r.get("predicted_ms"), (int, float))]
    decode_vals = [r["decode_tps"] for r in task_results if isinstance(r.get("decode_tps"), (int, float))]
    prefill_vals = [r["prompt_tps"] for r in task_results if isinstance(r.get("prompt_tps"), (int, float))]
    vram_vals = [r["vram_used_mib"] for r in task_results if isinstance(r.get("vram_used_mib"), (int, float))]
    draft_n_tot = sum(r["draft_n"] for r in task_results if isinstance(r.get("draft_n"), (int, float)))
    draft_acc_tot = sum(r["draft_n_accepted"] for r in task_results if isinstance(r.get("draft_n_accepted"), (int, float)))

    by_cat: dict[str, dict[str, Any]] = {}
    for cat in ("coding", "json", "longctx", "calibration"):
        sub = [r for r in task_results if r["category"] == cat]
        if sub:
            c_pass = sum(1 for r in sub if r["passed"])
            by_cat[cat] = {"passed": c_pass, "total": len(sub), "rate": round(c_pass / len(sub), 4)}

    avg_sec_task = round(total_wall / total, 2) if total > 0 else None
    sec_per_solved = round(total_wall / passed, 2) if passed > 0 else None
    tok_per_solved = round(total_comp_tok / passed, 1) if passed > 0 else None
    cu_per_100 = round((sec_per_solved * 100.0 / 3600.0) * est_cu_per_hr, 3) if sec_per_solved is not None else None
    kwh_per_100 = round((sec_per_solved * 100.0 / 3600.0) * (ref_local_watts / 1000.0), 4) if sec_per_solved is not None else None

    return {
        "preset_id": preset_id,
        "passed": passed,
        "total": total,
        "pass_rate": round(passed / total, 4) if total else 0.0,
        "truncated_count": truncated_count,
        "trunc_rate": round(truncated_count / total, 4) if total else 0.0,
        "escalated_count": escalated_count,
        "escalation_rate": round(escalated_count / total, 4) if total else 0.0,
        "tier1_pass_count": tier1_pass_count,
        "tier2_recovered_count": tier2_recovered_count,
        "false_negative_gate_count": false_neg_count,
        "false_positive_escalation_count": false_pos_count,
        "by_category": by_cat,
        "total_wall_sec": round(total_wall, 2),
        "avg_sec_per_task": avg_sec_task,
        "total_prompt_ms": round(sum(prompt_ms_vals), 1) if prompt_ms_vals else None,
        "total_predicted_ms": round(sum(pred_ms_vals), 1) if pred_ms_vals else None,
        "sec_per_solved_task": sec_per_solved,
        "tokens_per_solved_task": tok_per_solved,
        "median_decode_tps": round(statistics.median(decode_vals), 2) if decode_vals else None,
        "median_prefill_tps": round(statistics.median(prefill_vals), 1) if prefill_vals else None,
        "spec_acceptance_rate": round(draft_acc_tot / draft_n_tot, 4) if draft_n_tot > 0 else None,
        "peak_vram_mib": round(max(vram_vals), 1) if vram_vals else None,
        "est_cu_per_100_solved": cu_per_100,
        "est_kwh_per_100_solved_250w": kwh_per_100,
    }


def run_task_via_ttc(
    service: TTCService,
    task: EvalTask,
    mode: str,
    strategy: str,
    request_overrides: dict[str, Any],
    max_tokens_cap: int,
    coding_max_tokens: int,
) -> dict[str, Any]:
    effective_max_tokens = resolve_max_tokens(task, coding_max_tokens=coding_max_tokens, max_tokens_cap=max_tokens_cap)
    ttc_opts: dict[str, Any] = {
        "retry_strategy": strategy,
    }
    if mode == "test_verified" and task.grader_spec.get("type") == "python_test":
        ttc_opts["test_code"] = task.grader_spec["test_code"]
        if task.grader_spec.get("forbid_imports"):
            ttc_opts["forbid_imports"] = list(task.grader_spec["forbid_imports"])

    payload: dict[str, Any] = {
        "model": "default",
        "messages": [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.user_prompt},
        ],
        "max_tokens": effective_max_tokens,
        "stream": False,
        "sovereign_ttc": ttc_opts,
    }
    for k, v in request_overrides.items():
        if k == "chat_template_kwargs":
            # Avoid overwriting TTC reasoning_effort control
            ctk = dict(v)
            ctk.pop("reasoning_effort", None)
            if ctk:
                payload["chat_template_kwargs"] = ctk
        else:
            payload[k] = v

    t0 = time.perf_counter()
    status, resp, _hdrs = service.handle_chat(payload)
    wall_sec = round(time.perf_counter() - t0, 3)
    gpu_after = query_gpu_info()

    if status != 200:
        err = ((resp.get("error") or {}).get("message") if isinstance(resp.get("error"), dict) else str(resp)) or f"HTTP {status}"
        return {
            "task_id": task.id,
            "category": task.category,
            "title": task.title,
            "passed": False,
            "reason": err[:400],
            "finish_reason": None,
            "truncated": False,
            "escalated": False,
            "tier_used": 1,
            "tier1_passed_oracle": False,
            "tier1_gate_failures": [],
            "wall_sec": wall_sec,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "prompt_ms": None,
            "predicted_ms": None,
            "prompt_tps": None,
            "decode_tps": None,
            "draft_n": 0,
            "draft_n_accepted": 0,
            "vram_used_mib": gpu_after.get("vram_used_mib"),
        }

    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    final_content = msg.get("content") or ""
    final_finish = choice.get("finish_reason")
    meta = resp.get("sovereign_ttc") or {}
    attempts = meta.get("attempts") or []

    passed, reason = grade_response(task, final_content)

    # Zero-extra-GPU offline audit: check if Tier 1 would have passed the ground-truth grader
    tier1_passed_oracle: bool | None = None
    if attempts and isinstance(attempts[0].get("content"), str):
        if not meta.get("escalated"):
            tier1_passed_oracle = passed
        else:
            t1_ok, _ = grade_response(task, attempts[0]["content"])
            tier1_passed_oracle = t1_ok

    last_att = attempts[-1] if attempts else {}
    return {
        "task_id": task.id,
        "category": task.category,
        "title": task.title,
        "passed": passed,
        "reason": reason,
        "finish_reason": final_finish,
        "truncated": final_finish == "length",
        "max_tokens_used": effective_max_tokens,
        "escalated": bool(meta.get("escalated")),
        "tier_used": int(meta.get("tier_used") or 1),
        "tier1_passed_oracle": tier1_passed_oracle,
        "tier1_gate_failures": list(meta.get("tier1_gate_failures") or []),
        "verify_ms": meta.get("verify_ms"),
        "wall_sec": wall_sec,
        "prompt_tokens": meta.get("total_prompt_tokens"),
        "completion_tokens": meta.get("total_completion_tokens"),
        "prompt_ms": meta.get("total_prompt_ms"),
        "predicted_ms": meta.get("total_predicted_ms"),
        "prompt_tps": (resp.get("timings") or {}).get("prompt_per_second"),
        "decode_tps": last_att.get("decode_tps"),
        "draft_n": meta.get("total_draft_n") or 0,
        "draft_n_accepted": meta.get("total_draft_n_accepted") or 0,
        "spec_acceptance_rate": meta.get("spec_acceptance_rate"),
        "vram_used_mib": gpu_after.get("vram_used_mib"),
    }


def _print_baseline_delta(ttc_summaries: list[dict[str, Any]], baseline_paths: list[Path]) -> None:
    baselines: list[dict[str, Any]] = []
    for bp in baseline_paths:
        if not bp.is_file():
            continue
        doc = json.loads(bp.read_text(encoding="utf-8"))
        for run in doc.get("runs", []):
            if run.get("status") == "ok" and "summary" in run:
                baselines.append(run["summary"])
    if not baselines:
        return
    print("\n--- Comparison vs. Lane 1 Fixed Baselines ---")
    print(render_markdown(baselines + ttc_summaries))


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate Lane 2 adaptive TTC (low -> verify -> med) on the 24-task suite")
    ap.add_argument("--endpoint", default="", help="Live OpenAI-compatible base URL (Colab tunnel or local llama-server)")
    ap.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", ""))
    ap.add_argument("--manage-server", action="store_true", help="Auto-start single llama-server using --preset")
    ap.add_argument("--preset", default="muse15_dflash_q4kv_med", help="Single server preset for --manage-server (default: muse15_dflash_q4kv_med 64K)")
    ap.add_argument("--llama-bin", default=os.environ.get("LLAMA_SERVER_BIN", "/content/llama.cpp/build/bin/llama-server"))
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/content/drive/MyDrive/SovereignAI/models"))
    ap.add_argument("--ctx-override", type=int, default=0)
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--modes", default="unassisted,test_verified", help="Comma-separated: unassisted,test_verified")
    ap.add_argument("--strategies", default="feedback_retry,clean_retry", help="Comma-separated: feedback_retry,clean_retry")
    ap.add_argument("--tier1-effort", default="low")
    ap.add_argument("--tier2-effort", default="medium")
    ap.add_argument("--cache-prompt", choices=("false", "true"), default="false")
    ap.add_argument("--categories", default="")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--longctx-tokens", type=int, default=8000)
    ap.add_argument("--max-tokens-cap", type=int, default=12288)
    ap.add_argument("--coding-max-tokens", type=int, default=0)
    ap.add_argument("--req-timeout", type=float, default=240.0)
    ap.add_argument("--max-run-minutes", type=float, default=45.0)
    ap.add_argument("--log-jsonl", default="")
    ap.add_argument("--baseline-json", action="append", default=[], help="Optional Lane 1 JSON(s) for delta printout")
    ap.add_argument("--out", default="./results/eval_ttc_l4.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip()]
    strategies = [s.strip().lower() for s in args.strategies.split(",") if s.strip()]
    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    tasks = build_task_suite(categories=cats, smoke=args.smoke, longctx_tokens=args.longctx_tokens)
    deadline = time.time() + args.max_run_minutes * 60.0

    preset = PRESETS.get(args.preset)
    request_overrides = dict(preset.request_overrides) if (args.manage_server and preset) else {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    gpu_info = query_gpu_info()
    probe_info: dict[str, Any] = {}
    proc = None
    upstream_url = args.endpoint
    upstream_key = args.api_key

    try:
        if args.manage_server:
            if not preset:
                print(f"ERROR: Unknown preset '{args.preset}'", file=sys.stderr)
                return 2
            llama_bin = Path(args.llama_bin)
            probe_info = probe_llama_server(llama_bin)
            if not probe_info.get("exists"):
                print(f"ERROR: llama-server not found at {llama_bin}", file=sys.stderr)
                return 2
            mfiles = discover_model_files(Path(args.model_dir) / preset.model_subdir, draft_glob=preset.draft_glob)
            if not mfiles["primary_gguf"]:
                print(f"ERROR: Primary GGUF not found in {mfiles['model_dir']}", file=sys.stderr)
                return 2
            log_path = out_path.parent / f"llama_ttc_{preset.id}.log"
            print(f"[eval-ttc] Starting single shared server: {preset.id} ({preset.description})", flush=True)
            proc, cmd = start_managed_server(
                llama_bin=llama_bin,
                preset=preset,
                model_files=mfiles,
                probe_flags=probe_info.get("flags", {}),
                port=args.port,
                ctx_override=args.ctx_override or None,
                log_path=log_path,
            )
            upstream_url = f"http://127.0.0.1:{args.port}"
            upstream_key = ""
            wait_for_server(upstream_url, proc, timeout_sec=240.0)
        elif not upstream_url:
            print("ERROR: Specify either --endpoint URL or --manage-server.", file=sys.stderr)
            return 2

        results_doc: dict[str, Any] = {
            "schema_version": 1,
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "mode": "eval_ttc",
            "smoke": args.smoke,
            "longctx_tokens": args.longctx_tokens,
            "cache_prompt": args.cache_prompt == "true",
            "tier1_effort": args.tier1_effort,
            "tier2_effort": args.tier2_effort,
            "server_preset": preset.id if args.manage_server and preset else args.endpoint,
            "gpu": gpu_info,
            "llama_server": probe_info,
            "runs": [],
        }
        ttc_summaries: list[dict[str, Any]] = []

        for mode in modes:
            if mode not in ("unassisted", "test_verified"):
                print(f"[eval-ttc] SKIP unknown mode '{mode}'", flush=True)
                continue
            allow_exec = (mode == "test_verified")
            for strat in strategies:
                if strat not in ("feedback_retry", "clean_retry"):
                    print(f"[eval-ttc] SKIP unknown strategy '{strat}'", flush=True)
                    continue
                if time.time() > deadline:
                    print("[eval-ttc] Budget exhausted; stopping cleanly.", flush=True)
                    break
                run_label = f"ttc_{mode}_{strat}"
                print(f"\n[eval-ttc] === {run_label} ({args.tier1_effort} -> verify -> {args.tier2_effort}, allow_exec={allow_exec}) ===", flush=True)

                svc = TTCService(
                    ProxyConfig(
                        upstream=upstream_url,
                        api_key=upstream_key,
                        tier1_effort=args.tier1_effort,
                        tier2_effort=args.tier2_effort,
                        retry_strategy=strat,
                        cache_prompt=(args.cache_prompt == "true"),
                        max_escalations=1,
                        req_timeout=args.req_timeout,
                        allow_exec=allow_exec,
                        log_jsonl=args.log_jsonl,
                        include_attempt_content=True,
                    )
                )

                t_rows: list[dict[str, Any]] = []
                for idx, task in enumerate(tasks, 1):
                    if time.time() > deadline:
                        print("[eval-ttc] Hit --max-run-minutes budget mid-run.", flush=True)
                        break
                    r = run_task_via_ttc(
                        svc,
                        task,
                        mode=mode,
                        strategy=strat,
                        request_overrides=request_overrides,
                        max_tokens_cap=args.max_tokens_cap,
                        coding_max_tokens=args.coding_max_tokens,
                    )
                    t_rows.append(r)
                    esc_tag = f" [ESC:{','.join(r['tier1_gate_failures'])}]" if r.get("escalated") else ""
                    trunc_tag = " [TRUNC]" if r.get("truncated") else ""
                    print(
                        f"  [{idx}/{len(tasks)}] {task.id}: {'PASS' if r['passed'] else 'FAIL'}{esc_tag}{trunc_tag} "
                        f"({r['wall_sec']}s, tok={r['completion_tokens']}) "
                        f"{'' if r['passed'] else r['reason'][:100]}",
                        flush=True,
                    )

                summary = summarize_ttc_runs(run_label, t_rows)
                ttc_summaries.append(summary)
                results_doc["runs"].append({
                    "preset_id": run_label,
                    "description": f"Adaptive TTC ({mode}, {strat}, {args.tier1_effort}->{args.tier2_effort})",
                    "status": "ok",
                    "ttc_mode": mode,
                    "retry_strategy": strat,
                    "summary": summary,
                    "tasks": t_rows,
                })
                out_path.write_text(json.dumps(results_doc, indent=2), encoding="utf-8")

        print("\n--- Lane 2 TTC Results ---")
        print(render_markdown(ttc_summaries))
        if args.baseline_json:
            _print_baseline_delta(ttc_summaries, [Path(p) for p in args.baseline_json])
        print(f"[eval-ttc] Complete -> {out_path}", flush=True)
    finally:
        stop_managed_server(proc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
