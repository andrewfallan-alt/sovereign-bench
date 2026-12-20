#!/usr/bin/env python3
"""24 GB Single-GPU Compute Multiplier Benchmark Runner.

Supports three modes:
  - probe         : Inspect GPU, llama-server flags, and local/Drive model files (0 inference).
  - eval          : Run the deterministic 24-task suite (or --smoke 4-task subset) against an
                    existing --endpoint OR auto-managed llama-server across --presets.
  - context-cliff : Sweep prompt lengths (4K..128K) measuring prefill tok/s, decode tok/s, and VRAM.

Zero external dependencies (Python 3.10+ stdlib only). Works locally on Windows/Linux or headless
on Google Colab (auto-adds sibling bench/ and /content/inputs to sys.path).
"""

from __future__ import annotations

import argparse
import datetime as dt
import http.client
import json
import os
import platform
import socket
import ssl
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

for _p in (Path(__file__).resolve().parent, Path("/content/inputs")):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from graders import grade_response
from presets import (
    DEFAULT_SWEEP,
    PRESETS,
    MatrixPreset,
    discover_model_files,
    filter_optional_flags,
    probe_llama_server,
)
from tasks import EvalTask, _build_haystack, build_task_suite

_DOH_CACHE: dict[str, tuple[str, float]] = {}


def _resolve_host_doh(hostname: str) -> str | None:
    """Fallback DNS-over-HTTPS resolver when local DNS drops *.trycloudflare.com."""
    now = time.time()
    cached = _DOH_CACHE.get(hostname)
    if cached and cached[1] > now:
        return cached[0]
    for rr_type, rr_code in (("A", 1), ("AAAA", 28)):
        try:
            q = urllib.parse.urlencode({"name": hostname, "type": rr_type})
            req = urllib.request.Request(
                f"https://cloudflare-dns.com/dns-query?{q}",
                headers={"Accept": "application/dns-json"},
            )
            with urllib.request.urlopen(req, timeout=4.0) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            for ans in data.get("Answer", []):
                if ans.get("type") == rr_code and ans.get("data"):
                    ip = ans["data"]
                    ttl = min(max(int(ans.get("TTL", 120)), 30), 600)
                    _DOH_CACHE[hostname] = (ip, now + ttl)
                    return ip
        except Exception:
            continue
    return None


class _DoHHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        try:
            super().connect()
            return
        except socket.gaierror:
            ip = _resolve_host_doh(self.host)
            if not ip:
                raise
            raw_sock = socket.create_connection((ip, self.port), self.timeout, self.source_address)
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


class _DoHHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request):
        return self.do_open(
            lambda host, **kw: _DoHHTTPSConnection(host, context=ssl.create_default_context(), **kw),
            req,
        )


_HTTP_OPENER = urllib.request.build_opener(_DoHHTTPSHandler())


def query_gpu_info() -> dict[str, Any]:
    """Query nvidia-smi for GPU name, total VRAM, used VRAM, power, and temperature."""
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,power.draw,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return {"available": False, "raw": (res.stderr or res.stdout).strip()}
        line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return {
            "available": True,
            "name": parts[0],
            "vram_total_mib": float(parts[1]),
            "vram_used_mib": float(parts[2]),
            "power_w": float(parts[3]) if parts[3] not in ("N/A", "[N/A]", "") else None,
            "temp_c": float(parts[4]) if parts[4] not in ("N/A", "[N/A]", "") else None,
            "driver": parts[5] if len(parts) > 5 else "",
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    timeout: float = 180.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with _HTTP_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_sec: float = 240.0) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            req = urllib.request.Request(f"{base_url}/health")
            with _HTTP_OPENER.open(req, timeout=2.0) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_sec}s")


def start_managed_server(
    llama_bin: Path,
    preset: MatrixPreset,
    model_files: dict[str, Any],
    probe_flags: dict[str, bool],
    port: int,
    ctx_override: int | None,
    log_path: Path,
) -> tuple[subprocess.Popen, list[str]]:
    ctx = ctx_override or preset.default_ctx
    filtered_flags = filter_optional_flags(preset.server_flags, probe_flags)
    cmd = [
        str(llama_bin),
        "-m",
        model_files["primary_gguf"],
        "-c",
        str(ctx),
        "--jinja",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if model_files.get("draft_gguf"):
        cmd += ["-md", model_files["draft_gguf"]]
    cmd += filtered_flags

    env = os.environ.copy()
    # Ensure sibling shared libraries next to llama-server are discoverable on Linux
    bin_dir = str(llama_bin.resolve().parent)
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if bin_dir not in existing_ld.split(":"):
        env["LD_LIBRARY_PATH"] = f"{bin_dir}:{existing_ld}" if existing_ld else bin_dir
    for k, v in (preset.server_env or {}).items():
        env[str(k)] = str(v)

    log_f = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, text=True, env=env)
    proc._bench_log_file = log_f  # type: ignore[attr-defined]
    return proc, cmd


def stop_managed_server(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    try:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    finally:
        log_f = getattr(proc, "_bench_log_file", None)
        if log_f:
            try:
                log_f.close()
            except Exception:
                pass


def resolve_max_tokens(task: EvalTask, coding_max_tokens: int = 0, max_tokens_cap: int = 0) -> int:
    """Resolve effective max_tokens with optional --coding-max-tokens override and hard cap."""
    base = coding_max_tokens if (coding_max_tokens > 0 and task.category == "coding") else task.max_tokens
    return min(base, max_tokens_cap) if max_tokens_cap > 0 else base


def run_single_task(
    base_url: str,
    api_key: str,
    task: EvalTask,
    request_overrides: dict[str, Any],
    req_timeout: float,
    max_tokens_cap: int,
    coding_max_tokens: int = 0,
) -> dict[str, Any]:
    effective_max_tokens = resolve_max_tokens(task, coding_max_tokens=coding_max_tokens, max_tokens_cap=max_tokens_cap)
    payload: dict[str, Any] = {
        "model": "default",
        "messages": [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.user_prompt},
        ],
        "max_tokens": effective_max_tokens,
        "stream": False,
        "cache_prompt": False,
    }
    for k, v in request_overrides.items():
        payload[k] = v

    t0 = time.perf_counter()
    error_str = ""
    raw_content = ""
    reasoning_text = ""
    timings: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    finish_reason = None

    try:
        resp = http_json(f"{base_url}/v1/chat/completions", payload=payload, api_key=api_key, timeout=req_timeout)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        raw_content = msg.get("content") or ""
        reasoning_text = msg.get("reasoning_content") or ""
        finish_reason = choice.get("finish_reason")
        timings = resp.get("timings") or {}
        usage = resp.get("usage") or {}
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:400]
        error_str = f"HTTP {exc.code}: {body}"
    except Exception as exc:
        error_str = str(exc)

    wall_sec = round(time.perf_counter() - t0, 3)
    gpu_after = query_gpu_info()

    if error_str:
        passed, reason = False, error_str
    else:
        passed, reason = grade_response(task, raw_content)

    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    spec_rate = (
        (draft_acc / draft_n)
        if (isinstance(draft_n, (int, float)) and draft_n > 0 and isinstance(draft_acc, (int, float)))
        else None
    )

    return {
        "task_id": task.id,
        "category": task.category,
        "title": task.title,
        "passed": passed,
        "reason": reason,
        "finish_reason": finish_reason,
        "truncated": finish_reason == "length",
        "max_tokens_used": effective_max_tokens,
        "wall_sec": wall_sec,
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
        "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n"),
        "reasoning_chars": len(reasoning_text),
        "answer_chars": len(raw_content),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_tps": timings.get("prompt_per_second"),
        "decode_tps": timings.get("predicted_per_second"),
        "draft_n": draft_n,
        "draft_n_accepted": draft_acc,
        "spec_acceptance_rate": spec_rate,
        "vram_used_mib": gpu_after.get("vram_used_mib"),
    }


def summarize_preset_runs(
    preset_id: str,
    task_results: list[dict[str, Any]],
    est_cu_per_hr: float = 1.5,
    ref_local_watts: float = 250.0,
) -> dict[str, Any]:
    total = len(task_results)
    passed = sum(1 for r in task_results if r["passed"])
    truncated_count = sum(1 for r in task_results if r.get("truncated") or r.get("finish_reason") == "length")
    trunc_rate = round(truncated_count / total, 4) if total else 0.0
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
        "trunc_rate": trunc_rate,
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


def run_context_cliff(
    base_url: str,
    api_key: str,
    request_overrides: dict[str, Any],
    lengths: list[int],
    req_timeout: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ctx_len in lengths:
        hay = _build_haystack(
            approx_tokens=max(512, ctx_len - 256),
            seed=2026121999 + ctx_len,
            needles=[(0.5, "[CLIFF-KEY] TARGET_VALUE=88421")],
        )
        payload: dict[str, Any] = {
            "model": "default",
            "messages": [
                {"role": "system", "content": "Return ONLY JSON: {\"target_value\": int}."},
                {"role": "user", "content": "Find `[CLIFF-KEY]` TARGET_VALUE in the log.\n\n" + hay},
            ],
            "max_tokens": 128,
            "stream": False,
            "cache_prompt": False,
            **request_overrides,
        }
        t0 = time.perf_counter()
        try:
            resp = http_json(f"{base_url}/v1/chat/completions", payload=payload, api_key=api_key, timeout=req_timeout)
            timings = resp.get("timings") or {}
            usage = resp.get("usage") or {}
            content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            gpu = query_gpu_info()
            rows.append({
                "target_tokens": ctx_len,
                "ok": True,
                "found_key": "88421" in content,
                "wall_sec": round(time.perf_counter() - t0, 2),
                "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n"),
                "prompt_ms": timings.get("prompt_ms"),
                "predicted_ms": timings.get("predicted_ms"),
                "prompt_tps": timings.get("prompt_per_second"),
                "decode_tps": timings.get("predicted_per_second"),
                "vram_used_mib": gpu.get("vram_used_mib"),
            })
            print(
                f"  [cliff] {ctx_len} tok -> ok={rows[-1]['found_key']} "
                f"prefill={rows[-1]['prompt_tps']} ({rows[-1]['prompt_ms']}ms) "
                f"decode={rows[-1]['decode_tps']} ({rows[-1]['predicted_ms']}ms) "
                f"vram={rows[-1]['vram_used_mib']} MiB",
                flush=True,
            )
        except Exception as exc:
            rows.append({"target_tokens": ctx_len, "ok": False, "error": str(exc)[:300]})
            print(f"  [cliff] {ctx_len} tok -> FAILED: {exc}", flush=True)
            break
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="24 GB Single-GPU Compute Multiplier Benchmark Runner")
    ap.add_argument("--mode", choices=("probe", "eval", "context-cliff"), default="eval")
    ap.add_argument("--endpoint", default="", help="Use an already-running OpenAI-compatible base URL")
    ap.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", ""), help="Optional Bearer token for --endpoint")
    ap.add_argument("--label", default="custom_endpoint", help="Preset label when using --endpoint")
    ap.add_argument("--reasoning-effort", default="", choices=("", "low", "medium", "high", "xhigh"), help="Optional Muse reasoning_effort override for --endpoint")
    ap.add_argument("--thinking", default="", choices=("", "on", "off"), help="Optional Qwen enable_thinking override for --endpoint")
    ap.add_argument("--manage-server", action="store_true", help="Auto-start and stop llama-server across --presets")
    ap.add_argument("--llama-bin", default=os.environ.get("LLAMA_SERVER_BIN", "/content/llama.cpp/build/bin/llama-server"))
    ap.add_argument("--model-dir", default=os.environ.get("MODEL_DIR", "/content/drive/MyDrive/SovereignAI/models"))
    ap.add_argument("--presets", default=",".join(DEFAULT_SWEEP), help="Comma-separated preset IDs from presets.py")
    ap.add_argument("--categories", default="", help="Comma-separated subset: coding,json,longctx,calibration")
    ap.add_argument("--smoke", action="store_true", help="Run 4-task smoke subset (1 per category)")
    ap.add_argument("--longctx-tokens", type=int, default=8000, help="Approx token length for longctx tasks (default 8000)")
    ap.add_argument("--cliff-lengths", default="4096,16384,32768,65536,131072")
    ap.add_argument("--ctx-override", type=int, default=0, help="Override llama-server -c context size")
    ap.add_argument("--max-tokens-cap", type=int, default=12288, help="Hard per-task max_tokens cap (0 disables cap)")
    ap.add_argument("--coding-max-tokens", type=int, default=0, help="Optional max_tokens override for coding tasks (e.g. 2048 for tight-budget comparison; 0 uses task default)")
    ap.add_argument("--req-timeout", type=float, default=240.0)
    ap.add_argument("--max-run-minutes", type=float, default=45.0, help="Hard wall-clock budget guardrail")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--out", default="./results/bench_results.json")
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    llama_bin = Path(args.llama_bin)
    model_root = Path(args.model_dir)
    gpu_info = query_gpu_info()
    probe_info = probe_llama_server(llama_bin) if (args.mode == "probe" or args.manage_server) else {}

    if args.mode == "probe":
        models_found = {
            sub: discover_model_files(model_root / sub, draft_glob="dflash" if "muse" in sub else "mtp")
            for sub in ("muse-glimmer-1.5-30b", "qwen4-35b-a3b", "gemma-4-31b-it")
        }
        report = {
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "platform": platform.platform(),
            "gpu": gpu_info,
            "llama_server": probe_info,
            "models": models_found,
        }
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        print(f"\n[probe] Saved report -> {out_path}", flush=True)
        return 0

    cats = [c.strip() for c in args.categories.split(",") if c.strip()] if args.categories else None
    tasks = build_task_suite(categories=cats, smoke=args.smoke, longctx_tokens=args.longctx_tokens)
    cliff_lengths = [int(x.strip()) for x in args.cliff_lengths.split(",") if x.strip()]
    deadline = time.time() + args.max_run_minutes * 60.0

    results_doc: dict[str, Any] = {
        "schema_version": 1,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "mode": args.mode,
        "smoke": args.smoke,
        "longctx_tokens": args.longctx_tokens,
        "max_tokens_cap": args.max_tokens_cap,
        "coding_max_tokens": args.coding_max_tokens,
        "gpu": gpu_info,
        "llama_server": probe_info,
        "runs": [],
    }

    if args.endpoint and not args.manage_server:
        base_url = args.endpoint.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        overrides: dict[str, Any] = {}
        ctk: dict[str, Any] = {}
        if args.reasoning_effort:
            ctk["reasoning_effort"] = args.reasoning_effort
        if args.thinking == "on":
            ctk["enable_thinking"] = True
        elif args.thinking == "off":
            ctk["enable_thinking"] = False
        if ctk:
            overrides["chat_template_kwargs"] = ctk

        print(f"[bench] Endpoint={base_url} label={args.label} mode={args.mode} tasks={len(tasks)}", flush=True)
        if args.mode == "context-cliff":
            cliff_rows = run_context_cliff(base_url, args.api_key, overrides, cliff_lengths, args.req_timeout)
            results_doc["runs"].append({"preset_id": args.label, "status": "ok", "context_cliff": cliff_rows})
        else:
            t_rows = []
            for idx, task in enumerate(tasks, 1):
                if time.time() > deadline:
                    print("[bench] Hit --max-run-minutes budget; stopping cleanly.", flush=True)
                    break
                r = run_single_task(
                    base_url,
                    args.api_key,
                    task,
                    overrides,
                    args.req_timeout,
                    args.max_tokens_cap,
                    coding_max_tokens=args.coding_max_tokens,
                )
                t_rows.append(r)
                pm = f"{r['prompt_ms']:.0f}ms" if isinstance(r.get("prompt_ms"), (int, float)) else "—"
                dm = f"{r['predicted_ms']:.0f}ms" if isinstance(r.get("predicted_ms"), (int, float)) else "—"
                trunc_tag = " [TRUNC]" if r.get("truncated") else ""
                print(
                    f"  [{idx}/{len(tasks)}] {task.id}: {'PASS' if r['passed'] else 'FAIL'}{trunc_tag} "
                    f"({r['wall_sec']}s, prefill={pm}, decode={dm} @ {r['decode_tps']} tok/s) "
                    f"{'' if r['passed'] else r['reason'][:120]}",
                    flush=True,
                )
            summary = summarize_preset_runs(args.label, t_rows)
            results_doc["runs"].append({"preset_id": args.label, "status": "ok", "summary": summary, "tasks": t_rows})
        out_path.write_text(json.dumps(results_doc, indent=2), encoding="utf-8")
        print(f"[bench] Wrote {out_path}", flush=True)
        return 0

    if not args.manage_server:
        print("ERROR: Specify either --endpoint URL or --manage-server.", file=sys.stderr)
        return 2
    if not probe_info.get("exists"):
        print(f"ERROR: llama-server binary not found at {llama_bin}", file=sys.stderr)
        return 2

    preset_ids = [p.strip() for p in args.presets.split(",") if p.strip()]
    probe_flags = probe_info.get("flags", {})

    for pid in preset_ids:
        if time.time() > deadline:
            print(f"[bench] Budget exhausted before preset {pid}; stopping cleanly.", flush=True)
            break
        preset = PRESETS.get(pid)
        if not preset:
            results_doc["runs"].append({"preset_id": pid, "status": "skipped", "skip_reason": "Unknown preset ID"})
            continue

        missing_flags = [f for f in preset.requires_flags if not probe_flags.get(f, False)]
        if missing_flags:
            reason = f"llama-server build lacks required flag/capability: {missing_flags}"
            print(f"[bench] SKIP {pid}: {reason}", flush=True)
            results_doc["runs"].append({"preset_id": pid, "status": "skipped", "skip_reason": reason})
            continue

        mfiles = discover_model_files(model_root / preset.model_subdir, draft_glob=preset.draft_glob)
        if not mfiles["primary_gguf"]:
            reason = f"Primary GGUF not found under {mfiles['model_dir']}"
            print(f"[bench] SKIP {pid}: {reason}", flush=True)
            results_doc["runs"].append({"preset_id": pid, "status": "skipped", "skip_reason": reason})
            continue
        if preset.draft_glob and not preset.draft_optional and not mfiles["draft_gguf"]:
            reason = f"Draft GGUF matching '{preset.draft_glob}' not found under {mfiles['model_dir']}"
            print(f"[bench] SKIP {pid}: {reason}", flush=True)
            results_doc["runs"].append({"preset_id": pid, "status": "skipped", "skip_reason": reason})
            continue

        print(f"\n[bench] === Starting preset: {pid} ({preset.description}) ===", flush=True)
        log_path = out_path.parent / f"llama_{pid}.log"
        proc: subprocess.Popen | None = None
        base_url = f"http://127.0.0.1:{args.port}"
        try:
            proc, cmd = start_managed_server(
                llama_bin=llama_bin,
                preset=preset,
                model_files=mfiles,
                probe_flags=probe_flags,
                port=args.port,
                ctx_override=args.ctx_override or None,
                log_path=log_path,
            )
            wait_for_server(base_url, proc, timeout_sec=240.0)
            if args.mode == "context-cliff":
                cliff_rows = run_context_cliff(base_url, "", preset.request_overrides, cliff_lengths, args.req_timeout)
                results_doc["runs"].append({
                    "preset_id": pid,
                    "description": preset.description,
                    "status": "ok",
                    "cmd": cmd,
                    "server_env": preset.server_env,
                    "context_cliff": cliff_rows,
                })
            else:
                t_rows = []
                for idx, task in enumerate(tasks, 1):
                    if time.time() > deadline:
                        print("[bench] Hit --max-run-minutes budget mid-preset.", flush=True)
                        break
                    r = run_single_task(
                        base_url,
                        "",
                        task,
                        preset.request_overrides,
                        args.req_timeout,
                        args.max_tokens_cap,
                        coding_max_tokens=args.coding_max_tokens,
                    )
                    t_rows.append(r)
                    pm = f"{r['prompt_ms']:.0f}ms" if isinstance(r.get("prompt_ms"), (int, float)) else "—"
                    dm = f"{r['predicted_ms']:.0f}ms" if isinstance(r.get("predicted_ms"), (int, float)) else "—"
                    trunc_tag = " [TRUNC]" if r.get("truncated") else ""
                    print(
                        f"  [{idx}/{len(tasks)}] {task.id}: {'PASS' if r['passed'] else 'FAIL'}{trunc_tag} "
                        f"({r['wall_sec']}s, prefill={pm}, decode={dm} @ {r['decode_tps']} tok/s) "
                        f"{'' if r['passed'] else r['reason'][:120]}",
                        flush=True,
                    )
                summary = summarize_preset_runs(pid, t_rows, est_cu_per_hr=preset.est_cu_per_hr)
                results_doc["runs"].append({
                    "preset_id": pid,
                    "description": preset.description,
                    "status": "ok",
                    "cmd": cmd,
                    "server_env": preset.server_env,
                    "summary": summary,
                    "tasks": t_rows,
                })
        except Exception as exc:
            tail = ""
            if log_path.is_file():
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            print(f"[bench] ERROR in {pid}: {exc}", flush=True)
            results_doc["runs"].append({
                "preset_id": pid,
                "status": "error",
                "error": str(exc),
                "server_log_tail": tail,
            })
        finally:
            stop_managed_server(proc)
            out_path.write_text(json.dumps(results_doc, indent=2), encoding="utf-8")

    print(f"\n[bench] Complete -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
