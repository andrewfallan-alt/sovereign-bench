# sovereign-bench

Reproducible, zero-LLM-judge benchmark harness for measuring **real inference-side compute multipliers on a single 24 GB GPU** (`Colab L4`, `RTX 3090`, `RTX 4090`) via `llama.cpp` — plus a zero-dependency **Lane 2 adaptive test-time compute proxy** (`low -> verify -> med`).

## Why This Exists

Raw `tok/s` is a misleading metric for reasoning models and sparse MoEs:
- A dense 30B model (`Muse Glimmer 1.5 30B`) with **`DFlash-2`** speculative decoding runs at **67–72 tok/s** inside **17.0–17.4 GiB VRAM** on an L4 (`5.20x` decode speedup vs plain `15.6 tok/s`), burning far fewer tokens per solved task than `Qwen 4 35B-A3B`.
- Running at default `xhigh` reasoning effort wastes wall-clock time and lowers speculative acceptance (`34.9% -> 20.8%`), whereas `low` solves **21/24 (88%)** at **~0.49 CU/100** vs `med`'s **23/24 (96%, 8/8 coding)** at **~1.03 CU/100**.

`sovereign-bench` measures what actually matters at `batch=1` on 24 GB VRAM:
1. **Wall-clock seconds per verified solved task** (`sec_per_solved_task`), alongside **`total_wall_sec`** and **`avg_sec_per_task`** (so a single pass/fail swing never obscures raw speedups)
2. **Exact prefill vs. decode breakdown** (`timings.prompt_ms` and `timings.predicted_ms`)
3. **Truncation tracking** (`finish_reason == "length"` -> `truncated_count` / `Trunc` column) to separate genuine reasoning failures from `max_tokens` cutoffs
4. **Completion tokens per verified solved task** (`tokens_per_solved_task`)
5. **Deterministic pass rate** across coding, strict JSON, long-context multi-hop, and calibration traps (zero LLM-as-judge)
6. **Context-length decode cliff** (`4K -> 128K`) and **peak VRAM** (`nvidia-smi`)
7. **Speculative acceptance rate** (`draft_n_accepted / draft_n`) and **estimated cost/energy per 100 solved tasks**

## Repository Layout

```text
sovereign-bench/
├── bench/
│   ├── presets.py           # 14 presets (Muse 1.5 plain/DFlash-2/low/DEV=0/q4_0-KV/hybrid-KV;
│   │                        # Qwen 4 CPU n-gram + -ncmoe 10/12, MTP, q4_0-KV) + flag prober + multi-shard GGUF discovery
│   ├── tasks.py             # 24 deterministic tasks (8 coding, 6 JSON, 5 long-ctx, 5 calibration)
│   ├── graders.py           # Isolated subprocess Python test runner, strict JSON diff, calibration grader
│   ├── runner.py            # probe | eval (--smoke) | context-cliff; --endpoint or --manage-server
│   ├── eval_ttc.py          # Lane 2 2-mode evaluator (unassisted vs test_verified, feedback vs clean retry)
│   └── analyze.py           # Markdown leaderboard (+ conditional Esc col) + CSV + 2-panel Pareto PNG
├── ttc/
│   ├── gates.py             # Zero-GPU deterministic gates (trunc, fence, JSON, AST, opt-in sandboxed tests)
│   └── proxy.py             # OpenAI-compatible adaptive proxy on 127.0.0.1:9932 -> upstream llama-server
├── scripts/
│   ├── build_llama_sm89.sh  # Build & cache CUDA sm80;89 llama-server from ggml-org/llama.cpp
│   └── run-l4-bench.ps1     # Windows PowerShell wrapper for headless Colab L4 bursts via colab-job.ps1
└── tests/
    ├── test_harness.py      # Zero-GPU offline self-test (Lane 1: 24/24 refs + negative graders + discovery)
    └── test_ttc.py          # Zero-GPU offline tests (Lane 2: gates, security default, mock proxy e2e)
```

## 1. Offline Self-Tests (Zero GPU, Run Locally First)

Zero external dependencies (Python 3.10+ stdlib only; `matplotlib` optional for Pareto PNG charts):

```powershell
python .\tests\test_harness.py
python .\tests\test_ttc.py
```

## 2. Build Fresh `sm80;89` `llama-server` on Colab (PR #35153+ for `DFlash-2`)

Builds prior to PR #35153 (merged Dec 18, 2026 — e.g. `b13171`) do **not** include `DFlash-2` (`--spec-type draft-dflash2 -md <drafter.gguf>`). Inside a Colab VM with Drive mounted:

```bash
bash scripts/build_llama_sm89.sh \
  --cache-dir /content/drive/MyDrive/SovereignAI/runtimes/llama.cpp/colab-cache
```

Defaults to `--arch "80;89"` (covers A100 + L4 / RTX 40xx in one archive) and supports branch names, tags, full 40-char SHAs, **and** short hex SHAs (e.g. `--ref a5377922f`). Writes `llama-server-sm80-89-<sha>.tar.gz`, `latest-sm80-89.tar.gz`, and updates compatibility pointer `latest-sm89.tar.gz`.

## 3. Fast Live Test Against an Active `llama-server` / Tunnel

Point `bench/runner.py` directly at any local `llama-server` (`http://127.0.0.1:9931`) or Cloudflare tunnel (`https://<session>.trycloudflare.com` — built-in DoH fallback included):

```powershell
# 4-task smoke check (1 per category, ~1-2 min)
python .\bench\runner.py `
  --endpoint "https://<session>.trycloudflare.com" `
  --api-key "sk-sov-..." `
  --label "muse15_dflash_q4kv_low" `
  --reasoning-effort low `
  --smoke `
  --out .\results\smoke_muse15_dflash_q4kv_low.json

# Full 24-task evaluation (coding defaults to max_tokens=8192; pass --coding-max-tokens 2048 for tight-budget comparison)
python .\bench\runner.py `
  --endpoint "https://<session>.trycloudflare.com" `
  --api-key "sk-sov-..." `
  --label "muse15_dflash_med" `
  --reasoning-effort medium `
  --out .\results\eval_muse15_dflash_med.json

# Context-length decode cliff (4K -> 128K)
python .\bench\runner.py `
  --mode context-cliff `
  --endpoint "https://<session>.trycloudflare.com" `
  --api-key "sk-sov-..." `
  --label "muse15_dflash_q4kv_med" `
  --out .\results\cliff_muse15_dflash_q4kv_med.json
```

## 4. Managed Multi-Preset Matrix Sweep (Lane 1)

> **Calibration note:** `_build_haystack()` uses `approx_tokens // 59` (calibrated on `llama.cpp a537792` L4 where `// 22` produced `~58.4–59.2` real tokens/line). Earlier runs generated before this calibration (e.g. `eval_l4_muse.json`) exercised `~21K` real tokens per `longctx` task — pass `--longctx-tokens 21000` if comparing wall times apples-to-apples against those runs.

Inside a Colab L4 notebook (with Drive mounted) or on a local Linux 24 GB GPU box:

```bash
# 0-inference capability & file probe
python3 bench/runner.py --mode probe \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --out /content/outputs/probe.json

# Full managed matrix sweep (incremental JSON checkpoints + hard wall-clock budget)
# Default --max-tokens-cap is 12288 (0 disables cap); coding tasks default to 8192.
python3 bench/runner.py --mode eval --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets muse15_dflash_low,muse15_dflash_q4kv_low,muse15_dflash_med,muse15_dflash_xhigh,qwen4_q8kv_nothink,qwen4_q8kv_think,qwen4_mtp_think \
  --max-run-minutes 45 \
  --out /content/outputs/eval_l4_matrix.json

# Qwen 4 24 GB L4 comparison burst (-ncmoe 10 for q8_0 32K, -ncmoe 12 for MTP / q4_0 64K)
python3 bench/runner.py --mode eval --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets qwen4_q8kv_nothink,qwen4_q8kv_think,qwen4_mtp_think,qwen4_q4kv_think \
  --max-run-minutes 45 \
  --out /content/outputs/eval_l4_qwen4.json

# Compressed-KV context-cliff comparison (q8_0 vs q4_0)
python3 bench/runner.py --mode context-cliff --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets muse15_dflash_med,muse15_dflash_q4kv_med \
  --out /content/outputs/cliff_l4_kv.json
```

## 5. Lane 2: Adaptive Test-Time Compute Proxy (`low -> verify -> med`)

Runs on **one single** `Muse Glimmer 1.5 30B + DFlash-2 + q4_0 KV 64K` server with zero weight reload. Starts every request at `reasoning_effort="low"`, runs zero-GPU deterministic verification gates, and escalates to `medium` **only** on gate failure.

### Run as a Standalone OpenAI-Compatible Proxy (`127.0.0.1:9932`)

```powershell
python -m ttc.proxy `
  --upstream "https://<session>.trycloudflare.com" `
  --api-key "sk-sov-..." `
  --tier1-effort low `
  --tier2-effort medium `
  --retry-strategy feedback_retry `
  --log-jsonl .\results\ttc_traces.jsonl
```

Point any OpenAI-compatible client at `http://127.0.0.1:9932/v1`. Response headers expose `X-TTC-Tier`, `X-TTC-Escalated`, `X-TTC-Gate-Passed`, `X-TTC-Gate-Reason`, and `X-TTC-Total-Ms`; `GET /ttc/stats` returns live escalation rate and timing totals. Subprocess execution (`sovereign_ttc.test_code` / `--verify-cmd`) is **disabled by default** — pass `--allow-exec` only for trusted local callers.

### Benchmark Lane 2 Against Lane 1 Baselines (`bench/eval_ttc.py`)

`eval_ttc.py` reports two explicitly separated modes to keep syntax-vs-logic trade-offs transparent:
- **`unassisted` (Mode A):** Zero oracle leakage (prompt/JSON/truncation/fence/AST gates only).
- **`test_verified` (Mode B):** Agentic loop passing unit tests (`test_code` + `forbid_imports`) into isolated `python -I` execution.

```bash
# Single shared Muse 1.5 + DFlash-2 + q4_0 KV 64K server across both modes & retry strategies
python3 bench/eval_ttc.py --manage-server \
  --preset muse15_dflash_q4kv_med \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --modes unassisted,test_verified \
  --strategies feedback_retry,clean_retry \
  --baseline-json /content/outputs/eval_l4_muse_pr3.json \
  --log-jsonl /content/outputs/ttc_traces_l4.jsonl \
  --out /content/outputs/eval_ttc_l4.json
```

## 6. Generate Leaderboard, CSV & Pareto Chart

```powershell
python .\bench\analyze.py .\results\eval_*.json `
  --csv .\results\summary.csv `
  --plot .\results\pareto_24gb.png
```
