# sovereign-bench

Reproducible, zero-LLM-judge benchmark harness for measuring **real inference-side compute multipliers on a single 24 GB GPU** (`Colab L4`, `RTX 3090`, `RTX 4090`) via `llama.cpp`.

## Why This Exists

Raw `tok/s` is a misleading metric for reasoning models and sparse MoEs:
- A dense 30B model (`Muse Glimmer 1.5 30B`) with **`DFlash-2`** speculative decoding may generate fewer tokens/sec than a 3B-active MoE (`Qwen 4 35B-A3B`), yet burn **~68% fewer thinking tokens** per solved task.
- Conversely, running at default `xhigh` reasoning effort can waste huge wall-clock time on routine prompts compared to `low` / `medium` effort.

`sovereign-bench` measures what actually matters at `batch=1` on 24 GB VRAM:
1. **Wall-clock seconds per verified solved task** (`sec_per_solved_task`), alongside **`total_wall_sec`** and **`avg_sec_per_task`** (so a single pass/fail swing never obscures raw speedups)
2. **Exact prefill vs. decode breakdown** (`timings.prompt_ms` and `timings.predicted_ms`)
3. **Completion tokens per verified solved task** (`tokens_per_solved_task`)
4. **Deterministic pass rate** across coding, strict JSON, long-context multi-hop, and calibration traps (zero LLM-as-judge)
5. **Context-length decode cliff** (`4K -> 128K`) and **peak VRAM** (`nvidia-smi`)
6. **Speculative acceptance rate** (`draft_n_accepted / draft_n`) and **estimated cost/energy per 100 solved tasks**

## Repository Layout

```text
sovereign-bench/
├── bench/
│   ├── presets.py           # 13 presets (Muse 1.5 plain/DFlash-2/low/DEV=0/q4_0-KV/hybrid-KV;
│   │                        # Qwen 4 CPU n-gram/MTP/q4_0-KV) + flag prober + multi-shard GGUF discovery
│   ├── tasks.py             # 24 deterministic tasks (8 coding, 6 JSON, 5 long-ctx, 5 calibration)
│   ├── graders.py           # Isolated subprocess Python test runner, strict JSON diff, calibration grader
│   ├── runner.py            # probe | eval (--smoke) | context-cliff; --endpoint or --manage-server
│   └── analyze.py           # Markdown leaderboard + CSV + 2-panel Pareto & context-cliff PNG
├── scripts/
│   ├── build_llama_sm89.sh  # Build & cache CUDA sm80;89 llama-server from ggml-org/llama.cpp
│   └── run-l4-bench.ps1     # Windows PowerShell wrapper for headless Colab L4 bursts via colab-job.ps1
└── tests/
    └── test_harness.py      # Zero-GPU offline self-test (24/24 references + negative graders + discovery)
```

## 1. Offline Self-Test (Zero GPU, Run Locally First)

Zero external dependencies (Python 3.10+ stdlib only; `matplotlib` optional for Pareto PNG charts):

```powershell
python .\tests\test_harness.py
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
  --label "muse15_dflash_med" `
  --reasoning-effort medium `
  --smoke `
  --out .\results\smoke_muse15_dflash_med.json

# Full 24-task evaluation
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

## 4. Managed Multi-Preset Matrix Sweep

Inside a Colab L4 notebook (with Drive mounted) or on a local Linux 24 GB GPU box:

```bash
# 0-inference capability & file probe
python3 bench/runner.py --mode probe \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --out /content/outputs/probe.json

# Full managed matrix sweep (incremental JSON checkpoints + hard wall-clock budget)
python3 bench/runner.py --mode eval --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets muse15_q8kv_low,muse15_q8kv_med,muse15_q8kv_xhigh,muse15_dflash_low,muse15_dflash_med,muse15_dflash_xhigh,qwen4_q8kv_nothink,qwen4_q8kv_think,qwen4_mtp_think \
  --max-run-minutes 45 \
  --out /content/outputs/eval_l4_matrix.json

# Compressed-KV context-cliff comparison (q8_0 vs q4_0)
python3 bench/runner.py --mode context-cliff --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets muse15_dflash_med,muse15_dflash_q4kv_med \
  --out /content/outputs/cliff_l4_kv.json
```

## 5. Generate Leaderboard, CSV & Pareto Chart

```powershell
python .\bench\analyze.py .\results\eval_*.json `
  --csv .\results\summary.csv `
  --plot .\results\pareto_24gb.png
```
