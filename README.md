# sovereign-bench

Reproducible, zero-LLM-judge benchmark harness and zero-dependency **adaptive test-time compute proxy** (`low -> verify -> med`) for measuring **real inference-side compute multipliers on a single 24 GB GPU** (`Colab L4`, `RTX 3090`, `RTX 4090`) via `llama.cpp`.

> **Hardware scope:** All published numbers below were measured on an **NVIDIA L4 (24 GB, `sm89`)** on Google Colab Pro with `ggml-org/llama.cpp` `a5377922f` (`1.2.0-dev`, built `sm80;89`, PR #35153+ for `DFlash-2`). Expect different throughput ratios on RTX 3090 / 4090 (different memory-bandwidth-to-FLOP ratios).

## Why This Exists

Raw `tok/s` is a misleading metric for reasoning models and sparse MoEs:
- A dense 30B model (`Muse Glimmer 1.5 30B`) with **`DFlash-2`** speculative decoding ran at **66.8–72.1 tok/s** inside **16.9–17.4 GiB VRAM** on an L4 (**5.20×** decode speedup over plain `15.60 tok/s` in the 4-task smoke test) and outperformed `Qwen 4 35B-A3B` (`-ncmoe 10/12` + `MTP`) on pass rate, prefill speed, and CU/100 solved.
- Default `xhigh` reasoning burned **3.48×** more decode time than `low` (`564.1s` vs `162.0s`) while dropping DFlash-2 acceptance from **34.9% → 20.8%**.
- Pairing `low` effort with deterministic verification gates and escalating to `medium` **only** on failure (`sovereign-ttc`) matched always-`medium`'s **23/24 (96%, 8/8 coding)** ceiling while cutting measured L4 CU/100 solved by **1.50×–2.17×** (expected **~1.6×–1.9×** under `temp=1.0` sampling rates).

`sovereign-bench` measures what matters at `batch=1` on 24 GB VRAM:
1. **Wall-clock seconds per verified solved task** (`sec_per_solved_task`), alongside **`total_wall_sec`** and **`avg_sec_per_task`** (so a single pass/fail swing never obscures raw speedups)
2. **Exact prefill vs. decode breakdown** (`timings.prompt_ms` and `timings.predicted_ms`)
3. **Truncation tracking** (`finish_reason == "length"` → `truncated_count` / `Trunc` column) to separate genuine reasoning failures from `max_tokens` cutoffs
4. **Completion tokens per verified solved task** (`tokens_per_solved_task`)
5. **Deterministic pass rate** across coding, strict JSON, long-context multi-hop, and calibration traps (zero LLM-as-judge)
6. **Context-length decode cliff** (`4K → 64K+`) and **peak VRAM** (`nvidia-smi`)
7. **Speculative acceptance rate** (`draft_n_accepted / draft_n`) and **estimated cost/energy per 100 solved tasks**

---

## Verified NVIDIA L4 (24 GB, `sm89`) Results

### A. 4-Task Smoke: `DFlash-2` Speedup & `LLAMA_DFLASH_DEV` Ablation
*Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.69 GB) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.88 GB), `q8_0` KV, `medium` reasoning, `llama.cpp a5377922f`.*

| Preset | Pass | Total Wall | Decode tok/s | Spec Acc | Peak VRAM | Est CU/100\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `muse15_dflash_med` (`DEV=1`) | 4/4 (100%) | **53.44s** | **81.14** | 45.0% | 17.0 GiB | **0.557** |
| `muse15_dflash_med_dev0` (`DEV=0`) | 3/4 (75%) | 58.80s | 75.48 | 44.2% | 16.7 GiB | 0.817 |
| `muse15_q8kv_med` (plain) | 3/4 (75%) | 152.55s | 15.60 | — | 14.6 GiB | 2.119 |

- **5.20×** decode speedup (`15.60 → 81.14 tok/s`) and **2.85×** end-to-end speedup (`152.55s → 53.44s`) on the 4-task smoke suite (token totals matched closely: `1,890–1,942` tokens across all three runs).
- Device-buffer feature injection (`DEV=1`, default) beat host copies (`DEV=0`) by **+7.5%** decode speed (`81.14` vs `75.48 tok/s`) for **+0.3 GiB** VRAM.
- Both `3/4` failures were pre-PR #2 wording variance on `json_01_gpu_bench` (`"RTX 3090 (250W cap)"` vs `"RTX 3090"`), clarified in PR #2.

### B. Lane 1: Full 24-Task Matrix (`8192` Coding Budget, Calibrated `~8K` `longctx`)
*`eval_l4_muse_pr3.json` + `eval_l4_qwen4_pr3.json` (`sovereign-bench @ 240f4f0`, `llama.cpp a537792`, `cache_prompt=false`). Qwen 4 35B-A3B (`UD-Q4_K_M`, 2 shards, 35.18 GB) ran with `-ot per_layer_token_embd=CPU` plus `-ncmoe 10` (`q8_0`) or `-ncmoe 12` (`mtp`).*

| Preset | Pass | Coding | JSON | LongCtx | Calib | Trunc | Total Wall | Sec / Solved | Prefill / Decode | Decode tok/s | Spec Acc | Peak VRAM | Est CU / 100\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `muse15_dflash_med` (`q8_0`, 32K) | **23/24 (96%)** | **8/8** | 5/6 | 5/5 | 5/5 | 0/24 | 569.81s | 24.77s | 60.0s / 508.8s | 66.83 | 24.1% | 17.0 GiB | 1.032 |
| `muse15_dflash_q4kv_low` (`q4_0`, 64K) | **21/24 (88%)** | 6/8 | 5/6 | 5/5 | 5/5 | 0/24 | **245.16s** | **11.67s** | **59.9s** / **184.5s** | **72.09** | 31.8% | **16.9 GiB** | **0.486** |
| `qwen4_q8kv_nothink` (`-ncmoe 10`) | 20/24 (83%) | 5/8 | 5/6 | 5/5 | 5/5 | 0/24 | 449.09s | 22.45s | 144.9s / 303.0s | 33.37 | — | 17.8 GiB | 0.935 |
| `qwen4_q8kv_think` (`-ncmoe 10`) | 20/24 (83%) | 5/8 | 5/6 | 5/5 | 5/5 | 2/24 | 1011.29s | 50.56s | 116.9s / 893.0s | 38.09 | — | 17.8 GiB | 2.107 |
| `qwen4_mtp_think` (`-ncmoe 12`) | 18/24 (75%) | 3/8 | 5/6 | 5/5 | 5/5 | 3/24 | 1090.06s | 60.56s | 136.5s / 952.0s | 52.02 | 59.0% | 17.6 GiB | 2.523 |

- Earlier pre-PR #3 sweep (`eval_l4_muse.json`, `2048`/`2560` coding cap, `~21K` real tok per `longctx` task) showed the reasoning-effort cliff under tight token caps: `low` **22/24** (`306.84s`, `73.55 tok/s`, `34.9%` acc) → `med` **19/24** (`570.52s`, `68.76 tok/s`, `23.3%` acc) → `xhigh` **15/24** (`709.32s`, `60.98 tok/s`, `20.8%` acc). Note: `xhigh` was **not** re-run at the `8192` coding cap.
- `q4_0` KV vs `q8_0` KV (`eval_l4_muse.json`, `med`): identical `19/24` pass rate, slightly faster median decode (`71.36` vs `68.76 tok/s`), `0.1 GiB` less peak VRAM (`16.9` vs `17.0 GiB`), and **2×** usable context capacity.

### C. Calibrated Context-Length Cliff (`cliff_l4_kv_cal.json`, `// 59`)
| Preset | KV Type | `-c` Slot | Verified Needle Retrieval (Real Tokens) | Prefill tok/s (Max) | Decode tok/s (Max) | Peak VRAM |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `muse15_dflash_med` | `q8_0` | `32768` | PASS: `3,954` / `16,067` / `32,234` | `823.9` | `71.9` (@ 32K) | `17.36 GiB` |
| `muse15_dflash_q4kv_med` | `q4_0` | `65536` | PASS: `3,954` / `16,067` / `32,234` / **`64,511`** | `754.2` | `38.9` (@ 64K) | `17.35 GiB` |

### D. Lane 2: Adaptive TTC (`low → verify → med`) vs. Lane 1 Baselines
*Single shared `muse15_dflash_q4kv_med` server (`64K q4_0 KV + DFlash-2`, zero weight reload). `eval_ttc_l4.json` + `eval_ttc_l4_cached.json`.*

| Preset | Pass | Coding | Trunc | Esc | Tier1 Pass | Tier2 Recov | FP Esc | FN Gate | Total Wall | Sec / Solved | Prefill / Decode | Decode tok/s | Spec Acc | Est CU / 100\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ttc_unassisted_feedback_retry` (`cache=F`) | 23/24 (96%) | 8/8 | 0/24 | 0/24 | 23 | 0 | 0 | 1 | 249.43s | 10.84s | 59.1s / 189.6s | 70.26 | 30.9% | 0.452 |
| `ttc_test_verified_feedback_retry` (`cache=T`) | 23/24 (96%) | 8/8 | 0/24 | 0/24 | 23 | 0 | 0 | 1 | 257.47s | 11.19s | **55.7s** / 200.6s | 84.49† | 30.5% | 0.466 |
| `ttc_test_verified_feedback_retry` (`cache=F`) | **23/24 (96%)** | **8/8** | 0/24 | **1/24** | 22 | **1** | **0** | 1 | 263.00s | **11.43s** | 60.5s / 201.0s | 73.75 | 30.5% | **0.476** |
| `ttc_test_verified_clean_retry` (`cache=F`) | **23/24 (96%)** | **8/8** | 0/24 | **2/24** | 21 | **2** | **0** | 1 | 380.46s | 16.54s | 60.3s / 318.5s | 72.23 | 29.4% | **0.689** |
| `muse15_dflash_med` *(Lane 1 full `med`)* | 23/24 (96%) | 8/8 | 0/24 | — | — | — | — | — | 569.81s | 24.77s | 60.0s / 508.8s | 66.83 | 24.1% | 1.032 |
| `muse15_dflash_q4kv_low` *(Lane 1 full `low`)* | 21/24 (88%) | 6/8 | 0/24 | — | — | — | — | — | 245.16s | 11.67s | 59.9s / 184.5s | 72.09 | 31.8% | 0.486 |
| `ttc_unassisted_clean_retry` (`cache=F`) | 21/24 (88%) | 6/8 | 0/24 | 0/24 | 21 | 0 | 0 | 3 | 248.77s | 11.85s | 59.2s / 188.7s | 76.14 | 30.7% | 0.494 |

- **Escalations triggered & recovered (100% precision, `0` false positives):**
  - `ttc_test_verified_feedback_retry` (`cache=F`): escalated `code_08_rfc4180_csv` (`58.8s`) → recovered to **PASS**.
  - `ttc_test_verified_clean_retry` (`cache=F`): escalated `code_04_cron_next` (`136.2s`) and `code_06_sql_where_eval` (`82.4s`) → recovered **both** to **PASS**.
- **Executable verification matters:** `unassisted` (truncation/fence/JSON/AST only) caught **0/3** clean-parsing coding bugs (`FN=1` and `FN=3`), whereas `test_verified` caught and recovered **3/3**.

![Lane 1 and Lane 2 NVIDIA L4 Pareto Chart](docs/results/pareto_lane2_l4.png)
*Generated via `bench/analyze.py` from the tracked JSONs in `docs/results/` — see [`summary_lane2_l4.csv`](docs/results/summary_lane2_l4.csv).*

### Methodology Notes & Caveats (Read Before Citing)
1. **Sampling variance (`temp=1.0`, `n=24`):** Across all six `low` Tier-1 draws (`131/144 = 91.0%` overall; `41/48 = 85.4%` coding, averaging `~1.17` coding misses per 8-task draw), a clean `8/8` draw happens roughly `~28%` of the time ($0.854^8 \approx 0.283$). That explains why `unassisted_feedback` and `test_verified (cache=T)` happened to hit `0/24` escalations (`23/24`), while `unassisted_clean` hit `21/24`. Expected CU savings under `test_verified` are roughly **`~1.6×–1.9×`** (`~297–355s` expected wall per 24 tasks), spanning the single-run measurements of **`1.50×`** (`2` escalations) to **`2.17×`** (`1` escalation).
2. **`feedback_retry` vs. `clean_retry` & `cache_prompt=true`:** The two strategies escalated *different* tasks (`code_08` vs `code_04` + `code_06`), so task difficulty is confounded with retry strategy until a paired replay runs on identical failing drafts. Likewise, `cache_prompt=true` had **zero escalations** (`Esc=0/24`), so it was only exercised on prefill (`-4.8s` / `-7.9%`: `60.5s → 55.7s` from shared prompts/ledgers). †Its `84.49 tok/s` median decode came from nearly identical total tokens (`11,390` vs `11,430`; `min/med/max` `41.6 / 84.49 / 116.5` vs `44.2 / 73.75 / 119.3 tok/s`), spec acceptance (`30.5%` vs `30.5%`), and total decode time (`200.6s` vs `201.0s`) as `cache=F` — confirming per-task distribution variance rather than a decode speedup.
3. **\*Compute Unit rate assumption (`1.5 CU/hr`):** `Est CU/100` in the tables keeps the harness default `1.5 CU/hr` L4 rate so values match the JSON/CSV outputs verbatim. Relative multipliers (`1.50×`, `2.17×`, `5.20×`) are invariant to the hourly rate. Observed Colab Pro L4 High-RAM session CU deltas ran **~2.6–3.0 CU/hr** (`3.72 CU` across the 85-min PR #3 session ≈ `2.63 CU/hr`; `1.82 CU` across the 36-min Lane 2 session ≈ `3.03 CU/hr` including spin-up/idle). At ~2.6–3.0 CU/hr, absolute costs are **~1.73×–2.00×** the table values (e.g., `muse15_dflash_med` **~1.79–2.06 CU/100**, `muse15_dflash_q4kv_low` **~0.84–0.97 CU/100**, `ttc_test_verified_feedback_retry` `cache=F` **~0.83–0.95 CU/100**, `ttc_test_verified_clean_retry` **~1.19–1.38 CU/100**).
4. **Full 24-task plain baseline extrapolated:** To conserve Compute Units, plain `15.60 tok/s` decode was measured on the 4-task smoke suite rather than all 24 tasks.
5. **Known task/eval notes:** `json_05_cli_flags_parse` failed across every full `med` and Lane 2 run; in both audited `test_verified` `feedback_retry` JSONs (`eval_ttc_l4.json` and `eval_ttc_l4_cached.json`), the failure was `$.cpu_overrides[0]: expected 'per_layer_token_embd', got 'per_layer_token_embd=CPU'` — a prompt-spec ambiguity (the prompt did not ask to strip `=CPU`), kept unedited in v1 scores so published tables match the raw JSONs verbatim (similar to the pre-PR #2 `json_01` wording note); `cal_01`–`05` saturated at `5/5` on every model; Qwen 4 `-ncmoe 10` showed a `28s` prefill spread (`116.9s` vs `144.9s`) across two runs, likely vCPU/RAM contention on Colab.

See [`docs/results/README.md`](docs/results/README.md) for publishable artifact layout and [`docs/COMMUNITY_POST.md`](docs/COMMUNITY_POST.md) for a ready-to-edit write-up draft.

---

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
├── docs/
│   ├── COMMUNITY_POST.md    # Draft r/LocalLLaMA / llama.cpp Discussions write-up
│   └── results/             # Tracked sanitized result artifacts (JSON/CSV/PNG; see docs/results/README.md)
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
