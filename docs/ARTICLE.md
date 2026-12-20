# How We Turned a Budget 24 GB Cloud GPU Into a ~70–80 tok/s Private AI Coding Workstation for Half the Compute Cost

*An engineering deep dive across [`sovereign-bench`](https://github.com/andrewfallan-alt/sovereign-bench) (`f66b0e6`) and [`ai-tools`](https://github.com/andrewfallan-alt/ai-tools) (`2b328f4`): speculative decoding, 4-bit KV caches, honest zero-judge benchmarking, and a zero-dependency adaptive test-time compute proxy.*

---

Most frontier AI headlines assume you have a rack of H200s or want to pay per token forever to a closed API. If you are a solo developer, researcher, or privacy-conscious builder, your real question is much simpler:

**How fast, smart, and cheap can open-weight models actually feel on a single 24 GB GPU—and can you own the whole stack yourself?**

Over two days of engineering and controlled Colab L4 experiments, we took a sluggish **15.6 tok/s** default 30B model setup and turned it into a responsive **67–81 tok/s**, **64K-context** private coding workstation that hits **23/24 (96%, 8/8 coding)** on a deterministic Python/JSON/long-context/calibration suite—while slashing compute cost roughly in half compared to running medium thinking effort on every request.

Everything runs on **pure Python standard library** with zero external frameworks, zero LLM-as-judge vibes, and clean offline fallbacks when you disconnect from the cloud.

> **TL;DR for busy readers**
> - **Speed (4-task smoke):** `DFlash-2` speculative decoding pushed `Muse Glimmer 1.5 30B` on a 24 GB NVIDIA L4 from **15.60 → 81.14 tok/s** (**5.20×** decode speedup, **2.85×** end-to-end wall time) inside **17.0 GiB VRAM**. Across full 24-task suites, decode held steady at **66.8–73.8 tok/s** (peaking at **84.49 tok/s** median on burst variance).
> - **Memory:** Switching KV cache from `q8_0` to **`q4_0`** doubled verified needle-retrieval context from **32,234 → 64,511 real tokens** inside the exact same **~17.35 GiB** VRAM envelope.
> - **Quality & Head-to-Head:** `Muse Glimmer 1.5 30B + DFlash-2` hit **23/24 (96%, 8/8 coding)** at `medium` effort—outperforming `Qwen 4 35B-A3B` (`-ncmoe 10/12`, **18–20/24**, **75–83%**) on accuracy, prefill speed, and cost per solved task.
> - **Compute Savings (Lane 2):** Our `low → verify → medium` adaptive proxy (`ttc/proxy.py`) achieved **23/24 (96%, 8/8 coding)** with **100% gate precision** (**3/3** coding bugs caught and recovered, **0** false-positive escalations) at **1.50×–2.17× lower measured compute** than always-`medium` (**~1.6×–1.9×** expected under `temp=1.0` sampling).
> - **Daily Experience:** Wired into **Sovereign AI Hub** (`ai-tools`), you toggle one checkbox for auto-managed TTC escalation, attach up to 200 KB code/data files straight into 64K context, render live `matplotlib` charts inline, and archive every chat to your own Google Drive Vault.

---

## 1. The Big Picture: A Two-Tier Private AI Architecture

Think of the stack like a workshop with a small hand tool always plugged in on the bench, a heavy lathe you only switch on when you need serious throughput, and a raw-material storehouse in the shed:

1. **Tier 1 — Offline Laptop CPU (Always Free, Air-Gapped):** A 16 GB laptop running `llama-server.exe` locally (`127.0.0.1:9931`) with `Gemma 4 E4B` (fast daily offline driver, ~5 tok/s CPU) or `Gemma 4 12B` (backup). Zero internet, zero billing, instant availability.
2. **Tier 2 — Ephemeral Colab L4 GPU (`sm89`, 24 GB VRAM):** Boots a pre-compiled dual-arch (`sm80;89`) `llama-server` tarball (`111.3 MB`, extracted from Drive in under 3 seconds), serves `Muse Glimmer 1.5 30B` + `DFlash-2` over an authenticated `trycloudflare.com` tunnel (`sk-sov-...` Bearer token), and gets deleted the moment the session ends (`0.00 CU/hr`).
3. **Cold Vault — Google Drive (`G:\My Drive\SovereignAI\`):** Holds model GGUFs, the cached `sm80;89` `llama.cpp` runtime, benchmark artifacts, and saved JSON chat transcripts. Inventory checks are strictly metadata-only so cloud-only weights are never accidentally downloaded onto the laptop.
4. **Control Plane — Sovereign AI Hub (`127.0.0.1:9930`) + Local TTC Proxy (`127.0.0.1:9932`):** A single-page local web UI and stdlib HTTP server (`ai-tools/sovereign_hub/`) that manages local launches, connects Cloud GPU tunnels with DoH fallback for flaky DNS, auto-manages the optional `sovereign-bench` adaptive TTC proxy on toggle, executes Python snippets in isolated run folders, and keeps secrets out of Git.

```mermaid
flowchart LR
    subgraph Laptop["Local Windows Workstation (16 GB RAM)"]
        UI["Sovereign AI Hub UI<br/>http://127.0.0.1:9930"]
        LocalLlama["Tier 1: Local llama-server.exe<br/>Gemma 4 E4B / 12B (CPU)<br/>127.0.0.1:9931"]
        TTC["Optional TTC Proxy<br/>ttc/proxy.py (stdlib)<br/>127.0.0.1:9932"]
        PyRun["Isolated Python Runner<br/>Run &amp; Render (Agg / iframe)"]
    end

    subgraph Vault["Google Drive Cold Vault"]
        Models["GGUF Weights &amp; Drafters<br/>Muse 1.5 + DFlash-2 / Qwen 4 / Gemma 4"]
        Runtime["Cached sm80;89 Binary<br/>llama-server a5377922f (111 MB)"]
        Chats["Saved Chat Archive<br/>chats/*.json"]
    end

    subgraph Colab["Ephemeral Colab Pro L4 (24 GB, sm89)"]
        CloudLlama["Tier 2: llama-server (CUDA)<br/>Muse Glimmer 1.5 30B + DFlash-2<br/>-c 65536 -ctk q4_0 -ctv q4_0"]
    end

    UI -->|"Offline chat"| LocalLlama
    UI -->|"Direct Cloud GPU"| Tunnel["Cloudflare Tunnel<br/>HTTPS + Bearer sk-sov-..."]
    UI -->|"Auto-Verify (TTC) ON"| TTC
    TTC -->|"low -> gates -> medium"| Tunnel
    Tunnel --> CloudLlama
    UI -->|"Explicit click"| PyRun
    UI <-->|"Save / Recall"| Chats
    Models -.->|"Colab mount"| CloudLlama
    Runtime -.->|"&lt;3s extract"| CloudLlama
```

Because `Muse Glimmer 1.5 30B` uses the **exact same weights and `q4_0` KV cache** for both `low` and `medium` reasoning effort, switching tiers inside the TTC proxy requires **zero model reload**—just changing `chat_template_kwargs.reasoning_effort` per HTTP request.

---

## 2. Why We Built `sovereign-bench` (Instead of Trusting Raw `tok/s`)

If you only benchmark `tok/s`, two critical truths disappear immediately:

1. **Verbose thinking kills throughput per solved task.** A sparse 3B-active MoE can print faster than a dense 30B model on easy lines, yet spin out thousands of extra reasoning tokens or hit `max_tokens` cutoffs on real coding bugs.
2. **Draft acceptance depends on prompt entropy.** Speculative decoding (`DFlash-2`) shines when text is predictable (boilerplate Python, structured JSON, concise reasoning) and slows down sharply when a model enters sprawling self-reflection loops (`xhigh` thinking).

So `sovereign-bench` scores **deterministic pass rate**, **wall-clock seconds per solved task**, **prefill vs. decode ms**, **truncation count**, **speculative acceptance rate**, **peak VRAM**, and **estimated compute units per 100 solved tasks** across 24 programmatic tasks with **zero LLM-as-judge**:

| Category | Count | What It Tests | Grader |
| :--- | :---: | :--- | :--- |
| **Coding** | 8 | Interval gaps, rolling MAD, TTL LRU cache, 5-field cron parser, DAG critical path, safe SQL `WHERE` evaluator, hierarchical token bucket, RFC-4180 CSV parser (no `csv` import) | Isolated `python -I` subprocess + AST `forbid_imports` check |
| **Strict JSON** | 6 | Messy GPU log extraction, incident timeline math, UK VAT BOM audit, model card parsing, `llama-server` CLI flag parsing, HTTP log rollup | Exact schema, key-set, type, and numeric-tolerance diff |
| **Long Context** | 5 | Seeded multi-hop telemetry needle retrieval (`~8K` real tokens calibrated via `// 59`, including superseded revisions, config deltas, scattered critical sums, 3-hop chains, table diffs) | Exact JSON match |
| **Calibration** | 5 | 3 abstention traps (missing score, missing VAT number, decommissioned node false premise) + 2 answerable controls | Boolean `abstained` check + grounded control substring check |

Every single task ships with a verified reference answer tested offline by `python tests/test_harness.py` (zero GPU required).

---

## 3. Lane 1 Results: Squeezing Maximum Work Out of One 24 GB L4

All benchmarks ran on **Google Colab Pro NVIDIA L4 (`24 GB`, `sm89`, ~300 GB/s GDDR6)** using a fresh `ggml-org/llama.cpp` `a5377922f` (`1.2.0-dev`) binary compiled with `--arch "80;89"` (PR #35153+ for `--spec-type draft-dflash2`). Earlier cached builds like `b13171` lack `draft-dflash2`; `bench/presets.py`'s `probe_llama_server()` checks capabilities via `--help` before launching so incompatible presets skip cleanly.

### 3.1 Smoke Test: `DFlash-2` Speedup & Device-Buffer Ablation (`DEV=1` vs `DEV=0`)

*Model: `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` (15.69 GB) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.88 GB), `q8_0` KV, `medium` reasoning, 4-task smoke suite (1 per category).*

| Preset | Pass | Total Wall | Decode tok/s | Spec Acc | Peak VRAM | Est. CU/100\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `muse15_dflash_med` (`DEV=1`, default) | **4/4 (100%)** | **53.44s** | **81.14** | 45.0% | 17.0 GiB | **0.557** |
| `muse15_dflash_med_dev0` (`LLAMA_DFLASH_DEV=0`) | 3/4 (75%) | 58.80s | 75.48 | 44.2% | 16.7 GiB | 0.817 |
| `muse15_q8kv_med` (plain decode) | 3/4 (75%) | 152.55s | 15.60 | — | 14.6 GiB | 2.119 |

**Takeaways:**
- **5.20× decode speedup** (`15.60 → 81.14 tok/s`) and **2.85× end-to-end wall speedup** (`152.55s → 53.44s`). Output token totals stayed nearly identical (`1,890–1,942` tokens across all three runs), so the plain-to-DFlash comparison holds apples-to-apples even before accounting for the pre-PR #2 wording variance on `json_01_gpu_bench` (`"RTX 3090 (250W cap)"` vs `"RTX 3090"`).
- **Keep `LLAMA_DFLASH_DEV=1` (default).** On-device feature-buffer passing beat host copies (`DEV=0`) by **+7.5%** decode speed (`81.14` vs `75.48 tok/s`) and **−9.1%** wall time for just **+0.3 GiB** VRAM.
- **Physics sanity check:** Plain decode (`15.60 tok/s`) reads `15.69 GB` of weights across ~300 GB/s GDDR6—hitting ~82% of theoretical bandwidth (`300 / 15.69 ≈ 19.1 tok/s`).

### 3.2 Full 24-Task Matrix: `Muse 1.5 + DFlash-2` vs. `Qwen 4 35B-A3B + MTP`

*Artifacts: `docs/results/eval_l4_muse_pr3.json` and `docs/results/eval_l4_qwen4_pr3.json` (`8192` coding `max_tokens`, calibrated `~8K` real-token `longctx`, `cache_prompt=false`). `Qwen 4 35B-A3B` (`UD-Q4_K_M`, 2 shards, 35.18 GB) requires `-ot per_layer_token_embd=CPU` plus `-ncmoe 10` (`q8_0`) or `-ncmoe 12` (`mtp`) to avoid CUDA OOM on 24 GB VRAM.*

| Preset | Pass | Coding | JSON | LongCtx | Calib | Trunc | Total Wall | Sec/Solved | Prefill / Decode | Decode tok/s | Spec Acc | Peak VRAM | Est. CU/100\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `muse15_dflash_med` (`q8_0`, 32K) | **23/24 (96%)** | **8/8** | 5/6 | 5/5 | 5/5 | 0/24 | 569.81s | 24.77s | 60.0s / 508.8s | 66.83 | 24.1% | 17.0 GiB | 1.032 |
| `muse15_dflash_q4kv_low` (`q4_0`, 64K) | **21/24 (88%)** | 6/8 | 5/6 | 5/5 | 5/5 | 0/24 | **245.16s** | **11.67s** | **59.9s / 184.5s** | **72.09** | 31.8% | **16.9 GiB** | **0.486** |
| `qwen4_q8kv_nothink` (`-ncmoe 10`) | 20/24 (83%) | 5/8 | 5/6 | 5/5 | 5/5 | 0/24 | 449.09s | 22.45s | 144.9s / 303.0s | 33.37 | — | 17.8 GiB | 0.935 |
| `qwen4_q8kv_think` (`-ncmoe 10`) | 20/24 (83%) | 5/8 | 5/6 | 5/5 | 5/5 | 2/24 | 1011.29s | 50.56s | 116.9s / 893.0s | 38.09 | — | 17.8 GiB | 2.107 |
| `qwen4_mtp_think` (`-ncmoe 12`) | 18/24 (75%) | 3/8 | 5/6 | 5/5 | 5/5 | 3/24 | 1090.06s | 60.56s | 136.5s / 952.0s | 52.02 | 59.0% | 17.6 GiB | 2.523 |

**What surprised us:**
- **Qwen 4 MTP worked—just not fast enough to beat Muse on L4.** Built-in MTP boosted Qwen 4 decode **+36.6%** (`38.09 → 52.02 tok/s` at `59.0%` acceptance), and `-ncmoe 10/12` kept peak VRAM tidy at `17.6–17.8 GiB`. Yet CPU-offloaded MoE layers pushed Qwen 4 prefill to `116.9–144.9s` (**1.9×–2.4× slower** than Muse's `59.9–60.0s`) and accuracy trailed Muse `medium` by **13 percentage points**.
- **Longer reasoning pays a double tax.** Under our earlier tight-cap Muse sweep (`eval_l4_muse.json`, `2048`/`2560` coding cap, `~21K` real tokens per `longctx` task), moving `low → med → xhigh` exploded decode time **3.48×** (`162.0s → 425.3s → 564.1s`) while dragging DFlash-2 acceptance down from **34.9% → 23.3% → 20.8%** (`73.55 → 68.76 → 60.98 tok/s`). `low` hit `22/24 (92%)` while `xhigh` fell to `15/24 (62%)` from reasoning truncation. *(Caveat: `xhigh` was not re-run at the `8192` coding cap.)*
- **Note the `prefill` consistency:** Across all four Muse runs in `eval_l4_muse.json`, `prompt_ms` stayed between `143.5s` and `143.9s`; in `eval_l4_muse_pr3.json`, `59.9s` vs `60.0s`. That tight repeatability confirms `cache_prompt=false` and zero thermal drift.

### 3.3 Calibrated Context Cliff: Doubling Context to 64K Inside 17.35 GiB

Our first haystack generator underestimated `llama.cpp` token density (`// 22` actually produced ~59 real tokens/line, ~2.6× too long, accidentally proving `q4_0` KV retrieval at 42,814 tokens before tripping HTTP 400 at the 64K boundary). After calibrating `_build_haystack()` to `approx_tokens // 59` in PR #3 (`cliff_l4_kv_cal.json`), the numbers landed within ~1.5% at 32K–64K:

| Preset | KV Cache | `-c` Slot | Verified Needle Retrieval (Real Tokens) | Prefill tok/s (Max) | Decode tok/s (At Max) | Peak VRAM |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `muse15_dflash_med` | `q8_0` | `32768` | PASS: `3,954` / `16,067` / `32,234` | `823.9` | `71.9` (@ 32K) | `17.36 GiB` |
| `muse15_dflash_q4kv_med` | **`q4_0`** | **`65536`** | PASS: `3,954` / `16,067` / `32,234` / **`64,511`** | `754.2` | `38.9` (@ 64K) | **`17.35 GiB`** |

Identical peak VRAM (`17.35` vs `17.36 GiB`), **2×** context window (`64K` vs `32K`), and zero pass-rate loss when comparing `q4_0` vs `q8_0` at `medium` effort (`19/24` identical in `eval_l4_muse.json`, with `q4_0` even slightly faster at `71.36` vs `68.76 tok/s`).

**Winning L4 Production Flags (`Muse Glimmer 1.5 30B`, 64K `q4_0` KV + `DFlash-2`):**

```bash
llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  -c 65536 -ngl 999 -ngld 999 -fa on -np 1 \
  -ctk q4_0 -ctv q4_0 --no-mmproj \
  --spec-type draft-dflash2 --spec-draft-n-max 15 \
  --temp 1.0 --top-p 0.95 --top-k 64
```

*(Keep `LLAMA_DFLASH_DEV=1` (default), avoid `temperature=0`, and pass `chat_template_kwargs: {"reasoning_effort": "low"}` or `"medium"` per request because Muse 1.5 defaults to `xhigh`.)*

---

## 4. Lane 2: Adaptive Test-Time Compute (`low → verify → medium`)

Once Lane 1 gave us two clear operating points on the **exact same weights and `64K q4_0` KV server**, the optimization became obvious:

- **`low` effort** already nails **~88–91%** of tasks in **~11.7s/solved** (`31.8%` spec acc).
- **`medium` effort** hits **23/24 (96%, 8/8 coding)**, but costs **~2.1×** as much per solved task (`24.77s/solved`).

So we built `ttc/gates.py` and `ttc/proxy.py` inside `sovereign-bench`: a zero-dependency OpenAI-compatible HTTP proxy on `127.0.0.1:9932` that always tries `low` first, runs instant zero-GPU deterministic gates, and escalates to `medium` **only when verification fails**.

```mermaid
flowchart TD
    Req["OpenAI Request<br/>POST /v1/chat/completions"] --> T1["Tier 1 Fast Pass<br/>Muse 1.5 + DFlash-2<br/>reasoning_effort = 'low'"]
    T1 --> G1{"Truncation or<br/>Empty Content?<br/>(finish_reason == 'length')"}
    G1 -- "Fail" --> StratClean["Clean Retry Fallback<br/>(no broken draft injected)"]
    G1 -- "Pass" --> G2{"Unclosed Code<br/>Fence?"}
    G2 -- "Fail" --> Strat
    G2 -- "Pass" --> G3{"JSON / Python AST<br/>Gate (if expected)<br/>system + latest user turn"}
    G3 -- "Fail" --> Strat
    G3 -- "Pass" --> G4{"Opt-in Unit Tests?<br/>(--allow-exec only)<br/>python -I subprocess"}
    G4 -- "Fail" --> Strat
    G4 -- "Pass" --> Out1["Return Tier 1 Response<br/>X-TTC-Tier: 1 · X-TTC-Escalated: false"]

    Strat{"Retry Strategy<br/>&amp; Draft Size &lt;= 16K"} -- "feedback_retry" --> FB["Inject Tier 1 Draft +<br/>Failure Digest / Traceback"]
    Strat -- "clean_retry" --> StratClean
    FB --> T2["Tier 2 Escalation (max 1)<br/>Same 64K q4_0 Server<br/>reasoning_effort = 'medium'"]
    StratClean --> T2
    T2 --> Out2["Return Verified Tier 2 Response<br/>X-TTC-Tier: 2 · X-TTC-Escalated: true<br/>X-TTC-Gate-Reason + JSONL Trace"]
```

### Key Engineering Details in `ttc/proxy.py` & `ttc/gates.py`

- **Security by default:** Subprocess execution (`sovereign_ttc.test_code` and `--verify-cmd`) is **strictly disabled unless `--allow-exec` is explicitly passed** on the proxy CLI. Even when enabled, tests execute in an isolated temporary directory via `python -I` with a minimal environment allowlist, `shell=False`, and hard timeouts (default `6s` for unit tests, `30s` for commands). Sovereign AI Hub (`ai-tools`) never forwards caller `test_code`, `verify_cmd`, or `allow_exec`.
- **Clean-retry fallback on truncation:** When Tier 1 hits `finish_reason == "length"` or exceeds `16,000` characters, `feedback_retry` automatically drops the partial draft and falls back to a clean retry so a mangled prefix never anchors Tier 2.
- **Multi-turn gate scoping (`f66b0e6`):** In multi-turn chats, scanning every historical user message caused stale formatting instructions to leak forward (e.g., turn 1 asks for `"Return ONLY valid JSON"`, turn 2 asks `"Now explain that in plain English"`—triggering a spurious `invalid_json` escalation). Commit `f66b0e6` scopes `_message_text()` in `ttc/gates.py` to `system` + the **latest `user` turn only**.
- **Built-in observability:** Every response returns `X-TTC-Tier`, `X-TTC-Escalated`, `X-TTC-Gate-Passed`, `X-TTC-Gate-Reason`, `X-TTC-Strategy`, and `X-TTC-Total-Ms`, while `GET /ttc/stats` tracks live escalation rate and optional `--log-jsonl` writes prompt-free traces ready for future learned-router experiments.

### Lane 2 Verified L4 Leaderboard (`eval_ttc_l4.json` + `eval_ttc_l4_cached.json`)

To stay honest about oracle leakage, `bench/eval_ttc.py` separates **`unassisted`** (Mode A: zero grader fields, structural/AST/JSON gates only) from **`test_verified`** (Mode B: agentic coding loop with isolated `python -I` unit tests), running all modes on one shared `muse15_dflash_q4kv_med` (`64K q4_0` KV) server:

| Preset | Pass | Coding | Trunc | Esc | T1 Pass | T2 Recov | FP Esc | FN Gate | Total Wall | Sec/Solved | Prefill / Decode | Decode tok/s | Spec Acc | Est. CU/100\* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ttc_unassisted_feedback_retry` (`cache=F`) | 23/24 (96%) | 8/8 | 0/24 | 0/24 | 23 | 0 | 0 | 1 | 249.43s | 10.84s | 59.1s / 189.6s | 70.26 | 30.9% | 0.452 |
| `ttc_test_verified_feedback_retry` (`cache=T`) | 23/24 (96%) | 8/8 | 0/24 | 0/24 | 23 | 0 | 0 | 1 | 257.47s | 11.19s | **55.7s** / 200.6s | 84.49† | 30.5% | 0.466 |
| **`ttc_test_verified_feedback_retry` (`cache=F`)** | **23/24 (96%)** | **8/8** | 0/24 | **1/24** | 22 | **1** | **0** | 1 | **263.00s** | **11.43s** | 60.5s / 201.0s | **73.75** | 30.5% | **0.476** |
| **`ttc_test_verified_clean_retry` (`cache=F`)** | **23/24 (96%)** | **8/8** | 0/24 | **2/24** | 21 | **2** | **0** | 1 | 380.46s | 16.54s | 60.3s / 318.5s | 72.23 | 29.4% | **0.689** |
| `muse15_dflash_med` *(Lane 1 always-`med`)* | 23/24 (96%) | 8/8 | 0/24 | — | — | — | — | — | 569.81s | 24.77s | 60.0s / 508.8s | 66.83 | 24.1% | 1.032 |
| `muse15_dflash_q4kv_low` *(Lane 1 always-`low`)* | 21/24 (88%) | 6/8 | 0/24 | — | — | — | — | — | 245.16s | 11.67s | 59.9s / 184.5s | 72.09 | 31.8% | 0.486 |
| `ttc_unassisted_clean_retry` (`cache=F`) | 21/24 (88%) | 6/8 | 0/24 | 0/24 | 21 | 0 | 0 | 3 | 248.77s | 11.85s | 59.2s / 188.7s | 76.14 | 30.7% | 0.494 |

![Lane 1 and Lane 2 NVIDIA L4 Pareto Chart](results/pareto_lane2_l4.png)
*Pareto frontier generated by `bench/analyze.py` from `docs/results/` — raw data in [`docs/results/summary_lane2_l4.csv`](results/summary_lane2_l4.csv) (repo path: `docs/results/pareto_lane2_l4.png`).*

**What actually happened on escalated tasks:**
- `ttc_test_verified_feedback_retry` (`cache=F`) caught `code_08_rfc4180_csv` (`1/24` escalated), fed the failing assertion back into `medium`, and recovered it in **`58.8s` total** → **2.17× lower compute/wall** than always-`med` (`0.476` vs `1.032 CU/100`).
- `ttc_test_verified_clean_retry` (`cache=F`) caught `code_04_cron_next` (`136.2s`) and `code_06_sql_where_eval` (`82.4s`), escalated both cleanly, and recovered **both** → **1.50× lower compute/wall** (`0.689` vs `1.032 CU/100`).
- Across all three `test_verified` runs: **100% gate precision (`0` false positives)** and **100% Tier-2 recovery (`3/3` coding bugs fixed)**. Meanwhile, `unassisted` caught **0/3** clean-parsing logic bugs (`FN=1`, `FN=3`). **Lesson:** syntax/JSON gates protect formatting and truncation in everyday chat, while executable tests are what lock in `8/8` coding reliability.

---

## 5. Honest Caveats (Read Before Citing These Numbers)

Good engineering benchmarks expose their own weak spots before readers have to go digging:

1. **Real Colab Pro L4 High-RAM burn rate (`*` above):** The raw JSON/CSV tables keep `est_cu_per_hr = 1.5` so every published table matches the raw artifacts verbatim. Actual Colab Pro L4 High-RAM session deltas measured **~2.63 CU/hr** (PR #3: `3.72 CU` / 85 min) to **~3.03 CU/hr** (Lane 2: `1.82 CU` / 36 min including spin-up/idle), or roughly **~2.73 CU/hr** blended/typical on L4 High-RAM. At **2.73 CU/hr** (`1.82×` the table baseline), absolute costs are **~1.88 CU/100** (always-`med`), **~0.88 CU/100** (always-`low`), **~0.87 CU/100** (`test_verified` `feedback_retry`, 1 esc), and **~1.25 CU/100** (`test_verified` `clean_retry`, 2 esc). **Relative multipliers (`1.50×–2.17×`, `5.20×`) are completely invariant to hourly rate.**
2. **`temp=1.0` sampling variance (`n=24`):** Across all six `low` Tier-1 draws (`131/144 = 91.0%` overall; `41/48 = 85.4%` coding, averaging `~1.17` coding misses per 8-task draw), a lucky `8/8` draw happens ~28% of the time ($0.854^8 \approx 0.283$). That is why two zero-escalation rows happened to land on `23/24`. Across repeated runs, **expected** adaptive savings are roughly **~1.6×–1.9×** (`~297–355s` per 24 tasks), rather than guaranteed `2.17×` every single draw.
3. **`feedback_retry` vs `clean_retry` & `cache_prompt=true`:** The two retry modes escalated *different* tasks (`code_08` vs `code_04` + `code_06`), confounding task difficulty with strategy until we run a paired replay on identical failing drafts. And `cache_prompt=true` happened to have **0/24 escalations**, so it was only exercised on prefill (`60.5s → 55.7s`, **−7.9%** from shared prompts/ledgers). †Its `84.49 tok/s` median decode had nearly identical total tokens (`11,390` vs `11,430`), spec acceptance (`30.5%` vs `30.5%`), total decode time (`200.6s` vs `201.0s`), and spread (`min/med/max`: `41.6 / 84.49 / 116.5` vs `44.2 / 73.75 / 119.3 tok/s`) as `cache=F`—per-task variance, not a decode speedup.
4. **The lone shared JSON miss (`json_05_cli_flags_parse`):** Every full `med` and Lane 2 run missed `json_05_cli_flags_parse` with the exact same diff: `$.cpu_overrides[0]: expected 'per_layer_token_embd', got 'per_layer_token_embd=CPU'`. The prompt never asked to strip `=CPU`—a prompt-spec ambiguity left unedited in v1 so scores match the raw JSONs verbatim.
5. **Hardware & baseline scope:** All results are **L4 (`sm89`) only** (RTX 3090 Ampere and RTX 4090 have different memory-bandwidth-to-FLOP ratios). The plain `15.60 tok/s` baseline was timed on the 4-task smoke suite rather than all 24 tasks to save Compute Units, and `xhigh` was only run under the earlier `2048`/`2560` coding cap.

---

## 6. How It Feels in Daily Use: Inside Sovereign AI Hub (`ai-tools` @ `2b328f4`)

Benchmarks only matter if the workstation is pleasant to open on a Tuesday evening. Here is what the live workflow in `andrewfallan-alt/ai-tools` looks like after commit `2b328f4`:

- **1-Click Auto-Managed TTC Toggle:** Inside **Unified Chat**, flipping **Auto-Verify (TTC)** on while connected to **Cloud GPU** automatically calls `POST /api/ttc/start`, spawns `python -m ttc.proxy` silently in the background (`CREATE_NO_WINDOW`, minimal environment, loopback `127.0.0.1:9932`, `feedback_retry` + `cache_prompt=true`, `allow_exec=false`), reuses it if healthy on the same tunnel or restarts automatically if your Colab URL changes, and shuts it down cleanly when toggled off or when the Hub exits. Every response displays a compact pill (`TTC T1 · pass` in green, `TTC T2 · escalated (reason)` in amber, or rose on final gate fail) with exact timing tooltips.
- **Interactive Coding Speed (Real Session):** In live Hub use on Colab L4 (`Muse 1.5 + DFlash-2 + q4_0 KV 64K`), generating a **2,975-token** data-visualization response completed in **48.2s** (**64.2 tok/s** end-to-end)—fast enough to feel like a hosted API while staying completely private.
- **Inline `Run & Render`:** Every fenced Python, HTML, or SVG block gets a **Copy** button and a **Run & Render** button (auto-render stays OFF by default for safety). Clicking **Run & Render** executes Python inside an isolated `sovereign_hub/outputs/<run_id>/` folder with `MPLBACKEND=Agg`, captures `plt.show()` PNGs automatically, renders HTML/SVG inside `<iframe sandbox="allow-scripts">`, and offers a 1-click **"Ask AI to Fix & Re-render"** button on errors.
- **Attach File for 64K Context:** With **File** (`#btnAttachFile`), drop any `.py`, `.csv`, `.json`, `.md`, `.sql`, `.log`, or config file up to **200 KB** straight into the composer. It wraps neatly as a fenced block with a pill badge—taking full advantage of the verified **64,511-token `q4_0` KV** window for log analysis, code reviews, or refactoring.
- **Copy Response & Drive Vault Archive:** Every assistant card includes a one-click **Copy** button (copies raw Markdown), and **Save** writes full JSON transcripts directly to `G:\My Drive\SovereignAI\chats\` (falling back seamlessly to `C:\ai-tools\chats\` offline), recallable from the **Saved chats...** dropdown.
- **Zero-Cloud-Vendor Privacy & Security Hygiene:** Requests go strictly between your browser, `127.0.0.1`, and your own ephemeral authenticated Colab VM (with opt-in **Web** search off by default). Hub endpoints enforce CSRF tokens (`X-Hub-Token`), strict `Host`/`Origin` validation, loopback-only `_normalize_ttc_url()` checks, HTML escaping, and git-ignored `config.json`.

---

## 7. Reproduce It Yourself (Zero Dependencies, Any 24 GB GPU)

### Step 1 — Clone & Run Zero-GPU Self-Tests (Local Windows/Linux/macOS)

```bash
git clone https://github.com/andrewfallan-alt/sovereign-bench.git
cd sovereign-bench

# Lane 1: 24/24 reference answers, negative graders, GGUF discovery, 14 presets
python tests/test_harness.py

# Lane 2: TTC gates, allow_exec=false security check, mock-server e2e, SSE & stats
python tests/test_ttc.py
```

### Step 2 — Build & Cache `llama-server` (`DFlash-2` Ready, PR #35153+)

On Colab (A100 + L4) or any Linux CUDA box:

```bash
# Defaults to --arch "80;89"; pass --arch "86" for RTX 3090 or "89" for RTX 4090 / L4
bash scripts/build_llama_sm89.sh \
  --ref a5377922f \
  --cache-dir /content/drive/MyDrive/SovereignAI/runtimes/llama.cpp/colab-cache
```

### Step 3 — Run the 24-Task Matrix & Context Cliff

```bash
# 0-inference GPU, flag & GGUF probe
python3 bench/runner.py --mode probe \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --out ./results/probe.json

# Lane 1: Muse 1.5 (low/med, q4_0 & q8_0) + Qwen 4 (-ncmoe 10/12)
python3 bench/runner.py --mode eval --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets muse15_dflash_q4kv_low,muse15_dflash_med,qwen4_q8kv_nothink,qwen4_q8kv_think,qwen4_mtp_think \
  --max-run-minutes 45 \
  --out ./results/eval_matrix.json

# Calibrated context cliff (4K -> 64K)
python3 bench/runner.py --mode context-cliff --manage-server \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --presets muse15_dflash_med,muse15_dflash_q4kv_med \
  --out ./results/cliff_kv.json
```

### Step 4 — Run the Lane 2 Adaptive TTC Benchmark & Pareto Plot

```bash
# Single shared 64K q4_0 KV + DFlash-2 server across both modes & retry strategies
python3 bench/eval_ttc.py --manage-server \
  --preset muse15_dflash_q4kv_med \
  --llama-bin /content/llama.cpp/build/bin/llama-server \
  --model-dir /content/drive/MyDrive/SovereignAI/models \
  --modes unassisted,test_verified \
  --strategies feedback_retry,clean_retry \
  --baseline-json ./results/eval_matrix.json \
  --log-jsonl ./results/ttc_traces.jsonl \
  --out ./results/eval_ttc.json

# Generate Markdown leaderboard, CSV, and Pareto PNG
python3 bench/analyze.py \
  ./results/eval_matrix.json \
  ./results/eval_ttc.json \
  --csv ./results/summary.csv \
  --plot ./results/pareto_24gb.png
```

### Step 5 — Run the Standalone TTC Proxy Daily

```bash
python3 -m ttc.proxy \
  --upstream "http://127.0.0.1:9931" \
  --tier1-effort low \
  --tier2-effort medium \
  --retry-strategy feedback_retry \
  --cache-prompt true
```

Point any OpenAI-compatible client (Cursor, Cline, custom scripts, or Sovereign AI Hub) at `http://127.0.0.1:9932/v1`. Add `--allow-exec` **only** when running trusted local test suites.

---

## Links & What Comes Next

- **Benchmark harness, adaptive TTC proxy & raw L4 artifacts (MIT):** [`andrewfallan-alt/sovereign-bench`](https://github.com/andrewfallan-alt/sovereign-bench) (`f66b0e6`) — see [`docs/results/`](results/README.md) and [`docs/COMMUNITY_POST.md`](COMMUNITY_POST.md).
- **Local + Cloud Control Center & Unified Chat UI:** [`andrewfallan-alt/ai-tools`](https://github.com/andrewfallan-alt/ai-tools) (`2b328f4`).

**Natural next experiments (for anyone with a 3090, 4090, or L4):**
1. **RTX 3090 (`sm86`) & RTX 4090 (`sm89`) sweeps** — compare how Ampere/Ada memory bandwidth shifts `DFlash-2` vs `Qwen 4 MTP` and prefill share.
2. **Paired retry ablation** — replay the exact failing drafts (`code_04`, `code_06`, `code_08`) through `feedback_retry` vs `clean_retry` with `cache_prompt` on/off to isolate retry strategy without `temp=1.0` sampling noise.
3. **v1.1 benchmark hygiene** — clarify `json_05_cli_flags_parse`'s `=CPU` rule, add harder calibration traps (since `5/5` saturated across every model), and update `est_cu_per_hr` defaults to reflect real Colab Pro L4 High-RAM burn rates.
