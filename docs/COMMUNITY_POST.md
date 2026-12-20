# Draft Community Post (`r/LocalLLaMA` / `llama.cpp` Discussions)

> **Before posting:** Commit the scrubbed artifacts staged in `docs/results/` onto `main` and flip the repo public. All metric/audit checks below are resolved.

---

**Title:** Benchmarking `Muse Glimmer 1.5 30B + DFlash-2` vs. `Qwen 4 35B-A3B + MTP` on a single 24 GB L4 in `llama.cpp` (cost per solved task + adaptive `low -> verify -> med` proxy)

Raw `tok/s` is a rough proxy once reasoning tokens and speculative acceptance rates vary by effort level, so I put together a small zero-dependency MIT-licensed benchmark (`sovereign-bench`) to measure **wall-clock seconds, VRAM, and compute cost per verified solved task** on a single **24 GB NVIDIA L4 (`sm89`)** with `llama.cpp` `a5377922f` (`PR #35153+`).

No LLM-as-judge: 24 deterministic tasks (8 unit-tested Python problems run in `python -I`, 6 strict-JSON extraction/math tasks, 5 seeded multi-hop log retrievals at ~8K real tokens, and 5 calibration tasks with 3 abstention traps + 2 controls).

### What Worked (NVIDIA L4 24 GB, `llama.cpp a5377922f`)

1. **`DFlash-2` (`Q4_K_M`, 1.88 GB drafter) on `Muse Glimmer 1.5 30B` (`UD-Q4_K_XL`, 15.69 GB):**
   - 4-task smoke: **15.60 → 81.14 tok/s** (**5.20×** decode speedup, **2.85×** end-to-end) in **17.0 GiB VRAM**.
   - `LLAMA_DFLASH_DEV=1` (default) beat `DEV=0` by **+7.5%** decode (`81.14` vs `75.48 tok/s`) for **+0.3 GiB** VRAM.
2. **`q4_0` KV doubles usable context inside the same VRAM:**
   - `q8_0` (`-c 32768`): passed needle retrieval at **32,234 tokens** (`71.9 tok/s` decode, **17.36 GiB**).
   - `q4_0` (`-c 65536`): passed needle retrieval at **64,511 tokens** (`38.9 tok/s` decode, **17.35 GiB**).
3. **24-Task Matrix (`8192` coding cap, `cache_prompt=false`):**
   - `muse15_dflash_med` (`q8_0`, 32K): **23/24 (96%, 8/8 coding)**, `0/24` trunc, **66.83 tok/s**, `24.1%` spec acc, `24.77s/solved`, `17.0 GiB`.
   - `muse15_dflash_q4kv_low` (`q4_0`, 64K): **21/24 (88%, 6/8 coding)**, `0/24` trunc, **72.09 tok/s**, `31.8%` spec acc, **11.67s/solved**, `16.9 GiB`.
   - `qwen4_q8kv_nothink` (`-ot per_layer_token_embd=CPU -ncmoe 10`): **20/24 (83%, 5/8 coding)**, `0/24` trunc, `33.37 tok/s`, `17.8 GiB` (prefill `144.9s` vs Muse's `59.9s`).
   - `qwen4_q8kv_think` (`-ncmoe 10`): **20/24 (83%, 5/8 coding)**, `2/24` trunc, `38.09 tok/s`, `17.8 GiB`.
   - `qwen4_mtp_think` (`-ncmoe 12`): **18/24 (75%, 3/8 coding)**, `3/24` trunc, `52.02 tok/s` (`59.0%` spec acc), `17.6 GiB`.
4. **Adaptive `low -> verify -> med` OpenAI-compatible proxy (`ttc/proxy.py`, single 64K `q4_0` server):**
   - Runs every request at `reasoning_effort="low"`, runs zero-GPU deterministic checks (truncation, fence, JSON, AST, and opt-in isolated unit tests), and escalates to `medium` only on gate failure.
   - `test_verified` recovered **3/3** escalated coding bugs with **0** false-positive escalations, matching always-`medium`'s **23/24 (8/8 coding)** at **11.43s/solved** (`1` esc, **2.17×** lower wall/CU) and **16.54s/solved** (`2` esc, **1.50×** lower wall/CU).
   - Unassisted structural checks alone (`allow_exec=False`) missed **3/3** clean-parsing logic bugs — executable tests are what unlock the reliability lift.

### Caveats & Limitations

- **L4 (`sm89`) only:** Results won't translate 1:1 to RTX 3090 (Ampere) or 4090 (higher memory bandwidth and different Tensor-core balance).
- **Small sample / `temp=1.0` variance (`n=24`):** Across 6 `low` Tier-1 draws (`41/48 = 85.4%` coding), `2/6` happened to score `8/8` without escalating (`~28%` chance per draw), so expected adaptive savings are roughly **~1.6×–1.9×**, not guaranteed `2.17×` every run.
- **`feedback_retry` vs `clean_retry` & `cache_prompt=true`:** The two retry modes escalated different coding tasks (`code_08` vs `code_04` + `code_06`), and `cache_prompt=true` happened to have `0/24` escalations (`-7.9%` prefill from shared prompt prefixes; `11,390` vs `11,430` tokens, `min/med/max` `41.6/84.49/116.5` vs `44.2/73.75/119.3 tok/s`, `200.6s` vs `201.0s` total decode, identical `30.5%` spec acc — per-task distribution variance rather than a decode speedup). A paired replay on identical failing drafts is still on the todo list.
- **No full 24-task plain baseline:** Plain `15.60 tok/s` decode was only timed on the 4-task smoke test to save Colab Compute Units.
- **Pre-`8192` `xhigh`:** `xhigh` was only run under the earlier `2048`/`2560` coding cap (where it dropped to `15/24`, `20.8%` spec acc, `60.98 tok/s`); not re-run at `8192`.
- **Single shared JSON miss (`json_05_cli_flags_parse`):** Audited in both `test_verified` `feedback_retry` runs (`eval_ttc_l4.json` and `eval_ttc_l4_cached.json`): `$.cpu_overrides[0]: expected 'per_layer_token_embd', got 'per_layer_token_embd=CPU'` — a prompt-spec ambiguity (the prompt did not ask to strip `=CPU`), kept unedited at `23/24` as graded so published tables match the raw JSONs verbatim.
- **Colab billing note:** The harness default assumes `1.5 CU/hr` for `Est CU/100`. Observed Colab Pro L4 High-RAM session deltas ran **~2.6–3.0 CU/hr** (`3.72 CU` over 85 min in PR #3; `1.82 CU` over 36 min in Lane 2 including spin-up/idle), putting absolute cost ~1.73×–2.00× higher (`~1.79–2.06 CU/100` for always-`med` vs. `~0.83–0.95 CU/100` for single-esc `test_verified` `feedback_retry`). Relative multipliers (`1.50×–2.17×` single-run, `~1.6×–1.9×` expected) are invariant to the hourly rate.

### Working Copy-Paste Recipes

- **Muse Glimmer 1.5 30B (64K, `q4_0` KV, `DFlash-2` on L4 24 GB):**
  ```bash
  llama-server -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf \
    -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
    -c 65536 -ngl 999 -ngld 999 -fa on -np 1 \
    -ctk q4_0 -ctv q4_0 --no-mmproj \
    --spec-type draft-dflash2 --spec-draft-n-max 15 \
    --temp 1.0 --top-p 0.95 --top-k 64
  ```
- **Qwen 4 35B-A3B (`UD-Q4_K_M`, 2 shards, L4 24 GB):** add `-ot per_layer_token_embd=CPU -ncmoe 10` (`q8_0`, 32K) or `-ncmoe 12` (`mtp` / `q4_0` 64K) to fit comfortably around `17.6–17.8 GiB` VRAM.

Repo (MIT, stdlib-only): `https://github.com/andrewfallan-alt/sovereign-bench`
