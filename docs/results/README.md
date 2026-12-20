# Published L4 Benchmark Artifacts

Raw working directories (`results/` and `outputs/`) are intentionally git-ignored so temporary logs, unvetted experiments, and local paths stay out of Git history.

Verified, sanitized artifacts belong in this directory before flipping `sovereign-bench` public:

```text
docs/results/
├── eval_l4_muse_pr3.json          # Lane 1 Muse 1.5 24-task matrix (8192 coding cap, //59 calibrated)
├── eval_l4_qwen4_pr3.json         # Lane 1 Qwen 4 35B-A3B (-ncmoe 10/12) 24-task matrix
├── cliff_l4_kv_cal.json           # Calibrated q8_0 (32K) vs q4_0 (64K) needle context-cliff
├── eval_ttc_l4.json               # Lane 2 adaptive TTC sweep (cache_prompt=false)
├── eval_ttc_l4_cached.json        # Lane 2 adaptive TTC sweep (cache_prompt=true)
├── ttc_traces_l4.jsonl            # Per-request TTC telemetry traces (no prompts/contents stored)
├── ttc_traces_l4_cached.jsonl     # Per-request TTC telemetry traces (cached run)
├── summary_lane2_l4.csv           # Combined CSV leaderboard from bench/analyze.py
└── pareto_lane2_l4.png            # 2-panel Pareto chart from bench/analyze.py
```

## Pre-Publish Checklist

- [x] **Secret & path scrub:** 0 hits across all 12 outputs (`sk-sov-...`, `trycloudflare.com`, sensitive paths).
- [x] **Audit `json_05_cli_flags_parse` failure string:** Confirmed `$.cpu_overrides[0]: expected 'per_layer_token_embd', got 'per_layer_token_embd=CPU'` in both `eval_ttc_l4.json` and `eval_ttc_l4_cached.json` (`test_verified` `feedback_retry`); documented in `README.md` and `docs/COMMUNITY_POST.md`.
- [x] **Audit `eval_ttc_l4_cached.json` vs `eval_ttc_l4.json` decode stats:** Confirmed `11,390` vs `11,430` tokens (`min/med/max` `41.6/84.49/116.5` vs `44.2/73.75/119.3 tok/s`, `200.6s` vs `201.0s` total decode, `30.5%` spec acc) — per-task distribution variance rather than a decode speedup.
- [x] **Record actual Colab Pro L4 High-RAM burn rate:** ~2.6–3.0 CU/hr from session deltas (`3.72 CU` / 85 min in PR #3; `1.82 CU` / 36 min in Lane 2 incl. spin-up/idle). Documented alongside the default `1.5 CU/hr` harness assumption.
- [x] **Commit staged artifacts in `docs/results/`** (the 7 JSON/JSONL files + `summary_lane2_l4.csv` + `pareto_lane2_l4.png` — landed in `07b56c4`, PR #5 merged at `b1baf88`). Flip `sovereign-bench` public under **Settings → Danger Zone → Change visibility** when ready.
