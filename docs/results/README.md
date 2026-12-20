# Published L4 Benchmark Artifacts

Raw working directories (`results/` and `outputs/`) are intentionally git-ignored so temporary logs, unvetted experiments, and local paths stay out of Git history.

Copy **verified, sanitized** artifacts here before flipping `sovereign-bench` public:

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

## Pre-Publish Checklist (Run Locally Before Pushing)

1. **Secret & path scrub:** Confirm none of the JSON files contain `sk-sov-...` keys, Cloudflare tunnel URLs, or personal usernames/paths you do not want public (note: `--endpoint` runs record the endpoint string inside `server_preset`, whereas `--manage-server` runs only record local paths like `/content/drive/...`).
2. **Verify `json_05_cli_flags_parse` failure string** (the lone miss across full `med` and Lane 2 runs — check whether Muse returned `=CPU` suffixes in `cpu_overrides`, and update the README note accordingly).
3. **Verify `eval_ttc_l4_cached.json` vs `eval_ttc_l4.json` completion tokens & per-task `decode_tps`** to confirm why median decode spiked to `84.49 tok/s` while total decode time stayed flat (`200.6s` vs `201.0s`).
4. **Re-check `colab usage` L4 hourly rate** and note the real CU/hr rate next to the default `1.5 CU/hr` assumption in `README.md`.
5. **Regenerate combined CSV & PNG** directly from the tracked JSONs:
   ```powershell
   python .\bench\analyze.py `
     .\docs\results\eval_l4_muse_pr3.json `
     .\docs\results\eval_l4_qwen4_pr3.json `
     .\docs\results\eval_ttc_l4.json `
     .\docs\results\eval_ttc_l4_cached.json `
     --csv .\docs\results\summary_lane2_l4.csv `
     --plot .\docs\results\pareto_lane2_l4.png
   ```
