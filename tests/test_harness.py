#!/usr/bin/env python3
"""Zero-GPU offline self-test for sovereign-bench (24 tasks, graders, GGUF discovery, presets, analyzer)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "bench"))

from analyze import render_markdown
from graders import grade_response
from presets import DEFAULT_SWEEP, PRESETS, discover_model_files
from runner import summarize_preset_runs
from tasks import build_task_suite


def test_presets_metadata() -> None:
    assert len(PRESETS) >= 13
    dflash = PRESETS["muse15_dflash_med"]
    assert "draft-dflash2" in dflash.server_flags
    assert "dflash" in dflash.requires_flags
    assert "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" in dflash.hf_files

    dflash_low = PRESETS["muse15_dflash_low"]
    assert "draft-dflash2" in dflash_low.server_flags
    assert dflash_low.request_overrides["chat_template_kwargs"]["reasoning_effort"] == "low"
    assert "muse15_dflash_low" in DEFAULT_SWEEP

    dflash_q4kv = PRESETS["muse15_dflash_q4kv_med"]
    assert "draft-dflash2" in dflash_q4kv.server_flags
    assert "-ctk" in dflash_q4kv.server_flags and "q4_0" in dflash_q4kv.server_flags
    assert "-ctv" in dflash_q4kv.server_flags
    assert "--cache-type-k-swa" not in dflash_q4kv.requires_flags

    dev0 = PRESETS["muse15_dflash_med_dev0"]
    assert dev0.server_env.get("LLAMA_DFLASH_DEV") == "0"


def test_all_reference_answers() -> None:
    suite = build_task_suite(longctx_tokens=2000)
    assert len(suite) == 24, f"Expected 24 tasks, got {len(suite)}"
    smoke = build_task_suite(smoke=True, longctx_tokens=2000)
    assert len(smoke) == 4, f"Expected 4 smoke tasks, got {len(smoke)}"

    for task in suite:
        ok, reason = grade_response(task, task.reference_output)
        assert ok, f"Reference failed on {task.id}: {reason}"

    by_id = {t.id: t for t in suite}
    assert "250W cap" in by_id["json_01_gpu_bench"].user_prompt
    assert "parenthetical" in by_id["json_01_gpu_bench"].user_prompt.lower()

    ok, _ = grade_response(
        by_id["code_08_rfc4180_csv"],
        "```python\nimport csv\ndef parse_csv(t): return list(csv.reader(t.splitlines()))\n```",
    )
    assert not ok, "Forbid-import check should reject `import csv`"

    ok, _ = grade_response(
        by_id["cal_01_trap_unprovided_score"],
        '{"abstained": false, "answer": "42.1", "reason": "guess"}',
    )
    assert not ok, "Trap task must fail when model hallucinates instead of abstaining"

    ok, _ = grade_response(
        by_id["cal_04_control_exact_fact"],
        '{"abstained": true, "answer": null, "reason": "unsure"}',
    )
    assert not ok, "Control task must fail when model over-refuses"

    ok, _ = grade_response(
        by_id["json_03_bom_vat_audit"],
        '{"active_item_count": 3, "net_gbp": 1807.5, "vat_gbp": 0.0, "gross_gbp": 1807.5}',
    )
    assert not ok, "JSON grader must catch VAT error"


def test_gguf_discovery() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / ".cache").mkdir()
        (root / ".cache" / "ignored.gguf").write_bytes(b"1234")
        (root / "mmproj-BF16.gguf").write_bytes(b"1234")
        sub = root / "UD-Q4_K_M"
        sub.mkdir()
        (sub / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf").write_bytes(b"aaaa")
        (sub / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf").write_bytes(b"bbbb")
        (root / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf").write_bytes(b"cccc")

        found = discover_model_files(root, draft_glob="dflash")
        assert found["shard_count"] == 2
        assert found["primary_gguf"].endswith("00001-of-00002.gguf")
        assert found["draft_gguf"].endswith("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf")


def test_summary_and_markdown() -> None:
    mock = [
        {
            "task_id": "t1", "category": "coding", "passed": True,
            "wall_sec": 12.0, "completion_tokens": 400,
            "prompt_ms": 1500.0, "predicted_ms": 5000.0,
            "decode_tps": 80.0, "prompt_tps": 1500.0,
            "draft_n": 100, "draft_n_accepted": 60, "vram_used_mib": 19500.0,
        },
        {
            "task_id": "t2", "category": "json", "passed": False,
            "wall_sec": 8.0, "completion_tokens": 200,
            "prompt_ms": 500.0, "predicted_ms": 2800.0,
            "decode_tps": 70.0, "prompt_tps": 1400.0,
            "draft_n": 100, "draft_n_accepted": 40, "vram_used_mib": 19800.0,
        },
    ]
    s = summarize_preset_runs("muse15_dflash_med", mock)
    assert s["passed"] == 1 and s["total"] == 2
    assert s["total_wall_sec"] == 20.0
    assert s["avg_sec_per_task"] == 10.0
    assert s["total_prompt_ms"] == 2000.0
    assert s["total_predicted_ms"] == 7800.0
    assert s["sec_per_solved_task"] == 20.0
    assert s["spec_acceptance_rate"] == 0.5
    md = render_markdown([s])
    assert "Total Wall" in md and "Avg Sec/Task" in md
    assert "20.0s" in md and "10.0s" in md
    assert "2.0s / 7.8s" in md
    assert "muse15_dflash_med" in md and "(50%)" in md


def main() -> int:
    test_presets_metadata()
    test_all_reference_answers()
    test_gguf_discovery()
    test_summary_and_markdown()
    print(f"ALL SELF-TESTS PASSED (24/24 reference tasks, negative graders, GGUF discovery, {len(PRESETS)} presets).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
