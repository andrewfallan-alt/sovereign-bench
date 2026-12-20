#!/usr/bin/env python3
"""Zero-GPU offline unit & mock-server integration tests for Lane 2 (sovereign-ttc)."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "bench"))

from analyze import render_markdown
from eval_ttc import run_task_via_ttc, summarize_ttc_runs
from tasks import build_task_suite
from ttc.gates import (
    check_empty_or_truncated,
    check_json,
    check_python_ast,
    check_python_tests,
    check_unclosed_fence,
    detect_request_expectations,
    run_gates,
)
from ttc.proxy import ProxyConfig, TTCService, make_handler


def test_gates_unit() -> None:
    assert not check_empty_or_truncated("", "stop").passed
    assert check_empty_or_truncated("   ", "stop").reason == "empty_content"
    assert check_empty_or_truncated("partial", "length").reason == "truncated"
    assert check_empty_or_truncated("ok", "stop").passed

    assert check_unclosed_fence("```python\nx = 1\n```").passed
    assert not check_unclosed_fence("```python\nx = 1\n").passed
    assert check_unclosed_fence("Inline `code` and ``more``.").passed

    assert check_json('{"a": 1, "b": 2}', required_keys=["a", "b"]).passed
    assert check_json('```json\n{"a": 1}\n```', required_keys=["a"]).passed
    assert check_json('{"a": 1}', required_keys=["a", "b"]).reason == "json_missing_keys"
    assert check_json("{bad json}").reason == "invalid_json"

    assert check_python_ast("```python\ndef f(x):\n    return x + 1\n```", expect_python=True).passed
    assert check_python_ast("```python\ndef f(x)\n    return x\n```").reason == "syntax_error"
    assert check_python_ast("```python\nimport csv\n```", forbid_imports=["csv"]).reason == "forbidden_import"
    assert check_python_ast("```python\nfrom csv import reader\n```", forbid_imports=["csv"]).reason == "forbidden_import"
    assert check_python_ast("plain answer", expect_python=False).skipped is True
    assert check_python_ast("plain answer", expect_python=True).reason == "no_python_block"

    assert check_python_tests("```python\ndef add(a, b): return a + b\n```", "assert add(2, 3) == 5").passed
    bad_t = check_python_tests("```python\ndef add(a, b): return a - b\n```", "assert add(2, 3) == 5")
    assert (not bad_t.passed) and bad_t.reason == "test_failed" and "AssertionError" in bad_t.detail
    to_t = check_python_tests("```python\nwhile True: pass\n```", "assert True", timeout_sec=1.0)
    assert (not to_t.passed) and to_t.reason == "test_timeout"

    # Security default: test_code must NOT execute when allow_exec=False
    with tempfile.TemporaryDirectory() as tmp:
        sentinel = Path(tmp) / "pwned.txt"
        evil_test = f"open(r'{sentinel}', 'w').write('boom')"
        ok, results, _ = run_gates("```python\nx = 1\n```", "stop", test_code=evil_test, allow_exec=False)
        assert ok is True
        assert not sentinel.exists(), "test_code executed despite allow_exec=False!"
        assert any(r.reason == "skipped_exec_disabled" for r in results)

    # Request expectation inference
    j_exp = detect_request_expectations(
        [{"role": "system", "content": "Return ONLY valid JSON."}],
        {},
    )
    assert j_exp["expect_json"] is True and j_exp["expect_python"] is False

    rf_exp = detect_request_expectations(
        [{"role": "user", "content": "Summarize."}],
        {"response_format": {"type": "json_schema", "json_schema": {"schema": {"required": ["id", "score"]}}}},
    )
    assert rf_exp["expect_json"] is True and rf_exp["required_keys"] == ["id", "score"]

    p_exp = detect_request_expectations(
        [{"role": "system", "content": "Return ONLY a single ```python code block."}],
        {},
    )
    assert p_exp["expect_python"] is True and p_exp["expect_json"] is False

    chat_exp = detect_request_expectations(
        [{"role": "user", "content": "Explain why caching helps LLM inference."}],
        {},
    )
    assert chat_exp["expect_json"] is False and chat_exp["expect_python"] is False


def _start_mock_upstream(
    responder: Callable[[dict[str, Any], int], dict[str, Any]],
) -> tuple[ThreadingHTTPServer, threading.Thread, list[dict[str, Any]], str]:
    recorded: list[dict[str, Any]] = []

    class MockHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path == "/health":
                raw = json.dumps({"status": "ok"}).encode("utf-8")
            elif self.path == "/v1/models":
                raw = json.dumps({"data": [{"id": "mock-muse-1.5"}]}).encode("utf-8")
            else:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            recorded.append(body)
            out = responder(body, len(recorded))
            raw = json.dumps(out).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), MockHandler)
    thr = threading.Thread(target=srv.serve_forever, daemon=True)
    thr.start()
    return srv, thr, recorded, f"http://127.0.0.1:{srv.server_port}"


def _mock_resp(content: str, finish_reason: str = "stop", comp_tok: int = 100) -> dict[str, Any]:
    return {
        "id": "mock-1",
        "object": "chat.completion",
        "created": 1766220000,
        "model": "mock-muse-1.5",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": finish_reason,
            }
        ],
        "usage": {"prompt_tokens": 50, "completion_tokens": comp_tok, "total_tokens": 50 + comp_tok},
        "timings": {
            "prompt_n": 50,
            "prompt_ms": 120.0,
            "predicted_n": comp_tok,
            "predicted_ms": 1000.0,
            "prompt_per_second": 416.7,
            "predicted_per_second": float(comp_tok),
            "draft_n": 100,
            "draft_n_accepted": 35,
        },
    }


def _post_json(url: str, payload: dict[str, Any], headers: dict[str, str] | None = None) -> tuple[dict[str, Any], Any]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=10.0) as r:
        return json.loads(r.read().decode("utf-8")), r.headers


def test_proxy_end_to_end() -> None:
    def responder(body: dict[str, Any], call_no: int) -> dict[str, Any]:
        assert "sovereign_ttc" not in body, "sovereign_ttc leaked upstream!"
        msg_str = json.dumps(body["messages"])
        effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
        if "CASE_PASS" in msg_str:
            return _mock_resp("```python\ndef f(x): return x\n```", comp_tok=40)
        if "CASE_SYNTAX" in msg_str:
            if effort == "low":
                return _mock_resp("```python\ndef f(x)\n    return x\n```", comp_tok=50)
            return _mock_resp("```python\ndef f(x):\n    return x\n```", comp_tok=90)
        if "CASE_TRUNC" in msg_str:
            if effort == "low":
                return _mock_resp("```python\ndef f(x):\n    return", finish_reason="length", comp_tok=100)
            return _mock_resp("```python\ndef f(x):\n    return x * 2\n```", comp_tok=60)
        if "CASE_LOGIC" in msg_str:
            if effort == "low":
                return _mock_resp("```python\ndef add(a, b): return a - b\n```", comp_tok=45)
            return _mock_resp("```python\ndef add(a, b): return a + b\n```", comp_tok=75)
        if "CASE_ALWAYS_BAD" in msg_str:
            return _mock_resp("{not valid json", comp_tok=25)
        return _mock_resp("ok", comp_tok=10)

    up_srv, up_thr, recorded, up_url = _start_mock_upstream(responder)
    with tempfile.TemporaryDirectory() as tmp:
        jsonl_path = str(Path(tmp) / "traces.jsonl")
        svc = TTCService(
            ProxyConfig(
                upstream=up_url,
                tier1_effort="low",
                tier2_effort="medium",
                retry_strategy="feedback_retry",
                allow_exec=True,
                log_jsonl=jsonl_path,
            )
        )
        px_srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(svc))
        px_thr = threading.Thread(target=px_srv.serve_forever, daemon=True)
        px_thr.start()
        px_url = f"http://127.0.0.1:{px_srv.server_port}"
        try:
            # 1. Tier-1 pass skips Tier 2
            recorded.clear()
            data, hdrs = _post_json(
                f"{px_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "CASE_PASS Return only a ```python code block."}]},
            )
            assert len(recorded) == 1
            assert recorded[0]["chat_template_kwargs"]["reasoning_effort"] == "low"
            assert hdrs["X-TTC-Tier"] == "1" and hdrs["X-TTC-Escalated"] == "false"
            assert data["sovereign_ttc"]["total_completion_tokens"] == 40

            # 2. Tier-1 SyntaxError escalates to medium with feedback digest
            recorded.clear()
            data, hdrs = _post_json(
                f"{px_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "CASE_SYNTAX Return only a ```python code block."}]},
            )
            assert len(recorded) == 2
            assert recorded[0]["chat_template_kwargs"]["reasoning_effort"] == "low"
            assert recorded[1]["chat_template_kwargs"]["reasoning_effort"] == "medium"
            assert "SyntaxError" in json.dumps(recorded[1]["messages"])
            assert hdrs["X-TTC-Tier"] == "2" and hdrs["X-TTC-Escalated"] == "true"
            assert data["sovereign_ttc"]["gate_passed"] is True
            assert data["sovereign_ttc"]["total_completion_tokens"] == 140

            # 3. Tier-1 truncation falls back to clean retry (no truncated assistant draft injected)
            recorded.clear()
            data, hdrs = _post_json(
                f"{px_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "CASE_TRUNC Return only a ```python code block."}]},
            )
            assert len(recorded) == 2
            assert all(m["role"] != "assistant" for m in recorded[1]["messages"])
            assert data["sovereign_ttc"]["attempts"][1]["mode"] == "clean_retry_fallback"
            assert data["sovereign_ttc"]["gate_passed"] is True

            # 4. test_code catches clean-parsing logic bug when allow_exec=True
            recorded.clear()
            data, hdrs = _post_json(
                f"{px_url}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "CASE_LOGIC write add(a, b)"}],
                    "sovereign_ttc": {"test_code": "assert add(2, 3) == 5"},
                },
            )
            assert len(recorded) == 2
            assert "AssertionError" in json.dumps(recorded[1]["messages"])
            assert data["sovereign_ttc"]["gate_passed"] is True

            # 5. Max escalations stops loop at 2 calls when Tier 2 also fails
            recorded.clear()
            data, hdrs = _post_json(
                f"{px_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "CASE_ALWAYS_BAD Return ONLY valid JSON."}]},
            )
            assert len(recorded) == 2
            assert data["sovereign_ttc"]["gate_passed"] is False
            assert hdrs["X-TTC-Gate-Passed"] == "false"

            # 6. Bypass header skips gating & escalation
            recorded.clear()
            _data, hdrs = _post_json(
                f"{px_url}/v1/chat/completions",
                {"messages": [{"role": "user", "content": "CASE_ALWAYS_BAD Return ONLY valid JSON."}]},
                headers={"X-TTC-Bypass": "1"},
            )
            assert len(recorded) == 1
            assert hdrs["X-TTC-Gate-Reason"] == "bypassed"

            # 7. SSE streaming mode emits valid OpenAI chunks + [DONE]
            recorded.clear()
            req = urllib.request.Request(
                f"{px_url}/v1/chat/completions",
                data=json.dumps(
                    {"stream": True, "messages": [{"role": "user", "content": "CASE_PASS Return only a ```python code block."}]}
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10.0) as r:
                raw_sse = r.read().decode("utf-8")
                assert r.headers["X-TTC-Tier"] == "1"
            assert "chat.completion.chunk" in raw_sse and "data: [DONE]" in raw_sse

            # 8. /ttc/stats and JSONL log populated
            with urllib.request.urlopen(f"{px_url}/ttc/stats", timeout=5.0) as r:
                stats = json.loads(r.read().decode("utf-8"))
            assert stats["requests"] == 7 and stats["escalated"] == 4 and stats["bypassed"] == 1
            lines = Path(jsonl_path).read_text(encoding="utf-8").splitlines()
            assert len(lines) == 6
        finally:
            px_srv.shutdown()
            px_srv.server_close()
            px_thr.join(timeout=3)
            up_srv.shutdown()
            up_srv.server_close()
            up_thr.join(timeout=3)


def test_eval_ttc_summary_and_analyze_column() -> None:
    tasks = build_task_suite(smoke=True, longctx_tokens=2000)
    code_task = next(t for t in tasks if t.category == "coding")

    def responder(body: dict[str, Any], call_no: int) -> dict[str, Any]:
        effort = (body.get("chat_template_kwargs") or {}).get("reasoning_effort")
        if effort == "low":
            return _mock_resp("```python\ndef merge_and_gaps(intervals, window):\n    return ([], [])\n```", comp_tok=40)
        return _mock_resp(code_task.reference_output, comp_tok=80)

    up_srv, up_thr, _rec, up_url = _start_mock_upstream(responder)
    try:
        # Mode A (unassisted): clean-parsing wrong code slips past AST gate -> false negative counted!
        svc_a = TTCService(ProxyConfig(upstream=up_url, allow_exec=False, include_attempt_content=True))
        res_a = run_task_via_ttc(svc_a, code_task, "unassisted", "feedback_retry", {}, 12288, 0)
        assert res_a["escalated"] is False and res_a["passed"] is False
        sum_a = summarize_ttc_runs("ttc_unassisted_feedback_retry", [res_a])
        assert sum_a["false_negative_gate_count"] == 1 and sum_a["escalated_count"] == 0

        # Mode B (test_verified): catches wrong logic on Tier 1, escalates to Tier 2, recovers!
        svc_b = TTCService(ProxyConfig(upstream=up_url, allow_exec=True, include_attempt_content=True))
        res_b = run_task_via_ttc(svc_b, code_task, "test_verified", "feedback_retry", {}, 12288, 0)
        assert res_b["escalated"] is True and res_b["passed"] is True
        assert res_b["tier1_passed_oracle"] is False
        assert res_b["completion_tokens"] == 120
        sum_b = summarize_ttc_runs("ttc_test_verified_feedback_retry", [res_b])
        assert sum_b["tier2_recovered_count"] == 1 and sum_b["escalated_count"] == 1
        md = render_markdown([sum_a, sum_b])
        assert "| Esc |" in md and "1/1" in md and "0/1" in md
    finally:
        up_srv.shutdown()
        up_srv.server_close()
        up_thr.join(timeout=3)


def main() -> int:
    test_gates_unit()
    test_proxy_end_to_end()
    test_eval_ttc_summary_and_analyze_column()
    print("ALL LANE 2 TTC SELF-TESTS PASSED (gates, security default, mock proxy e2e, eval_ttc, analyze Esc column).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
