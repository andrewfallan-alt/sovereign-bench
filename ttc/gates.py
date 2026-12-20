"""Deterministic, zero-GPU verification gates for adaptive test-time compute (Lane 2).

All gates run strictly offline with Python stdlib only. Subprocess execution gates
(`check_python_tests`, `check_verify_cmd`) are strictly opt-in (`allow_exec=True`)
and run inside isolated temporary directories with minimal environments and hard timeouts.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_FENCE_LINE_RE = re.compile(r"^\s*`{3,}")
_PY_BLOCK_RE = re.compile(r"```(?:python|py)\s*\r?\n([\s\S]*?)```", re.I)
_ANY_BLOCK_RE = re.compile(r"```[a-zA-Z0-9_-]*\s*\r?\n([\s\S]*?)```")
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\r?\n([\s\S]*?)```", re.I)

_SAFE_ENV_KEYS = ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PYTHONHOME")

_JSON_INTENT_CUES = (
    "return only valid json",
    "return only json",
    "respond with only json",
    "output only json",
    "valid json only",
    "json only",
)
_PYTHON_INTENT_CUES = (
    "single ```python",
    "only a ```python",
    "```python code block",
    "return only python",
)


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    reason: str
    detail: str = ""
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_python_blocks(raw: str, allow_generic_fence: bool = False) -> list[str]:
    text = raw or ""
    blocks = [b.strip() for b in _PY_BLOCK_RE.findall(text) if b.strip()]
    if blocks:
        return blocks
    if allow_generic_fence:
        return [b.strip() for b in _ANY_BLOCK_RE.findall(text) if b.strip()]
    return []


def extract_python_code(raw: str) -> str:
    blocks = extract_python_blocks(raw, allow_generic_fence=True)
    if blocks:
        return max(blocks, key=len)
    return (raw or "").strip()


def extract_json_value(raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty response")

    fenced = _JSON_BLOCK_RE.findall(text)
    for block in reversed(fenced):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    obj_start = text.find("{")
    obj_end = text.rfind("}")
    if obj_start != -1 and obj_end > obj_start:
        try:
            return json.loads(text[obj_start : obj_end + 1])
        except json.JSONDecodeError:
            pass

    arr_start = text.find("[")
    arr_end = text.rfind("]")
    if arr_start != -1 and arr_end > arr_start:
        return json.loads(text[arr_start : arr_end + 1])

    raise ValueError("No valid JSON object or array found")


def _check_forbidden_imports(tree: ast.AST, forbidden: list[str]) -> str | None:
    if not forbidden:
        return None
    bad = set(forbidden)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in bad:
                    return f"Forbidden import used: {root}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".", 1)[0]
            if root in bad:
                return f"Forbidden import used: {root}"
    return None


def _clip(text: str, limit: int = 600) -> str:
    s = (text or "").strip()
    if len(s) <= limit:
        return s
    return "..." + s[-limit:]


def _message_text(messages: list[dict[str, Any]]) -> str:
    """Extract system instructions plus the latest user turn (avoids stale multi-turn gate leaks)."""
    parts: list[str] = []
    last_user_idx = -1
    for i, m in enumerate(messages):
        if m.get("role") == "user":
            last_user_idx = i
    for i, m in enumerate(messages):
        role = m.get("role")
        if role != "system" and i != last_user_idx:
            continue
        c = m.get("content", "")
        if isinstance(c, str):
            parts.append(c)
        elif isinstance(c, list):
            for item in c:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    return "\n".join(parts)


def detect_request_expectations(messages: list[dict[str, Any]], payload: dict[str, Any]) -> dict[str, Any]:
    """Infer lightweight non-oracle structural expectations from standard OpenAI fields and prompt text."""
    expect_json = False
    required_keys: list[str] = []
    expect_python = False

    rf = payload.get("response_format")
    if isinstance(rf, dict):
        rf_type = str(rf.get("type", "")).lower()
        if rf_type == "json_object":
            expect_json = True
        elif rf_type == "json_schema":
            expect_json = True
            schema = (rf.get("json_schema") or {}).get("schema")
            if isinstance(schema, dict) and isinstance(schema.get("required"), list):
                required_keys = [str(k) for k in schema["required"] if isinstance(k, str)]

    prompt_low = _message_text(messages).lower()
    if not expect_json and any(cue in prompt_low for cue in _JSON_INTENT_CUES):
        expect_json = True
    if any(cue in prompt_low for cue in _PYTHON_INTENT_CUES):
        expect_python = True

    return {
        "expect_json": expect_json,
        "required_keys": required_keys,
        "expect_python": expect_python,
    }


def check_empty_or_truncated(content: str, finish_reason: str | None) -> GateResult:
    if finish_reason == "length":
        return GateResult(
            name="empty_or_truncated",
            passed=False,
            reason="truncated",
            detail="Response stopped at max_tokens (finish_reason='length').",
        )
    if not (content or "").strip():
        return GateResult(
            name="empty_or_truncated",
            passed=False,
            reason="empty_content",
            detail="Response content was empty.",
        )
    return GateResult(name="empty_or_truncated", passed=True, reason="ok")


def check_unclosed_fence(content: str) -> GateResult:
    fence_lines = sum(1 for ln in (content or "").splitlines() if _FENCE_LINE_RE.match(ln))
    if fence_lines % 2 == 1:
        return GateResult(
            name="unclosed_fence",
            passed=False,
            reason="unclosed_code_fence",
            detail=f"Detected odd number of markdown code fence markers ({fence_lines}).",
        )
    return GateResult(name="unclosed_fence", passed=True, reason="ok")


def check_json(content: str, required_keys: list[str] | None = None) -> GateResult:
    try:
        parsed = extract_json_value(content)
    except Exception as exc:
        return GateResult(
            name="json",
            passed=False,
            reason="invalid_json",
            detail=_clip(str(exc), 300),
        )
    if required_keys:
        if not isinstance(parsed, dict):
            return GateResult(
                name="json",
                passed=False,
                reason="json_not_object",
                detail=f"Expected JSON object with keys {required_keys}, got {type(parsed).__name__}.",
            )
        missing = [k for k in required_keys if k not in parsed]
        if missing:
            return GateResult(
                name="json",
                passed=False,
                reason="json_missing_keys",
                detail=f"Missing required JSON key(s): {missing}",
            )
    return GateResult(name="json", passed=True, reason="ok")


def check_python_ast(
    content: str,
    forbid_imports: list[str] | None = None,
    expect_python: bool = False,
) -> GateResult:
    blocks = extract_python_blocks(content, allow_generic_fence=expect_python)
    if not blocks:
        if expect_python:
            return GateResult(
                name="python_ast",
                passed=False,
                reason="no_python_block",
                detail="Expected a fenced ```python code block but none was found.",
            )
        return GateResult(name="python_ast", passed=True, reason="skipped_no_python", skipped=True)

    forbidden = list(forbid_imports or [])
    for idx, code in enumerate(blocks, 1):
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            loc = f"line {exc.lineno}" if exc.lineno else "unknown line"
            return GateResult(
                name="python_ast",
                passed=False,
                reason="syntax_error",
                detail=f"Block {idx} SyntaxError ({loc}): {exc.msg}",
            )
        forbid_err = _check_forbidden_imports(tree, forbidden)
        if forbid_err:
            return GateResult(
                name="python_ast",
                passed=False,
                reason="forbidden_import",
                detail=forbid_err,
            )
    return GateResult(name="python_ast", passed=True, reason="ok")


def check_python_tests(
    content: str,
    test_code: str,
    forbid_imports: list[str] | None = None,
    timeout_sec: float = 6.0,
) -> GateResult:
    code = extract_python_code(content)
    if not code:
        return GateResult(
            name="python_tests",
            passed=False,
            reason="no_python_code",
            detail="No Python code could be extracted for test execution.",
        )

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        loc = f"line {exc.lineno}" if exc.lineno else "unknown line"
        return GateResult(
            name="python_tests",
            passed=False,
            reason="syntax_error",
            detail=f"SyntaxError ({loc}): {exc.msg}",
        )

    forbid_err = _check_forbidden_imports(tree, list(forbid_imports or []))
    if forbid_err:
        return GateResult(
            name="python_tests",
            passed=False,
            reason="forbidden_import",
            detail=forbid_err,
        )

    script = code + "\n\n# --- TTC VERIFICATION TESTS ---\n" + test_code + "\nprint('__TTC_TESTS_PASSED__')\n"
    env = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"

    with tempfile.TemporaryDirectory(prefix="ttc_verify_") as tmpdir:
        test_path = Path(tmpdir) / "verify_solution.py"
        test_path.write_text(script, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-I", str(test_path)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                env=env,
            )
        except subprocess.TimeoutExpired:
            return GateResult(
                name="python_tests",
                passed=False,
                reason="test_timeout",
                detail=f"Verification timed out after {timeout_sec:.1f}s.",
            )
        except Exception as exc:
            return GateResult(
                name="python_tests",
                passed=False,
                reason="test_runner_error",
                detail=_clip(str(exc), 300),
            )

    if res.returncode == 0 and "__TTC_TESTS_PASSED__" in (res.stdout or ""):
        return GateResult(name="python_tests", passed=True, reason="ok")
    err = _clip(res.stderr or res.stdout or f"exit code {res.returncode}", 600)
    return GateResult(
        name="python_tests",
        passed=False,
        reason="test_failed",
        detail=err,
    )


def check_verify_cmd(
    cmd: list[str],
    cwd: str | None = None,
    timeout_sec: float = 30.0,
) -> GateResult:
    env = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"
    try:
        res = subprocess.run(
            cmd,
            cwd=cwd or None,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            env=env,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return GateResult(
            name="verify_cmd",
            passed=False,
            reason="cmd_timeout",
            detail=f"Command timed out after {timeout_sec:.1f}s.",
        )
    except Exception as exc:
        return GateResult(
            name="verify_cmd",
            passed=False,
            reason="cmd_error",
            detail=_clip(str(exc), 300),
        )
    if res.returncode == 0:
        return GateResult(name="verify_cmd", passed=True, reason="ok")
    detail = _clip((res.stderr or "") + ("\n" + res.stdout if res.stdout else ""), 600)
    return GateResult(
        name="verify_cmd",
        passed=False,
        reason="cmd_failed",
        detail=detail or f"Command exited with code {res.returncode}.",
    )


def format_failure_digest(results: list[GateResult]) -> str:
    failed = [r for r in results if not r.passed]
    if not failed:
        return ""
    lines = []
    for r in failed:
        msg = f"- [{r.name}] {r.reason}"
        if r.detail:
            msg += f": {r.detail}"
        lines.append(msg)
    return "\n".join(lines)


def run_gates(
    content: str,
    finish_reason: str | None,
    *,
    expect_json: bool = False,
    required_keys: list[str] | None = None,
    expect_python: bool = False,
    forbid_imports: list[str] | None = None,
    test_code: str | None = None,
    allow_exec: bool = False,
    test_timeout_sec: float = 6.0,
    verify_cmd: list[str] | None = None,
    verify_cwd: str | None = None,
    verify_timeout_sec: float = 30.0,
) -> tuple[bool, list[GateResult], str]:
    """Run deterministic gates in order and return (all_passed, gate_results, failure_digest)."""
    results: list[GateResult] = []

    g_trunc = check_empty_or_truncated(content, finish_reason)
    results.append(g_trunc)
    if not g_trunc.passed:
        return False, results, format_failure_digest(results)

    g_fence = check_unclosed_fence(content)
    results.append(g_fence)
    if not g_fence.passed:
        return False, results, format_failure_digest(results)

    if expect_json or required_keys:
        results.append(check_json(content, required_keys=required_keys))

    g_ast = check_python_ast(content, forbid_imports=forbid_imports, expect_python=expect_python)
    results.append(g_ast)

    if test_code:
        if not allow_exec:
            results.append(
                GateResult(
                    name="python_tests",
                    passed=True,
                    reason="skipped_exec_disabled",
                    detail="Subprocess test execution disabled (start proxy with --allow-exec to enable).",
                    skipped=True,
                )
            )
        elif g_ast.passed:
            results.append(
                check_python_tests(
                    content,
                    test_code=test_code,
                    forbid_imports=forbid_imports,
                    timeout_sec=test_timeout_sec,
                )
            )

    if verify_cmd:
        if not allow_exec:
            results.append(
                GateResult(
                    name="verify_cmd",
                    passed=True,
                    reason="skipped_exec_disabled",
                    detail="Command verification disabled (start proxy with --allow-exec to enable).",
                    skipped=True,
                )
            )
        else:
            results.append(check_verify_cmd(verify_cmd, cwd=verify_cwd, timeout_sec=verify_timeout_sec))

    all_ok = all(r.passed for r in results)
    return all_ok, results, format_failure_digest(results)
