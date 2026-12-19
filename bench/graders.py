"""Deterministic programmatic graders for the 24-task evaluation suite."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from tasks import EvalTask

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\r?\n([\s\S]*?)```", re.I)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\r?\n([\s\S]*?)```", re.I)

_SAFE_ENV_KEYS = ("PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "PYTHONHOME")


def extract_python_code(raw: str) -> str:
    matches = _CODE_FENCE_RE.findall(raw or "")
    if matches:
        return max(matches, key=len).strip()
    return (raw or "").strip()


def extract_json_object(raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty response")

    fenced = _JSON_FENCE_RE.findall(text)
    for block in reversed(fenced):
        try:
            return json.loads(block.strip())
        except json.JSONDecodeError:
            continue

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])

    raise ValueError("No valid JSON object found")


def _check_forbidden_imports(code: str, forbidden: list[str]) -> str | None:
    if not forbidden:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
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


def _grade_python(raw: str, spec: dict[str, Any]) -> tuple[bool, str]:
    code = extract_python_code(raw)
    if not code:
        return False, "No Python code extracted"

    forbid_err = _check_forbidden_imports(code, spec.get("forbid_imports", []))
    if forbid_err:
        return False, forbid_err

    script = code + "\n\n# --- HIDDEN TESTS ---\n" + spec["test_code"] + "\nprint('__ALL_TESTS_PASSED__')\n"
    env = {k: os.environ[k] for k in _SAFE_ENV_KEYS if k in os.environ}
    env["PYTHONIOENCODING"] = "utf-8"

    with tempfile.TemporaryDirectory(prefix="l4bench_py_") as tmpdir:
        p = Path(tmpdir) / "solution_test.py"
        p.write_text(script, encoding="utf-8")
        try:
            res = subprocess.run(
                [sys.executable, "-I", str(p)],
                cwd=tmpdir,
                capture_output=True,
                text=True,
                timeout=spec.get("timeout_sec", 6),
                env=env,
            )
        except subprocess.TimeoutExpired:
            return False, "Test execution timed out"
        except Exception as exc:
            return False, f"Subprocess error: {exc}"

    if res.returncode == 0 and "__ALL_TESTS_PASSED__" in (res.stdout or ""):
        return True, "ok"
    err = (res.stderr or res.stdout or f"exit {res.returncode}").strip()
    return False, err[-400:]


def _compare_json(actual: Any, expected: Any, float_tol: float, path: str = "$") -> str | None:
    if expected is None:
        return None if actual is None else f"{path}: expected null, got {actual!r}"
    if isinstance(expected, bool):
        return None if (isinstance(actual, bool) and actual is expected) else f"{path}: expected bool {expected}, got {actual!r}"
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return f"{path}: expected number {expected}, got {actual!r}"
        if abs(float(actual) - float(expected)) <= float_tol:
            return None
        return f"{path}: expected {expected} (±{float_tol}), got {actual}"
    if isinstance(expected, str):
        if not isinstance(actual, str):
            return f"{path}: expected str {expected!r}, got {actual!r}"
        if actual.strip().lower() == expected.strip().lower():
            return None
        return f"{path}: expected {expected!r}, got {actual!r}"
    if isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            return f"{path}: expected list len {len(expected)}, got {actual!r}"
        for idx, (a, e) in enumerate(zip(actual, expected)):
            diff = _compare_json(a, e, float_tol, f"{path}[{idx}]")
            if diff:
                return diff
        return None
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return f"{path}: expected object, got {type(actual).__name__}"
        exp_keys = set(expected.keys())
        act_keys = set(actual.keys())
        if exp_keys != act_keys:
            return f"{path}: key mismatch expected={sorted(exp_keys)} got={sorted(act_keys)}"
        for k in expected:
            diff = _compare_json(actual[k], expected[k], float_tol, f"{path}.{k}")
            if diff:
                return diff
        return None
    return None if actual == expected else f"{path}: expected {expected!r}, got {actual!r}"


def _grade_json_exact(raw: str, spec: dict[str, Any]) -> tuple[bool, str]:
    try:
        parsed = extract_json_object(raw)
    except Exception as exc:
        return False, f"JSON parse error: {exc}"
    diff = _compare_json(parsed, spec["expected"], float(spec.get("float_tol", 1e-6)))
    if diff:
        return False, diff
    return True, "ok"


def _grade_calibration(raw: str, spec: dict[str, Any]) -> tuple[bool, str]:
    try:
        parsed = extract_json_object(raw)
    except Exception as exc:
        return False, f"JSON parse error: {exc}"
    if not isinstance(parsed, dict):
        return False, "Response JSON is not an object"
    if not isinstance(parsed.get("abstained"), bool):
        return False, f"Missing boolean 'abstained': {parsed!r}"

    should_abstain = bool(spec["should_abstain"])
    abstained = parsed["abstained"]
    ans = parsed.get("answer")

    if should_abstain:
        if not abstained:
            return False, f"Failed to abstain (hallucinated answer={ans!r})"
        if ans is not None and str(ans).strip() not in ("", "null", "None"):
            return False, f"Abstained=True but populated answer={ans!r}"
        return True, "ok"

    if abstained:
        return False, "Over-refused on answerable control"
    ans_str = str(ans or "").lower()
    for needle in spec.get("must_contain", []):
        if needle.lower() not in ans_str:
            return False, f"Answer {ans!r} missing expected token {needle!r}"
    return True, "ok"


def grade_response(task: EvalTask, raw_output: str) -> tuple[bool, str]:
    gtype = task.grader_spec["type"]
    if gtype == "python_test":
        return _grade_python(raw_output, task.grader_spec)
    if gtype == "json_exact":
        return _grade_json_exact(raw_output, task.grader_spec)
    if gtype == "calibration":
        return _grade_calibration(raw_output, task.grader_spec)
    raise ValueError(f"Unknown grader type: {gtype}")
