#!/usr/bin/env python3
"""Zero-dependency OpenAI-compatible adaptive test-time compute proxy (Lane 2).

Routes requests through:
  Tier 1 (fast effort, e.g. `low`) -> deterministic 0-GPU gate pipeline -> Tier 2 (`medium`)
  ONLY when a gate fails. Works against a single `llama-server` (e.g. Muse Glimmer 1.5 30B
  + DFlash-2 + q4_0 KV 64K with zero weight reload) or separate Tier-1 / Tier-2 upstreams.

Default bind: http://127.0.0.1:9932 (non-overlapping with Sovereign Hub 9930 / local llama 9931).
Subprocess test execution (`test_code` / `verify_cmd`) is OFF by default; enable explicitly
with `--allow-exec` only for trusted local callers.
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import http.client
import json
import os
import re
import secrets
import shlex
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

# Support both `python -m ttc.proxy` and direct `python ttc/proxy.py` execution
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ttc.gates import detect_request_expectations, run_gates

MAX_BODY_BYTES = 25 * 1024 * 1024
MAX_FEEDBACK_DRAFT_CHARS = 16000
_HEADER_SAFE_RE = re.compile(r"[\r\n]+")
_DOH_CACHE: dict[str, tuple[str, float]] = {}


def _resolve_host_doh(hostname: str) -> str | None:
    """Fallback DNS-over-HTTPS resolver when local DNS drops *.trycloudflare.com."""
    now = time.time()
    cached = _DOH_CACHE.get(hostname)
    if cached and cached[1] > now:
        return cached[0]
    for rr_type, rr_code in (("A", 1), ("AAAA", 28)):
        try:
            q = urllib.parse.urlencode({"name": hostname, "type": rr_type})
            req = urllib.request.Request(
                f"https://cloudflare-dns.com/dns-query?{q}",
                headers={"Accept": "application/dns-json"},
            )
            with urllib.request.urlopen(req, timeout=4.0) as r:
                data = json.loads(r.read().decode("utf-8", errors="replace"))
            for ans in data.get("Answer", []):
                if ans.get("type") == rr_code and ans.get("data"):
                    ip = ans["data"]
                    ttl = min(max(int(ans.get("TTL", 120)), 30), 600)
                    _DOH_CACHE[hostname] = (ip, now + ttl)
                    return ip
        except Exception:
            continue
    return None


class _DoHHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        try:
            super().connect()
            return
        except socket.gaierror:
            ip = _resolve_host_doh(self.host)
            if not ip:
                raise
            raw_sock = socket.create_connection((ip, self.port), self.timeout, self.source_address)
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)


class _DoHHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request):
        return self.do_open(
            lambda host, **kw: _DoHHTTPSConnection(host, context=ssl.create_default_context(), **kw),
            req,
        )


_HTTP_OPENER = urllib.request.build_opener(_DoHHTTPSHandler())


def _normalize_base_url(url: str) -> str:
    clean = (url or "").strip().rstrip("/")
    if clean.endswith("/v1"):
        clean = clean[:-3]
    return clean


def _safe_header_val(val: str, max_len: int = 180) -> str:
    s = _HEADER_SAFE_RE.sub(" ", str(val or "")).strip()
    s = s.encode("ascii", errors="replace").decode("ascii")
    return s[:max_len]


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    api_key: str = "",
    forward_auth: str = "",
    timeout: float = 240.0,
) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    elif forward_auth:
        headers["Authorization"] = forward_auth
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with _HTTP_OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


@dataclass
class ProxyConfig:
    upstream: str
    host: str = "127.0.0.1"
    port: int = 9932
    api_key: str = ""
    tier2_upstream: str = ""
    tier2_api_key: str = ""
    tier1_effort: str = "low"
    tier2_effort: str = "medium"
    retry_strategy: str = "feedback_retry"  # "feedback_retry" | "clean_retry"
    cache_prompt: bool = False
    max_escalations: int = 1
    max_tier1_tokens: int = 0
    max_tier2_tokens: int = 0
    req_timeout: float = 240.0
    test_timeout_sec: float = 6.0
    verify_cmd: list[str] = field(default_factory=list)
    verify_cwd: str = ""
    verify_timeout_sec: float = 30.0
    allow_exec: bool = False
    disable_ttc: bool = False
    proxy_token: str = ""
    log_jsonl: str = ""
    include_attempt_content: bool = False  # Internal opt-in for offline grading inside bench/eval_ttc.py


class TTCStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.requests = 0
        self.bypassed = 0
        self.tier1_only = 0
        self.escalated = 0
        self.escalated_gate_passed = 0
        self.total_prompt_ms = 0.0
        self.total_predicted_ms = 0.0
        self.total_verify_ms = 0.0
        self.total_wall_ms = 0.0
        self.total_completion_tokens = 0
        self.gate_failure_counts: dict[str, int] = {}

    def record(self, meta: dict[str, Any], bypassed: bool = False) -> None:
        with self._lock:
            self.requests += 1
            if bypassed:
                self.bypassed += 1
            elif meta.get("escalated"):
                self.escalated += 1
                if meta.get("gate_passed"):
                    self.escalated_gate_passed += 1
            else:
                self.tier1_only += 1
            self.total_prompt_ms += float(meta.get("total_prompt_ms") or 0.0)
            self.total_predicted_ms += float(meta.get("total_predicted_ms") or 0.0)
            self.total_verify_ms += float(meta.get("verify_ms") or 0.0)
            self.total_wall_ms += float(meta.get("total_wall_ms") or 0.0)
            self.total_completion_tokens += int(meta.get("total_completion_tokens") or 0)
            for reason in meta.get("tier1_gate_failures") or []:
                self.gate_failure_counts[reason] = self.gate_failure_counts.get(reason, 0) + 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            routed = self.tier1_only + self.escalated
            return {
                "requests": self.requests,
                "bypassed": self.bypassed,
                "tier1_only": self.tier1_only,
                "escalated": self.escalated,
                "escalated_gate_passed": self.escalated_gate_passed,
                "escalation_rate": round(self.escalated / routed, 4) if routed else 0.0,
                "total_wall_ms": round(self.total_wall_ms, 1),
                "total_prompt_ms": round(self.total_prompt_ms, 1),
                "total_predicted_ms": round(self.total_predicted_ms, 1),
                "total_verify_ms": round(self.total_verify_ms, 1),
                "total_completion_tokens": self.total_completion_tokens,
                "gate_failure_counts": dict(self.gate_failure_counts),
            }


def _extract_metrics(resp: dict[str, Any], wall_ms: float) -> dict[str, Any]:
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    timings = resp.get("timings") or {}
    usage = resp.get("usage") or {}
    draft_n = timings.get("draft_n")
    draft_acc = timings.get("draft_n_accepted")
    spec_rate = (
        (draft_acc / draft_n)
        if (isinstance(draft_n, (int, float)) and draft_n > 0 and isinstance(draft_acc, (int, float)))
        else None
    )
    return {
        "content": msg.get("content") or "",
        "reasoning_content": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "wall_ms": round(wall_ms, 2),
        "prompt_ms": timings.get("prompt_ms"),
        "predicted_ms": timings.get("predicted_ms"),
        "prompt_tokens": usage.get("prompt_tokens") or timings.get("prompt_n") or 0,
        "completion_tokens": usage.get("completion_tokens") or timings.get("predicted_n") or 0,
        "prompt_tps": timings.get("prompt_per_second"),
        "decode_tps": timings.get("predicted_per_second"),
        "draft_n": draft_n if isinstance(draft_n, (int, float)) else 0,
        "draft_n_accepted": draft_acc if isinstance(draft_acc, (int, float)) else 0,
        "spec_acceptance_rate": round(spec_rate, 4) if spec_rate is not None else None,
    }


def _build_upstream_payload(
    base_payload: dict[str, Any],
    messages: list[dict[str, Any]],
    effort: str,
    max_tokens_cap: int,
    cache_prompt: bool,
) -> dict[str, Any]:
    out = copy.deepcopy(base_payload)
    out.pop("sovereign_ttc", None)
    out.pop("stream_options", None)
    out["messages"] = copy.deepcopy(messages)
    out["stream"] = False
    out["cache_prompt"] = bool(cache_prompt)

    if max_tokens_cap > 0:
        cur = out.get("max_tokens")
        if isinstance(cur, int) and cur > 0:
            out["max_tokens"] = min(cur, max_tokens_cap)
        else:
            out["max_tokens"] = max_tokens_cap

    if effort and effort.lower() != "none":
        ctk = out.get("chat_template_kwargs")
        if not isinstance(ctk, dict):
            ctk = {}
        ctk = dict(ctk)
        ctk["reasoning_effort"] = effort
        out["chat_template_kwargs"] = ctk
    return out


class TTCService:
    def __init__(self, config: ProxyConfig) -> None:
        self.config = config
        self.tier1_base = _normalize_base_url(config.upstream)
        self.tier2_base = _normalize_base_url(config.tier2_upstream or config.upstream)
        self.tier1_key = config.api_key
        self.tier2_key = config.tier2_api_key or config.api_key
        self.stats = TTCStats()
        self._log_lock = threading.Lock()

    def _write_jsonl(self, record: dict[str, Any]) -> None:
        if not self.config.log_jsonl:
            return
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._log_lock:
            p = Path(self.config.log_jsonl)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a", encoding="utf-8") as f:
                f.write(line)

    def _call_upstream(
        self,
        tier: int,
        payload: dict[str, Any],
        forward_auth: str,
    ) -> tuple[dict[str, Any], float]:
        base = self.tier1_base if tier == 1 else self.tier2_base
        key = self.tier1_key if tier == 1 else self.tier2_key
        t0 = time.perf_counter()
        resp = _http_json(
            f"{base}/v1/chat/completions",
            payload=payload,
            api_key=key,
            forward_auth=forward_auth,
            timeout=self.config.req_timeout,
        )
        return resp, (time.perf_counter() - t0) * 1000.0

    def handle_chat(
        self,
        body: dict[str, Any],
        incoming_headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, Any], dict[str, str]]:
        hdrs = {k.lower(): v for k, v in (incoming_headers or {}).items()}
        forward_auth = "" if self.config.proxy_token else hdrs.get("authorization", "")

        raw_opts = body.get("sovereign_ttc")
        ttc_opts = raw_opts if isinstance(raw_opts, dict) else {}
        orig_messages = body.get("messages")
        if not isinstance(orig_messages, list) or not orig_messages:
            return 400, {"error": {"message": "`messages` must be a non-empty list."}}, {}

        bypass_hdr = hdrs.get("x-ttc-bypass", "").strip().lower() in ("1", "true", "yes")
        bypass = self.config.disable_ttc or bypass_hdr or (ttc_opts.get("enabled") is False)

        base_payload = {k: v for k, v in body.items() if k != "sovereign_ttc"}

        if bypass:
            up_payload = copy.deepcopy(base_payload)
            up_payload.pop("stream_options", None)
            up_payload["stream"] = False
            try:
                resp, wall_ms = self._call_upstream(1, up_payload, forward_auth)
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")[:500]
                return 502, {"error": {"message": f"Upstream HTTP {exc.code}: {err_txt}"}}, {}
            except Exception as exc:
                return 502, {"error": {"message": f"Upstream error: {exc}"}}, {}

            m = _extract_metrics(resp, wall_ms)
            meta = {
                "tier_used": 1,
                "escalated": False,
                "bypassed": True,
                "gate_passed": True,
                "tier1_gate_failures": [],
                "total_wall_ms": m["wall_ms"],
                "total_prompt_ms": m["prompt_ms"] or 0.0,
                "total_predicted_ms": m["predicted_ms"] or 0.0,
                "total_completion_tokens": m["completion_tokens"],
                "verify_ms": 0.0,
            }
            self.stats.record(meta, bypassed=True)
            resp["sovereign_ttc"] = meta
            return 200, resp, {
                "X-TTC-Tier": "1",
                "X-TTC-Escalated": "false",
                "X-TTC-Gate-Reason": "bypassed",
                "X-TTC-Total-Ms": f"{m['wall_ms']:.1f}",
            }

        # Resolve per-request config safely
        tier1_effort = str(ttc_opts.get("tier1_effort", self.config.tier1_effort) or "")
        tier2_effort = str(ttc_opts.get("tier2_effort", self.config.tier2_effort) or "")
        hdr_strat = hdrs.get("x-ttc-strategy", "").strip().lower()
        strategy = str(ttc_opts.get("retry_strategy") or hdr_strat or self.config.retry_strategy).lower()
        if strategy not in ("clean_retry", "feedback_retry"):
            strategy = "feedback_retry"
        cache_prompt = bool(ttc_opts["cache_prompt"]) if "cache_prompt" in ttc_opts else self.config.cache_prompt
        max_esc_raw = ttc_opts.get("max_escalations", self.config.max_escalations)
        try:
            max_escalations = max(0, min(int(max_esc_raw), 2))
        except (TypeError, ValueError):
            max_escalations = 1

        inferred = detect_request_expectations(orig_messages, base_payload)
        expect_json = bool(ttc_opts.get("expect_json", inferred["expect_json"]))
        expect_python = bool(ttc_opts.get("expect_python", inferred["expect_python"]))
        required_keys = list(ttc_opts.get("required_keys") or inferred["required_keys"] or [])
        forbid_imports = list(ttc_opts.get("forbid_imports") or [])
        test_code = ttc_opts.get("test_code") if isinstance(ttc_opts.get("test_code"), str) else None
        req_verify_cmd = self.config.verify_cmd or None

        attempts: list[dict[str, Any]] = []
        total_t0 = time.perf_counter()
        total_verify_ms = 0.0
        tier1_gate_failures: list[str] = []
        last_resp: dict[str, Any] = {}
        last_metrics: dict[str, Any] = {}
        last_gate_ok = False
        last_digest = ""
        last_effective_mode = "tier1"

        cur_messages = copy.deepcopy(orig_messages)
        for attempt_idx in range(1 + max_escalations):
            tier = 1 if attempt_idx == 0 else 2
            effort = tier1_effort if tier == 1 else tier2_effort
            cap = self.config.max_tier1_tokens if tier == 1 else self.config.max_tier2_tokens
            up_payload = _build_upstream_payload(
                base_payload=base_payload,
                messages=cur_messages,
                effort=effort,
                max_tokens_cap=cap,
                cache_prompt=cache_prompt,
            )

            try:
                resp, wall_ms = self._call_upstream(tier, up_payload, forward_auth)
            except urllib.error.HTTPError as exc:
                err_txt = exc.read().decode("utf-8", errors="replace")[:500]
                return 502, {"error": {"message": f"Upstream tier {tier} HTTP {exc.code}: {err_txt}"}}, {}
            except Exception as exc:
                return 502, {"error": {"message": f"Upstream tier {tier} error: {exc}"}}, {}

            m = _extract_metrics(resp, wall_ms)
            vt0 = time.perf_counter()
            gate_ok, gate_results, digest = run_gates(
                m["content"],
                m["finish_reason"],
                expect_json=expect_json,
                required_keys=required_keys or None,
                expect_python=expect_python,
                forbid_imports=forbid_imports or None,
                test_code=test_code,
                allow_exec=self.config.allow_exec,
                test_timeout_sec=self.config.test_timeout_sec,
                verify_cmd=req_verify_cmd,
                verify_cwd=self.config.verify_cwd or None,
                verify_timeout_sec=self.config.verify_timeout_sec,
            )
            v_ms = (time.perf_counter() - vt0) * 1000.0
            total_verify_ms += v_ms

            fail_reasons = [g.reason for g in gate_results if not g.passed]
            if attempt_idx == 0:
                tier1_gate_failures = list(fail_reasons)

            att_record: dict[str, Any] = {
                "attempt": attempt_idx + 1,
                "tier": tier,
                "effort": effort or "default",
                "mode": last_effective_mode,
                "wall_ms": m["wall_ms"],
                "verify_ms": round(v_ms, 2),
                "prompt_ms": m["prompt_ms"],
                "predicted_ms": m["predicted_ms"],
                "prompt_tokens": m["prompt_tokens"],
                "completion_tokens": m["completion_tokens"],
                "decode_tps": m["decode_tps"],
                "draft_n": m["draft_n"],
                "draft_n_accepted": m["draft_n_accepted"],
                "spec_acceptance_rate": m["spec_acceptance_rate"],
                "finish_reason": m["finish_reason"],
                "gate_passed": gate_ok,
                "gate_failures": fail_reasons,
                "gates": [g.to_dict() for g in gate_results],
            }
            if self.config.include_attempt_content:
                att_record["content"] = m["content"]
            attempts.append(att_record)

            last_resp = resp
            last_metrics = m
            last_gate_ok = gate_ok
            last_digest = digest

            if gate_ok or attempt_idx >= max_escalations:
                break

            # Build next retry messages
            can_feedback = (
                strategy == "feedback_retry"
                and m["finish_reason"] != "length"
                and bool(m["content"].strip())
                and len(m["content"]) <= MAX_FEEDBACK_DRAFT_CHARS
            )
            if can_feedback:
                last_effective_mode = "feedback_retry"
                cur_messages = copy.deepcopy(orig_messages) + [
                    {"role": "assistant", "content": m["content"]},
                    {
                        "role": "user",
                        "content": (
                            "Automated verification failed on the previous attempt:\n"
                            f"{last_digest}\n\n"
                            "Fix the issue completely and return a valid response following the original instructions."
                        ),
                    },
                ]
            else:
                last_effective_mode = "clean_retry_fallback" if strategy == "feedback_retry" else "clean_retry"
                cur_messages = copy.deepcopy(orig_messages)

        total_wall_ms = round((time.perf_counter() - total_t0) * 1000.0, 2)
        total_prompt_ms = round(sum(float(a["prompt_ms"] or 0.0) for a in attempts), 2)
        total_predicted_ms = round(sum(float(a["predicted_ms"] or 0.0) for a in attempts), 2)
        total_prompt_tok = sum(int(a["prompt_tokens"] or 0) for a in attempts)
        total_comp_tok = sum(int(a["completion_tokens"] or 0) for a in attempts)
        total_draft_n = sum(float(a["draft_n"] or 0) for a in attempts)
        total_draft_acc = sum(float(a["draft_n_accepted"] or 0) for a in attempts)
        escalated = len(attempts) > 1
        tier_used = attempts[-1]["tier"]

        meta: dict[str, Any] = {
            "tier_used": tier_used,
            "escalated": escalated,
            "gate_passed": last_gate_ok,
            "retry_strategy": strategy,
            "tier1_gate_failures": tier1_gate_failures,
            "final_gate_failures": attempts[-1]["gate_failures"],
            "total_wall_ms": total_wall_ms,
            "total_prompt_ms": total_prompt_ms,
            "total_predicted_ms": total_predicted_ms,
            "verify_ms": round(total_verify_ms, 2),
            "total_prompt_tokens": total_prompt_tok,
            "total_completion_tokens": total_comp_tok,
            "total_draft_n": total_draft_n,
            "total_draft_n_accepted": total_draft_acc,
            "spec_acceptance_rate": round(total_draft_acc / total_draft_n, 4) if total_draft_n > 0 else None,
            "attempts": attempts,
        }

        self.stats.record(meta, bypassed=False)
        self._write_jsonl({
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "model": last_resp.get("model"),
            "expect_json": expect_json,
            "expect_python": expect_python,
            "has_test_code": bool(test_code and self.config.allow_exec),
            **{k: v for k, v in meta.items() if k != "attempts"},
            "attempts": [
                {k: v for k, v in a.items() if k not in ("content", "gates")}
                for a in attempts
            ],
        })

        last_resp["sovereign_ttc"] = meta
        reason_hdr = ",".join(tier1_gate_failures) if tier1_gate_failures else "ok"
        extra_headers = {
            "X-TTC-Tier": str(tier_used),
            "X-TTC-Escalated": "true" if escalated else "false",
            "X-TTC-Gate-Passed": "true" if last_gate_ok else "false",
            "X-TTC-Gate-Reason": _safe_header_val(reason_hdr),
            "X-TTC-Strategy": _safe_header_val(strategy),
            "X-TTC-Total-Ms": f"{total_wall_ms:.1f}",
        }
        return 200, last_resp, extra_headers


def _make_sse_chunks(resp: dict[str, Any]) -> list[bytes]:
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    finish_reason = choice.get("finish_reason") or "stop"
    cid = resp.get("id") or f"chatcmpl-ttc-{int(time.time())}"
    created = resp.get("created") or int(time.time())
    model = resp.get("model") or "default"

    delta: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning:
        delta["reasoning_content"] = reasoning

    chunk1 = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    chunk2: dict[str, Any] = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    if resp.get("usage") is not None:
        chunk2["usage"] = resp["usage"]
    if resp.get("timings") is not None:
        chunk2["timings"] = resp["timings"]
    if resp.get("sovereign_ttc") is not None:
        chunk2["sovereign_ttc"] = resp["sovereign_ttc"]

    return [
        f"data: {json.dumps(chunk1, ensure_ascii=False)}\n\n".encode("utf-8"),
        f"data: {json.dumps(chunk2, ensure_ascii=False)}\n\n".encode("utf-8"),
        b"data: [DONE]\n\n",
    ]


def make_handler(service: TTCService) -> type[BaseHTTPRequestHandler]:
    class TTCProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(
            self,
            data: dict[str, Any],
            status: int = 200,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            for k, v in (extra_headers or {}).items():
                self.send_header(k, _safe_header_val(v))
            self.end_headers()
            self.wfile.write(raw)

        def _check_proxy_auth(self) -> bool:
            tok = service.config.proxy_token
            if not tok:
                return True
            hdr = (self.headers.get("Authorization") or "").strip()
            expected = f"Bearer {tok}"
            return secrets.compare_digest(hdr, expected)

        def _read_json(self) -> dict[str, Any]:
            raw_len = (self.headers.get("Content-Length") or "0").strip()
            length = int(raw_len)
            if length < 0:
                raise ValueError("Negative Content-Length")
            if length > MAX_BODY_BYTES:
                raise OverflowError(f"Body exceeds {MAX_BODY_BYTES // (1024 * 1024)} MB limit")
            if length == 0:
                return {}
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data

        def do_GET(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            forward_auth = "" if service.config.proxy_token else (self.headers.get("Authorization") or "")

            if path == "/ttc/stats":
                if not self._check_proxy_auth():
                    self._send_json({"error": "Unauthorized"}, status=401)
                    return
                self._send_json(service.stats.snapshot())
                return

            if path == "/health":
                try:
                    _http_json(
                        f"{service.tier1_base}/health",
                        api_key=service.tier1_key,
                        forward_auth=forward_auth,
                        timeout=5.0,
                    )
                    self._send_json({"status": "ok", "ttc_proxy": True, "upstream_ok": True})
                except Exception as exc:
                    self._send_json({"status": "degraded", "ttc_proxy": True, "upstream_ok": False, "error": str(exc)}, status=503)
                return

            if path == "/v1/models":
                if not self._check_proxy_auth():
                    self._send_json({"error": "Unauthorized"}, status=401)
                    return
                try:
                    data = _http_json(
                        f"{service.tier1_base}/v1/models",
                        api_key=service.tier1_key,
                        forward_auth=forward_auth,
                        timeout=10.0,
                    )
                    self._send_json(data)
                except Exception as exc:
                    self._send_json({"error": {"message": f"Upstream /v1/models failed: {exc}"}}, status=502)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            if path != "/v1/chat/completions":
                self._send_json({"error": "Not found"}, status=404)
                return
            if not self._check_proxy_auth():
                self._send_json({"error": {"message": "Unauthorized"}}, status=401)
                return
            try:
                body = self._read_json()
            except OverflowError as exc:
                self._send_json({"error": {"message": str(exc)}}, status=413)
                return
            except Exception as exc:
                self._send_json({"error": {"message": f"Invalid JSON: {exc}"}}, status=400)
                return

            wants_stream = bool(body.get("stream", False))
            hdrs = {k: v for k, v in self.headers.items()}
            status, resp, extra_headers = service.handle_chat(body, incoming_headers=hdrs)

            if status != 200 or not wants_stream:
                self._send_json(resp, status=status, extra_headers=extra_headers)
                return

            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                for k, v in extra_headers.items():
                    self.send_header(k, _safe_header_val(v))
                self.end_headers()
                for chunk in _make_sse_chunks(resp):
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

    return TTCProxyHandler


def main() -> int:
    ap = argparse.ArgumentParser(description="sovereign-ttc OpenAI-compatible adaptive proxy (low -> verify -> escalate)")
    ap.add_argument("--upstream", default=os.environ.get("TTC_UPSTREAM", ""), help="Primary llama-server / tunnel URL (e.g. http://127.0.0.1:9931)")
    ap.add_argument("--api-key", default=os.environ.get("TTC_API_KEY", ""), help="Upstream Bearer token")
    ap.add_argument("--tier2-upstream", default=os.environ.get("TTC_TIER2_UPSTREAM", ""), help="Optional separate Tier-2 upstream URL")
    ap.add_argument("--tier2-api-key", default=os.environ.get("TTC_TIER2_API_KEY", ""), help="Optional separate Tier-2 Bearer token")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9932)
    ap.add_argument("--tier1-effort", default="low")
    ap.add_argument("--tier2-effort", default="medium")
    ap.add_argument("--retry-strategy", choices=("feedback_retry", "clean_retry"), default="feedback_retry")
    ap.add_argument("--cache-prompt", choices=("false", "true"), default="false")
    ap.add_argument("--max-escalations", type=int, default=1)
    ap.add_argument("--max-tier1-tokens", type=int, default=0)
    ap.add_argument("--max-tier2-tokens", type=int, default=0)
    ap.add_argument("--req-timeout", type=float, default=240.0)
    ap.add_argument("--test-timeout-sec", type=float, default=6.0)
    ap.add_argument("--verify-cmd", default="", help="Optional shell-free command run when --allow-exec is set (e.g. 'pytest -q')")
    ap.add_argument("--verify-cwd", default="")
    ap.add_argument("--allow-exec", action="store_true", help="Enable isolated subprocess verification (trusted local callers only)")
    ap.add_argument("--disable-ttc", action="store_true", help="Pass-through baseline mode (no gating/escalation)")
    ap.add_argument("--proxy-token", default=os.environ.get("TTC_PROXY_TOKEN", ""), help="Optional Bearer token required from proxy callers")
    ap.add_argument("--log-jsonl", default="", help="Optional JSONL telemetry trace path")
    args = ap.parse_args()

    if not args.upstream:
        print("ERROR: --upstream (or TTC_UPSTREAM) is required.", file=sys.stderr)
        return 2

    cfg = ProxyConfig(
        upstream=args.upstream,
        host=args.host,
        port=args.port,
        api_key=args.api_key,
        tier2_upstream=args.tier2_upstream,
        tier2_api_key=args.tier2_api_key,
        tier1_effort=args.tier1_effort,
        tier2_effort=args.tier2_effort,
        retry_strategy=args.retry_strategy,
        cache_prompt=(args.cache_prompt == "true"),
        max_escalations=max(0, min(args.max_escalations, 2)),
        max_tier1_tokens=args.max_tier1_tokens,
        max_tier2_tokens=args.max_tier2_tokens,
        req_timeout=args.req_timeout,
        test_timeout_sec=args.test_timeout_sec,
        verify_cmd=shlex.split(args.verify_cmd) if args.verify_cmd.strip() else [],
        verify_cwd=args.verify_cwd,
        allow_exec=args.allow_exec,
        disable_ttc=args.disable_ttc,
        proxy_token=args.proxy_token,
        log_jsonl=args.log_jsonl,
    )
    service = TTCService(cfg)
    server = ThreadingHTTPServer((cfg.host, cfg.port), make_handler(service))
    print(
        f"[ttc-proxy] Listening on http://{cfg.host}:{cfg.port} -> {service.tier1_base} "
        f"(tier1={cfg.tier1_effort}, tier2={cfg.tier2_effort}, strategy={cfg.retry_strategy}, allow_exec={cfg.allow_exec})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[ttc-proxy] Shutting down...", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
