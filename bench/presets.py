"""Matrix presets, GGUF discovery, and llama-server flag capability probing for 24 GB GPU multiplier benchmarks."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_GGUF_SHARD_RE = re.compile(r"^(?P<prefix>.+)-(?P<idx>\d+)-of-(?P<total>\d+)\.gguf$", re.I)


@dataclass(frozen=True)
class MatrixPreset:
    id: str
    model_family: str          # "muse" | "qwen4" | "gemma4"
    model_subdir: str          # Folder name under --model-dir
    description: str
    server_flags: tuple[str, ...] = ()
    server_env: dict[str, str] = field(default_factory=dict)
    requires_flags: tuple[str, ...] = ()  # Capabilities that must be True in probe_llama_server()["flags"]
    draft_glob: str | None = None         # Optional filename substring for draft/MTP GGUF
    draft_optional: bool = False          # If True, run without -md when built-in (e.g. Qwen4 MTP)
    request_overrides: dict[str, Any] = field(default_factory=dict)
    hf_repo: str = ""
    hf_files: tuple[str, ...] = ()
    default_ctx: int = 32768
    est_cu_per_hr: float = 1.5


# Default 24 GB (Colab L4 / RTX 3090 / 4090) compute-multiplier sweep
PRESETS: dict[str, MatrixPreset] = {
    # --- Muse Glimmer 1.5 30B (Dense 30B, Apache 2.0) ---
    "muse15_q8kv_xhigh": MatrixPreset(
        id="muse15_q8kv_xhigh",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B UD-Q4_K_XL | plain decode | q8_0 KV | xhigh reasoning",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "xhigh"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",),
        default_ctx=32768,
    ),
    "muse15_q8kv_med": MatrixPreset(
        id="muse15_q8kv_med",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B UD-Q4_K_XL | plain decode | q8_0 KV | medium reasoning",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",),
        default_ctx=32768,
    ),
    "muse15_q8kv_low": MatrixPreset(
        id="muse15_q8kv_low",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B UD-Q4_K_XL | plain decode | q8_0 KV | low reasoning",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",),
        default_ctx=32768,
    ),
    "muse15_dflash_low": MatrixPreset(
        id="muse15_dflash_low",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M | q8_0 KV | low reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        requires_flags=("--spec-type", "-md", "dflash"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=32768,
    ),
    "muse15_dflash_med": MatrixPreset(
        id="muse15_dflash_med",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M | q8_0 KV | medium reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        requires_flags=("--spec-type", "-md", "dflash"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=32768,
    ),
    "muse15_dflash_med_dev0": MatrixPreset(
        id="muse15_dflash_med_dev0",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M (LLAMA_DFLASH_DEV=0) | q8_0 KV | medium reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        server_env={"LLAMA_DFLASH_DEV": "0"},
        requires_flags=("--spec-type", "-md", "dflash"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=32768,
    ),
    "muse15_dflash_xhigh": MatrixPreset(
        id="muse15_dflash_xhigh",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M | q8_0 KV | xhigh reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        requires_flags=("--spec-type", "-md", "dflash"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "xhigh"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=32768,
    ),
    "muse15_dflash_q4kv_low": MatrixPreset(
        id="muse15_dflash_q4kv_low",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M | q4_0 KV | low reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q4_0", "-ctv", "q4_0", "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        requires_flags=("--spec-type", "-md", "dflash"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "low"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=65536,
    ),
    "muse15_dflash_q4kv_med": MatrixPreset(
        id="muse15_dflash_q4kv_med",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M | q4_0 KV | medium reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q4_0", "-ctv", "q4_0", "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        requires_flags=("--spec-type", "-md", "dflash"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=65536,
    ),
    "muse15_dflash_hybridkv_med": MatrixPreset(
        id="muse15_dflash_hybridkv_med",
        model_family="muse",
        model_subdir="muse-glimmer-1.5-30b",
        description="Muse Glimmer 1.5 30B + DFlash-2 Q4_K_M | hybrid q4_1/f16-SWA KV | medium reasoning",
        server_flags=(
            "-ngl", "999", "-ngld", "999", "-fa", "on", "-np", "1",
            "-ctk", "q4_1", "-ctv", "q4_1",
            "--cache-type-k-swa", "f16", "--cache-type-v-swa", "f16",
            "--no-mmproj",
            "--spec-type", "draft-dflash2", "--spec-draft-n-max", "15",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "64",
        ),
        requires_flags=("--spec-type", "-md", "dflash", "--cache-type-k-swa", "--cache-type-v-swa"),
        draft_glob="dflash",
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 64,
            "chat_template_kwargs": {"reasoning_effort": "medium"},
        },
        hf_repo="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        hf_files=("Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"),
        default_ctx=65536,
    ),
    # --- Qwen 4 35B-A3B (Sparse MoE 3B active + 20B CPU n-gram table, Apache 2.0) ---
    "qwen4_q8kv_think": MatrixPreset(
        id="qwen4_q8kv_think",
        model_family="qwen4",
        model_subdir="qwen4-35b-a3b",
        description="Qwen 4 35B-A3B (CPU n-gram, ncmoe=10) | plain decode | q8_0 KV | thinking ON",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU", "-ncmoe", "10",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
        ),
        requires_flags=("-ot", "-ncmoe"),
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        default_ctx=32768,
    ),
    "qwen4_q8kv_nothink": MatrixPreset(
        id="qwen4_q8kv_nothink",
        model_family="qwen4",
        model_subdir="qwen4-35b-a3b",
        description="Qwen 4 35B-A3B (CPU n-gram, ncmoe=10) | plain decode | q8_0 KV | thinking OFF",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU", "-ncmoe", "10",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--temp", "0.7", "--top-p", "0.80", "--top-k", "20",
            "--presence-penalty", "1.5",
        ),
        requires_flags=("-ot", "-ncmoe"),
        request_overrides={
            "temperature": 0.7,
            "top_p": 0.80,
            "top_k": 20,
            "presence_penalty": 1.5,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        default_ctx=32768,
    ),
    "qwen4_mtp_think": MatrixPreset(
        id="qwen4_mtp_think",
        model_family="qwen4",
        model_subdir="qwen4-35b-a3b",
        description="Qwen 4 35B-A3B (CPU n-gram, ncmoe=12) + MTP speculative | q8_0 KV | thinking ON",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU", "-ncmoe", "12",
            "-ctk", "q8_0", "-ctv", "q8_0", "--no-mmproj",
            "--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
        ),
        requires_flags=("-ot", "-ncmoe", "--spec-type"),
        draft_glob="mtp",
        draft_optional=True,
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        default_ctx=32768,
    ),
    "qwen4_q4kv_think": MatrixPreset(
        id="qwen4_q4kv_think",
        model_family="qwen4",
        model_subdir="qwen4-35b-a3b",
        description="Qwen 4 35B-A3B (CPU n-gram, ncmoe=12) | q4_0 Hadamard KV | thinking ON",
        server_flags=(
            "-ngl", "999", "-fa", "on", "-np", "1",
            "--load-mode", "mmap", "--lazy-mode", "on",
            "-ot", "per_layer_token_embd=CPU", "-ncmoe", "12",
            "-ctk", "q4_0", "-ctv", "q4_0", "--no-mmproj",
            "--temp", "1.0", "--top-p", "0.95", "--top-k", "20",
        ),
        requires_flags=("-ot", "-ncmoe"),
        request_overrides={
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        default_ctx=65536,
    ),
}

DEFAULT_SWEEP = [
    "muse15_q8kv_low",
    "muse15_q8kv_med",
    "muse15_q8kv_xhigh",
    "muse15_dflash_low",
    "muse15_dflash_q4kv_low",
    "muse15_dflash_med",
    "muse15_dflash_xhigh",
    "qwen4_q8kv_nothink",
    "qwen4_q8kv_think",
    "qwen4_mtp_think",
]


def probe_llama_server(llama_bin: Path) -> dict[str, Any]:
    """Inspect llama-server --version and --help to detect supported flags without starting a model."""
    info: dict[str, Any] = {
        "binary": str(llama_bin),
        "exists": llama_bin.is_file(),
        "version": "",
        "flags": {},
        "spec_types_hint": [],
    }
    if not info["exists"]:
        return info

    try:
        v = subprocess.run([str(llama_bin), "--version"], capture_output=True, text=True, timeout=15)
        info["version"] = ((v.stdout or "") + "\n" + (v.stderr or "")).strip()[:600]
    except Exception as exc:
        info["version"] = f"error: {exc}"

    help_text = ""
    try:
        h = subprocess.run([str(llama_bin), "--help"], capture_output=True, text=True, timeout=15)
        help_text = (h.stdout or "") + "\n" + (h.stderr or "")
    except Exception as exc:
        info["help_error"] = str(exc)

    low_help = help_text.lower()
    check_flags = (
        "--spec-type",
        "--model-draft",
        "-md",
        "-ngld",
        "--spec-draft-n-max",
        "--cache-type-k-swa",
        "--cache-type-v-swa",
        "--load-mode",
        "--lazy-mode",
        "--no-mmproj",
        "-ot",
        "-ncmoe",
        "--n-cpu-moe",
    )
    for flag in check_flags:
        info["flags"][flag] = flag in help_text
    info["flags"]["dflash"] = "dflash" in low_help
    info["flags"]["draft-dflash2"] = "draft-dflash2" in low_help
    info["flags"]["draft-mtp"] = "draft-mtp" in low_help

    spec_lines = [
        ln.strip()
        for ln in help_text.splitlines()
        if any(k in ln.lower() for k in ("dflash", "mtp", "spec-type", "cache-type-k-swa", "ncmoe", "n-cpu-moe"))
    ]
    info["spec_types_hint"] = spec_lines[:15]
    return info


def _scan_dir_one_level(model_dir: Path) -> list[tuple[str, Path]]:
    """Metadata-only scan of model_dir + 1 non-hidden subdir level (skips dot-dirs like .cache)."""
    out: list[tuple[str, Path]] = []
    if not model_dir.is_dir():
        return out
    try:
        top = list(model_dir.iterdir())
    except OSError:
        return out

    dirs: list[tuple[str, list[Path]]] = [("", top)]
    for entry in top:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_dir():
                dirs.append((entry.name.lower(), list(entry.iterdir())))
        except OSError:
            continue

    for rel_sub, entries in dirs:
        for entry in entries:
            if not entry.name.lower().endswith(".gguf"):
                continue
            try:
                if entry.is_file() and entry.stat().st_size > 0:
                    out.append((rel_sub, entry))
            except OSError:
                continue
    return out


def discover_model_files(model_dir: Path, draft_glob: str | None = None) -> dict[str, Any]:
    """Locate primary weight GGUF (single or shard 1 of complete set) and optional draft GGUF."""
    entries = _scan_dir_one_level(model_dir)
    single_weights: list[Path] = []
    shard_groups: dict[tuple[str, str, int], dict[int, Path]] = {}
    drafts: list[Path] = []

    for rel_sub, path in entries:
        low = path.name.lower()
        if low.startswith("mmproj"):
            continue
        if "dflash" in low or low.startswith("mtp-") or "-mtp-" in low or "draft" in low:
            drafts.append(path)
            continue
        m = _GGUF_SHARD_RE.match(path.name)
        if m:
            prefix = m.group("prefix").lower()
            idx = int(m.group("idx"))
            total = int(m.group("total"))
            if total > 0 and 1 <= idx <= total:
                shard_groups.setdefault((rel_sub, prefix, total), {})[idx] = path
        else:
            single_weights.append(path)

    primary_path: Path | None = None
    shard_count = 0
    if single_weights:
        single_weights.sort(key=lambda p: p.stat().st_size, reverse=True)
        primary_path = single_weights[0]
        shard_count = 1
    else:
        complete = [
            (total, mapping)
            for (_sub, _pref, total), mapping in shard_groups.items()
            if len(mapping) == total and 1 in mapping
        ]
        if complete:
            complete.sort(key=lambda item: item[0], reverse=True)
            shard_count, mapping = complete[0]
            primary_path = mapping[1]

    draft_path: Path | None = None
    if draft_glob:
        key = draft_glob.lower()
        matching = [p for p in drafts if key in p.name.lower()]
        if matching:
            matching.sort(key=lambda p: p.stat().st_size)  # prefer smallest (e.g. Q4_K_M 1.88 GB)
            draft_path = matching[0]

    return {
        "model_dir": str(model_dir),
        "primary_gguf": str(primary_path) if primary_path else None,
        "shard_count": shard_count,
        "draft_gguf": str(draft_path) if draft_path else None,
        "all_drafts": [str(p) for p in drafts],
    }


def filter_optional_flags(flags: tuple[str, ...], probe_flags: dict[str, bool]) -> list[str]:
    """Drop optional newer flags (like --load-mode/--lazy-mode/--no-mmproj) if absent from this llama-server build."""
    optional_with_value = {"--load-mode", "--lazy-mode"}
    optional_bare = {"--no-mmproj"}
    out: list[str] = []
    i = 0
    while i < len(flags):
        tok = flags[i]
        if tok in optional_with_value and not probe_flags.get(tok, False):
            i += 2
            continue
        if tok in optional_bare and not probe_flags.get(tok, False):
            i += 1
            continue
        out.append(tok)
        i += 1
    return out
