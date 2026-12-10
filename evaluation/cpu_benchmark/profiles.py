"""Configuration profiles, applied only to the benchmark's own worker processes.

``production`` reproduces what the packaged app runs with: the values build_exe.bat writes to
dist/EduGuard/.env, which app_launcher.build_environment() also sets when it starts the backend.
``ctx2048`` is the same configuration with a 2048-token generator context window. Neither profile
writes to .env or any production file; they are environment variables of the worker process, which
take precedence over .env in backend.config.Settings.
"""
from __future__ import annotations

import os
from typing import Any

# Application settings are removed from the environment child processes inherit, so only the profile
# and the pinned artifact paths reach backend.config. EDUGUARD_BENCH_* (API test credentials) are kept.
_SETTINGS_PREFIXES = ("GENERATOR_", "BLOOM_", "RETRIEVAL_", "EDUGUARD_", "NOTES_")
_SETTINGS_KEYS = ("DATA_DIR", "FL_LABEL_STORE", "OFFLINE_MODE")


def _is_setting(key: str) -> bool:
    k = key.upper()
    return (k.startswith(_SETTINGS_PREFIXES) or k in _SETTINGS_KEYS) and not k.startswith("EDUGUARD_BENCH_")


def child_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not _is_setting(k)}


def ignored_shell_settings() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if _is_setting(k)}


PRODUCTION = {
    "OFFLINE_MODE": "true",
    "BLOOM_MODEL_SIZE": "0.5b",
    "BLOOM_USE_QUANTIZED": "false",
    "GENERATOR_REWRITE_LORA_SCALE": "0",
    "RETRIEVAL_ENCODER": "bge-small",
    "GENERATOR_THREADS": "8",
    "GENERATOR_CONTEXT_TOKENS": "4096",
    "GENERATOR_ANSWER_TOKENS": "160",
    "GENERATOR_SUMMARY_TOKENS": "384",
    "GENERATOR_MODERATION_TOKENS": "96",
    "GENERATOR_REWRITE_TOKENS": "96",
}

PROFILES: dict[str, dict[str, Any]] = {
    "production": {
        "env": dict(PRODUCTION),
        "description": "packaged production configuration (dist/EduGuard/.env and app_launcher.py)",
        "experimental": False,
    },
    "ctx2048": {
        "env": {**PRODUCTION, "GENERATOR_CONTEXT_TOKENS": "2048"},
        "description": "EXPERIMENTAL: packaged configuration with GENERATOR_CONTEXT_TOKENS=2048 (production uses 4096)",
        "experimental": True,
    },
}

# Settings fields whose effective value must equal the profile after the worker imports backend.config.
SETTINGS_FIELDS = {
    "BLOOM_MODEL_SIZE": "bloom_model_size",
    "BLOOM_USE_QUANTIZED": "bloom_use_quantized",
    "GENERATOR_REWRITE_LORA_SCALE": "generator_rewrite_lora_scale",
    "RETRIEVAL_ENCODER": "retrieval_encoder",
    "GENERATOR_THREADS": "generator_threads",
    "GENERATOR_CONTEXT_TOKENS": "generator_context_tokens",
    "GENERATOR_ANSWER_TOKENS": "generator_answer_tokens",
    "GENERATOR_SUMMARY_TOKENS": "generator_summary_tokens",
    "GENERATOR_MODERATION_TOKENS": "generator_moderation_tokens",
    "GENERATOR_REWRITE_TOKENS": "generator_rewrite_tokens",
}


def _normalize(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip().lower()


def check_effective_settings(profile: str) -> list[dict[str, Any]]:
    """Compare the effective Settings in this process with the profile; one check row per field."""
    from backend.config import settings

    rows = []
    env = PROFILES[profile]["env"]
    for key, field in SETTINGS_FIELDS.items():
        actual = getattr(settings, field, None)
        ok = _normalize(actual) == _normalize(env[key])
        rows.append({"check": f"setting_{field}", "value": actual, "expected": env[key], "passed": ok, "required": True,
                     "note": f"profile {profile}"})
    return rows
