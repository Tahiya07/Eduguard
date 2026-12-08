"""Run the real FastAPI app in-process against an isolated data folder.

Call ``start()`` before anything imports ``backend``: settings are read from the environment
at import time. The isolated install gets its own test access codes (set up through
/auth/setup, as on first run), so the user's real workspace and credentials are never read
or changed. Uses the deployed generator unless GENERATOR_MODEL_PATH is set.
"""
from __future__ import annotations

import os
import secrets
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GENERATOR = "models/gguf/qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf"


@dataclass
class Session:
    client: object
    student: dict
    teacher: dict
    student_code: str
    teacher_code: str
    data_dir: Path


def start(guard_mode: str = "legacy", context_head: Path | None = None, workdir: Path | None = None) -> Session:
    if "backend" in sys.modules or "backend.config" in sys.modules:
        raise RuntimeError("eval_harness.start() must run before backend is imported")
    work = Path(workdir or tempfile.mkdtemp(prefix="eduguard_eval_"))
    data_dir = work / "data" / "web_sessions"
    os.environ["DATA_DIR"] = str(data_dir)
    os.environ.setdefault("GENERATOR_MODEL_PATH", str(ROOT / DEFAULT_GENERATOR))
    os.environ["PRIVACY_GUARD_MODE"] = guard_mode
    if context_head is not None:
        os.environ["CONTEXT_GUARD_HEAD_PATH"] = str(context_head)
    os.environ["EDUGUARD_WARMUP_ON_STARTUP"] = "0"
    os.environ["FL_LABEL_STORE"] = str(work / "data" / "federated_local" / "confirmed_labels.jsonl")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from fastapi.testclient import TestClient

    from backend.config import settings
    from backend.main import app

    assert Path(settings.data_dir).resolve() == data_dir.resolve(), settings.data_dir
    client = TestClient(app, raise_server_exceptions=False)
    student_code, teacher_code = "stu-" + secrets.token_hex(8), "tch-" + secrets.token_hex(8)
    r = client.post("/auth/setup", json={"student_code": student_code, "teacher_code": teacher_code})
    r.raise_for_status()

    def login(role, code):
        resp = client.post("/auth/session", json={"role": role, "access_code": code})
        resp.raise_for_status()
        return {"Authorization": f"Bearer {resp.json()['access_token']}"}

    return Session(client, login("student", student_code), login("teacher", teacher_code), student_code, teacher_code, data_dir)


def settings_snapshot() -> dict:
    from backend.config import settings

    keys = ("generator_model_path", "privacy_guard_mode", "context_guard_head_path", "retrieval_encoder",
            "notes_min_relevance", "notes_min_relevance_with_terms", "generator_answer_tokens", "data_dir")
    return {k: str(getattr(settings, k)) for k in keys}
