from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
import uuid
from pathlib import Path

from fastapi import Depends, Header, HTTPException

from .config import settings

_AUTH_FILE = settings.data_dir.parent / "access_control.json"
_AUTH_LOCK = threading.RLock()
_PBKDF2_ROUNDS = 310_000
# For the classroom demonstration, accept role-specific demo sessions without
# configuring access codes. Set EDUGUARD_DEMO_MODE=false in the root .env to restore code auth.
DEMO_MODE = settings.eduguard_demo_mode


def _derive(value: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", value.encode("utf-8"), bytes.fromhex(salt), _PBKDF2_ROUNDS).hex()


def _hash(value: str) -> dict[str, str]:
    salt = secrets.token_hex(16)
    return {"salt": salt, "hash": _derive(value, salt)}


def _matches(value: str, stored: dict[str, str]) -> bool:
    try:
        return hmac.compare_digest(_derive(value, stored["salt"]), stored["hash"])
    except (KeyError, ValueError, TypeError):
        return False


def _read() -> dict | None:
    if not _AUTH_FILE.is_file():
        return None
    try:
        record = json.loads(_AUTH_FILE.read_text(encoding="utf-8"))
        if record.get("version") != 1 or not all(k in record for k in ("student", "teacher", "recovery", "session_secret")):
            raise ValueError("invalid credential record")
        return record
    except (OSError, json.JSONDecodeError, ValueError, AttributeError) as exc:
        raise RuntimeError("Local access settings are damaged. Use the offline recovery instructions to restore access.") from exc


def _write(record: dict) -> None:
    _AUTH_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary = _AUTH_FILE.with_name(f".{_AUTH_FILE.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            os.chmod(temporary, 0o600)
        except OSError:
            pass
        os.replace(temporary, _AUTH_FILE)
    finally:
        temporary.unlink(missing_ok=True)


def setup_status() -> dict[str, bool]:
    with _AUTH_LOCK:
        return {"configured": _read() is not None}


def _validate_codes(student_code: str, teacher_code: str | None = None) -> None:
    if len(student_code.strip()) < 10:
        raise HTTPException(422, "Access codes must contain at least 10 characters.")
    if teacher_code is not None:
        if len(teacher_code.strip()) < 10:
            raise HTTPException(422, "Access codes must contain at least 10 characters.")
        if hmac.compare_digest(student_code, teacher_code):
            raise HTTPException(422, "Choose different student and teacher access codes.")


def setup_credentials(student_code: str, teacher_code: str) -> dict[str, str]:
    _validate_codes(student_code, teacher_code)
    recovery_key = secrets.token_urlsafe(24)
    with _AUTH_LOCK:
        if _read() is not None:
            raise HTTPException(409, "Access codes have already been set up on this computer.")
        _write({
            "version": 1,
            "student": _hash(student_code),
            "teacher": _hash(teacher_code),
            "recovery": _hash(recovery_key),
            "session_secret": secrets.token_urlsafe(48),
            "token_version": 1,
            "workspace_ids": {"student": uuid.uuid4().hex, "teacher": uuid.uuid4().hex},
        })
    return {"recovery_key": recovery_key}


def authenticate(role: str, access_code: str) -> None:
    if role not in {"student", "teacher"}:
        raise HTTPException(422, "Choose a student or teacher workspace.")
    with _AUTH_LOCK:
        record = _read()
        if record is None:
            raise HTTPException(428, "Set up student and teacher access codes on this computer first.")
        if not _matches(access_code, record[role]):
            raise HTTPException(401, "Invalid access code.")


def _new_recovery_key(record: dict) -> str:
    key = secrets.token_urlsafe(24)
    record["recovery"] = _hash(key)
    return key


def change_access_code(role: str, new_code: str) -> None:
    _validate_codes(new_code)
    with _AUTH_LOCK:
        record = _read()
        if record is None:
            raise HTTPException(428, "Set up access codes on this computer first.")
        other_role = "teacher" if role == "student" else "student"
        if _matches(new_code, record[other_role]):
            raise HTTPException(422, "Student and teacher access codes must remain different.")
        record[role] = _hash(new_code)
        record["token_version"] += 1
        _write(record)


def recover_access_code(role: str, recovery_key: str, new_code: str) -> dict[str, str]:
    _validate_codes(new_code)
    if role not in {"student", "teacher"}:
        raise HTTPException(422, "Choose a student or teacher workspace.")
    with _AUTH_LOCK:
        record = _read()
        if record is None:
            raise HTTPException(428, "Set up access codes on this computer first.")
        if not _matches(recovery_key.strip(), record["recovery"]):
            raise HTTPException(401, "The recovery key is incorrect.")
        other_role = "teacher" if role == "student" else "student"
        if _matches(new_code, record[other_role]):
            raise HTTPException(422, "Student and teacher access codes must remain different.")
        record[role] = _hash(new_code)
        record["token_version"] += 1
        replacement_key = _new_recovery_key(record)
        _write(record)
    return {"recovery_key": replacement_key}


def create_token(role: str, sid: str | None = None) -> str:
    with _AUTH_LOCK:
        record = _read()
        if record is None:
            raise HTTPException(428, "Set up student and teacher access codes on this computer first.")
        if role not in {"student", "teacher"}:
            raise HTTPException(422, "Choose a student or teacher workspace.")
        if sid is None:
            workspace_ids = record.get("workspace_ids")
            if not isinstance(workspace_ids, dict):
                workspace_ids = {}
                record["workspace_ids"] = workspace_ids
            if not workspace_ids.get(role):
                # Give older installations a stable local workspace after upgrading.
                workspace_ids[role] = uuid.uuid4().hex
                _write(record)
            sid = workspace_ids[role]
        payload = {"role": role, "sid": sid or uuid.uuid4().hex,
                   "exp": int(time.time()) + 60 * 60 * 8, "ver": record["token_version"]}
        raw = base64.urlsafe_b64encode(json.dumps(payload, separators=(",", ":")).encode()).decode().rstrip("=")
        sig = hmac.new(record["session_secret"].encode(), raw.encode(), hashlib.sha256).hexdigest()
        return raw + "." + sig


def current_session(authorization: str | None = Header(default=None)) -> dict:
    # Existing signed-session validation stays intact below for easy restoration.
    if DEMO_MODE and authorization in {"Bearer demo-student", "Bearer demo-teacher"}:
        role = authorization.removeprefix("Bearer demo-")
        return {"role": role, "sid": f"demo-{role}", "exp": int(time.time()) + 60 * 60 * 24, "ver": 0}
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(401, "A valid local session is required.")
    try:
        raw, sig = authorization[7:].split(".", 1)
        with _AUTH_LOCK:
            record = _read()
            if record is None:
                raise ValueError("not configured")
            expected = hmac.new(record["session_secret"].encode(), raw.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(sig, expected):
                raise ValueError("signature")
            payload = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
            if (payload["exp"] < time.time() or payload["role"] not in {"student", "teacher"}
                    or payload.get("ver") != record["token_version"]):
                raise ValueError("expired or revoked")
            return payload
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(401, "Invalid or expired local session.")


def require_teacher(session: dict = Depends(current_session)) -> dict:
    if session["role"] != "teacher":
        raise HTTPException(403, "Teacher authorization is required.")
    return session
