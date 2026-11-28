import os
import sys
import time
import shutil
import socket
import threading
import subprocess
import webbrowser
from pathlib import Path



def get_root():
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


ROOT = get_root()

FRONTEND_DIR = ROOT / "frontend" / ".next" / "standalone"
# The backend is a PyInstaller folder build (backend\EduGuardBackend.exe + backend\_internal).
# A single-file build of torch/transformers would unpack several GB to %TEMP% on every start.
BACKEND_EXE = ROOT / "backend" / "EduGuardBackend.exe"
if not BACKEND_EXE.exists() and (ROOT / "EduGuardBackend.exe").exists():
    BACKEND_EXE = ROOT / "EduGuardBackend.exe"  # older single-file layout

# Check if running from bundled exe
if getattr(sys, "frozen", False):
    # In bundled mode, frontend should be in the same directory
    if not FRONTEND_DIR.exists():
        FRONTEND_DIR = ROOT / "frontend" / ".next" / "standalone"
        # Try alternative paths for bundled app
        if not FRONTEND_DIR.exists():
            # Try relative to exe
            alt_frontend = ROOT / "frontend" / ".next" / "standalone"
            if alt_frontend.exists():
                FRONTEND_DIR = alt_frontend

bundled_node = ROOT / "node.exe"
system_node = shutil.which("node")

if bundled_node.exists():
    NODE = bundled_node
elif system_node:
    NODE = Path(system_node)
else:
    NODE = None

frontend_process = None
backend_process = None
frontend_log_stream = None
backend_log_stream = None


def open_child_log(filename: str):
    log_dir = ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stream = (log_dir / filename).open("a", encoding="utf-8", buffering=1)
    stream.write(f"\n--- EduGuard started {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
    return stream


def resolve_runtime_bloom_dir(root: Path) -> Path:
    """Final Bloom classifier: FedProx IID r20 best merged Qwen2.5-0.5B only."""
    configured = root / "models" / "qwen_bloom_federated0.5B_fedprox_iid_r20_best_r20_merged"
    return configured


def build_environment():
    env = os.environ.copy()

    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["HF_DATASETS_OFFLINE"] = "1"
    env["OFFLINE_MODE"] = "true"

    # Tell the backend where models/, data/ and .env live (its own code sits in a private bundle folder).
    env["EDUGUARD_ROOT"] = str(ROOT)

    # Generator: multitask v3.9 Q4_K_M GGUF for every task (Bloom rewrites, QA, summaries, wording).
    gguf_dir = ROOT / "models" / "gguf"
    env["GENERATOR_MODEL_PATH"] = str(gguf_dir / "qwen15b_multitask_eduguard_v3_9_q4_k_m.gguf")
    env["GENERATOR_REWRITE_LORA_SCALE"] = "0"  # full v3.9 for rewrites, no base-model blend
    # Token budgets measured on v3.9 outputs (median / p99): rewrite 27 / 60, QA 45 / 107, summary 106 / 431.
    env["GENERATOR_THREADS"] = env.get("GENERATOR_THREADS") or "8"
    env["GENERATOR_CONTEXT_TOKENS"] = env.get("GENERATOR_CONTEXT_TOKENS") or "4096"
    env["GENERATOR_ANSWER_TOKENS"] = env.get("GENERATOR_ANSWER_TOKENS") or "160"
    env["GENERATOR_SUMMARY_TOKENS"] = env.get("GENERATOR_SUMMARY_TOKENS") or "384"
    env["GENERATOR_MODERATION_TOKENS"] = env.get("GENERATOR_MODERATION_TOKENS") or "96"
    env["GENERATOR_REWRITE_TOKENS"] = env.get("GENERATOR_REWRITE_TOKENS") or "96"
    env["EDUGUARD_WARMUP_ON_STARTUP"] = env.get("EDUGUARD_WARMUP_ON_STARTUP") or "1"

    # Image OCR: use a Tesseract copy shipped next to the app if present (else a system install on PATH).
    bundled_tesseract = ROOT / "tesseract" / "tesseract.exe"
    if bundled_tesseract.exists():
        env["TESSERACT_CMD"] = str(bundled_tesseract)
        env["TESSDATA_PREFIX"] = str(ROOT / "tesseract" / "tessdata")

    # Final Bloom classifier: FedProx r20 best (not centralized merge)
    env["BLOOM_MODEL_DIR"] = str(resolve_runtime_bloom_dir(ROOT))
    env["BLOOM_MODEL_SIZE"] = "0.5b"
    env["BLOOM_USE_QUANTIZED"] = "false"

    # Profile name, not a path: resolves to models/bge-small (BAAI/bge-small-en-v1.5) relative to ROOT,
    # which is the backend's working directory.
    env["RETRIEVAL_ENCODER"] = "bge-small"

    env["CORS_ORIGINS"] = (
        "http://127.0.0.1:3000,"
        "http://localhost:3000"
    )

    env["NEXT_PUBLIC_API_URL"] = "http://127.0.0.1:8000"

    return env


def port_ready(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def run_backend():
    global backend_process, backend_log_stream

    env = build_environment()
    backend_log_stream = open_child_log("backend.log")
    if getattr(sys, "frozen", False):
        if not BACKEND_EXE.exists():
            raise RuntimeError(f"Backend executable missing: {BACKEND_EXE}")
        backend_process = subprocess.Popen(
            [str(BACKEND_EXE)],
            cwd=str(ROOT),
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=backend_log_stream,
            stderr=subprocess.STDOUT,
        )
    else:
        python_exe = Path(sys.executable)

        backend_process = subprocess.Popen(
            [
                str(python_exe),
                "-m",
                "uvicorn",
                "backend.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
            ],
            cwd=str(ROOT),
            env=env,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=backend_log_stream,
            stderr=subprocess.STDOUT,
        )


def wait_for_backend(timeout=300):
    start = time.time()

    while time.time() - start < timeout:
        if port_ready("127.0.0.1", 8000):
            return True

        time.sleep(0.5)

    return False


def wait_for_frontend(timeout=60):
    import urllib.request

    start = time.time()

    while time.time() - start < timeout:
        # Do not mistake an unrelated or older server already listening on
        # port 3000 for the child process started by this launcher.
        if frontend_process is not None and frontend_process.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:3000/",
                timeout=1.5
            ) as response:
                if 200 <= response.status < 500:
                    return True
        except Exception:
            pass

        time.sleep(0.25)

    return False


def start():
    global frontend_process, backend_process, frontend_log_stream

    os.environ.update(build_environment())

    print("========================================")
    print("             EduGuard")
    print("========================================")
    print()

    if not NODE or not NODE.exists():
        raise RuntimeError("Node.js runtime could not be located.")

    frontend_busy = port_ready("127.0.0.1", 3000)
    backend_busy = port_ready("127.0.0.1", 8000)
    reuse_frontend = False
    reuse_backend = False
    if frontend_busy or backend_busy:
        # Identify healthy EduGuard services so a partial failure can recover
        # only the missing child instead of colliding with the surviving port.
        frontend_is_eduguard = False
        backend_is_eduguard = False
        try:
            import json
            import urllib.request

            if frontend_busy:
                with urllib.request.urlopen("http://127.0.0.1:3000/", timeout=2) as response:
                    page = response.read(65536).decode("utf-8", errors="ignore")
                frontend_is_eduguard = "EduGuard" in page
            if backend_busy:
                with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=2) as response:
                    health = json.loads(response.read().decode("utf-8"))
                backend_is_eduguard = health.get("status") == "ok"
            if frontend_busy and backend_busy and frontend_is_eduguard and backend_is_eduguard:
                print("EduGuard is already running. Opening the existing workspace.")
                webbrowser.open("http://127.0.0.1:3000")
                return
            reuse_frontend = frontend_busy and frontend_is_eduguard
            reuse_backend = backend_busy and backend_is_eduguard
        except Exception:
            pass

        if frontend_busy and not reuse_frontend:
            raise RuntimeError("Port 3000 is occupied by another app. Close it and retry.")
        if backend_busy and not reuse_backend:
            raise RuntimeError("Port 8000 is occupied by another app. Close it and retry.")

    server_file = FRONTEND_DIR / "server.js"

    if not server_file.exists():
        raise RuntimeError(
            f"Next.js server missing: {server_file}"
        )

    # ---------------------------------------------------------
    # START FRONTEND AND BACKEND CONCURRENTLY
    # ---------------------------------------------------------
    if reuse_frontend:
        print("EduGuard frontend is already running; reconnecting its backend...")
    else:
        print("Starting frontend...")
        frontend_env = os.environ.copy()
        frontend_env["HOSTNAME"] = "127.0.0.1"
        frontend_env["PORT"] = "3000"
        frontend_log_stream = open_child_log("frontend.log")

        frontend_process = subprocess.Popen(
            [str(NODE), "server.js"],
            cwd=str(FRONTEND_DIR),
            env=frontend_env,
            creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=frontend_log_stream,
            stderr=subprocess.STDOUT,
        )

    if reuse_backend:
        print("EduGuard backend is already running; starting its frontend...")
    else:
        print("Starting backend in background...")
        threading.Thread(target=run_backend, daemon=True).start()

    print("Waiting for frontend...")

    if not wait_for_frontend(timeout=60):
        raise RuntimeError("EduGuard frontend failed to start.")

    webbrowser.open("http://127.0.0.1:3000")
    print("Frontend ready.")
    print()
    print("========================================")
    print("        EduGuard is running")
    print("========================================")
    print()
    print("Frontend: http://127.0.0.1:3000")
    print("AI engine is initializing in background...")
    print()

    # ---------------------------------------------------------
    # MONITOR BOTH PROCESSES
    # ---------------------------------------------------------
    backend_ready_reported = reuse_backend
    backend_warning_reported = False
    backend_start_time = time.time()
    backend_failed = False
    backend_crashes: list[float] = []

    try:
        while True:

            if frontend_process is not None and frontend_process.poll() is not None:
                raise RuntimeError(
                    "EduGuard frontend stopped unexpectedly."
                )

            # Check if backend process crashed
            if backend_process is not None and backend_process.poll() is not None and not backend_failed:
                if not backend_failed:
                    backend_failed = True
                    exit_code = backend_process.returncode
                    now = time.time()
                    backend_crashes = [stamp for stamp in backend_crashes if now - stamp < 600]
                    backend_crashes.append(now)
                    print()
                    print(f"ERROR: EduGuard backend stopped unexpectedly (exit code {exit_code}).")
                    if len(backend_crashes) <= 2:
                        print("Restarting the backend in 5 seconds. See data\\logs\\backend.log for details.")
                        time.sleep(5)
                        try:
                            run_backend()
                            backend_start_time = time.time()
                            backend_ready_reported = False
                            backend_warning_reported = False
                            backend_failed = False
                        except Exception as exc:
                            print(f"Backend restart failed: {exc}")
                    else:
                        print("The backend exited repeatedly. The frontend remains open; see data\\logs\\backend.log.")
                    print()
                # Continue running so frontend remains usable

            if (
                not backend_ready_reported
                and not backend_failed
                and port_ready("127.0.0.1", 8000)
            ):
                backend_ready_reported = True

                elapsed = time.time() - backend_start_time

                print(
                    f"AI engine ready ({elapsed:.1f}s)."
                )

            # Give backend a generous initialization period.
            # Print warning only once after 300 seconds
            if (
                not backend_ready_reported
                and not backend_warning_reported
                and not backend_failed
                and time.time() - backend_start_time > 300
            ):
                backend_warning_reported = True
                print(
                    "WARNING: AI engine is taking longer than expected."
                )
                print("The frontend is still usable while initialization continues.")

            time.sleep(1)

    except KeyboardInterrupt:
        pass

def shutdown():
    global frontend_process, backend_process, frontend_log_stream, backend_log_stream

    print()
    print("Stopping EduGuard...")

    if frontend_process is not None:
        if frontend_process.poll() is None:
            try:
                frontend_process.terminate()
                frontend_process.wait(timeout=5)
            except Exception:
                try:
                    frontend_process.kill()
                except Exception:
                    pass
        if frontend_log_stream is not None:
            frontend_log_stream.close()

    if backend_process is not None:
        if backend_process.poll() is None:
            try:
                backend_process.terminate()
                backend_process.wait(timeout=5)
            except Exception:
                try:
                    backend_process.kill()
                except Exception:
                    pass
        if backend_log_stream is not None:
            backend_log_stream.close()


if __name__ == "__main__":
    try:
        start()
    except Exception as exc:
        print()
        print("EduGuard failed to start:")
        print(exc)
        input("\nPress Enter to exit...")
    finally:
        shutdown()











