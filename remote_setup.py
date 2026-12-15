"""Remote bootstrap script executed on the Google Colab GPU VM via `colab exec`.

Installs Ollama if missing, starts `ollama serve` tuned for a 16 GB T4 GPU,
and pulls the requested coding model.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("COLAB_CLAUDE_MODEL", "qwen3:8b").strip()
CONTEXT_LENGTH = os.environ.get("COLAB_CLAUDE_CONTEXT", "32768").strip()
OLLAMA_HOST = "127.0.0.1:11434"
TAGS_URL = f"http://{OLLAMA_HOST}/api/tags"


def log(msg: str) -> None:
    print(f"[colab-remote] {msg}", flush=True)


def run_checked(cmd: str) -> None:
    proc = subprocess.run(cmd, shell=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {cmd}")


def check_gpu() -> None:
    if not shutil.which("nvidia-smi"):
        log("WARNING: nvidia-smi not found; runtime may not have a GPU attached.")
        return
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    if res.returncode == 0 and res.stdout.strip():
        log(f"GPU detected: {res.stdout.strip()}")
    else:
        log("WARNING: nvidia-smi did not report a GPU.")


def fetch_tags(timeout: float = 2.0):
    try:
        with urllib.request.urlopen(TAGS_URL, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def ensure_ollama_installed() -> None:
    if shutil.which("ollama"):
        log("Ollama is already installed.")
        return
    log("Installing Ollama on Colab VM...")
    run_checked("curl -fsSL https://ollama.com/install.sh | sh")
    if not shutil.which("ollama"):
        raise RuntimeError("Ollama installation completed but `ollama` binary not found in PATH.")


def ensure_ollama_running() -> None:
    if fetch_tags() is not None:
        log("Ollama server is already running.")
        return

    log(f"Starting Ollama server (context={CONTEXT_LENGTH}, flash_attn=1, kv_cache=q8_0)...")
    env = os.environ.copy()
    env.update(
        {
            "OLLAMA_HOST": OLLAMA_HOST,
            "OLLAMA_CONTEXT_LENGTH": CONTEXT_LENGTH,
            "OLLAMA_FLASH_ATTENTION": "1",
            "OLLAMA_KV_CACHE_TYPE": "q8_0",
            "OLLAMA_KEEP_ALIVE": "30m",
        }
    )

    log_file = open("/tmp/ollama.log", "ab")
    subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    deadline = time.time() + 45
    while time.time() < deadline:
        if fetch_tags() is not None:
            log("Ollama server is up and responding.")
            return
        time.sleep(0.5)

    try:
        with open("/tmp/ollama.log", "r", encoding="utf-8", errors="replace") as f:
            tail = f.read()[-2000:]
    except Exception:
        tail = "(unable to read /tmp/ollama.log)"
    raise RuntimeError(f"Ollama server did not start in time.\nLog tail:\n{tail}")


def ensure_model_pulled() -> None:
    tags = fetch_tags(timeout=5.0) or {}
    installed = {m.get("name", "") for m in tags.get("models", [])}
    candidates = {MODEL, f"{MODEL}:latest"} if ":" not in MODEL else {MODEL}
    if installed & candidates:
        log(f"Model '{MODEL}' is already present.")
        return

    log(f"Pulling model '{MODEL}' (this takes ~30-90s on a fresh Colab VM)...")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = OLLAMA_HOST
    proc = subprocess.run(["ollama", "pull", MODEL], env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"`ollama pull {MODEL}` failed with exit code {proc.returncode}")
    log(f"Model '{MODEL}' pulled successfully.")


def main() -> None:
    check_gpu()
    ensure_ollama_installed()
    ensure_ollama_running()
    ensure_model_pulled()
    log(f"Ready! Serving '{MODEL}' on http://{OLLAMA_HOST} (context={CONTEXT_LENGTH}).")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[colab-remote] ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
