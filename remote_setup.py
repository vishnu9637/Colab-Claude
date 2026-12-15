"""Remote bootstrap script executed on the Google Colab GPU VM via `colab exec`.

Installs required system packages (zstd, pciutils) and Ollama if missing,
starts `ollama serve` tuned for Colab GPU VRAM, and pulls the requested model
while streaming output cleanly through Jupyter's captured stdout.
"""

from collections import deque
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

MODEL = os.environ.get("COLAB_CLAUDE_MODEL", "qwen3:8b").strip()
CONTEXT_LENGTH = os.environ.get("COLAB_CLAUDE_CONTEXT", "32768").strip()
OLLAMA_HOST = "127.0.0.1:11434"
TAGS_URL = f"http://{OLLAMA_HOST}/api/tags"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def log(msg: str) -> None:
    print(f"[colab-remote] {msg}", flush=True)


def run_streaming(
    cmd: str | list[str],
    *,
    env: dict[str, str] | None = None,
    throttle_cr: bool = False,
) -> None:
    """Runs a subprocess and streams its combined output to Python's sys.stdout.

    Inside a Colab IPython kernel (`colab exec`), child processes inherit the
    container's raw OS fd 1/2 rather than Jupyter's redirected `sys.stdout`.
    Piping through Python ensures both live progress and error diagnostics
    reach the caller's terminal.
    """
    tail: deque[str] = deque(maxlen=30)
    buf: list[str] = []
    last_cr_emit = 0.0
    last_emitted = ""

    def emit(raw: str, is_cr: bool) -> None:
        nonlocal last_cr_emit, last_emitted
        clean = ANSI_RE.sub("", raw).strip()
        if not clean or clean == last_emitted:
            return
        tail.append(clean)
        now = time.monotonic()
        if is_cr and throttle_cr and (now - last_cr_emit) < 2.0:
            return
        print(clean, flush=True)
        last_emitted = clean
        if is_cr:
            last_cr_emit = now

    with subprocess.Popen(
        cmd,
        shell=isinstance(cmd, str),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
    ) as proc:
        assert proc.stdout is not None
        while True:
            ch = proc.stdout.read(1)
            if not ch:
                if buf:
                    emit("".join(buf), is_cr=False)
                    buf.clear()
                break
            if ch in ("\n", "\r"):
                if buf:
                    emit("".join(buf), is_cr=(ch == "\r"))
                    buf.clear()
            else:
                buf.append(ch)
        rc = proc.wait()
    if rc != 0:
        cmd_str = cmd if isinstance(cmd, str) else " ".join(cmd)
        detail = "\n".join(tail)
        msg = f"Command failed (exit {rc}): {cmd_str}"
        if detail:
            msg = f"{msg}\n--- output tail ---\n{detail}"
        raise RuntimeError(msg)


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

    # Ollama's Linux installer extracts .tar.zst (needs zstd) and probes GPU via lspci (pciutils).
    prereqs = [("zstd", "zstd"), ("lspci", "pciutils"), ("curl", "curl")]
    missing_pkgs = [pkg for binary, pkg in prereqs if not shutil.which(binary)]
    if missing_pkgs:
        pkgs_str = " ".join(missing_pkgs)
        log(f"Installing missing system packages on Colab VM: {pkgs_str}...")
        run_streaming(
            f"DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {pkgs_str}"
        )

    log("Installing Ollama on Colab VM...")
    run_streaming("curl -fsSL https://ollama.com/install.sh | sh")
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

    with open("/tmp/ollama.log", "ab") as log_file:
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

    log(f"Pulling model '{MODEL}' onto Colab VM (progress streams below)...")
    env = os.environ.copy()
    env["OLLAMA_HOST"] = OLLAMA_HOST
    run_streaming(["ollama", "pull", MODEL], env=env, throttle_cr=True)
    log(f"Model '{MODEL}' pulled successfully.")


def main() -> None:
    check_gpu()
    ensure_ollama_installed()
    ensure_ollama_running()
    ensure_model_pulled()
    log(f"Ready! Serving '{MODEL}' on http://{OLLAMA_HOST} (context={CONTEXT_LENGTH}).")


if __name__ == "__main__":
    main()
