"""Remote bootstrap script executed on the Google Colab GPU VM via `colab exec`.

Provides full live visibility into every step on the Colab VM:
1. GPU / VRAM / disk telemetry
2. Missing system prerequisites (`zstd`, `pciutils`, `curl`)
3. Ollama installation & server startup (tuned for GPU VRAM + Flash Attention + q8_0 KV cache)
4. Live model download via Ollama's streaming `/api/pull` HTTP API with progress bar,
   GB downloaded/total, transfer speed (MB/s), and ETA
"""

from __future__ import annotations

from collections import deque
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request

MODEL = os.environ.get("COLAB_CLAUDE_MODEL", "qwen3:8b").strip()
CONTEXT_LENGTH = os.environ.get("COLAB_CLAUDE_CONTEXT", "32768").strip()
MODELS_DIR = os.environ.get("COLAB_CLAUDE_MODELS_DIR", "").strip()
OLLAMA_HOST = "127.0.0.1:11434"
BASE_URL = f"http://{OLLAMA_HOST}"
TAGS_URL = f"{BASE_URL}/api/tags"
PULL_URL = f"{BASE_URL}/api/pull"
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[colab-remote {ts}] {msg}", flush=True)


def format_bytes(num_bytes: float) -> str:
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(max(0.0, num_bytes))
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.2f} {unit}" if unit in ("GB", "TB") else f"{val:.1f} {unit}"
        val /= 1024.0
    return f"{val:.2f} TB"


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    total = int(seconds)
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}h {mins:02d}m"
    return f"{mins}m {secs:02d}s"


def render_progress_bar(completed: int, total: int, width: int = 22) -> str:
    if total <= 0:
        return "[" + ("." * width) + "]"
    ratio = min(1.0, max(0.0, completed / total))
    filled = int(round(ratio * width))
    return "[" + ("#" * filled) + ("-" * (width - filled)) + "]"


def run_streaming(
    cmd: str | list[str],
    *,
    env: dict[str, str] | None = None,
    throttle_cr: bool = False,
) -> None:
    """Runs a subprocess and streams combined output through Python's sys.stdout."""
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
        print(f"  | {clean}", flush=True)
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


def report_vm_telemetry() -> None:
    if not shutil.which("nvidia-smi"):
        log("WARNING: nvidia-smi not found; runtime may not have a GPU attached.")
    else:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free,driver_version",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0 and res.stdout.strip():
            log(f"GPU: {res.stdout.strip()}")
        else:
            log("WARNING: nvidia-smi did not report an active GPU.")

    try:
        cache_dir = resolve_models_dir()
        target = cache_dir if os.path.exists(cache_dir) else "/"
        usage = shutil.disk_usage(target)
        log(
            f"Storage ({cache_dir}): {format_bytes(usage.free)} free of {format_bytes(usage.total)}"
        )
    except OSError:
        pass


def resolve_models_dir() -> str:
    """Returns persistent Google Drive models dir when mounted, else local VM path."""
    if MODELS_DIR:
        drive_root = "/content/drive/MyDrive"
        if os.path.isdir(drive_root):
            os.makedirs(MODELS_DIR, exist_ok=True)
            return MODELS_DIR
        log(f"WARNING: Google Drive not mounted at {drive_root}; falling back to local VM disk.")
    return "/root/.ollama/models"


def is_model_installed(model: str, tags: dict | None) -> bool:
    """Case-insensitive match against Ollama /api/tags (handles HF mixed-case repo names)."""
    installed = {str(m.get("name", "")).strip().lower() for m in (tags or {}).get("models", [])}
    target = model.strip().lower()
    candidates = {target, f"{target}:latest"} if ":" not in target else {target}
    return bool(installed & candidates)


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
        res = subprocess.run(["ollama", "--version"], capture_output=True, text=True)
        ver = (res.stdout or res.stderr).strip()
        log(f"Ollama already installed ({ver or 'ok'}).")
        return

    prereqs = [("zstd", "zstd"), ("lspci", "pciutils"), ("curl", "curl")]
    missing_pkgs = [pkg for binary, pkg in prereqs if not shutil.which(binary)]
    if missing_pkgs:
        pkgs_str = " ".join(missing_pkgs)
        log(f"Installing required system packages on Colab VM: {pkgs_str}...")
        run_streaming(
            f"DEBIAN_FRONTEND=noninteractive apt-get update -qq && "
            f"DEBIAN_FRONTEND=noninteractive apt-get install -y -qq {pkgs_str}"
        )

    log("Installing Ollama on Colab VM...")
    run_streaming("curl -fsSL https://ollama.com/install.sh | sh")
    if not shutil.which("ollama"):
        raise RuntimeError("Ollama installation completed but `ollama` binary not found in PATH.")
    log("Ollama installed successfully.")


def ensure_ollama_running() -> None:
    if fetch_tags() is not None:
        log("Ollama server is already running on 127.0.0.1:11434.")
        return

    models_dir = resolve_models_dir()
    log(
        f"Starting Ollama server (context={CONTEXT_LENGTH}, flash_attn=1, "
        f"kv_cache=q8_0, models={models_dir})..."
    )
    env = os.environ.copy()
    env.update(
        {
            "OLLAMA_HOST": OLLAMA_HOST,
            "OLLAMA_MODELS": models_dir,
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
            log("Ollama server is healthy and listening on 127.0.0.1:11434.")
            return
        time.sleep(0.5)

    try:
        with open("/tmp/ollama.log", "r", encoding="utf-8", errors="replace") as f:
            tail = f.read()[-2000:]
    except Exception:
        tail = "(unable to read /tmp/ollama.log)"
    raise RuntimeError(f"Ollama server did not start in time.\nLog tail:\n{tail}")


def pull_model_via_api(model: str) -> None:
    """Streams Ollama's `/api/pull` JSON events and prints live GB, MB/s, and ETA."""
    payload = json.dumps({"model": model, "stream": True}).encode("utf-8")
    req = urllib.request.Request(
        PULL_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    last_status = ""
    last_emit_time = 0.0
    last_emit_pct = -1
    digest_start_time: dict[str, float] = {}
    digest_start_bytes: dict[str, int] = {}

    with urllib.request.urlopen(req, timeout=None) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue

            if "error" in evt:
                raise RuntimeError(f"Ollama pull failed for '{model}': {evt['error']}")

            status = str(evt.get("status", "")).strip()
            total = int(evt.get("total") or 0)
            completed = int(evt.get("completed") or 0)
            digest = str(evt.get("digest", ""))[:19]

            if total > 0:
                now = time.monotonic()
                if digest not in digest_start_time:
                    digest_start_time[digest] = now
                    digest_start_bytes[digest] = completed
                pct = int((completed / total) * 100)
                should_emit = (
                    completed >= total
                    or (now - last_emit_time) >= 1.5
                    or pct >= last_emit_pct + 5
                )
                if should_emit:
                    elapsed = max(0.001, now - digest_start_time[digest])
                    delta_bytes = max(0, completed - digest_start_bytes[digest])
                    speed_bps = delta_bytes / elapsed
                    speed_mbs = speed_bps / (1024 * 1024)
                    eta = (total - completed) / speed_bps if speed_bps > 1 else 0.0
                    bar = render_progress_bar(completed, total)
                    log(
                        f"Downloading {bar} {pct:3d}% | "
                        f"{format_bytes(completed)} / {format_bytes(total)} | "
                        f"{speed_mbs:6.1f} MB/s | ETA {format_eta(eta)}"
                    )
                    last_emit_time = now
                    last_emit_pct = pct
                    last_status = status
            elif status and status != last_status:
                log(f"Ollama pull: {status}")
                last_status = status
                last_emit_pct = -1


def ensure_model_pulled() -> None:
    tags = fetch_tags(timeout=5.0) or {}
    models_dir = resolve_models_dir()
    if is_model_installed(MODEL, tags):
        log(f"Model '{MODEL}' is already cached at {models_dir} — skipping download!")
        return

    t0 = time.monotonic()
    log(f"Downloading model '{MODEL}' to {models_dir} (cached for future sessions)...")
    pull_model_via_api(MODEL)
    elapsed = time.monotonic() - t0
    log(f"Model '{MODEL}' download complete in {format_eta(elapsed)}.")


def main() -> None:
    report_vm_telemetry()
    ensure_ollama_installed()
    ensure_ollama_running()
    ensure_model_pulled()
    log(f"Colab VM READY! Serving '{MODEL}' on {BASE_URL} (context={CONTEXT_LENGTH}).")


if __name__ == "__main__":
    main()
