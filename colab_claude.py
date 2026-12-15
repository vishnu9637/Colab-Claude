"""PIN-protected Google Colab GPU launcher for local Claude Code (Windows + Linux/Ubuntu).

Features:
- Secret 6-digit PIN gate (salted PBKDF2-HMAC-SHA256 hash stored locally)
- Automatic HTTP 503 retry + optional automatic GPU fallback (e.g. L4 -> T4)
- Full live visibility: 5-phase progress, clickable Colab browser URL (`--open`),
  live GPU/VRAM/disk stats, live model download progress bar (GB, MB/s, ETA)
- Guaranteed auto-stop on exit / Ctrl+C / terminal close + before/after credit accounting
- Structured local run history (`~/.colab-claude/runs.jsonl`, never logs secrets)
- Live inspection commands: `url`, `logs`, `history`, `credits`, `status`, `stop`, `config`, `test`

Usage:
  claude <6-digit-pin> [--open] [--no-fallback] [--colab-gpu L4|T4] [--colab-model NAME] [claude args...]
  colab-claude <6-digit-pin> [...]
  colab-claude run [6-digit-pin] [--open] [...]
  claude [normal args without PIN]  -> runs normal Claude Code directly
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
from datetime import datetime, timezone
import getpass
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
import uuid

IS_WIN = sys.platform == "win32"

APP_DIR = Path(__file__).resolve().parent
REMOTE_SETUP_SCRIPT = APP_DIR / "remote_setup.py"
CONFIG_DIR = Path.home() / ".colab-claude"
CONFIG_PATH = CONFIG_DIR / "config.json"
RUNS_LOG_PATH = CONFIG_DIR / "runs.jsonl"
WRAPPER_DIR = CONFIG_DIR / "bin"

PIN_RE = re.compile(r"^\d{6}$")
BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
PBKDF2_ITERS = 200_000


def _default_config() -> dict:
    cfg = {
        "gpu": "L4",
        "model": "hf.co/mradermacher/Qwen2.5-Coder-14B-Instruct-heretic-i1-GGUF:Q4_K_M",
        "context_length": 32768,
        "fallback_gpu": "T4",
        "fallback_model": "hf.co/bartowski/Qwen2.5-Coder-7B-Instruct-abliterated-GGUF:Q4_K_M",
        "fallback_context": 16384,
        "retry_attempts": 1,
        "retry_delay_s": 5,
        "alloc_timeout_s": 45,
        "drive_cache": True,
        "drive_models_path": "/content/drive/MyDrive/colab-claude-models",
        "open_browser": False,
        "session_name": "claude-gpu",
        "local_port": 11435,
        "ssh_key": str(Path.home() / ".ssh" / "id_ed25519_colab"),
    }
    if IS_WIN:
        cfg.update(
            {
                "real_claude_exe": str(Path.home() / ".local" / "bin" / "claude.exe"),
                "real_claude_cmd": str(
                    Path.home() / "AppData" / "Roaming" / "npm" / "claude.cmd"
                ),
                "colab_exe": str(
                    Path.home()
                    / "AppData"
                    / "Roaming"
                    / "Python"
                    / f"Python{sys.version_info.major}{sys.version_info.minor}"
                    / "Scripts"
                    / "colab.exe"
                ),
            }
        )
    else:
        cfg.update(
            {
                "real_claude_bin": "",
                "colab_exe": str(CONFIG_DIR / "venv" / "bin" / "colab"),
            }
        )
    return cfg


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[colab-claude {ts}] {msg}", flush=True)


def phase(step: int, total: int, title: str) -> None:
    print(f"\n=== [{step}/{total}] {title} ===", flush=True)


def err(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[colab-claude {ts}] ERROR: {msg}", file=sys.stderr, flush=True)


def format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs:
        return f"{hrs}h {mins:02d}m {secs:02d}s"
    if mins:
        return f"{mins}m {secs:02d}s"
    return f"{secs}s"


def load_config() -> dict:
    cfg = _default_config()
    if CONFIG_PATH.exists():
        try:
            saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                cfg.update(saved)
        except Exception as exc:
            err(f"Warning: could not parse {CONFIG_PATH}: {exc}")
    return cfg


def save_config(cfg: dict) -> None:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if not IS_WIN:
        try:
            os.chmod(CONFIG_PATH, 0o600)
        except OSError:
            pass


def record_run(event: dict) -> None:
    """Appends a non-sensitive structured session summary to runs.jsonl."""
    try:
        CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        with RUNS_LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event) + "\n")
    except OSError:
        pass


def hash_pin(pin: str, salt_hex: str) -> str:
    salt = bytes.fromhex(salt_hex)
    digest = hashlib.pbkdf2_hmac("sha256", pin.encode("utf-8"), salt, PBKDF2_ITERS)
    return digest.hex()


def verify_pin(pin: str, cfg: dict) -> bool:
    salt_hex = cfg.get("pin_salt")
    expected = cfg.get("pin_hash")
    if not salt_hex or not expected:
        return False
    actual = hash_pin(pin, salt_hex)
    return hmac.compare_digest(actual, expected)


def _is_in_wrapper_dir(path_str: str) -> bool:
    try:
        return Path(path_str).resolve().parent == WRAPPER_DIR.resolve()
    except OSError:
        return False


def _find_in_path_excluding_wrapper(name: str) -> str | None:
    path_env = os.environ.get("PATH", "")
    dirs = path_env.split(os.pathsep)
    wrapper_resolved = WRAPPER_DIR.resolve() if WRAPPER_DIR.exists() else WRAPPER_DIR

    filtered_dirs = []
    for d in dirs:
        if not d:
            continue
        try:
            if Path(d).resolve() == wrapper_resolved:
                continue
        except OSError:
            pass
        filtered_dirs.append(d)

    return shutil.which(name, path=os.pathsep.join(filtered_dirs))


def resolve_colab_cmd(cfg: dict) -> list[str]:
    colab_exe = cfg.get("colab_exe", "")
    if colab_exe and Path(colab_exe).exists():
        return [colab_exe]
    found = _find_in_path_excluding_wrapper("colab")
    if found:
        return [found]
    return [sys.executable, "-m", "colab_cli.cli"]


def resolve_real_claude(cfg: dict) -> list[str]:
    if IS_WIN:
        for candidate in (
            Path(cfg.get("real_claude_exe", "")),
            Path.home() / ".local" / "bin" / "claude.exe",
            Path.home()
            / "AppData"
            / "Roaming"
            / "npm"
            / "node_modules"
            / "@anthropic-ai"
            / "claude-code"
            / "bin"
            / "claude.exe",
        ):
            if str(candidate) and candidate.exists() and not _is_in_wrapper_dir(str(candidate)):
                return [str(candidate)]
        cmd_file = Path(cfg.get("real_claude_cmd", ""))
        if cmd_file.exists() and not _is_in_wrapper_dir(str(cmd_file)):
            return ["cmd.exe", "/c", str(cmd_file)]
        found = _find_in_path_excluding_wrapper("claude")
        if found:
            return [found]
    else:
        configured = cfg.get("real_claude_bin", "")
        if configured and Path(configured).exists() and not _is_in_wrapper_dir(configured):
            return [configured]
        found = _find_in_path_excluding_wrapper("claude")
        if found:
            return [found]
        for candidate in (
            Path.home() / ".local" / "bin" / "claude",
            Path("/usr/local/bin/claude"),
            Path("/usr/bin/claude"),
            Path.home() / ".npm-global" / "bin" / "claude",
            Path.home() / ".claude" / "local" / "claude",
        ):
            if candidate.exists() and os.access(candidate, os.X_OK):
                return [str(candidate)]

    raise FileNotFoundError(
        "Could not locate the real Claude Code binary. "
        "Install Claude Code or set its path in ~/.colab-claude/config.json."
    )


def ensure_ssh_key(cfg: dict) -> tuple[Path, Path]:
    priv = Path(os.path.expanduser(cfg["ssh_key"]))
    pub = Path(str(priv) + ".pub")
    if priv.exists() and pub.exists():
        if not IS_WIN:
            try:
                os.chmod(priv, 0o600)
            except OSError:
                pass
        return priv, pub

    priv.parent.mkdir(parents=True, exist_ok=True)
    if not IS_WIN:
        try:
            os.chmod(priv.parent, 0o700)
        except OSError:
            pass

    log(f"Generating dedicated Ed25519 SSH key for Colab at {priv}...")
    res = subprocess.run(
        ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv), "-C", "colab-claude"],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0 or not pub.exists():
        raise RuntimeError(f"ssh-keygen failed: {res.stderr.strip() or res.stdout.strip()}")
    if not IS_WIN:
        try:
            os.chmod(priv, 0o600)
            os.chmod(pub, 0o644)
        except OSError:
            pass
    return priv, pub


def pick_local_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def fetch_ollama_tags(port: int, timeout: float = 1.5) -> dict | None:
    url = f"http://127.0.0.1:{port}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            if resp.status == 200:
                return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None
    return None


def parse_compute_balance(text: str) -> float | None:
    match = BALANCE_RE.search(text or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def fetch_compute_balance(colab_cmd: list[str], *, echo: bool = False) -> float | None:
    try:
        res = subprocess.run(
            [*colab_cmd, "usage"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        out = (res.stdout or "") + (res.stderr or "")
        if echo and out.strip():
            print(out.strip(), flush=True)
        return parse_compute_balance(out)
    except Exception:
        return None


def stop_colab_session(cfg: dict, session_name: str, *, quiet: bool = False) -> bool:
    colab_cmd = resolve_colab_cmd(cfg)
    for attempt in range(2):
        res = subprocess.run(
            [*colab_cmd, "stop", "-s", session_name],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            if not quiet:
                log(f"Stopped Colab GPU session '{session_name}' (credits saved).")
            return True
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if "not found" in combined or "no active session" in combined:
            if not quiet:
                log(f"Colab session '{session_name}' already stopped.")
            return True
        if attempt == 0:
            time.sleep(1.0)
    if not quiet:
        err(f"Warning: `colab stop -s {session_name}` failed. Check `colab-claude status`.")
    return False


def is_capacity_503(output: str) -> bool:
    low = (output or "").lower()
    return "http 503" in low or "temporarily unavailable" in low or "capacity" in low


def _run_colab_new_with_heartbeat(
    colab_cmd: list[str],
    session_name: str,
    gpu: str,
    *,
    timeout_s: int,
    has_fallback: bool,
) -> tuple[int, str, bool]:
    """Runs `colab new` with live 10s heartbeat output and a fast-failover timeout.

    `colab new` internally retries HTTP 503 with 20s/40s/80s sleeps (>3 min silent wait).
    Capping the wait when a fallback GPU is configured lets us fail over to T4 in ~45s
    instead of hanging silently for 3+ minutes.

    Returns (returncode, combined_output, timed_out).
    """
    proc = subprocess.Popen(
        [*colab_cmd, "new", "-s", session_name, "--gpu", gpu],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    start = time.monotonic()
    next_beat = start + 10.0
    deadline = start + max(15, int(timeout_s))

    while proc.poll() is None:
        now = time.monotonic()
        if now >= deadline:
            try:
                proc.terminate()
                out, err_txt = proc.communicate(timeout=5)
            except Exception:
                proc.kill()
                out, err_txt = proc.communicate()
            combined = ((out or "") + "\n" + (err_txt or "")).strip()
            return 124, combined or f"Timed out after {timeout_s}s waiting for {gpu} capacity (HTTP 503).", True
        if now >= next_beat:
            elapsed = int(now - start)
            suffix = f" / {timeout_s}s max before fallback" if has_fallback else f" / {timeout_s}s max"
            log(f"Still waiting for Colab {gpu} allocation... ({elapsed}s{suffix})")
            next_beat = now + 10.0
        time.sleep(0.5)

    out, err_txt = proc.communicate()
    combined = ((out or "") + "\n" + (err_txt or "")).strip()
    return proc.returncode, combined, False


def allocate_gpu_session(
    colab_cmd: list[str],
    session_name: str,
    *,
    gpu: str,
    model: str,
    context_length: int,
    fallback_gpu: str | None,
    fallback_model: str | None,
    fallback_context: int | None,
    retry_attempts: int = 1,
    retry_delay_s: int = 5,
    alloc_timeout_s: int = 45,
    allow_fallback: bool = True,
) -> tuple[bool, str, str, int, bool, str]:
    """Allocates a Colab GPU with live heartbeat, fast-failover timeout, and fallback.

    Returns (ok, active_gpu, active_model, active_context, fallback_used, error_summary).
    """
    check = subprocess.run(
        [*colab_cmd, "status", "-s", session_name],
        capture_output=True,
        text=True,
    )
    if check.returncode == 0:
        log(f"Reusing existing active Colab session '{session_name}'.")
        return True, gpu, model, context_length, False, ""

    candidates: list[tuple[str, str, int, bool]] = [(gpu, model, context_length, False)]
    if allow_fallback and fallback_gpu and fallback_gpu.upper() != gpu.upper():
        candidates.append(
            (
                fallback_gpu.upper(),
                fallback_model or model,
                int(fallback_context or context_length),
                True,
            )
        )

    last_err = ""
    attempts = max(1, int(retry_attempts))

    for idx, (cand_gpu, cand_model, cand_ctx, is_fallback) in enumerate(candidates):
        has_more = idx + 1 < len(candidates)
        if is_fallback:
            log(
                f"Primary GPU '{gpu}' unavailable/busy. "
                f"Switching to {cand_gpu} with '{cand_model}' (context={cand_ctx})..."
            )
        for attempt in range(1, attempts + 1):
            suffix = f" (attempt {attempt}/{attempts})" if attempts > 1 else ""
            log(f"Requesting Colab {cand_gpu} GPU runtime '{session_name}'{suffix}...")
            step_timeout = alloc_timeout_s if has_more else max(alloc_timeout_s, 120)
            rc, combined, timed_out = _run_colab_new_with_heartbeat(
                colab_cmd,
                session_name,
                cand_gpu,
                timeout_s=step_timeout,
                has_fallback=has_more,
            )
            if combined:
                for line in combined.splitlines():
                    print(f"  {line}", flush=True)

            if rc == 0:
                return True, cand_gpu, cand_model, cand_ctx, is_fallback, ""

            if timed_out:
                # Double-check if assignment completed right as we timed out
                late = subprocess.run(
                    [*colab_cmd, "status", "-s", session_name],
                    capture_output=True,
                    text=True,
                )
                if late.returncode == 0:
                    return True, cand_gpu, cand_model, cand_ctx, is_fallback, ""
                last_err = f"Timed out after {step_timeout}s waiting for {cand_gpu} capacity (HTTP 503)."
                log(f"Colab {cand_gpu} did not allocate within {step_timeout}s (likely HTTP 503 capacity).")
                break

            last_err = combined or f"`colab new --gpu {cand_gpu}` exited with code {rc}"
            if is_capacity_503(combined) and attempt < attempts:
                log(f"Colab {cand_gpu} returned HTTP 503; retrying in {retry_delay_s}s...")
                time.sleep(retry_delay_s)
                continue
            break

        if not is_capacity_503(last_err):
            break

    if "terms of service" in last_err.lower():
        err(
            "Tip: If you have never opened Colab in your browser on this Google account, "
            "visit https://colab.research.google.com/ once to accept the Terms of Service."
        )
    return False, gpu, model, context_length, False, last_err


def get_colab_url(colab_cmd: list[str], session_name: str, *, open_browser: bool = False) -> str | None:
    args = [*colab_cmd, "url", "-s", session_name]
    if open_browser:
        args.append("--open")
    res = subprocess.run(args, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    for line in (res.stdout or "").splitlines():
        s = line.strip()
        if s.startswith("http://") or s.startswith("https://"):
            return s
    return (res.stdout or "").strip() or None


def _session_hostname(session_name: str) -> str | None:
    """Reads the newly allocated Colab runtime hostname from colab-cli's sessions.json."""
    sessions_file = Path.home() / ".config" / "colab-cli" / "sessions.json"
    if not sessions_file.exists():
        return None
    try:
        data = json.loads(sessions_file.read_text(encoding="utf-8"))
        entry = data.get(session_name) if isinstance(data, dict) else None
        if isinstance(entry, dict) and entry.get("url"):
            from urllib.parse import urlparse

            return urlparse(str(entry["url"])).hostname
    except Exception:
        return None
    return None


def wait_for_session_dns(session_name: str, timeout: float = 35.0) -> bool:
    """Waits for a freshly allocated Colab runtime hostname to resolve in DNS.

    Fresh Colab endpoints (`8080-gpu-...prod.r.colab.dev`) can take 3-15s to
    propagate to local DNS after `colab new` reports READY; calling drivemount
    or exec immediately causes NameResolutionError (Errno 11001).
    """
    host = _session_hostname(session_name)
    if not host:
        time.sleep(2.0)
        return True

    deadline = time.monotonic() + timeout
    attempt = 0
    while time.monotonic() < deadline:
        attempt += 1
        try:
            socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
            if attempt > 1:
                log(f"Colab runtime DNS resolved ({host}) after {attempt} checks.")
            return True
        except OSError:
            if attempt == 1:
                log(f"Waiting for Colab runtime DNS propagation ({host})...")
            time.sleep(1.5)
    err(f"Timed out waiting for DNS resolution of {host}.")
    return False


def mount_google_drive(colab_cmd: list[str], session_name: str) -> bool:
    """Mounts Google Drive on the Colab VM so Ollama models persist across sessions."""
    log("Mounting Google Drive (/content/drive) for persistent model cache...")
    log("(First time only: approve Drive access in browser if prompted, then press Enter.)")
    res = subprocess.run([*colab_cmd, "drivemount", "-s", session_name, "/content/drive"])
    if res.returncode == 0:
        log("Google Drive mounted! Cached models will be reused without re-downloading.")
        return True
    err("Warning: Google Drive mount failed — falling back to temporary Colab VM disk for this run.")
    return False


def install_windows_close_handler(callback) -> object | None:
    if not IS_WIN:
        return None
    try:
        CTRL_CLOSE_EVENT = 2
        CTRL_LOGOFF_EVENT = 5
        CTRL_SHUTDOWN_EVENT = 6
        HandlerRoutine = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

        def _handler(ctrl_type: int) -> bool:
            if ctrl_type in (CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT):
                callback()
                return False
            return False

        cb = HandlerRoutine(_handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(cb, True)
        return cb
    except Exception:
        return None


def _build_ssh_proxy_command(session_name: str, pub_key: Path) -> str:
    """Builds ProxyCommand with `--force` so stale SSH sessions never cause HTTP 429."""
    if IS_WIN:
        argv = [
            sys.executable.replace("\\", "/"),
            "-m",
            "colab_cli.cli",
            "ssh",
            "--proxy-mode",
            "--force",
            "-s",
            session_name,
            "-i",
            str(pub_key).replace("\\", "/"),
        ]
        return subprocess.list2cmdline(argv)
    argv = [
        sys.executable,
        "-m",
        "colab_cli.cli",
        "ssh",
        "--proxy-mode",
        "--force",
        "-s",
        session_name,
        "-i",
        str(pub_key),
    ]
    return shlex.join(argv)


def build_claude_env(local_port: int, model: str, context_length: int) -> dict[str, str]:
    """Builds Claude Code env vars routing ALL aliases (Haiku/Sonnet/Opus/Subagent) to Ollama."""
    env = os.environ.copy()
    env.update(
        {
            "ANTHROPIC_BASE_URL": f"http://127.0.0.1:{local_port}",
            "ANTHROPIC_AUTH_TOKEN": "ollama",
            "ANTHROPIC_API_KEY": "",
            "ANTHROPIC_MODEL": model,
            "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
            "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
            "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
            "ANTHROPIC_SMALL_FAST_MODEL": model,
            "CLAUDE_CODE_SUBAGENT_MODEL": model,
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS": str(context_length),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "DISABLE_TELEMETRY": "1",
            "DISABLE_ERROR_REPORTING": "1",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
        }
    )
    return env


def smoke_test_anthropic_endpoint(local_port: int, model: str, timeout: float = 60.0) -> tuple[bool, float, str]:
    """Verifies the tunneled Anthropic `/v1/messages` API responds end-to-end."""
    url = f"http://127.0.0.1:{local_port}/v1/messages"
    body = json.dumps(
        {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "Reply with OK"}],
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-api-key": "ollama",
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            elapsed = time.monotonic() - t0
            if resp.status != 200:
                return False, elapsed, f"HTTP {resp.status}: {raw[:200]}"
            data = json.loads(raw)
            content = data.get("content", [])
            snippet = ""
            if isinstance(content, list) and content:
                snippet = str(content[0].get("text", "") or content[0].get("thinking", "")).strip()[:60]
            return True, elapsed, snippet or "OK"
    except Exception as exc:
        return False, time.monotonic() - t0, str(exc)


def _ssh_null_device() -> str:
    if not IS_WIN:
        return "/dev/null"
    ssh_path = shutil.which("ssh")
    if ssh_path:
        bin_dir = os.path.dirname(ssh_path)
        if any(
            os.path.exists(os.path.join(bin_dir, dll))
            for dll in ("msys-2.0.dll", "cygwin1.dll")
        ):
            return "/dev/null"
    return "nul"


def launch_colab_session(
    cfg: dict,
    *,
    model: str,
    gpu: str,
    context_length: int,
    open_browser: bool,
    allow_fallback: bool,
    use_drive_cache: bool,
    extra_claude_args: list[str],
    bench_only: bool = False,
) -> int:
    run_id = uuid.uuid4().hex[:8]
    started_wall = datetime.now(timezone.utc).isoformat()
    started_mono = time.monotonic()

    session_name = cfg["session_name"]
    colab_cmd = resolve_colab_cmd(cfg)
    real_claude = resolve_real_claude(cfg)
    priv_key, pub_key = ensure_ssh_key(cfg)
    local_port = pick_local_port(int(cfg.get("local_port", 11435)))

    units_before = fetch_compute_balance(colab_cmd)
    if units_before is not None:
        log(f"Run {run_id} | Colab balance before start: {units_before:.2f} compute units")

    state = {
        "session_started": False,
        "tunnel_proc": None,
        "cleaned_up": False,
        "active_gpu": gpu,
        "active_model": model,
        "active_context": context_length,
        "fallback_used": False,
        "outcome": "failed",
        "error": "",
    }

    def cleanup() -> None:
        if state["cleaned_up"]:
            return
        state["cleaned_up"] = True

        proc = state["tunnel_proc"]
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        if state["session_started"]:
            log(f"Shutting down Colab {state['active_gpu']} runtime '{session_name}'...")
            stop_colab_session(cfg, session_name)

    atexit.register(cleanup)
    _win_handler_ref = install_windows_close_handler(cleanup)

    def _on_term_signal(signum, frame):
        cleanup()
        sys.exit(130)

    for sig_name in ("SIGHUP", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_term_signal)
            except Exception:
                pass

    try:
        # Phase 1: Provision GPU (with retry + optional fallback)
        phase(1, 5, f"Provisioning Colab GPU ({gpu})")
        state["session_started"] = True
        ok, active_gpu, active_model, active_ctx, fallback_used, alloc_err = allocate_gpu_session(
            colab_cmd,
            session_name,
            gpu=gpu,
            model=model,
            context_length=context_length,
            fallback_gpu=cfg.get("fallback_gpu"),
            fallback_model=cfg.get("fallback_model"),
            fallback_context=cfg.get("fallback_context"),
            retry_attempts=int(cfg.get("retry_attempts", 1)),
            retry_delay_s=int(cfg.get("retry_delay_s", 5)),
            alloc_timeout_s=int(cfg.get("alloc_timeout_s", 45)),
            allow_fallback=allow_fallback,
        )
        state["active_gpu"] = active_gpu
        state["active_model"] = active_model
        state["active_context"] = active_ctx
        state["fallback_used"] = fallback_used
        if not ok:
            state["session_started"] = False
            state["error"] = alloc_err[:400]
            err("Could not allocate a Colab GPU runtime.")
            return 1

        # Phase 2: Wait for DNS propagation + Live Colab Browser URL + Persistent Drive Cache
        phase(2, 5, "Live Colab Link & Persistent Model Cache")
        wait_for_session_dns(session_name)
        live_url = get_colab_url(colab_cmd, session_name, open_browser=open_browser)
        if live_url:
            log(f"Watch this live Colab {active_gpu} VM in your browser:")
            print(f"  {live_url}", flush=True)
            if not open_browser:
                log("Tip: pass `--open` (or `colab-claude url --open`) to auto-open Colab in your browser.")
        else:
            log("Session active (browser URL unavailable; run `colab-claude url` to retry).")

        models_dir_env = ""
        if use_drive_cache:
            if mount_google_drive(colab_cmd, session_name):
                models_dir_env = str(
                    cfg.get("drive_models_path") or "/content/drive/MyDrive/colab-claude-models"
                )
        else:
            log("Google Drive cache disabled for this run (--no-drive-cache); using temporary VM disk.")

        # Phase 3: Bootstrap Ollama + Stream Model Download (or Reuse Drive Cache)
        phase(3, 5, f"Bootstrapping {active_gpu} VM & Loading '{active_model}'")
        t_setup = time.monotonic()
        exec_cmd = [
            *colab_cmd,
            "exec",
            "-s",
            session_name,
            "--timeout",
            "0",
            "--env",
            f"COLAB_CLAUDE_MODEL={active_model}",
            "--env",
            f"COLAB_CLAUDE_CONTEXT={active_ctx}",
        ]
        if models_dir_env:
            exec_cmd.extend(["--env", f"COLAB_CLAUDE_MODELS_DIR={models_dir_env}"])
        exec_cmd.extend(["-f", str(REMOTE_SETUP_SCRIPT)])
        setup_res = subprocess.run(exec_cmd)
        if setup_res.returncode != 0:
            state["error"] = f"remote_setup exited with {setup_res.returncode}"
            err("Remote Ollama/model setup failed (see output above).")
            return setup_res.returncode
        log(f"Remote setup & model ready in {format_duration(time.monotonic() - t_setup)}.")

        # Phase 4: Open SSH Port-Forward Tunnel
        phase(4, 5, f"Opening Secure SSH Tunnel -> http://127.0.0.1:{local_port}")
        proxy_cmd = _build_ssh_proxy_command(session_name, pub_key)
        ssh_cmd = [
            "ssh",
            "-N",
            "-L",
            f"127.0.0.1:{local_port}:127.0.0.1:11434",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            f"UserKnownHostsFile={_ssh_null_device()}",
            "-o",
            "LogLevel=ERROR",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-i",
            str(priv_key),
            "root@colab-runtime",
        ]

        tunnel_proc = subprocess.Popen(
            ssh_cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        state["tunnel_proc"] = tunnel_proc

        resolved_model = active_model
        deadline = time.time() + 45.0
        while time.time() < deadline:
            if tunnel_proc.poll() is not None:
                stderr_out = (tunnel_proc.stderr.read() if tunnel_proc.stderr else "").strip()
                state["error"] = f"ssh tunnel exited ({tunnel_proc.returncode}): {stderr_out[:200]}"
                err(f"SSH tunnel exited early (code {tunnel_proc.returncode}): {stderr_out}")
                return 1
            tags = fetch_ollama_tags(local_port)
            if tags is not None:
                models = [m.get("name", "") for m in tags.get("models", [])]
                for m_name in models:
                    if m_name.lower() == active_model.lower():
                        resolved_model = m_name
                        break
                log(f"Tunnel connected! Remote Ollama models visible locally: {', '.join(models) or '(none)'}")
                break
            time.sleep(0.5)
        else:
            state["error"] = "ssh tunnel timeout"
            err("Timed out waiting for SSH tunnel to reach Colab Ollama.")
            return 1

        # Verify Anthropic `/v1/messages` works end-to-end through the SSH tunnel
        log(f"Running Anthropic /v1/messages smoke test over tunnel ({resolved_model})...")
        smoke_ok, smoke_s, smoke_detail = smoke_test_anthropic_endpoint(local_port, resolved_model)
        if smoke_ok:
            log(f"Anthropic /v1/messages smoke test PASSED in {smoke_s:.2f}s (reply: {smoke_detail!r}).")
        else:
            state["error"] = f"/v1/messages smoke test failed: {smoke_detail[:200]}"
            err(f"Anthropic /v1/messages smoke test FAILED ({smoke_s:.2f}s): {smoke_detail}")
            return 1

        if bench_only:
            state["outcome"] = "bench_ok"
            log("Benchmark mode complete — stopping Colab GPU cleanly.")
            return 0

        # Phase 5: Launch Local Claude Code
        phase(5, 5, f"Launching Claude Code ({active_gpu} | {resolved_model} | ctx={active_ctx})")
        log(f"Endpoint: http://127.0.0.1:{local_port} | GPU auto-stops when you exit Claude Code.")
        log("All Claude aliases (Haiku/Sonnet/Opus/Subagent) routed locally; telemetry disabled.")
        log("In another terminal you can run `colab-claude logs` or `colab-claude url --open` anytime.")

        claude_env = build_claude_env(local_port, resolved_model, active_ctx)

        claude_args = list(real_claude)
        has_model_flag = any(
            a == "--model" or a.startswith("--model=") for a in extra_claude_args
        )
        if not has_model_flag:
            claude_args.extend(["--model", resolved_model])
        claude_args.extend(extra_claude_args)

        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            proc = subprocess.run(claude_args, env=claude_env)
            exit_code = proc.returncode
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

        state["outcome"] = "completed" if exit_code == 0 else f"claude_exit_{exit_code}"
        return exit_code
    except KeyboardInterrupt:
        state["outcome"] = "interrupted"
        err("Interrupted by user — stopping Colab GPU...")
        return 130
    finally:
        cleanup()
        duration_s = round(time.monotonic() - started_mono, 1)
        units_after = fetch_compute_balance(colab_cmd, echo=True)
        units_used = (
            round(max(0.0, units_before - units_after), 3)
            if (units_before is not None and units_after is not None)
            else None
        )
        if units_used is not None:
            log(f"Session summary: duration={format_duration(duration_s)} | units_used={units_used:.2f}")
        else:
            log(f"Session summary: duration={format_duration(duration_s)}")

        record_run(
            {
                "run_id": run_id,
                "started_at": started_wall,
                "gpu_requested": gpu,
                "gpu_allocated": state["active_gpu"],
                "fallback_used": state["fallback_used"],
                "model": state["active_model"],
                "context_length": state["active_context"],
                "duration_s": duration_s,
                "units_before": units_before,
                "units_after": units_after,
                "units_used": units_used,
                "outcome": state["outcome"],
                "error": state["error"],
            }
        )
        _ = _win_handler_ref


def parse_dispatch_args(argv: list[str]) -> tuple[bool, str | None, dict, list[str]]:
    """Checks if argv requests Colab GPU mode via a 6-digit PIN or --colab/--pin."""
    if not argv:
        return False, None, {}, []

    colab_mode = False
    pin: str | None = None
    overrides: dict = {}
    passthrough: list[str] = []

    i = 0
    if PIN_RE.match(argv[0]):
        colab_mode = True
        pin = argv[0]
        i = 1

    while i < len(argv):
        arg = argv[i]
        if arg in ("--pin", "--colab") and i + 1 < len(argv):
            colab_mode = True
            pin = argv[i + 1]
            i += 2
        elif arg.startswith("--pin="):
            colab_mode = True
            pin = arg.split("=", 1)[1]
            i += 1
        elif arg.startswith("--colab="):
            colab_mode = True
            pin = arg.split("=", 1)[1]
            i += 1
        elif arg == "--colab-model" and i + 1 < len(argv):
            overrides["model"] = argv[i + 1]
            i += 2
        elif arg.startswith("--colab-model="):
            overrides["model"] = arg.split("=", 1)[1]
            i += 1
        elif arg == "--colab-gpu" and i + 1 < len(argv):
            overrides["gpu"] = argv[i + 1].upper()
            i += 2
        elif arg.startswith("--colab-gpu="):
            overrides["gpu"] = arg.split("=", 1)[1].upper()
            i += 1
        elif arg == "--colab-context" and i + 1 < len(argv):
            overrides["context_length"] = int(argv[i + 1])
            i += 2
        elif arg.startswith("--colab-context="):
            overrides["context_length"] = int(arg.split("=", 1)[1])
            i += 1
        elif arg in ("--open", "--open-colab"):
            overrides["open_browser"] = True
            i += 1
        elif arg == "--no-fallback":
            overrides["allow_fallback"] = False
            i += 1
        elif arg == "--no-drive-cache":
            overrides["drive_cache"] = False
            i += 1
        else:
            passthrough.append(arg)
            i += 1

    return colab_mode, pin, overrides, passthrough


def cmd_dispatch(argv: list[str]) -> int:
    cfg = load_config()
    colab_mode, pin, overrides, passthrough = parse_dispatch_args(argv)

    if not colab_mode:
        real_claude = resolve_real_claude(cfg)
        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            return subprocess.run([*real_claude, *argv]).returncode
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

    if not cfg.get("pin_hash"):
        err("No 6-digit secret code is configured yet. Run: colab-claude set-pin")
        return 1

    if not pin or not PIN_RE.match(pin) or not verify_pin(pin, cfg):
        err("Invalid 6-digit secret code. Colab GPU was NOT started.")
        return 1

    model = overrides.get("model", cfg["model"])
    gpu = overrides.get("gpu", cfg["gpu"])
    context_length = int(overrides.get("context_length", cfg["context_length"]))
    open_browser = bool(overrides.get("open_browser", cfg.get("open_browser", False)))
    use_drive_cache = bool(overrides.get("drive_cache", cfg.get("drive_cache", True)))
    # Disable automatic fallback if the user explicitly requested a specific --colab-gpu
    default_fallback = "gpu" not in overrides
    allow_fallback = bool(overrides.get("allow_fallback", default_fallback))

    return launch_colab_session(
        cfg,
        model=model,
        gpu=gpu,
        context_length=context_length,
        open_browser=open_browser,
        allow_fallback=allow_fallback,
        use_drive_cache=use_drive_cache,
        extra_claude_args=passthrough,
    )


def cmd_set_pin() -> int:
    cfg = load_config()
    pin1 = getpass.getpass("Enter a new 6-digit secret code: ").strip()
    if not PIN_RE.match(pin1):
        err("PIN must be exactly 6 digits (0-9).")
        return 1
    pin2 = getpass.getpass("Confirm 6-digit secret code: ").strip()
    if pin1 != pin2:
        err("PINs did not match. Nothing was changed.")
        return 1

    salt_hex = secrets.token_hex(16)
    cfg["pin_salt"] = salt_hex
    cfg["pin_hash"] = hash_pin(pin1, salt_hex)
    save_config(cfg)
    log(f"Secret 6-digit code saved securely (PBKDF2-SHA256 hash) to {CONFIG_PATH}.")
    log(f"Launch with: claude <pin>  OR  colab-claude <pin>  OR  colab-claude run")
    return 0


def cmd_login() -> int:
    cfg = load_config()
    colab_cmd = resolve_colab_cmd(cfg)
    log("Signing in to Google Colab (your browser will open for Google OAuth)...")
    return subprocess.run([*colab_cmd, "usage"]).returncode


def cmd_credits() -> int:
    cfg = load_config()
    colab_cmd = resolve_colab_cmd(cfg)
    return subprocess.run([*colab_cmd, "usage"]).returncode


def cmd_url(open_browser: bool) -> int:
    cfg = load_config()
    colab_cmd = resolve_colab_cmd(cfg)
    url = get_colab_url(colab_cmd, cfg["session_name"], open_browser=open_browser)
    if not url:
        err(f"No active Colab session '{cfg['session_name']}'. Run `colab-claude status`.")
        return 1
    print(url)
    return 0


def cmd_logs(lines: int) -> int:
    cfg = load_config()
    colab_cmd = resolve_colab_cmd(cfg)
    session_name = cfg["session_name"]
    inspect_code = (
        "import subprocess\n"
        "print('=== GPU & VRAM (nvidia-smi) ===')\n"
        "print(subprocess.run(['nvidia-smi', '--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu', '--format=csv,noheader'], capture_output=True, text=True).stdout.strip())\n"
        "print('\\n=== Loaded Ollama Models (ollama ps) ===')\n"
        "print(subprocess.run(['ollama', 'ps'], capture_output=True, text=True).stdout.strip())\n"
        f"print('\\n=== Last {int(lines)} lines of /tmp/ollama.log ===')\n"
        "try:\n"
        "    txt = open('/tmp/ollama.log', 'r', encoding='utf-8', errors='replace').read().splitlines()\n"
        f"    print('\\n'.join(txt[-{int(lines)}:]))\n"
        "except FileNotFoundError:\n"
        "    print('(no /tmp/ollama.log yet)')\n"
    )
    res = subprocess.run(
        [*colab_cmd, "exec", "-s", session_name, "--timeout", "20"],
        input=inspect_code,
        text=True,
    )
    return res.returncode


def cmd_history(limit: int) -> int:
    if not RUNS_LOG_PATH.exists():
        print("No sessions recorded yet.")
        return 0
    rows = []
    for line in RUNS_LOG_PATH.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    recent = rows[-max(1, limit):]
    if not recent:
        print("No sessions recorded yet.")
        return 0
    print(f"{'RUN_ID':8}  {'STARTED (UTC)':19}  {'GPU':6}  {'DURATION':10}  {'UNITS':6}  {'OUTCOME':14}  MODEL")
    print("-" * 96)
    for r in recent:
        gpu_label = f"{r.get('gpu_allocated', '?')}{'*' if r.get('fallback_used') else ''}"
        units = f"{r['units_used']:.2f}" if r.get("units_used") is not None else "--"
        started = str(r.get("started_at", ""))[:19].replace("T", " ")
        dur = format_duration(float(r.get("duration_s") or 0))
        print(
            f"{str(r.get('run_id', ''))[:8]:8}  {started:19}  {gpu_label:6}  "
            f"{dur:10}  {units:6}  {str(r.get('outcome', ''))[:14]:14}  {r.get('model', '')}"
        )
    print("\n(* = automatic fallback GPU used)")
    return 0


def cmd_status() -> int:
    cfg = load_config()
    print(f"Config file    : {CONFIG_PATH}")
    print(f"PIN configured : {'YES' if cfg.get('pin_hash') else 'NO (run: colab-claude set-pin)'}")
    print(f"Primary GPU    : {cfg['gpu']} (ctx={cfg['context_length']})")
    print(f"Primary model  : {cfg['model']}")
    print(f"Fallback GPU   : {cfg.get('fallback_gpu') or 'disabled'} (ctx={cfg.get('fallback_context')})")
    print(f"Fallback model : {cfg.get('fallback_model') or '(same)'}")
    print(f"Drive cache    : {cfg.get('drive_cache', True)} ({cfg.get('drive_models_path')})")
    print(f"Auto-open Colab: {cfg.get('open_browser', False)}")
    print(f"Session name   : {cfg['session_name']} | Local port: {cfg['local_port']}")
    print("")
    colab_cmd = resolve_colab_cmd(cfg)
    return subprocess.run([*colab_cmd, "sessions"]).returncode


def cmd_stop(stop_all: bool) -> int:
    cfg = load_config()
    colab_cmd = resolve_colab_cmd(cfg)
    if stop_all:
        return subprocess.run([*colab_cmd, "stop", "--all"]).returncode
    ok = stop_colab_session(cfg, cfg["session_name"])
    return 0 if ok else 1


def _parse_bool(val: str) -> bool:
    low = val.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError("Expected true or false")


def cmd_config(args: argparse.Namespace) -> int:
    cfg = load_config()
    changed = False
    updates = {
        "model": args.model,
        "gpu": args.gpu.upper() if args.gpu else None,
        "context_length": args.context,
        "fallback_gpu": "" if args.fallback_gpu == "none" else (args.fallback_gpu.upper() if args.fallback_gpu else None),
        "fallback_model": args.fallback_model,
        "fallback_context": args.fallback_context,
        "retry_attempts": args.retries,
        "drive_cache": args.drive_cache,
        "drive_models_path": args.drive_path,
        "open_browser": args.open_browser,
        "local_port": args.port,
        "session_name": args.session,
    }
    for key, val in updates.items():
        if val is not None:
            cfg[key] = val
            changed = True

    if changed:
        save_config(cfg)
        log(f"Updated config at {CONFIG_PATH}.")

    safe_view = {k: v for k, v in cfg.items() if k not in ("pin_hash", "pin_salt")}
    safe_view["pin_configured"] = bool(cfg.get("pin_hash"))
    print(json.dumps(safe_view, indent=2))
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    cfg = load_config()
    gpu = (args.gpu or cfg["gpu"]).upper()
    model = args.model or cfg["model"]
    context_length = int(args.context or cfg["context_length"])
    use_drive_cache = cfg.get("drive_cache", True) if not args.no_drive_cache else False
    return launch_colab_session(
        cfg,
        model=model,
        gpu=gpu,
        context_length=context_length,
        open_browser=False,
        allow_fallback=not args.no_fallback,
        use_drive_cache=use_drive_cache,
        extra_claude_args=[],
        bench_only=True,
    )


def cmd_test() -> int:
    cfg = load_config()
    ok = True

    def check(label: str, passed: bool, detail: str) -> None:
        nonlocal ok
        status = "OK" if passed else "FAIL"
        print(f"[{status:4}] {label}: {detail}")
        if not passed:
            ok = False

    check("OS", True, sys.platform)
    check("Python", True, f"{sys.executable} ({sys.version.split()[0]})")
    colab_cmd = resolve_colab_cmd(cfg)
    colab_ok = subprocess.run([*colab_cmd, "version"], capture_output=True).returncode == 0
    check("Colab CLI", colab_ok, " ".join(colab_cmd))

    ssh_path = shutil.which("ssh")
    check("OpenSSH", bool(ssh_path), ssh_path or "Not found on PATH")

    try:
        priv, pub = ensure_ssh_key(cfg)
        check("Colab SSH key", priv.exists() and pub.exists(), str(priv))
    except Exception as exc:
        check("Colab SSH key", False, str(exc))

    try:
        rc = resolve_real_claude(cfg)
        check("Real Claude binary", True, " ".join(rc))
    except Exception as exc:
        check("Real Claude binary", False, str(exc))

    check("Remote setup script", REMOTE_SETUP_SCRIPT.exists(), str(REMOTE_SETUP_SCRIPT))
    check(
        "6-digit PIN",
        bool(cfg.get("pin_hash")),
        "Configured" if cfg.get("pin_hash") else "Not set yet -> run `colab-claude set-pin`",
    )

    resolved_claude = shutil.which("claude")
    wrapper_active = bool(resolved_claude and _is_in_wrapper_dir(resolved_claude))
    check(
        "PATH wrapper (`claude`)",
        wrapper_active,
        resolved_claude or "Not found on PATH",
    )
    return 0 if ok else 1


def main() -> int:
    if len(sys.argv) >= 2 and sys.argv[1] == "_dispatch":
        return cmd_dispatch(sys.argv[2:])

    if len(sys.argv) >= 2 and PIN_RE.match(sys.argv[1]):
        return cmd_dispatch(sys.argv[1:])

    if len(sys.argv) >= 2 and sys.argv[1] == "run":
        rest = sys.argv[2:]
        if not rest or not PIN_RE.match(rest[0]):
            pin = getpass.getpass("Enter your 6-digit secret code: ").strip()
            rest = ["--pin", pin, *rest]
        return cmd_dispatch(rest)

    parser = argparse.ArgumentParser(
        prog="colab-claude",
        description="Manage the PIN-protected Google Colab GPU launcher for Claude Code.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("run", help="Launch Claude Code on Colab GPU (accepts 6-digit PIN or prompts; supports --open, --no-fallback)")
    sub.add_parser("set-pin", help="Set or change your secret 6-digit launch code")
    sub.add_parser("login", help="Sign in to Google Colab once (opens browser OAuth)")
    sub.add_parser("credits", help="Check your Google Colab compute units balance")
    sub.add_parser("status", help="Show current configuration and active Colab sessions")

    p_url = sub.add_parser("url", help="Print or open the live Colab browser URL for the active session")
    p_url.add_argument("--open", action="store_true", help="Open the live Colab session in your browser")

    p_logs = sub.add_parser("logs", help="Show live GPU VRAM, loaded Ollama models, and Ollama server logs")
    p_logs.add_argument("-n", "--lines", type=int, default=40, help="Number of Ollama log lines (default: 40)")

    p_hist = sub.add_parser("history", help="Show recent Colab sessions and compute units spent")
    p_hist.add_argument("-n", "--limit", type=int, default=10, help="Number of recent runs to show")

    p_stop = sub.add_parser("stop", help="Manually stop the Colab GPU session")
    p_stop.add_argument("--all", action="store_true", help="Stop all active Colab sessions")

    p_cfg = sub.add_parser("config", help="View or update GPU, fallback, model, context, or browser behavior")
    p_cfg.add_argument("--model", help="Primary Ollama model name")
    p_cfg.add_argument("--gpu", help="Primary Colab GPU type (e.g. L4, T4, A100)")
    p_cfg.add_argument("--context", type=int, help="Primary Ollama context length (default: 32768)")
    p_cfg.add_argument("--fallback-gpu", help="Fallback GPU on HTTP 503 (e.g. T4, or 'none' to disable)")
    p_cfg.add_argument("--fallback-model", help="Fallback model when falling back to smaller GPU")
    p_cfg.add_argument("--fallback-context", type=int, help="Fallback context length (default: 16384)")
    p_cfg.add_argument("--retries", type=int, help="Retry count on HTTP 503 before fallback (default: 2)")
    p_cfg.add_argument("--drive-cache", type=_parse_bool, help="Persist Ollama models in Google Drive (true/false)")
    p_cfg.add_argument("--drive-path", help="Google Drive folder for cached models (default: /content/drive/MyDrive/colab-claude-models)")
    p_cfg.add_argument("--open-browser", type=_parse_bool, help="Auto-open live Colab URL in browser (true/false)")
    p_cfg.add_argument("--port", type=int, help="Preferred local tunnel port (default: 11435)")
    p_cfg.add_argument("--session", help="Colab session name (default: claude-gpu)")

    p_bench = sub.add_parser("bench", help="Run a live end-to-end Colab GPU + Ollama + /v1/messages speed test, then auto-stop")
    p_bench.add_argument("--gpu", help="Override GPU for benchmark (e.g. L4, T4)")
    p_bench.add_argument("--model", help="Override model for benchmark")
    p_bench.add_argument("--context", type=int, help="Override context length for benchmark")
    p_bench.add_argument("--no-fallback", action="store_true", help="Disable GPU fallback")
    p_bench.add_argument("--no-drive-cache", action="store_true", help="Skip Google Drive mount")

    sub.add_parser("test", help="Verify all local prerequisites without starting a GPU")

    args = parser.parse_args()
    if args.command == "set-pin":
        return cmd_set_pin()
    if args.command == "login":
        return cmd_login()
    if args.command == "credits":
        return cmd_credits()
    if args.command == "url":
        return cmd_url(args.open)
    if args.command == "logs":
        return cmd_logs(args.lines)
    if args.command == "history":
        return cmd_history(args.limit)
    if args.command == "status":
        return cmd_status()
    if args.command == "stop":
        return cmd_stop(args.all)
    if args.command == "config":
        return cmd_config(args)
    if args.command == "bench":
        return cmd_bench(args)
    if args.command == "test":
        return cmd_test()
    return 0


if __name__ == "__main__":
    sys.exit(main())
