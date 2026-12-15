"""PIN-protected Google Colab GPU launcher for local Claude Code (Windows + Linux/Ubuntu).

Usage from cmd / PowerShell / bash / zsh:
  claude <6-digit-pin> [extra claude args...]
  claude --colab <6-digit-pin> [--colab-model MODEL] [--colab-gpu L4] [extra claude args...]
  claude [normal args without PIN]  -> runs normal Claude Code directly

Management commands:
  colab-claude set-pin
  colab-claude login
  colab-claude credits
  colab-claude status
  colab-claude stop [--all]
  colab-claude config [--model NAME] [--gpu TYPE] [--context N] [--port N] [--session NAME]
  colab-claude test
"""

from __future__ import annotations

import argparse
import atexit
import ctypes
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
import urllib.error
import urllib.request

IS_WIN = sys.platform == "win32"

APP_DIR = Path(__file__).resolve().parent
REMOTE_SETUP_SCRIPT = APP_DIR / "remote_setup.py"
CONFIG_DIR = Path.home() / ".colab-claude"
CONFIG_PATH = CONFIG_DIR / "config.json"
WRAPPER_DIR = CONFIG_DIR / "bin"


def _default_config() -> dict:
    cfg = {
        "gpu": "L4",
        "model": "hf.co/mradermacher/gemma-4-26B-A4B-it-SOMPOA-heresy-i1-GGUF:Q4_K_M",
        "context_length": 32768,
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


PIN_RE = re.compile(r"^\d{6}$")
PBKDF2_ITERS = 200_000


def log(msg: str) -> None:
    print(f"[colab-claude] {msg}", flush=True)


def err(msg: str) -> None:
    print(f"[colab-claude] {msg}", file=sys.stderr, flush=True)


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
    """Finds an executable on PATH while skipping our own ~/.local/bin wrapper."""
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
        "Install Claude Code (`npm install -g @anthropic-ai/claude-code`) "
        "or set its path in ~/.colab-claude/config.json."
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


def ollama_is_reachable(port: int, timeout: float = 1.5) -> bool:
    url = f"http://127.0.0.1:{port}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except Exception:
        return False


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
        err(f"Warning: `colab stop -s {session_name}` reported an error. Check `colab-claude status`.")
    return False


def install_windows_close_handler(callback) -> object | None:
    """Best-effort handler so closing the cmd window still stops the Colab GPU."""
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
    if IS_WIN:
        argv = [
            sys.executable.replace("\\", "/"),
            "-m",
            "colab_cli.cli",
            "ssh",
            "--proxy-mode",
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
        "-s",
        session_name,
        "-i",
        str(pub_key),
    ]
    return shlex.join(argv)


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
    extra_claude_args: list[str],
) -> int:
    session_name = cfg["session_name"]
    colab_cmd = resolve_colab_cmd(cfg)
    real_claude = resolve_real_claude(cfg)
    priv_key, pub_key = ensure_ssh_key(cfg)
    local_port = pick_local_port(int(cfg.get("local_port", 11435)))

    state = {
        "session_started": False,
        "tunnel_proc": None,
        "cleaned_up": False,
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
            log(f"Shutting down Colab {gpu} runtime '{session_name}'...")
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
        check = subprocess.run(
            [*colab_cmd, "status", "-s", session_name],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0:
            log(f"Reusing existing active Colab session '{session_name}'...")
            state["session_started"] = True
        else:
            log(f"Starting Colab {gpu} GPU runtime '{session_name}'...")
            state["session_started"] = True
            res = subprocess.run([*colab_cmd, "new", "-s", session_name, "--gpu", gpu])
            if res.returncode != 0:
                err(
                    "Failed to start Colab GPU runtime. "
                    "If you haven't signed in yet, run: colab-claude login"
                )
                return res.returncode

        log(f"Bootstrapping Ollama + '{model}' on Colab {gpu}...")
        setup_res = subprocess.run(
            [
                *colab_cmd,
                "exec",
                "-s",
                session_name,
                "--timeout",
                "0",
                "--env",
                f"COLAB_CLAUDE_MODEL={model}",
                "--env",
                f"COLAB_CLAUDE_CONTEXT={context_length}",
                "-f",
                str(REMOTE_SETUP_SCRIPT),
            ]
        )
        if setup_res.returncode != 0:
            err("Remote Ollama/model setup failed.")
            return setup_res.returncode

        log(f"Opening secure SSH tunnel to http://127.0.0.1:{local_port} ...")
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

        deadline = time.time() + 45.0
        while time.time() < deadline:
            if tunnel_proc.poll() is not None:
                stderr_out = (tunnel_proc.stderr.read() if tunnel_proc.stderr else "").strip()
                err(f"SSH tunnel exited early (code {tunnel_proc.returncode}): {stderr_out}")
                return 1
            if ollama_is_reachable(local_port):
                break
            time.sleep(0.5)
        else:
            err("Timed out waiting for SSH tunnel to reach Colab Ollama.")
            return 1

        log(f"Tunnel ready! Launching Claude Code with model '{model}' ({gpu} will auto-stop when you exit).")

        claude_env = os.environ.copy()
        claude_env["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{local_port}"
        claude_env["ANTHROPIC_AUTH_TOKEN"] = "ollama"
        claude_env["ANTHROPIC_API_KEY"] = ""
        claude_env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"

        claude_args = list(real_claude)
        has_model_flag = any(
            a == "--model" or a.startswith("--model=") for a in extra_claude_args
        )
        if not has_model_flag:
            claude_args.extend(["--model", model])
        claude_args.extend(extra_claude_args)

        prev_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            proc = subprocess.run(claude_args, env=claude_env)
            exit_code = proc.returncode
        finally:
            signal.signal(signal.SIGINT, prev_sigint)

        return exit_code
    except KeyboardInterrupt:
        err("Interrupted by user — cleaning up Colab GPU...")
        return 130
    finally:
        cleanup()
        try:
            subprocess.run([*colab_cmd, "usage"], timeout=10)
        except Exception:
            pass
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
            overrides["gpu"] = argv[i + 1]
            i += 2
        elif arg.startswith("--colab-gpu="):
            overrides["gpu"] = arg.split("=", 1)[1]
            i += 1
        elif arg == "--colab-context" and i + 1 < len(argv):
            overrides["context_length"] = int(argv[i + 1])
            i += 2
        elif arg.startswith("--colab-context="):
            overrides["context_length"] = int(arg.split("=", 1)[1])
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
        err("No 6-digit secret code is configured yet.")
        err("Run: colab-claude set-pin")
        return 1

    if not pin or not PIN_RE.match(pin) or not verify_pin(pin, cfg):
        err("Invalid 6-digit secret code. Colab GPU was NOT started.")
        return 1

    model = overrides.get("model", cfg["model"])
    gpu = overrides.get("gpu", cfg["gpu"])
    context_length = int(overrides.get("context_length", cfg["context_length"]))

    return launch_colab_session(
        cfg,
        model=model,
        gpu=gpu,
        context_length=context_length,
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
    log(f"You can now start Claude Code on Colab {cfg['gpu']} with: claude <your-6-digit-code>")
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


def cmd_status() -> int:
    cfg = load_config()
    print(f"Config file   : {CONFIG_PATH}")
    print(f"PIN configured: {'YES' if cfg.get('pin_hash') else 'NO (run: colab-claude set-pin)'}")
    print(f"GPU           : {cfg['gpu']}")
    print(f"Model         : {cfg['model']}")
    print(f"Context length: {cfg['context_length']}")
    print(f"Session name  : {cfg['session_name']}")
    print(f"Local port    : {cfg['local_port']}")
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


def cmd_config(args: argparse.Namespace) -> int:
    cfg = load_config()
    changed = False
    if args.model:
        cfg["model"] = args.model
        changed = True
    if args.gpu:
        cfg["gpu"] = args.gpu.upper()
        changed = True
    if args.context:
        cfg["context_length"] = args.context
        changed = True
    if args.port:
        cfg["local_port"] = args.port
        changed = True
    if args.session:
        cfg["session_name"] = args.session
        changed = True

    if changed:
        save_config(cfg)
        log(f"Updated config at {CONFIG_PATH}.")

    safe_view = {k: v for k, v in cfg.items() if k not in ("pin_hash", "pin_salt")}
    safe_view["pin_configured"] = bool(cfg.get("pin_hash"))
    print(json.dumps(safe_view, indent=2))
    return 0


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

    # Allow shorthand `colab-claude <6-digit-pin> [...]` directly
    if len(sys.argv) >= 2 and PIN_RE.match(sys.argv[1]):
        return cmd_dispatch(sys.argv[1:])

    # Allow `colab-claude run [6-digit-pin] [...]`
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

    sub.add_parser("run", help="Launch Claude Code on Colab GPU (accepts 6-digit PIN or prompts)")
    sub.add_parser("set-pin", help="Set or change your secret 6-digit launch code")
    sub.add_parser("login", help="Sign in to Google Colab once (opens browser OAuth)")
    sub.add_parser("credits", help="Check your Google Colab compute units balance")
    sub.add_parser("status", help="Show current configuration and active Colab sessions")

    p_stop = sub.add_parser("stop", help="Manually stop the Colab GPU session")
    p_stop.add_argument("--all", action="store_true", help="Stop all active Colab sessions")

    p_cfg = sub.add_parser("config", help="View or update GPU, model, context length, or port")
    p_cfg.add_argument("--model", help="Ollama model name (e.g. qwen3:8b, qwen3:14b, hf.co/...)")
    p_cfg.add_argument("--gpu", help="Colab GPU type (e.g. T4, L4, A100)")
    p_cfg.add_argument("--context", type=int, help="Ollama context length (default: 32768)")
    p_cfg.add_argument("--port", type=int, help="Preferred local tunnel port (default: 11435)")
    p_cfg.add_argument("--session", help="Colab session name (default: claude-gpu)")

    sub.add_parser("test", help="Verify all local prerequisites without starting a GPU")

    args = parser.parse_args()
    if args.command == "set-pin":
        return cmd_set_pin()
    if args.command == "login":
        return cmd_login()
    if args.command == "credits":
        return cmd_credits()
    if args.command == "status":
        return cmd_status()
    if args.command == "stop":
        return cmd_stop(args.all)
    if args.command == "config":
        return cmd_config(args)
    if args.command == "test":
        return cmd_test()
    return 0


if __name__ == "__main__":
    sys.exit(main())
