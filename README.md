# colab-claude

PIN-protected **Google Colab GPU** auto-launcher for **Claude Code** (`claude`) on **Windows** and **Ubuntu / Linux** — with full live visibility, automatic HTTP 503 retry + GPU fallback, and guaranteed auto-shutdown to save compute units.

Type `claude <6-digit-pin>`, `colab-claude <6-digit-pin>`, or `colab-claude run` to automatically:
1. Verify your secret 6-digit PIN (salted PBKDF2-HMAC-SHA256 hash stored locally — never committed to Git).
2. Provision a Google Colab GPU (**L4 24 GB** by default) with **automatic HTTP 503 retry + fallback to T4 16 GB** (with a T4-sized quant & 16K context) if L4 is temporarily at capacity.
3. Print (and optionally auto-open via `--open`) the **live Colab browser URL** and mount **Google Drive** (`/content/drive/MyDrive/colab-claude-models`) so models download **once** and stay cached across future sessions (on both Windows and Ubuntu).
4. Stream live VM telemetry (`nvidia-smi` GPU/VRAM/disk), install `zstd`/`pciutils` + Ollama (`OLLAMA_NUM_PARALLEL=1` for 100% GPU placement), display a **real-time download progress bar** (`GB / GB | MB/s | ETA`), pre-warm the model into VRAM, and verify `/v1/messages` over SSH before launching Claude Code.
5. Open a secure SSH port-forward tunnel (`--force` to prevent HTTP 429) and launch local `claude` with all aliases (`Haiku`/`Sonnet`/`Opus`/`Subagent`) routed locally and telemetry disabled.
6. **Auto-stop the Colab GPU** the instant you exit `claude` (or press `Ctrl+C` / close the terminal), show exact compute units spent, and append a clean summary to `~/.colab-claude/runs.jsonl`.

Running `claude` **without** a 6-digit PIN passes straight through to your normal Claude Code installation untouched.

---

## Quick Setup on Ubuntu (Second Laptop)

```bash
sudo apt update && sudo apt install -y git python3 python3-venv openssh-client nodejs npm
npm install -g @anthropic-ai/claude-code

git clone https://github.com/vishnu9637/Colab-Claude.git ~/colab-claude
cd ~/colab-claude
chmod +x install.sh
./install.sh
source ~/.bashrc

colab-claude set-pin
colab-claude login
colab-claude run --open
```

---

## Quick Setup on Windows

```powershell
git clone https://github.com/vishnu9637/Colab-Claude.git "$env:USERPROFILE\colab-claude"
cd "$env:USERPROFILE\colab-claude"
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

Then open a **new** `cmd` or PowerShell window:
```bat
colab-claude set-pin
colab-claude login
colab-claude run --open
```

---

## Daily Commands

| Command | Description |
| :--- | :--- |
| `colab-claude run` | Prompt securely for PIN, boot GPU (L4 -> T4 fallback), stream download progress, launch Claude Code |
| `colab-claude run --open` | Same as above + auto-open the live Colab VM tab in your browser |
| `claude <6-digit-pin>` / `colab-claude <6-digit-pin>` | One-liner launch with PIN argument |
| `claude <pin> --colab-gpu T4` | Force a specific GPU for this session |
| `claude <pin> --no-fallback` | Require primary GPU only (do not fall back on HTTP 503) |
| `claude <pin> --no-drive-cache` | Skip Google Drive mount and use temporary Colab VM disk for this run |
| `colab-claude config --drive-cache true\|false` | Enable/disable persistent Google Drive model cache (default: `true`) |
| `claude` | Normal Claude Code (no Colab GPU started) |
| `colab-claude url --open` | Open the active Colab session in your browser anytime |
| `colab-claude logs` | Inspect live `nvidia-smi` GPU/VRAM, `ollama ps`, and `/tmp/ollama.log` from another terminal |
| `colab-claude history` | Show recent sessions, GPUs used, durations, and exact compute units spent |
| `colab-claude credits` | Check current Google Colab compute-unit balance |
| `colab-claude config --open-browser true` | Always auto-open Colab in browser on launch |
| `colab-claude config --fallback-gpu T4` | Configure automatic fallback GPU (or `none` to disable) |
| `colab-claude stop` / `colab-claude stop --all` | Manually stop active Colab runtime(s) |
| `colab-claude test` | Verify all local prerequisites without starting a GPU |
