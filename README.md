# colab-claude

PIN-protected **Google Colab GPU** auto-launcher for **Claude Code** (`claude`) on **Windows** and **Ubuntu / Linux**.

Type `claude <your-6-digit-pin>` in your terminal to automatically:
1. Verify your secret 6-digit PIN (stored locally as a salted PBKDF2-HMAC-SHA256 hash — never committed to Git).
2. Provision a Google Colab GPU (**L4 24 GB** by default) via the official `google-colab-cli`.
3. Install/start **Ollama** (`32768` context, Flash Attention, `q8_0` KV cache) and pull your coding model (`hf.co/mradermacher/gemma-4-26B-A4B-it-SOMPOA-heresy-i1-GGUF:Q4_K_M` by default) directly on the Colab VM.
4. Open a secure SSH port-forward tunnel (`127.0.0.1:11435` -> Colab `127.0.0.1:11434`).
5. Launch your local `claude` CLI connected to the Colab model.
6. **Automatically shut down the Colab GPU** as soon as you exit `claude` (including on `Ctrl+C` or closing the terminal), saving your Colab compute units.

Running `claude` **without** a 6-digit PIN passes straight through to your normal Claude Code installation untouched.

---

## Quick Setup on Ubuntu (Second Laptop)

### 1. Install prerequisites
```bash
sudo apt update && sudo apt install -y git python3 python3-venv openssh-client nodejs npm
npm install -g @anthropic-ai/claude-code
```

### 2. Clone this repo & run the installer
```bash
git clone https://github.com/vishnu9637/Colab-Claude.git ~/colab-claude
cd ~/colab-claude
chmod +x install.sh
./install.sh
source ~/.bashrc
```

### 3. One-time PIN & Google Colab login
```bash
colab-claude set-pin
colab-claude login
```

### 4. Start coding on Colab L4
```bash
claude <your-6-digit-pin>
```

> **Note on Linux keyring (headless/server Ubuntu):** On Ubuntu Desktop, `google-colab-cli` stores your Google OAuth token in GNOME Keyring / Secret Service automatically. If you run on a headless server without a keyring unlocked, `colab-claude` will prompt or let you use `--auth=adc`.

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
claude <your-6-digit-pin>
```

---

## Daily Commands

| Command | Description |
| :--- | :--- |
| `claude <6-digit-pin>` | Boot Colab GPU, pull model on Colab, tunnel, run Claude Code, auto-stop GPU on exit |
| `claude <6-digit-pin> --colab-model qwen3:14b` | Override model for a single session |
| `claude <6-digit-pin> --colab-gpu T4` | Override GPU type for a single session |
| `claude` | Normal Claude Code (no Colab GPU started) |
| `colab-claude credits` | Check remaining Google Colab compute units |
| `colab-claude config --gpu L4 --context 32768 --model <name>` | Change default GPU / context / model |
| `colab-claude status` | Show current config and active Colab sessions |
| `colab-claude stop` / `colab-claude stop --all` | Manually stop any active Colab runtime |
| `colab-claude test` | Check all local prerequisites without starting a GPU |
