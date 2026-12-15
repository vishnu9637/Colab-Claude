#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="$HOME/.colab-claude/venv"
BIN_DIR="$HOME/.colab-claude/bin"

echo "[colab-claude] Installing from: $REPO_DIR"

# 1. Check prerequisites
for cmd in python3 ssh ssh-keygen; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[colab-claude] ERROR: '$cmd' is required. Install it with:"
        echo "  sudo apt update && sudo apt install -y python3 python3-venv openssh-client"
        exit 1
    fi
done

# Ensure python3-venv works
if ! python3 -m venv --help >/dev/null 2>&1; then
    echo "[colab-claude] ERROR: python3-venv is missing. Install it with:"
    echo "  sudo apt update && sudo apt install -y python3-venv"
    exit 1
fi

# 2. Create isolated venv (avoids Ubuntu PEP 668 externally-managed-environment errors)
echo "[colab-claude] Creating virtual environment at $VENV_DIR..."
mkdir -p "$HOME/.colab-claude"
python3 -m venv "$VENV_DIR"
"$VENV_DIR/bin/pip" install --upgrade pip
"$VENV_DIR/bin/pip" install google-colab-cli

# 3. Install executable shims into ~/.local/bin
mkdir -p "$BIN_DIR"

cat > "$BIN_DIR/claude" <<EOF
#!/usr/bin/env bash
exec "$VENV_DIR/bin/python" "$REPO_DIR/colab_claude.py" _dispatch "\$@"
EOF

cat > "$BIN_DIR/colab-claude" <<EOF
#!/usr/bin/env bash
exec "$VENV_DIR/bin/python" "$REPO_DIR/colab_claude.py" "\$@"
EOF

cat > "$BIN_DIR/colab" <<EOF
#!/usr/bin/env bash
exec "$VENV_DIR/bin/colab" "\$@"
EOF

chmod +x "$BIN_DIR/claude" "$BIN_DIR/colab-claude" "$BIN_DIR/colab"

# 4. Ensure ~/.colab-claude/bin is FIRST on PATH in ~/.bashrc (and ~/.zshrc if present)
PATH_LINE='export PATH="$HOME/.colab-claude/bin:$PATH"'
for rc in "$HOME/.bashrc" "$HOME/.zshrc"; do
    if [ -f "$rc" ]; then
        if ! grep -Fq '.colab-claude/bin' "$rc"; then
            printf '\n# Added by colab-claude\n%s\n' "$PATH_LINE" >> "$rc"
            echo "[colab-claude] Added ~/.colab-claude/bin to $rc"
        fi
    fi
done

# 5. Remind if Claude Code isn't installed yet
if ! PATH="${PATH//$BIN_DIR:/}" command -v claude >/dev/null 2>&1; then
    echo ""
    echo "[colab-claude] NOTE: Claude Code CLI ('claude') was not found yet."
    echo "  Install it with: npm install -g @anthropic-ai/claude-code"
fi

echo ""
echo "[colab-claude] Running self-test..."
export PATH="$BIN_DIR:$PATH"
"$BIN_DIR/colab-claude" test || true

echo ""
echo "=========================================="
echo " Setup complete! Next steps on Ubuntu:"
echo "   1) source ~/.bashrc"
echo "   2) colab-claude set-pin"
echo "   3) colab-claude login"
echo "   4) claude <your-6-digit-pin>"
echo "=========================================="
