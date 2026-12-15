"""Unit and regression tests for colab_claude.py and remote_setup.py."""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import unittest
from unittest import mock

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))

import colab_claude as cc
import remote_setup as rs


class TestRemoteSetup(unittest.TestCase):
    def test_install_ollama_installs_missing_zstd_and_pciutils_first(self):
        """Regression test: Colab lacks zstd/pciutils, causing ollama install.sh to fail (exit 1)."""
        commands_run: list[str] = []

        def fake_which(name: str) -> str | None:
            if name == "ollama":
                # Not installed before install.sh, present after install.sh runs
                return "/usr/local/bin/ollama" if any("ollama.com/install.sh" in c for c in commands_run) else None
            if name in ("zstd", "lspci"):
                return None
            return f"/usr/bin/{name}"

        def fake_run(cmd, **_kwargs):
            commands_run.append(cmd if isinstance(cmd, str) else " ".join(cmd))

        with mock.patch.object(rs.shutil, "which", side_effect=fake_which), \
             mock.patch.object(rs, "run_streaming", side_effect=fake_run):
            rs.ensure_ollama_installed()

        self.assertGreaterEqual(len(commands_run), 2, f"Expected apt install before ollama install, got: {commands_run}")
        self.assertIn("apt-get", commands_run[0])
        self.assertIn("zstd", commands_run[0])
        self.assertIn("pciutils", commands_run[0])
        self.assertIn("ollama.com/install.sh", commands_run[-1])

    def test_install_ollama_skips_apt_when_prereqs_present(self):
        commands_run: list[str] = []

        def fake_which(name: str) -> str | None:
            if name == "ollama":
                return "/usr/local/bin/ollama" if commands_run else None
            return f"/usr/bin/{name}"

        def fake_run(cmd, **_kwargs):
            commands_run.append(cmd if isinstance(cmd, str) else " ".join(cmd))

        with mock.patch.object(rs.shutil, "which", side_effect=fake_which), \
             mock.patch.object(rs, "run_streaming", side_effect=fake_run):
            rs.ensure_ollama_installed()

        self.assertEqual(len(commands_run), 1)
        self.assertIn("ollama.com/install.sh", commands_run[0])

    def test_run_streaming_writes_subprocess_output_to_sys_stdout(self):
        """Regression test: Jupyter captures sys.stdout, not raw OS fd 1."""
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rs.run_streaming([sys.executable, "-c", "print('hello-from-child')"])
        self.assertIn("hello-from-child", buf.getvalue())

    def test_run_streaming_includes_output_tail_on_failure(self):
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            with self.assertRaises(RuntimeError) as ctx:
                rs.run_streaming([sys.executable, "-c", "import sys; print('boom-detail', file=sys.stderr); sys.exit(1)"])
        self.assertIn("boom-detail", str(ctx.exception))

    def test_remote_setup_does_not_call_sys_exit_inside_except(self):
        """Regression test: calling sys.exit(1) inside except triggers IPython ultratb crash."""
        src = (REPO_DIR / "remote_setup.py").read_text(encoding="utf-8")
        self.assertNotIn("sys.exit(1)", src)

    def test_ensure_model_pulled_streams_when_missing(self):
        pulled: list = []
        with mock.patch.object(rs, "fetch_tags", return_value={"models": []}), \
             mock.patch.object(rs, "run_streaming", side_effect=lambda cmd, **kw: pulled.append(cmd)):
            rs.ensure_model_pulled()
        self.assertEqual(len(pulled), 1)
        self.assertEqual(pulled[0][:2], ["ollama", "pull"])

    def test_ensure_model_pulled_skips_when_already_present(self):
        pulled: list = []
        with mock.patch.object(rs, "MODEL", "qwen3:8b"), \
             mock.patch.object(rs, "fetch_tags", return_value={"models": [{"name": "qwen3:8b"}]}), \
             mock.patch.object(rs, "run_streaming", side_effect=lambda cmd, **kw: pulled.append(cmd)):
            rs.ensure_model_pulled()
        self.assertEqual(pulled, [])


class TestColabClaude(unittest.TestCase):
    def test_pin_hash_and_verify(self):
        salt = "00112233445566778899aabbccddeeff"
        digest = cc.hash_pin("482910", salt)
        cfg = {"pin_salt": salt, "pin_hash": digest}
        self.assertTrue(cc.verify_pin("482910", cfg))
        self.assertFalse(cc.verify_pin("482911", cfg))
        self.assertFalse(cc.verify_pin("", cfg))
        self.assertFalse(cc.verify_pin("482910", {}))

    def test_parse_dispatch_args_variants(self):
        self.assertEqual(cc.parse_dispatch_args([]), (False, None, {}, []))
        self.assertEqual(cc.parse_dispatch_args(["--version"]), (False, None, {}, ["--version"]))
        self.assertEqual(cc.parse_dispatch_args(["fix", "bug"]), (False, None, {}, ["fix", "bug"]))
        self.assertEqual(cc.parse_dispatch_args(["482910"]), (True, "482910", {}, []))
        self.assertEqual(
            cc.parse_dispatch_args(["482910", "--continue", "hello"]),
            (True, "482910", {}, ["--continue", "hello"]),
        )
        self.assertEqual(
            cc.parse_dispatch_args(["482910", "--colab-model", "qwen3:14b", "-p", "hi"]),
            (True, "482910", {"model": "qwen3:14b"}, ["-p", "hi"]),
        )
        self.assertEqual(
            cc.parse_dispatch_args(["--pin", "bad"]),
            (True, "bad", {}, []),
        )

    def test_dispatch_invalid_pin_never_runs_real_claude(self):
        fake_cfg = {
            "pin_salt": "00112233445566778899aabbccddeeff",
            "pin_hash": cc.hash_pin("482910", "00112233445566778899aabbccddeeff"),
            "gpu": "L4",
            "model": "qwen3:8b",
            "context_length": 32768,
            "session_name": "claude-gpu",
        }
        with mock.patch.object(cc, "load_config", return_value=fake_cfg), \
             mock.patch.object(cc, "resolve_real_claude") as mock_claude, \
             mock.patch.object(cc, "launch_colab_session") as mock_launch, \
             mock.patch.object(sys, "stderr", io.StringIO()):
            code = cc.cmd_dispatch(["--pin", "123"])
        self.assertEqual(code, 1)
        mock_claude.assert_not_called()
        mock_launch.assert_not_called()

    def test_run_subcommand_prompts_and_rejects_bad_pin(self):
        fake_cfg = {
            "pin_salt": "00112233445566778899aabbccddeeff",
            "pin_hash": cc.hash_pin("482910", "00112233445566778899aabbccddeeff"),
            "gpu": "L4",
            "model": "qwen3:8b",
            "context_length": 32768,
            "session_name": "claude-gpu",
        }
        with mock.patch.object(sys, "argv", ["colab-claude", "run"]), \
             mock.patch.object(cc.getpass, "getpass", return_value="999"), \
             mock.patch.object(cc, "load_config", return_value=fake_cfg), \
             mock.patch.object(cc, "launch_colab_session") as mock_launch, \
             mock.patch.object(sys, "stderr", io.StringIO()):
            code = cc.main()
        self.assertEqual(code, 1)
        mock_launch.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
