"""Unit and regression tests for colab_claude.py and remote_setup.py."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

REPO_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_DIR))

import colab_claude as cc
import remote_setup as rs


class _FakeHTTPResponse:
    def __init__(self, lines: list[dict]):
        self._lines = [(json.dumps(item) + "\n").encode("utf-8") for item in lines]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def __iter__(self):
        return iter(self._lines)


class TestRemoteSetup(unittest.TestCase):
    def test_install_ollama_installs_missing_zstd_and_pciutils_first(self):
        commands_run: list[str] = []

        def fake_which(name: str) -> str | None:
            if name == "ollama":
                return "/usr/local/bin/ollama" if any("ollama.com/install.sh" in c for c in commands_run) else None
            if name in ("zstd", "lspci"):
                return None
            return f"/usr/bin/{name}"

        def fake_run(cmd, **_kwargs):
            commands_run.append(cmd if isinstance(cmd, str) else " ".join(cmd))

        with mock.patch.object(rs.shutil, "which", side_effect=fake_which), \
             mock.patch.object(rs, "run_streaming", side_effect=fake_run), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            rs.ensure_ollama_installed()

        self.assertGreaterEqual(len(commands_run), 2)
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
             mock.patch.object(rs, "run_streaming", side_effect=fake_run), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            rs.ensure_ollama_installed()

        self.assertEqual(len(commands_run), 1)
        self.assertIn("ollama.com/install.sh", commands_run[0])

    def test_run_streaming_writes_subprocess_output_to_sys_stdout(self):
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            rs.run_streaming([sys.executable, "-c", "print('hello-from-child')"])
        self.assertIn("hello-from-child", buf.getvalue())

    def test_run_streaming_includes_output_tail_on_failure(self):
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            with self.assertRaises(RuntimeError) as ctx:
                rs.run_streaming(
                    [sys.executable, "-c", "import sys; print('boom-detail', file=sys.stderr); sys.exit(1)"]
                )
        self.assertIn("boom-detail", str(ctx.exception))

    def test_remote_setup_does_not_call_sys_exit_inside_except(self):
        src = (REPO_DIR / "remote_setup.py").read_text(encoding="utf-8")
        self.assertNotIn("sys.exit(1)", src)

    def test_pull_model_via_api_streams_progress_bar_and_metrics(self):
        events = [
            {"status": "pulling manifest"},
            {"status": "pulling sha256:abc", "digest": "sha256:abc", "total": 1000 * 1024 * 1024, "completed": 500 * 1024 * 1024},
            {"status": "pulling sha256:abc", "digest": "sha256:abc", "total": 1000 * 1024 * 1024, "completed": 1000 * 1024 * 1024},
            {"status": "success"},
        ]
        buf = io.StringIO()
        with mock.patch.object(rs.urllib.request, "urlopen", return_value=_FakeHTTPResponse(events)), \
             mock.patch.object(sys, "stdout", buf):
            rs.pull_model_via_api("demo-model")
        out = buf.getvalue()
        self.assertIn("pulling manifest", out)
        self.assertIn("100%", out)
        self.assertIn("MB/s", out)
        self.assertIn("ETA", out)
        self.assertIn("success", out)

    def test_pull_model_via_api_raises_on_error_event(self):
        events = [{"error": "manifest unknown"}]
        with mock.patch.object(rs.urllib.request, "urlopen", return_value=_FakeHTTPResponse(events)), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            with self.assertRaises(RuntimeError) as ctx:
                rs.pull_model_via_api("bad-model")
        self.assertIn("manifest unknown", str(ctx.exception))

    def test_pull_model_via_api_deduplicates_100_percent_spam(self):
        """Regression test: Ollama emits many identical completed==total frames at 100%."""
        full = 1000 * 1024 * 1024
        events = [
            {"status": "pulling sha256:abc", "digest": "sha256:abc", "total": full, "completed": full}
            for _ in range(25)
        ]
        buf = io.StringIO()
        with mock.patch.object(rs.urllib.request, "urlopen", return_value=_FakeHTTPResponse(events)), \
             mock.patch.object(sys, "stdout", buf):
            rs.pull_model_via_api("demo-model")
        self.assertEqual(buf.getvalue().count("100%"), 1)

    def test_build_ollama_env_forces_single_parallel_slot_for_gpu_fit(self):
        """Regression test: default OLLAMA_NUM_PARALLEL=4 multiplies KV cache 4x and spills to CPU."""
        env = rs.build_ollama_env("/content/drive/MyDrive/colab-claude-models", "32768")
        self.assertEqual(env["OLLAMA_NUM_PARALLEL"], "1")
        self.assertEqual(env["OLLAMA_MAX_LOADED_MODELS"], "1")
        self.assertEqual(env["OLLAMA_FLASH_ATTENTION"], "1")
        self.assertEqual(env["OLLAMA_KV_CACHE_TYPE"], "q8_0")
        self.assertEqual(env["OLLAMA_CONTEXT_LENGTH"], "32768")
        self.assertEqual(env["OLLAMA_MODELS"], "/content/drive/MyDrive/colab-claude-models")

    def test_prewarm_and_verify_gpu_warns_on_cpu_offload(self):
        chat_resp = {
            "eval_count": 10,
            "eval_duration": 200_000_000,
            "prompt_eval_count": 20,
            "prompt_eval_duration": 100_000_000,
        }

        class _JsonResp:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps(chat_resp).encode("utf-8")

        fake_ps = mock.Mock(
            returncode=0,
            stdout="NAME\tID\tSIZE\tPROCESSOR\nmodel\t123\t18 GB\t65% GPU / 35% CPU\n",
        )
        buf = io.StringIO()
        with mock.patch.object(rs.urllib.request, "urlopen", return_value=_JsonResp()), \
             mock.patch.object(rs.shutil, "which", return_value="/usr/local/bin/ollama"), \
             mock.patch.object(rs.subprocess, "run", return_value=fake_ps), \
             mock.patch.object(sys, "stdout", buf):
            rs.prewarm_and_verify_gpu("demo-model")
        out = buf.getvalue()
        self.assertIn("generate=50.0 tok/s", out)
        self.assertIn("WARNING: Part of the model spilled onto CPU RAM", out)

    def test_ensure_model_pulled_skips_when_already_present(self):
        with mock.patch.object(rs, "MODEL", "qwen3:8b"), \
             mock.patch.object(rs, "fetch_tags", return_value={"models": [{"name": "qwen3:8b"}]}), \
             mock.patch.object(rs, "pull_model_via_api") as mock_pull, \
             mock.patch.object(sys, "stdout", io.StringIO()):
            rs.ensure_model_pulled()
        mock_pull.assert_not_called()

    def test_is_model_installed_matches_mixed_case_hf_tags(self):
        """Regression test: Ollama lowercases HF repo names in /api/tags."""
        tags = {
            "models": [
                {"name": "hf.co/mradermacher/gemma-4-26b-a4b-it-sompoa-heresy-i1-gguf:Q4_K_M"}
            ]
        }
        self.assertTrue(
            rs.is_model_installed(
                "hf.co/mradermacher/gemma-4-26B-A4B-it-SOMPOA-heresy-i1-GGUF:Q4_K_M",
                tags,
            )
        )
        self.assertFalse(
            rs.is_model_installed(
                "hf.co/mradermacher/gemma-4-26B-A4B-it-SOMPOA-heresy-i1-GGUF:Q3_K_M",
                tags,
            )
        )

    def test_resolve_models_dir_uses_drive_when_mounted_else_falls_back(self):
        with mock.patch.object(rs, "MODELS_DIR", "/content/drive/MyDrive/colab-claude-models"), \
             mock.patch.object(rs.os.path, "isdir", return_value=True), \
             mock.patch.object(rs.os, "makedirs") as mock_mkdir:
            self.assertEqual(rs.resolve_models_dir(), "/content/drive/MyDrive/colab-claude-models")
            mock_mkdir.assert_called_once()

        with mock.patch.object(rs, "MODELS_DIR", "/content/drive/MyDrive/colab-claude-models"), \
             mock.patch.object(rs.os.path, "isdir", return_value=False), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            self.assertEqual(rs.resolve_models_dir(), "/root/.ollama/models")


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
        self.assertEqual(cc.parse_dispatch_args(["482910"]), (True, "482910", {}, []))
        self.assertEqual(
            cc.parse_dispatch_args(["482910", "--open", "--no-fallback", "--no-drive-cache", "--colab-gpu", "t4", "-p", "hi"]),
            (True, "482910", {"open_browser": True, "allow_fallback": False, "drive_cache": False, "gpu": "T4"}, ["-p", "hi"]),
        )
        self.assertEqual(cc.parse_dispatch_args(["--pin", "bad"]), (True, "bad", {}, []))

    def test_parse_compute_balance(self):
        sample = "Current balance: 198.75 compute units\nUsage rate: 2.00/hr\n"
        self.assertEqual(cc.parse_compute_balance(sample), 198.75)
        self.assertIsNone(cc.parse_compute_balance("unrelated output"))

    def test_allocate_gpu_retries_503_then_falls_back_to_t4(self):
        calls = []

        def fake_status(cmd, **_kw):
            return mock.Mock(returncode=1, stdout="", stderr="not found")

        def fake_new(_colab_cmd, _sess, gpu, **_kw):
            calls.append(gpu)
            if gpu == "L4":
                return 1, "Backend returned HTTP 503 while allocating L4.", False
            if gpu == "T4":
                return 0, "[colab] Session READY.", False
            return 1, "unexpected", False

        with mock.patch.object(cc.subprocess, "run", side_effect=fake_status), \
             mock.patch.object(cc, "_run_colab_new_with_heartbeat", side_effect=fake_new), \
             mock.patch.object(cc.time, "sleep"), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            ok, gpu, model, ctx, used_fb, err_msg = cc.allocate_gpu_session(
                ["colab"],
                "claude-gpu",
                gpu="L4",
                model="model-l4",
                context_length=32768,
                fallback_gpu="T4",
                fallback_model="model-t4",
                fallback_context=16384,
                retry_attempts=2,
                retry_delay_s=0,
                allow_fallback=True,
            )

        self.assertTrue(ok)
        self.assertEqual(gpu, "T4")
        self.assertEqual(model, "model-t4")
        self.assertEqual(ctx, 16384)
        self.assertTrue(used_fb)
        self.assertEqual(err_msg, "")
        self.assertEqual(calls.count("L4"), 2)

    def test_allocate_gpu_times_out_slow_l4_and_falls_back_fast_to_t4(self):
        """Regression test: colab new retries 503 silently for 3+ min; timeout triggers fast T4 fallback."""
        def fake_status(cmd, **_kw):
            return mock.Mock(returncode=1, stdout="", stderr="not found")

        def fake_new(_colab_cmd, _sess, gpu, **_kw):
            if gpu == "L4":
                return 124, "Timed out after 45s waiting for L4 capacity (HTTP 503).", True
            return 0, "[colab] Session READY.", False

        with mock.patch.object(cc.subprocess, "run", side_effect=fake_status), \
             mock.patch.object(cc, "_run_colab_new_with_heartbeat", side_effect=fake_new), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            ok, gpu, model, ctx, used_fb, _err = cc.allocate_gpu_session(
                ["colab"],
                "claude-gpu",
                gpu="L4",
                model="model-l4",
                context_length=32768,
                fallback_gpu="T4",
                fallback_model="model-t4",
                fallback_context=16384,
                retry_attempts=1,
                alloc_timeout_s=45,
                allow_fallback=True,
            )

        self.assertTrue(ok)
        self.assertEqual(gpu, "T4")
        self.assertEqual(model, "model-t4")
        self.assertEqual(ctx, 16384)
        self.assertTrue(used_fb)

    def test_allocate_gpu_respects_no_fallback(self):
        def fake_status(cmd, **_kw):
            return mock.Mock(returncode=1, stdout="", stderr="not found")

        def fake_new(_colab_cmd, _sess, _gpu, **_kw):
            return 1, "Backend returned HTTP 503 while allocating L4.", False

        with mock.patch.object(cc.subprocess, "run", side_effect=fake_status), \
             mock.patch.object(cc, "_run_colab_new_with_heartbeat", side_effect=fake_new), \
             mock.patch.object(cc.time, "sleep"), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            ok, gpu, _model, _ctx, used_fb, err_msg = cc.allocate_gpu_session(
                ["colab"],
                "claude-gpu",
                gpu="L4",
                model="model-l4",
                context_length=32768,
                fallback_gpu="T4",
                fallback_model="model-t4",
                fallback_context=16384,
                retry_attempts=1,
                retry_delay_s=0,
                allow_fallback=False,
            )

        self.assertFalse(ok)
        self.assertEqual(gpu, "L4")
        self.assertFalse(used_fb)
        self.assertIn("503", err_msg)

    def test_get_colab_url_extracts_https_link(self):
        fake = mock.Mock(
            returncode=0,
            stdout="https://colab.research.google.com/notebooks/empty.ipynb?dbu=abc#datalabBackendUrl=xyz\n",
            stderr="",
        )
        with mock.patch.object(cc.subprocess, "run", return_value=fake):
            url = cc.get_colab_url(["colab"], "claude-gpu", open_browser=False)
        self.assertTrue(url and url.startswith("https://colab.research.google.com/"))

    def test_ssh_proxy_command_includes_force_to_prevent_http_429(self):
        """Regression test: stale sshd on Colab returns HTTP 429 unless --force is passed."""
        cmd = cc._build_ssh_proxy_command("claude-gpu", Path("/tmp/id_ed25519_colab.pub"))
        self.assertIn("--proxy-mode", cmd)
        self.assertIn("--force", cmd)

    def test_build_claude_env_maps_all_model_aliases_and_context_limit(self):
        """Regression test: unmapped Haiku/Sonnet/Opus aliases cause 404 retry stalls in Claude Code."""
        env = cc.build_claude_env(11435, "demo-model", 32768)
        self.assertEqual(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:11435")
        self.assertEqual(env["ANTHROPIC_AUTH_TOKEN"], "ollama")
        self.assertEqual(env["ANTHROPIC_API_KEY"], "")
        self.assertEqual(env["ANTHROPIC_MODEL"], "demo-model")
        self.assertEqual(env["ANTHROPIC_DEFAULT_HAIKU_MODEL"], "demo-model")
        self.assertEqual(env["ANTHROPIC_DEFAULT_SONNET_MODEL"], "demo-model")
        self.assertEqual(env["ANTHROPIC_DEFAULT_OPUS_MODEL"], "demo-model")
        self.assertEqual(env["ANTHROPIC_SMALL_FAST_MODEL"], "demo-model")
        self.assertEqual(env["CLAUDE_CODE_SUBAGENT_MODEL"], "demo-model")
        self.assertEqual(env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768")
        self.assertEqual(env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")
        self.assertEqual(env["DISABLE_TELEMETRY"], "1")

    def test_smoke_test_anthropic_endpoint_ok_and_failure(self):
        class _OkResp:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def read(self): return json.dumps({"content": [{"type": "text", "text": "OK"}]}).encode("utf-8")

        with mock.patch.object(cc.urllib.request, "urlopen", return_value=_OkResp()):
            ok, _elapsed, detail = cc.smoke_test_anthropic_endpoint(11435, "demo-model")
        self.assertTrue(ok)
        self.assertEqual(detail, "OK")

        with mock.patch.object(cc.urllib.request, "urlopen", side_effect=OSError("connection refused")):
            ok, _elapsed, detail = cc.smoke_test_anthropic_endpoint(11435, "demo-model")
        self.assertFalse(ok)
        self.assertIn("connection refused", detail)

    def test_wait_for_session_dns_retries_until_resolved(self):
        """Regression test: fresh Colab hostnames fail DNS for several seconds after READY."""
        calls = {"n": 0}

        def fake_getaddrinfo(host, port, **_kw):
            calls["n"] += 1
            if calls["n"] < 3:
                raise OSError("getaddrinfo failed")
            return [(2, 1, 6, "", ("34.1.2.3", 443))]

        with mock.patch.object(cc, "_session_hostname", return_value="8080-gpu-t4.prod.r.colab.dev"), \
             mock.patch.object(cc.socket, "getaddrinfo", side_effect=fake_getaddrinfo), \
             mock.patch.object(cc.time, "sleep"), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            self.assertTrue(cc.wait_for_session_dns("claude-gpu", timeout=10.0))
        self.assertEqual(calls["n"], 3)

    def test_mount_google_drive_success_and_graceful_fallback(self):
        with mock.patch.object(cc.subprocess, "run", return_value=mock.Mock(returncode=0)), \
             mock.patch.object(sys, "stdout", io.StringIO()):
            self.assertTrue(cc.mount_google_drive(["colab"], "claude-gpu"))

        with mock.patch.object(cc.subprocess, "run", return_value=mock.Mock(returncode=1)), \
             mock.patch.object(sys, "stdout", io.StringIO()), \
             mock.patch.object(sys, "stderr", io.StringIO()):
            self.assertFalse(cc.mount_google_drive(["colab"], "claude-gpu"))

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

    def test_record_run_and_history_display(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs_file = Path(tmp) / "runs.jsonl"
            with mock.patch.object(cc, "CONFIG_DIR", Path(tmp)), \
                 mock.patch.object(cc, "RUNS_LOG_PATH", runs_file):
                cc.record_run(
                    {
                        "run_id": "abc12345",
                        "started_at": "2026-12-15T10:00:00+00:00",
                        "gpu_requested": "L4",
                        "gpu_allocated": "T4",
                        "fallback_used": True,
                        "model": "qwen3:8b",
                        "context_length": 16384,
                        "duration_s": 125.0,
                        "units_before": 200.0,
                        "units_after": 199.8,
                        "units_used": 0.2,
                        "outcome": "completed",
                        "error": "",
                    }
                )
                buf = io.StringIO()
                with mock.patch.object(sys, "stdout", buf):
                    rc = cc.cmd_history(5)
                self.assertEqual(rc, 0)
                out = buf.getvalue()
                self.assertIn("abc12345", out)
                self.assertIn("T4*", out)
                self.assertIn("0.20", out)
                self.assertIn("qwen3:8b", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
