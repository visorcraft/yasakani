# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 the YASAKANI authors
"""MongrelKV unit, conformance, security, ConvCache/Orchestrator isolation, CLI, and HTTP tests."""
from __future__ import annotations

import base64
import dataclasses
import http.client
import json
import os
from pathlib import Path
import shutil
import tempfile
import threading
import types
from typing import Any
import unittest

import numpy as np

from yasakani import cli, mongrelkv
from yasakani.chat import ChatParams, RequestError, Usage
from yasakani.conv_cache import ConvCache
from yasakani.server import ApiState, ServerConfig, bind

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_conformance_dir() -> Path | None:
    env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
    if env and Path(env).is_dir():
        return Path(env)
    mk_dir = os.environ.get("MONGRELKV_DIR")
    if mk_dir and (Path(mk_dir) / "conformance").is_dir():
        return Path(mk_dir) / "conformance"
    sibling = REPO_ROOT.parent / "mongrelkv" / "conformance"
    if sibling.is_dir():
        return sibling
    return None


def _has_mongrelkv_pkg() -> bool:
    try:
        import mongrelkv as _mk  # noqa: F401
        return True
    except ImportError:
        return False


class _FakeBuf:
    def __init__(self, cap: int):
        self.cap = cap
        self.freed = False

    def free(self):
        self.freed = True


class _FakeStateEngine:
    """Minimal stateful engine implementing ConvCache's contract for salt/sparse-SWA isolation tests."""

    def state_bytes(self) -> int:
        return 64

    def host_buffer(self, cap: int) -> _FakeBuf:
        return _FakeBuf(cap)

    def save_state(self, buf: _FakeBuf) -> int:
        return 64

    def restore_state(self, buf: _FakeBuf, nbytes: int) -> None:
        pass


class _FakeHttpEngine:
    max_ctx = 4096
    supports_kv_cache = False

    def __init__(self):
        self.injected = []
        self.cleared = 0

    def reset(self):
        pass

    def clear_mongrel_kv(self):
        self.cleared += 1


class _FakeHttpRunner:
    """Minimal ChatRunner stand-in to test live HTTP routes without requiring model weights on disk."""

    def __init__(self):
        self.engine = _FakeHttpEngine()
        self.vision = None
        self.last_params: ChatParams | None = None

    def count_prompt_tokens(self, params: ChatParams) -> int:
        return 8

    def prepare(self, params: ChatParams):
        return (np.asarray([1, 2, 3, 4], dtype=np.int32), False)

    def prepare_checked(self, params: ChatParams):
        return self.prepare(params)

    def run(self, params: ChatParams, emit, prepared=None, eng=None, **kw):
        self.last_params = params
        emit("content", "ok")
        return Usage(prompt_tokens=4, completion_tokens=1, finish="stop")


class TestMongrelKvUnit(unittest.TestCase):
    def test_zero_overhead_fast_path(self):
        self.assertEqual(mongrelkv.validate_mongrel_kv_request({}, None), (None, ""))
        self.assertEqual(
            mongrelkv.validate_mongrel_kv_request({"messages": [{"role": "user", "content": "hi"}]}, mongrelkv.MongrelKvConfig()),
            (None, ""),
        )

    def test_cache_salt_escaping_and_normative_formula(self):
        self.assertEqual(mongrelkv.escape_standard_cache_salt("tenant-a"), "tenant-a")
        self.assertEqual(mongrelkv.escape_standard_cache_salt("mongrelkv:deadbeef"), "standard:mongrelkv:deadbeef")
        plan, salt = mongrelkv.validate_mongrel_kv_request({"cache_salt": "mongrelkv:forged"}, None)
        self.assertIsNone(plan)
        self.assertEqual(salt, "standard:mongrelkv:forged")

        s1 = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t1", pos_offset=0, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        s2 = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t2", pos_offset=0, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        s3 = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t1", pos_offset=16, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        self.assertTrue(s1.startswith("mongrelkv:") and len(s1) == 74)
        self.assertNotEqual(s1, s2)
        self.assertNotEqual(s1, s3)

    def test_cli_flags_both_serve_parsers(self):
        p1 = cli.build_parser()
        a1 = p1.parse_args([
            "serve",
            "--enable-mongrel-kv-dir", "/tmp/d1",
            "--enable-mongrel-kv-dir", "/tmp/d2",
            "--mongrel-kv-hmac-key-file", "/tmp/hmac.key",
            "--mongrel-kv-base-fingerprint", "/tmp/bfp.json",
            "--mongrel-kv-allow-inline",
        ])
        cfg1 = mongrelkv.MongrelKvConfig.from_args(a1)
        self.assertEqual(cfg1.allowed_dirs, ("/tmp/d1", "/tmp/d2"))
        self.assertEqual(cfg1.hmac_key_file, "/tmp/hmac.key")
        self.assertEqual(cfg1.base_fingerprint_path, "/tmp/bfp.json")
        self.assertTrue(cfg1.allow_inline)

    def test_conv_cache_salt_isolation_and_swa_sparse_refusal(self):
        eng = _FakeStateEngine()
        cc = ConvCache(1024 * 1024, min_tokens=2, grain=64)
        toks = np.asarray([10, 20, 30, 40], dtype=np.int32)
        q = np.asarray([10, 20, 30, 40, 50], dtype=np.int32)

        # Save unsalted and salted entries for identical token prefix
        self.assertTrue(cc.save(eng, toks, 50, cache_salt=""))
        self.assertTrue(cc.save(eng, toks, 50, cache_salt="mongrelkv:" + "a" * 64))
        # Sparse SWA entry MUST NEVER be admitted to ConvCache
        self.assertFalse(cc.save(eng, toks, 50, cache_salt="mongrelkv:" + "b" * 64, swa_sparse=True))

        # Exact salt isolation on find()
        self.assertIsNotNone(cc.find(q, cache_salt=""))
        self.assertIsNotNone(cc.find(q, cache_salt="mongrelkv:" + "a" * 64))
        self.assertIsNone(cc.find(q, cache_salt="mongrelkv:" + "c" * 64))
        self.assertIsNone(cc.find(q, cache_salt="standard:mongrelkv:" + "a" * 64))
        cc.close()

    def test_generate_with_mongrel_kv_clamps_max_new_to_context_room_and_clears_state(self):
        import ctypes as C
        from yasakani.engine import CONTEXT_MARGIN, Engine, PrefillContextOverflow

        eng = object.__new__(Engine)
        eng._lock = threading.RLock()
        eng._e = object()
        eng.max_ctx = 100
        eng._cancelled = False
        eng._active_cache_salt = ""
        eng._active_mongrel_kv = False
        decode_calls = [0]

        def fake_reset(_e):
            return 0

        def fake_clear(_e):
            return 0

        def fake_prefill(_e, _ptr, _n, first_ptr):
            C.cast(first_ptr, C.POINTER(C.c_int32))[0] = 7
            return 0

        def fake_decode(_e, out_ptr, _n):
            decode_calls[0] += 1
            C.cast(out_ptr, C.POINTER(C.c_int32))[0] = 7
            return 0

        eng._f = {
            "yskn_reset": fake_reset,
            "yskn_clear_mongrel_kv": fake_clear,
            "yskn_prefill": fake_prefill,
            "yskn_decode": fake_decode,
            "yskn_inject_mongrel_kv": lambda *a: 0,
        }
        eng._need_open = lambda: None
        eng._check = lambda rc: None
        eng._prepare_cancel = lambda cb: None
        eng.inject_mongrel_kv = lambda plan: (int(plan.n_tokens), False)

        # max_ctx=100, CONTEXT_MARGIN=64, n_tokens=20, suffix=10 -> room=6 -> max total tokens = 7.
        plan = types.SimpleNamespace(
            n_tokens=20, pos_offset=0, captured_token_origin=0, raw_bytes=b"x", cache_salt="mongrelkv:" + "a" * 64
        )
        res = eng.generate_with_mongrel_kv(plan, [1] * 10, max_new=32768, stop_ids=(99,))
        self.assertEqual(res.finish, "length")
        self.assertEqual(res.prompt_tokens, 10)
        expected_room = 100 - (20 + 10) - CONTEXT_MARGIN
        self.assertEqual(len(res.ids), expected_room + 1)
        self.assertEqual(decode_calls[0], expected_room)
        # finally-block cleans up active MongrelKV state on return.
        self.assertFalse(eng._active_mongrel_kv)
        self.assertEqual(eng._active_cache_salt, "")

        # Direct clear_mongrel_kv() also resets cached salt & active flag.
        eng._active_mongrel_kv = True
        eng._active_cache_salt = plan.cache_salt
        eng.clear_mongrel_kv()
        self.assertFalse(eng._active_mongrel_kv)
        self.assertEqual(eng._active_cache_salt, "")

        # Overflow (room < 1) fails closed with PrefillContextOverflow.
        overflow_plan = types.SimpleNamespace(
            n_tokens=26, pos_offset=0, captured_token_origin=0, raw_bytes=b"x", cache_salt="mongrelkv:" + "b" * 64
        )
        with self.assertRaises(PrefillContextOverflow):
            eng.generate_with_mongrel_kv(overflow_plan, [1] * 10, max_new=8, stop_ids=(99,))

    def test_orchestrator_forwards_salt_and_mongrel_kv_in_think_free_and_accounts_prefix_budget(self):
        from yasakani.core.adapter import BatchGenResult, EngineCaps
        from yasakani.core.dialect import PreparedTurn
        from yasakani.core.orchestrator import TurnOrchestrator

        recorded: list[tuple[Any, str]] = []

        class _FakeStream:
            in_reasoning = True
            think_end_at = None
            think_start_at = None
            reasoning_tokens = 0

            def feed_token(self, tok: int):
                return [("content", "x")]

            def flush(self):
                return []

        class _FakeBatchAdapter:
            max_ctx = 128
            eos_ids = (2,)
            suppressed_set = frozenset()
            suppressed_array = None
            caps = EngineCaps(
                execution_mode="batch_poll",
                supports_logits=True,
                supports_draft=False,
                vocab_size=16,
                padded_vocab_size=16,
            )

            def is_cancelled(self):
                return False

            def clear_cancel(self):
                pass

            def cancel(self):
                pass

            def set_sampling(self, smp):
                pass

            def clear_mongrel_kv(self):
                pass

            def generate_batch(self, prompt_ids, max_new, *, stop_ids=None, on_tokens=None, mongrel_kv=None, cache_salt=""):
                recorded.append((mongrel_kv, cache_salt))
                return BatchGenResult(ids=np.asarray([5, 2], dtype=np.int32), finish="stop", passes=1)

        class _FakeThinkDialect:
            arch = "gemma4"
            eos_ids = (2,)
            think_end_id = 3
            think_start_id = 4
            bridge_strategy = "none"
            required_tool_strategy = "none"

            def prepare_turn(self, params, *, vision=None, max_ctx=128):
                return PreparedTurn(
                    prompt_ids=np.asarray([10, 11, 12, 13], dtype=np.int32),
                    in_reasoning=True,
                    g4_can_think=True,
                )

            def create_tool_filter(self, params):
                return None

            def create_output_stream(self, prep, params, *, eos_ids, force_answer_mode=False, strip_g4_header=None):
                return _FakeStream()

            def create_loop_watch(self, prep, params, *, base=0, in_reasoning=None):
                return None

            def initial_constraint(self, prep, params):
                return None

            def on_token_constraint(self, tok, prev_mode, stream, cstate):
                return (None, None)

            def stop_prefix_tokens(self, ids, in_reasoning, eos_ids, stops):
                return len(ids)

        orch = TurnOrchestrator(
            _FakeBatchAdapter(),
            _FakeThinkDialect(),
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        # Standard thinking request with cache_salt MUST forward cache_salt in S3_THINK_FREE.
        orch.run(
            ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=16, cache_salt="tenant-alpha"),
            lambda _k, _v: None,
        )
        self.assertEqual(recorded[-1], (None, "tenant-alpha"))

        # Thinking request with mongrel_kv MUST forward mongrel_kv + cache_salt in S3_THINK_FREE.
        mk = types.SimpleNamespace(n_tokens=20, pos_offset=0, cache_salt="mongrelkv:" + "c" * 64)
        orch.run(
            ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=16,
                mongrel_kv=mk,
                cache_salt=mk.cache_salt,
            ),
            lambda _k, _v: None,
        )
        self.assertEqual(recorded[-1], (mk, mk.cache_salt))

        # S6_CONSTRAINED rejects/terminates immediately when mk_n_tokens + len(prompt) leaves zero context room.
        prefill_called = [0]

        class _FakeConstrainedAdapter(_FakeBatchAdapter):
            def prefill_logits(self, prompt_ids, *, reset=True, visual=None, mongrel_kv=None, cache_salt=""):
                prefill_called[0] += 1
                return np.zeros(16, dtype=np.float32)

        class _FakeNoThinkDialect(_FakeThinkDialect):
            def prepare_turn(self, params, *, vision=None, max_ctx=128):
                return PreparedTurn(
                    prompt_ids=np.asarray([10, 11, 12, 13], dtype=np.int32),
                    in_reasoning=False,
                    g4_can_think=False,
                )

        orch_c = TurnOrchestrator(
            _FakeConstrainedAdapter(),
            _FakeNoThinkDialect(),
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        # max_ctx=128, context_margin=16 -> ctx_limit=112. mk.n_tokens=108 + prompt=4 -> rem=0 -> finish="length" without prefill!
        mk_full = types.SimpleNamespace(n_tokens=108, pos_offset=0, cache_salt="mongrelkv:" + "d" * 64)
        usage_c = orch_c.run(
            ChatParams(
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=32,
                response_format={"type": "json_object"},
                mongrel_kv=mk_full,
                cache_salt=mk_full.cache_salt,
            ),
            lambda _k, _v: None,
            prepared=PreparedTurn(prompt_ids=np.asarray([10, 11, 12, 13], dtype=np.int32), in_reasoning=False),
        )
        self.assertEqual(usage_c.finish, "length")
        self.assertEqual(prefill_called[0], 0)


@unittest.skipUnless(
    _has_mongrelkv_pkg() and _find_conformance_dir() is not None,
    "canonical mongrelkv package and conformance fixtures required",
)
class TestMongrelKvConformanceAndSecurity(unittest.TestCase):
    def setUp(self):
        self.conf = _find_conformance_dir()
        assert self.conf is not None
        self.tmp = Path(tempfile.mkdtemp(prefix="yskn_mk_py_"))
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_positive_vectors_arch_gating_and_chsp_fail_closed(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),))

        # Verify normative cache_salt_golden vector
        cs = vectors["security"]["cache_salt_golden"]
        self.assertEqual(
            mongrelkv.compute_cache_salt(
                cs["page_sha256s"],
                tenant_id=cs["tenant_id"],
                pos_offset=cs["pos_offset"],
                system_prompt_sha256=cs["system_prompt_sha256"],
                base_fingerprint=cs["base_fingerprint"],
            ),
            cs["expected_salt"],
        )

        for vec in vectors["positive"]:
            req = {"mongrel_kv": {"page_path": vec["path"], "sha256": vec["sha256"], "crc32": vec["crc32_hex"]}}
            if vec["format"] == "CHSP":
                with self.assertRaisesRegex(RequestError, "CHSP|unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg)
            elif vec["format"] == "MKKV":
                plan, salt = mongrelkv.validate_mongrel_kv_request(req, cfg, arch="gemma4")
                assert plan is not None
                self.assertEqual(plan.fmt, "MKKV")
                self.assertEqual(plan.page_sha256, vec["sha256"])
                self.assertTrue(salt.startswith("mongrelkv:"))
                # Cross-architecture fail-closed: MKKV rejected on qwen4 / qwen35 / inkling2
                with self.assertRaisesRegex(RequestError, "unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg, arch="qwen4")
                with self.assertRaisesRegex(RequestError, "unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg, arch="qwen35")
            elif vec["format"] == "MHSP":
                plan, salt = mongrelkv.validate_mongrel_kv_request(req, cfg, arch="qwen4")
                assert plan is not None
                self.assertEqual(plan.fmt, "MHSP")
                self.assertEqual(plan.page_sha256, vec["sha256"])
                self.assertTrue(salt.startswith("mongrelkv:"))
                # Cross-architecture fail-closed: MHSP rejected on gemma4
                with self.assertRaisesRegex(RequestError, "unsupported"):
                    mongrelkv.validate_mongrel_kv_request(req, cfg, arch="gemma4")

    def test_all_negative_fixtures_fail_closed(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),))
        for vec in vectors["negative"]:
            with self.assertRaises(RequestError, msg=f"negative vector {vec['id']} must fail closed"):
                mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": vec["path"]}}, cfg)
        for vec in vectors.get("negative_security", []):
            if vec["id"] == "corrupt_crc32":
                with self.assertRaises(RequestError):
                    mongrelkv.validate_mongrel_kv_request(
                        {"mongrel_kv": {"page_path": vec["page_path"], "crc32": vec["expected_crc32_hex"]}}, cfg
                    )

    def test_bound_bundle_provenance_and_thinking_guards(self):
        vectors = json.loads((self.conf / "vectors.json").read_text(encoding="utf-8"))
        bb = vectors["security"]["bound_bundle"]
        hmac_file = self.tmp / "hmac.key"
        hmac_file.write_text(bb["hmac_key_utf8"] + "\n", encoding="utf-8")
        os.chmod(hmac_file, 0o644)
        cfg = mongrelkv.MongrelKvConfig(
            allowed_dirs=(str(self.conf),),
            hmac_key_file=str(hmac_file),
            base_fingerprint_path=str(self.conf / bb["base_fingerprint_path"]),
        )
        bound_sys = "You are a concise, faithful assistant answering from memory."
        with self.assertRaises(RequestError, msg="0644 HMAC key file must fail closed"):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=[{"role": "system", "content": bound_sys}],
                arch="gemma4",
            )
        os.chmod(hmac_file, 0o600)
        plan, salt = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {
                "page_path": bb["page_path"],
                "manifest_path": bb["manifest_path"],
                "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                "runtime_oscar_rv_folded": bb["expected_is_oscar_rv_folded"],
                "crc32": bb["expected_crc32_hex"],
                "sha256": bb["expected_page_sha256"],
            }},
            cfg,
            messages=[{"role": "system", "content": bound_sys}, {"role": "user", "content": "hi"}],
            arch="gemma4",
        )
        assert plan is not None
        self.assertTrue(salt.startswith("mongrelkv:"))

        # Prompt-bound page without messages (or tampered system prompt) MUST fail closed
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=None,
            )
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_path": bb["page_path"], "manifest_path": bb["manifest_path"]}},
                cfg,
                messages=[{"role": "system", "content": "tampered"}],
            )
        # Wrong is_oscar_rv_folded fails closed
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {
                    "page_path": bb["page_path"],
                    "manifest_path": bb["manifest_path"],
                    "system_prompt_sha256": bb["expected_system_prompt_sha256"],
                    "runtime_oscar_rv_folded": not bb["expected_is_oscar_rv_folded"],
                }},
                cfg,
                messages=[{"role": "system", "content": bound_sys}],
            )
        # All thinking / reasoning controls fail closed
        for bad in (
            {"mongrel_kv": {"page_path": bb["page_path"]}, "enable_thinking": True},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning_effort": "high"},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {"effort": "high"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "reasoning": {"summary": "auto"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking": {"type": "enabled"}},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "thinking_budget": 128},
            {"mongrel_kv": {"page_path": bb["page_path"]}, "chat_template_kwargs": {"reasoning_effort": "low"}},
        ):
            with self.assertRaises(RequestError, msg=f"thinking control must fail closed: {bad}"):
                mongrelkv.validate_mongrel_kv_request(bad, cfg, messages=[{"role": "system", "content": bound_sys}])

    def test_adversarial_filesystem_symlinks_traversal_fifo_and_inline(self):
        allowed = self.tmp / "allowed"
        outside = self.tmp / "outside"
        allowed.mkdir()
        outside.mkdir()
        src = self.conf / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv"
        shutil.copyfile(src, allowed / "good.mkkv")
        shutil.copyfile(src, outside / "secret.mkkv")
        (allowed / "leaf_sym.mkkv").symlink_to(outside / "secret.mkkv")
        (allowed / "dir_sym").symlink_to(outside)
        os.mkfifo(allowed / "trap.mkkv")

        cfg = mongrelkv.MongrelKvConfig(allowed_dirs=(str(allowed),))
        for bad in ("../outside/secret.mkkv", str(outside / "secret.mkkv"), "leaf_sym.mkkv",
                    "dir_sym/secret.mkkv", "trap.mkkv", "good.mkkv\x00x"):
            with self.assertRaises(RequestError, msg=f"path {bad!r} must fail closed"):
                mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_path": bad}}, cfg)

        # Inline disabled by default; opt-in bounded succeeds
        b64 = base64.b64encode(src.read_bytes()).decode("ascii")
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request({"mongrel_kv": {"page_b64": b64}}, mongrelkv.MongrelKvConfig())
        plan, salt = mongrelkv.validate_mongrel_kv_request(
            {"mongrel_kv": {"page_b64": b64}}, mongrelkv.MongrelKvConfig(allow_inline=True)
        )
        assert plan is not None
        self.assertTrue(salt.startswith("mongrelkv:"))


@unittest.skipUnless(
    _has_mongrelkv_pkg() and _find_conformance_dir() is not None,
    "canonical mongrelkv package and conformance fixtures required",
)
class TestMongrelKvHttpEndpoints(unittest.TestCase):
    def setUp(self):
        self.conf = _find_conformance_dir()
        assert self.conf is not None
        cfg = ServerConfig(
            port=0,
            model_id="test-gemma4",
            mongrel_kv=mongrelkv.MongrelKvConfig(allowed_dirs=(str(self.conf),)),
            arch="gemma4",
        )
        self.state = ApiState(cfg)
        self.runner = _FakeHttpRunner()
        self.state.runner = self.runner
        self.httpd = bind(self.state)
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def _get(self, path: str) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request("GET", path, headers={"Host": f"127.0.0.1:{self.port}"})
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.startswith("{") else {"raw": raw}
        finally:
            conn.close()

    def test_props_advertises_mongrelkv_capabilities_fail_closed(self):
        st, body = self._get("/props")
        self.assertEqual(st, 200)
        self.assertTrue(body.get("supports_mongrel_kv_v2"))
        self.assertEqual(body.get("mongrel_kv_formats"), ["mkkv"])

        orig_arch = self.state.cfg.arch
        orig_mk = self.state.cfg.mongrel_kv
        try:
            self.state.cfg.arch = "qwen4"
            st, body = self._get("/props")
            self.assertEqual(st, 200)
            self.assertEqual(body.get("mongrel_kv_formats"), ["mhsp"])

            self.state.cfg.arch = "qwen38"
            st, body = self._get("/props")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", body)

            self.state.cfg.arch = "gemma4"
            self.state.cfg.mongrel_kv = mongrelkv.MongrelKvConfig()
            st, body = self._get("/props")
            self.assertEqual(st, 200)
            self.assertNotIn("supports_mongrel_kv_v2", body)
        finally:
            self.state.cfg.arch = orig_arch
            self.state.cfg.mongrel_kv = orig_mk

    def _post(self, path: str, body: dict) -> tuple[int, dict]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        try:
            conn.request(
                "POST",
                path,
                body=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}"},
            )
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw.startswith("{") else {"raw": raw}
        finally:
            conn.close()

    def test_chat_messages_and_responses_http_validation(self):
        # 1. /v1/chat/completions: traversal -> HTTP 400 pre-stream (both stream=False and stream=True)
        for stream in (False, True):
            st, _ = self._post("/v1/chat/completions", {
                "model": "test-gemma4",
                "stream": stream,
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {"page_path": "../escape.mkkv"},
            })
            self.assertEqual(st, 400)

        # 2. /v1/chat/completions: valid MKKV -> HTTP 200, enable_thinking forced False, salted plan passed
        st, body = self._post("/v1/chat/completions", {
            "model": "test-gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 200, body)
        assert self.runner.last_params is not None
        self.assertIsNotNone(self.runner.last_params.mongrel_kv)
        self.assertIs(self.runner.last_params.template_kwargs.get("enable_thinking"), False)
        self.assertTrue(self.runner.last_params.cache_salt.startswith("mongrelkv:"))

        # 3. /v1/chat/completions: standard request with spoofed cache_salt gets escaped
        st, _ = self._post("/v1/chat/completions", {
            "model": "test-gemma4",
            "messages": [{"role": "user", "content": "hi"}],
            "cache_salt": "mongrelkv:forged",
        })
        self.assertEqual(st, 200)
        assert self.runner.last_params is not None
        self.assertIsNone(self.runner.last_params.mongrel_kv)
        self.assertEqual(self.runner.last_params.cache_salt, "standard:mongrelkv:forged")

        # 4. /v1/messages (Anthropic): valid MKKV -> 200; thinking=enabled -> 400; CHSP -> 400
        st, _ = self._post("/v1/messages", {
            "model": "test-gemma4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 200)
        st, _ = self._post("/v1/messages", {
            "model": "test-gemma4",
            "max_tokens": 16,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 400)
        st, _ = self._post("/v1/messages", {
            "model": "test-gemma4",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "mongrel_kv": {"page_path": "positive/chsp_v1.chsp"},
        })
        self.assertEqual(st, 400)

        # 5. /v1/responses: valid MKKV -> 200; reasoning.effort=high -> 400; multimodal -> 400
        st, _ = self._post("/v1/responses", {
            "model": "test-gemma4",
            "input": "hi",
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 200)
        st, _ = self._post("/v1/responses", {
            "model": "test-gemma4",
            "input": "hi",
            "reasoning": {"effort": "high"},
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 400)
        st, _ = self._post("/v1/responses", {
            "model": "test-gemma4",
            "input": [{"type": "message", "role": "user",
                       "content": [{"type": "input_image", "image_url": "data:image/png;base64,AA=="}]}],
            "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
        })
        self.assertEqual(st, 400)

        # 6. --parallel scheduler rejects MongrelKV AND non-empty cache_salt fail-closed with HTTP 400
        self.state.sched = object()
        try:
            st, _ = self._post("/v1/chat/completions", {
                "model": "test-gemma4",
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"},
            })
            self.assertEqual(st, 400)
            st, _ = self._post("/v1/chat/completions", {
                "model": "test-gemma4",
                "messages": [{"role": "user", "content": "hi"}],
                "cache_salt": "tenant-a",
            })
            self.assertEqual(st, 400)
        finally:
            self.state.sched = None

    def test_round2_security_and_adapter_regressions(self) -> None:
        """Regression suite covering MongrelKV security and adapter hardening."""
        from yasakani.core.dialect import PreparedTurn
        from yasakani.core.orchestrator import TurnOrchestrator, _call_prefill_logits
        from yasakani.core.types import ChatParams, RequestError
        from yasakani.families.qwen38 import LibYsknEngineAdapter
        from yasakani.families.qwen4 import Qwen4EngineAdapter
        from yasakani.server import parse_chat_request

        mk_ref = {"page_path": "positive/mkkv_v2_mixed_l23q8_restq4.mkkv"}

        # [P1-1] Adversarial thinking/reasoning/effort/budget/media bypasses across all 3 endpoints
        for bad_chat in (
            {"thinking": {}},
            {"thinking": {"type": "disabled", "budget_tokens": 2048}},
            {"reasoning": {"budget_tokens": 1024}},
            {"reasoning": {"max_tokens": 1024}},
            {"chat_template_kwargs": {"thinking_budget": 1024}},
            {"chat_template_kwargs": {"preserve_thinking": True}},
            {"chat_template_kwargs": {"thinking_mode": "enabled"}},
            {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 2048}}},
            {"output_config": {"effort": "high"}},
            {"messages": [{"role": "user", "content": [{"image_url": {"url": "http://x"}}]}]},
        ):
            payload = {"model": "test-gemma4", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": mk_ref}
            payload.update(bad_chat)
            st, _ = self._post("/v1/chat/completions", payload)
            self.assertEqual(st, 400, f"/v1/chat/completions accepted adversarial payload: {bad_chat!r}")

        for bad_msg in (
            {"output_config": {"effort": "high"}},
            {"output_config": {"effort": "low"}},
            {"thinking": {"type": "disabled", "budget_tokens": 2048}},
        ):
            payload = {
                "model": "test-gemma4",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": mk_ref,
            }
            payload.update(bad_msg)
            st, _ = self._post("/v1/messages", payload)
            self.assertEqual(st, 400, f"/v1/messages accepted adversarial payload: {bad_msg!r}")

        for bad_resp in (
            {"reasoning_effort": "high"},
            {"thinking_budget_tokens": 1024},
            {"thinking_token_budget": 1024},
            {"reasoning_budget": 1024},
            {"reasoning_budget_tokens": 1024},
            {"reasoning_max_tokens": 1024},
            {"output_config": {"effort": "high"}},
        ):
            payload = {"model": "test-gemma4", "input": "hi", "mongrel_kv": mk_ref}
            payload.update(bad_resp)
            st, _ = self._post("/v1/responses", payload)
            self.assertEqual(st, 400, f"/v1/responses accepted adversarial payload: {bad_resp!r}")

        # Server default_thinking_budget > 0 must be forced to 0 when mongrel_kv is active
        cfg_tb = types.SimpleNamespace(
            model_id="test-gemma4",
            arch="gemma4",
            default_max_tokens=64,
            max_tokens_cap=128,
            default_thinking_budget=2048,
            default_temperature=0.0,
            default_top_p=1.0,
            default_top_k=1,
            default_min_p=0.0,
            default_loop_guard=0,
            mongrel_kv=self.state.cfg.mongrel_kv,
        )
        p_mk = parse_chat_request(
            {"model": "test-gemma4", "messages": [{"role": "user", "content": "hi"}], "mongrel_kv": mk_ref},
            cfg_tb,
        )
        self.assertIsNotNone(p_mk.mongrel_kv)
        self.assertEqual(p_mk.thinking_budget, 0)
        self.assertEqual(p_mk.template_kwargs.get("enable_thinking"), False)
        self.assertNotIn("reasoning_effort", p_mk.template_kwargs)

        # [P0-3] Engine / LibYsknEngineAdapter cache_salt isolation triggers reset across tenants
        class _FakeNativeEngine:
            max_ctx = 256
            supports_logits = True

            def __init__(self) -> None:
                self.resets = 0
                self.salts: list[str] = []
                self._active = ""

            def reset(self) -> None:
                self.resets += 1
                self._active = ""

            def generate(self, prompt_ids, max_new, *, stop_ids=None, on_tokens=None, cache_salt=""):
                if cache_salt != self._active:
                    self.resets += 1
                    self._active = cache_salt
                self.salts.append(cache_salt)
                return types.SimpleNamespace(ids=[1], finish="stop")

        fake_eng = _FakeNativeEngine()
        adapter_38 = LibYsknEngineAdapter(fake_eng)
        adapter_38.generate_batch(np.array([1, 2], dtype=np.int32), 4, stop_ids=None, cache_salt="tenant-a")
        self.assertEqual(fake_eng.resets, 1)
        adapter_38.generate_batch(np.array([1, 2], dtype=np.int32), 4, stop_ids=None, cache_salt="tenant-a")
        self.assertEqual(fake_eng.resets, 1)
        adapter_38.generate_batch(np.array([1, 2], dtype=np.int32), 4, stop_ids=None, cache_salt="tenant-b")
        self.assertEqual(fake_eng.resets, 2)
        self.assertEqual(fake_eng.salts, ["tenant-a", "tenant-a", "tenant-b"])

        # [P0-4] Qwen4EngineAdapter.prefill_logits honors mongrel_kv & cache_salt (constrained JSON path)
        class _FakeQwen4Engine:
            max_ctx = 512
            vocab_size = 16
            supports_vision = False

            def __init__(self) -> None:
                self.calls: list[tuple[Any, str]] = []
                self._logits = np.arange(16, dtype=np.float32)

            def read_prompt(self, ids, *, cache_salt="", mongrel_kv=None):
                self.calls.append((mongrel_kv, cache_salt))
                return 3, int(getattr(mongrel_kv, "n_tokens", 0))

            def get_logits(self, *, copy=False):
                return self._logits.copy() if copy else self._logits

            def prefill_logits(self, ids, *, reset=True, mongrel_kv=None, cache_salt=""):
                self.read_prompt(ids, cache_salt=cache_salt, mongrel_kv=mongrel_kv)
                return self.get_logits(copy=True)

        q4_fake = _FakeQwen4Engine()
        q4_adapter = Qwen4EngineAdapter(q4_fake)
        logits = _call_prefill_logits(
            q4_adapter,
            np.array([1, 2, 3], dtype=np.int32),
            reset=False,
            mongrel_kv=p_mk.mongrel_kv,
            cache_salt=p_mk.cache_salt,
        )
        self.assertEqual(logits.shape, (16,))
        self.assertEqual(len(q4_fake.calls), 1)
        self.assertIs(q4_fake.calls[0][0], p_mk.mongrel_kv)
        self.assertEqual(q4_fake.calls[0][1], p_mk.cache_salt)

        # [P1-2] Pre-stream prepare_checked enforces pos_offset & n_tokens + len(prompt) bounds -> HTTP 400
        class _FakeDialect:
            arch = "gemma4"

            def prepare_turn(self, params, *, vision=None, max_ctx=128):
                return PreparedTurn(prompt_ids=np.array([10, 11, 12, 13], dtype=np.int32), in_reasoning=False)

        orch = TurnOrchestrator(
            types.SimpleNamespace(max_ctx=100),
            _FakeDialect(),
            context_margin=16,
            min_output_room=0,
            min_tool_output_room=0,
        )
        bad_pos = dataclasses.replace(p_mk.mongrel_kv, pos_offset=4)
        with self.assertRaises(RequestError):
            orch.prepare_checked(ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=8, mongrel_kv=bad_pos))
        bad_len = dataclasses.replace(p_mk.mongrel_kv, pos_offset=0, n_tokens=80)
        with self.assertRaises(RequestError):
            orch.prepare_checked(ChatParams(messages=[{"role": "user", "content": "hi"}], max_tokens=8, mongrel_kv=bad_len))

        # [P2-1] compute_cache_salt normalizes case/whitespace and rejects NUL / invalid pos_offset
        s_lo = mongrelkv.compute_cache_salt(
            ["a" * 64], tenant_id="t", pos_offset=0, system_prompt_sha256="b" * 64, base_fingerprint="c" * 64
        )
        s_hi = mongrelkv.compute_cache_salt(
            ["  " + "A" * 64 + "  "],
            tenant_id="t",
            pos_offset=0,
            system_prompt_sha256="B" * 64,
            base_fingerprint="C" * 64,
        )
        self.assertEqual(s_lo, s_hi)
        for bad_kwargs in (
            {"pos_offset": -1},
            {"pos_offset": 1 << 32},
            {"pos_offset": True},
            {"tenant_id": "bad\x00id"},
            {"system_prompt_sha256": "a\x00b"},
            {"base_fingerprint": "a\x00b"},
        ):
            with self.assertRaises(RequestError):
                mongrelkv.compute_cache_salt(["a" * 64], **bad_kwargs)
        with self.assertRaises(RequestError):
            mongrelkv.compute_cache_salt(["a\x00b"])

        # [P1-3] previous_response_id + mongrel_kv rejected upfront before splicing, plus effort/max_thinking_tokens
        st, _ = self._post(
            "/v1/responses",
            {
                "model": "test-gemma4",
                "input": "continue",
                "previous_response_id": "resp_prior",
                "mongrel_kv": mk_ref,
            },
        )
        self.assertEqual(st, 400, "/v1/responses accepted previous_response_id with mongrel_kv")
        from yasakani import responses as yresp

        store = yresp.ResponseStore()
        with self.assertRaises(RequestError):
            yresp.parse_request(
                {
                    "input": "continue",
                    "previous_response_id": "resp_prior",
                    "mongrel_kv": mk_ref,
                },
                cfg_tb,
                store,
            )
        for bad_field in (
            {"max_thinking_tokens": 128},
            {"effort": "high"},
            {"effort_name": "medium"},
            {"reasoning": {}},
            {"clear_thinking": False},
            {"chat_template_kwargs": {"effort": "high"}},
            {"chat_template_kwargs": {"max_thinking_tokens": 64}},
            {"chat_template_kwargs": {"clear_thinking": False}},
            {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"chat_template_kwargs": {"reasoning": {}}},
            {"chat_template_kwargs": {"output_config": {"effort": "high"}}},
        ):
            with self.assertRaises(RequestError, msg=f"should reject {bad_field}"):
                mongrelkv.validate_no_thinking_fields(bad_field)

        # Reject non-standard JSON NaN/Infinity constants in strict JSON parser
        for bad_json in ('{"a": NaN}', '{"a": Infinity}', '{"a": -Infinity}'):
            with self.assertRaises(ValueError):
                mongrelkv._loads_json_no_dups(bad_json)

        # MHSP header enable_thinking != 0 fails closed
        mhsp_raw = bytearray((self.conf / "positive" / "mhsp_v1.mhsp").read_bytes())
        mhsp_raw[226] = 1
        with self.assertRaises(RequestError):
            mongrelkv.validate_mongrel_kv_request(
                {"mongrel_kv": {"page_b64": base64.b64encode(bytes(mhsp_raw)).decode("ascii")}},
                mongrelkv.MongrelKvConfig(allow_inline=True),
                arch="qwen4",
            )


if __name__ == "__main__":
    unittest.main()
