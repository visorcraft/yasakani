## Summary / 変更の概要

Adds opt-in Mindfall **MongrelKV** external memory page injection (`MKKV` v1/v2 sparse global-only KV pages for Gemma 4 31B and `MHSP` v1/v2 hybrid state pages for Qwen4-35B-A3B, failing closed as unsupported on `CHSP`, Qwen3.8, and Inkling-2) across YASAKANI's C++17/CUDA core, Gemma 4 and Qwen4 native C99 ABIs, CUDA kernels, `ConvCache`, CLI flags, and Python HTTP serving endpoints (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`).

- **Zero duplicated wire codec code:**
  - Native builds compile a single C11 translation unit (`src/core/mongrelkv_codec.c`) wrapping the canonical single-header [`mongrelkv.h`](https://github.com/VisorCraft/MongrelKV) discovered via `MONGRELKV_INCLUDE_DIR` / environment variable / sibling checkout (`cmake/mongrelkv.cmake`), consuming canonical `mk_mkkv_*`, `mk_mhsp_*`, `mk_chsp_*`, `mk_manifest_parse`, `mk_base_fingerprint_parse`, `mk_verify_manifest_json_hmac`, `mk_derive_cache_salt`, `mk_escape_standard_cache_salt`, `mk_rope_rebase_keys_f32`, and `mk_read_file_confined`.
  - Python request validation (`python/yasakani/mongrelkv.py`) imports the canonical `mongrelkv` Python package directly.
- **Gemma 4 (`MKKV` v1/v2 sparse global-only KV + FP64 proportional RoPE + empty-SWA semantics):**
  - Validates full global layer coverage (`lv.is_global == Y.global`, all global layers present so prior-tenant KV cannot leak, SWA layers either all-covered or zero-covered), layer geometry (`head_dim`, `n_kv_heads`, context bounds), rejects `pos_offset > 0` or `captured_token_origin != 0` on local-SWA pages, rebases global keys in FP64 via `mk_rope_rebase_keys_f32` (`delta_pos = pos_offset - captured_token_origin`), packs global layers to native 4-bit `RotG4Gemma4` + exact BF16 sink/ring caches, and commits atomically on GPU (resetting active speculative/draft state).
  - Adds empty-SWA skip masking (`swa_skip_lo`, `swa_skip_hi`) to `launch_g4_attn_sl` (`src/gemma4_kernels.cu`) for both prefix (`pos_offset == 0`) and interior (`pos_offset > 0`) sparse spans so skipped sliding-window slots are never loaded or weighted (zero NaN/canary contamination, zero softmax dilution, zero overhead when `swa_skip_hi <= swa_skip_lo`).
- **Qwen4-35B-A3B (`MHSP` v1/v2 hybrid state + DFlash2/speculative rollback safety):**
  - Two-phase atomic injection (`EngineQwen4::inject_mongrel_kv`, exposed via `MONGRELKV_SIGNATURES` in `yskn_qwen4_abi.h` / `qwen4_native.py` preserving legacy ABI symbol counts), including `Qwen4EngineAdapter.prefill_logits` / `Qwen4Engine.prefill_logits` support for constrained JSON (`response_format`) and required-tool fallback paths.
  - Validates full geometry (`hidden`, `n_layers`, `n_qsa`, `n_gdn`, `n_kv_heads`, `head_dim`, `idx_hd`, `idx_kpool == 4`, `hc`, GDN dims, PLE `(ple_conv_k - 1) * ple_ngram == 9` & `ple_index`, `vocab`, per-row `is_qsa` type, and `pool_stride == 4`), maps wire rows directly by `layers_[layer_id].gdn_idx` / `qsa_idx` (safe under arbitrary non-ascending wire order), bounds-checks every `tok_hist` entry against `[0, V)`, and rejects `pos_offset != 0`, `captured_token_origin != 0`, and Looped-Qwen4 extra passes fail-closed.
  - Transposes GDN recurrent states `[NV, DV, DK] -> [NV, DK, DV]` and conv states `[3, 8192] -> [8192, 3]`, transposes PLE conv history `[9, 8192] -> [8192, 9]` + `ple_ctx2`, packs QSA KV into native `RotG4Qwen4` + rotated BF16 sink/ring or `BF16` mode, packs FP8 pooled indexer keys + running unpooled tail sum from the 64-entry indexer ring, and resets DFlash2 / frontier logits / staged verify state on commit.
- **Fail-closed security (`spec/SECURITY.md`) and prefix-cache isolation:**
  - Disabled by default; enabled only via opt-in `--enable-mongrel-kv-dir` (repeatable) and/or `--mongrel-kv-allow-inline`, plus optional `--mongrel-kv-hmac-key-file` and `--mongrel-kv-base-fingerprint` on both `serve` CLI parsers (`cli.py` and `qwen4_cli.py`).
  - Confined POSIX reads (`O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC`, component-wise symlink rejection, `S_ISREG` via `fstat`, bounded size caps up to 256 MiB for pages/`.raw` sidecars and 4 MiB for manifests), closed-schema strict JSON parsing (rejecting duplicate JSON keys, unknown keys, unsigned top-level aliases), CRC32/SHA-256 TOCTOU pinning, manifest HMAC-SHA256 with mandatory `.raw` `content_hash` + combined `checksum`, unconditional `system_prompt_sha256` verification, strict boolean `is_oscar_rv_folded` + `vo_basis_sha256` provenance, `enable_thinking == false` across all thinking/reasoning controls, pre-stream multimodal rejection, and fail-closed rejection on `--parallel` multi-stream serving.
  - Normative `mongrelkv:<sha256>` prefix-cache isolation salt in `ConvCache`, `Engine` (`yskn_reset` on tenant salt change for Gemma 4 / Qwen3.8), and `Qwen4Engine` (with `standard:` escaping for caller-supplied `mongrelkv:` salts, fail-closed rejection of non-empty `cache_salt` in `--parallel` multi-stream mode, refusal to cache sparse-SWA states, and pre-stream `prepare_checked` bounds validation on `pos_offset` and `n_tokens + len(prompt)`), plus zero hot-path overhead when disabled or absent.

### Target area / 対象領域

- [x] Python CLI / HTTP server / API dialects (`python/yasakani/`)
- [ ] Browser launcher / Quickstart (`quickstart/`)
- [x] Qwen4-35B-A3B engine — CUDA / ROCm HIP (`src/qwen4/`, `include/yskn_qwen4_abi.h`, `src/hip/qwen4/`)
- [x] Qwen3.8-27B / Gemma 4 31B / Inkling-2 Mini engine — CUDA / ROCm HIP (`src/`, `src/inkling2/`, `src/hip/`, `include/yskn_abi.h`)
- [ ] Tools / Converters / CI (`tools/`)
- [ ] Documentation (`docs/`, `README*.md`, `BUILDING.md`)

## Hardware & Build Environment Tested / 検証環境

- **OS & Python**: Linux x86_64 (Arch Linux), Python 3.14.10
- **GPU & VRAM**: NVIDIA GeForce RTX 5080 Laptop GPU (Blackwell SM120 / `120a`, 16 GB VRAM)
- **CUDA / ROCm / Compiler**: CUDA 13.5.79 (`nvcc -arch=sm_120` / `120a`), GCC & Clang (C11/C++17)

## Verification & Parity Checklist / 確認事項

- [x] `python3 -B -X utf8 tools/ci/run_ci.py --fast` passes locally (syntax, C99 ABI parity for `qwen4`/`yskn`/`ink2`/`v2`, cleanroom scan, version check, package check, quickstart bundle check). *(Note: under `--full`, 9 pre-existing tests requiring optional `tiktoken`/`tokenizers` packages fail in this base environment where `tiktoken`/`tokenizers` are not installed; all 1,678 runnable tests and all MongrelKV/ABI/conv-cache/safety-guard tests pass.)*
- [x] No regressions on untouched code paths, model families, or default flags
- [x] Native CUDA SM120 kernel & library verification:
  - `cmake --build build_sm120 --target yskn yskn_qwen4` (`bin/libyskn.so` + `bin/libyskn_qwen4.so`, SM120 / `120a`) — PASS.
  - `test_mongrelkv_gpu` (`nvcc -arch=sm_120`, executed on RTX 5080 Blackwell GPU): verified `launch_g4_attn_sl` empty-SWA `[0, 12)` and interior `[6, 18)` with BF16 NaN (`0x7FC0`) + canary poison inside skipped slots (exact match vs FP64 reference, zero NaN/Inf leak) and `launch_g4_attn_gl` 4-bit `RotG4Gemma4` + BF16 sink/ring + FP64 proportional RoPE — PASS.
  - Full-model `yasakani selfcheck` / live weight-pack inference: not run (no `.yskn`/`.yq4` weight packs installed locally; Qwen4 `inject_mongrel_kv` host packing/transposes and CUDA build verified, live Qwen4 weight-pack parity unverified on physical weights).
- [x] Comprehensive unit, sanitizer, conformance, and HTTP integration tests added and passing:
  - CMake ASan+LSan (`YSKN_BUILD_SANITIZER_TESTS=ON`): `ctest` 5/5 PASS (`test_engine35_lifetimes`, `test_gemma4_lifetimes`, `test_qwen4_lifetimes`, `test_ink2_lifetimes`, `test_mongrelkv_core` with real POSIX `mkfifo` + all official MongrelKV positive/negative/RoPE/HMAC/bound-bundle/salt/duplicate-key/5 MiB `.raw` fixtures).
  - Standalone GCC and Clang C11/C++17 `-Wall -Wextra -Werror -fsanitize=address,undefined` on `mongrelkv_codec.c` + `mongrelkv.cpp` + `test_mongrelkv_core.cpp` (with real `mkfifo`) — BOTH PASS (0 warnings, 0 sanitizer findings).
  - Python `pytest`: `test_mongrelkv.py` (10/10 PASS), `test_qwen4_pkg.py`, `test_qwen4_suppress.py`, `test_conv_cache.py`, `test_cpp_safety_guards.py` — 65 passed, 29 skipped, 12 subtests passed.

## Cleanroom & License / クリーンルーム・ライセンス確認

- [x] This contribution is my own cleanroom work (or properly attributed compatible third-party code) and I have the right to contribute it under the [Apache License 2.0](../LICENSE).
