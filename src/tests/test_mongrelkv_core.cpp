// SPDX-License-Identifier: Apache-2.0
// CPU unit, conformance, RoPE, security, and native YASAKANI RotG4/GDN/PLE/FP8-indexer parity tests.
#include "core/mongrelkv.hpp"
#include "kv/rotg4_codec.cuh"
#include "prim/bf16_math.cuh"
#include "prim/fwht.cuh"

#include <mongrelkv.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using nlohmann::json;
using namespace yskn::core;

namespace {

int g_failures = 0;

void fail(const std::string& msg) {
  ++g_failures;
  std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
}

#define CHECK(cond, msg)                                                                           \
  do {                                                                                             \
    if (!(cond)) fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + (msg));     \
  } while (0)

std::string to_hex_lower(const uint8_t* p, size_t n) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(n * 2, '\0');
  for (size_t i = 0; i < n; ++i) {
    out[i * 2] = kHex[p[i] >> 4];
    out[i * 2 + 1] = kHex[p[i] & 0xF];
  }
  return out;
}

std::string sha256_hex(const void* data, size_t len) {
  uint8_t dig[32] = {};
  mk_sha256(static_cast<const uint8_t*>(data), len, dig);
  return to_hex_lower(dig, 32);
}

bool read_all_bytes(const fs::path& p, std::vector<uint8_t>& out) {
  std::ifstream f(p, std::ios::binary);
  if (!f) return false;
  f.seekg(0, std::ios::end);
  const auto sz = f.tellg();
  if (sz < 0) return false;
  f.seekg(0, std::ios::beg);
  out.resize(static_cast<size_t>(sz));
  if (sz > 0) f.read(reinterpret_cast<char*>(out.data()), sz);
  return f.good() || f.eof();
}

void write_all_bytes(const fs::path& p, const void* data, size_t len) {
  fs::create_directories(p.parent_path());
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  f.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(len));
  CHECK(f.good(), "write_all_bytes failed: " + p.string());
}

void write_text(const fs::path& p, const std::string& text) {
  write_all_bytes(p, text.data(), text.size());
}

std::string b64_encode(const std::vector<uint8_t>& in) {
  static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((in.size() + 2) / 3) * 4);
  for (size_t i = 0; i < in.size(); i += 3) {
    uint32_t v = static_cast<uint32_t>(in[i]) << 16;
    if (i + 1 < in.size()) v |= static_cast<uint32_t>(in[i + 1]) << 8;
    if (i + 2 < in.size()) v |= static_cast<uint32_t>(in[i + 2]);
    out.push_back(kTab[(v >> 18) & 0x3F]);
    out.push_back(kTab[(v >> 12) & 0x3F]);
    out.push_back(i + 1 < in.size() ? kTab[(v >> 6) & 0x3F] : '=');
    out.push_back(i + 2 < in.size() ? kTab[v & 0x3F] : '=');
  }
  return out;
}

fs::path find_conformance_dir() {
  if (const char* env = std::getenv("MONGRELKV_CONFORMANCE_DIR")) {
    if (env[0] != '\0' && fs::is_directory(env)) return fs::path(env);
  }
  if (const char* env = std::getenv("MONGRELKV_DIR")) {
    fs::path p = fs::path(env) / "conformance";
    if (fs::is_directory(p)) return p;
  }
  const fs::path candidates[] = {
      fs::current_path().parent_path() / "mongrelkv" / "conformance",
      fs::current_path().parent_path().parent_path() / "mongrelkv" / "conformance",
  };
  for (const fs::path& c : candidates) {
    if (fs::is_directory(c)) return c;
  }
  return {};
}

// Reference inverse 256-dim FWHT + sign un-flip matching yskn::kv::RotG4Gemma4 / RotG4Qwen4.
template <typename SignPolicy>
void inv_rotate_256(float x[256]) {
  yskn::prim::fwht_host<256>(x);
  for (int d = 0; d < 256; ++d) x[d] *= SignPolicy::sign(d);
}

void test_native_packers_and_transposes() {
  std::string err;

  // 1. Gemma 4 512-dim RotG4 + exact un-rotated BF16 sidecar parity
  {
    float src[512];
    for (int d = 0; d < 512; ++d) src[d] = std::sin(0.09f * static_cast<float>(d + 1)) * 1.4f;
    uint8_t pay[256] = {};
    uint16_t scl[8] = {};
    uint16_t bf[512] = {};
    CHECK(mongrelkv_pack_gemma4_rotg4_512(src, pay, scl, bf, err), "gemma4 rotg4 pack: " + err);

    for (int d = 0; d < 512; ++d) {
      const float back = yskn::prim::bf16_to_f32(bf[d]);
      CHECK(std::fabs(back - src[d]) <= 1.2e-2f, "gemma4 exact un-rotated BF16 sink/ring mismatch");
    }
    double mse = 0.0, ref_e = 0.0;
    for (int half = 0; half < 2; ++half) {
      uint64_t hdr = 0;
      std::memcpy(&hdr, scl + half * 4, sizeof(hdr));
      float dec[256] = {};
      yskn::kv::RotG4Gemma4::decode_row_host(pay + half * 128, hdr, dec);
      inv_rotate_256<yskn::kv::LegacySignHash>(dec);
      for (int d = 0; d < 256; ++d) {
        const double diff = static_cast<double>(dec[d]) - static_cast<double>(src[half * 256 + d]);
        mse += diff * diff;
        ref_e += static_cast<double>(src[half * 256 + d]) * static_cast<double>(src[half * 256 + d]);
      }
    }
    const double rel_l2 = std::sqrt(mse / ref_e);
    CHECK(rel_l2 < 0.14, "gemma4 rotg4 roundtrip rel L2 too high: " + std::to_string(rel_l2));

    // Non-finite input must fail closed
    src[17] = std::numeric_limits<float>::quiet_NaN();
    CHECK(!mongrelkv_pack_gemma4_rotg4_512(src, pay, scl, bf, err), "gemma4 rotg4 must reject NaN");
  }

  // 2. Qwen4 256-dim RotG4 + exact FWHT-rotated BF16 sidecar parity + BF16 mode
  {
    float src[256];
    for (int d = 0; d < 256; ++d) src[d] = std::cos(0.13f * static_cast<float>(d + 1)) * 1.2f;
    uint8_t pay[128] = {};
    uint64_t scl = 0;
    uint16_t rot_bf[256] = {};
    CHECK(mongrelkv_pack_qwen4_rotg4_256(src, pay, scl, rot_bf, err), "qwen4 rotg4 pack: " + err);

    // Un-rotate rot_bf and verify near-exact BF16 recovery of src!
    float rot_back[256];
    for (int d = 0; d < 256; ++d) rot_back[d] = yskn::prim::bf16_to_f32(rot_bf[d]);
    inv_rotate_256<yskn::kv::Qwen4SignHash>(rot_back);
    double max_bf_err = 0.0;
    for (int d = 0; d < 256; ++d) {
      max_bf_err = std::max(max_bf_err, std::fabs(static_cast<double>(rot_back[d]) - static_cast<double>(src[d])));
    }
    CHECK(max_bf_err < 2.5e-2, "qwen4 rotated BF16 sidecar inv-FWHT error too high: " + std::to_string(max_bf_err));

    // Decode 4-bit RotG4 payload via RotG4Qwen4::decode_row_host and inv-rotate
    float dec[256] = {};
    yskn::kv::RotG4Qwen4::decode_row_host(pay, scl, dec);
    inv_rotate_256<yskn::kv::Qwen4SignHash>(dec);
    double mse = 0.0, ref_e = 0.0;
    for (int d = 0; d < 256; ++d) {
      const double diff = static_cast<double>(dec[d]) - static_cast<double>(src[d]);
      mse += diff * diff;
      ref_e += static_cast<double>(src[d]) * static_cast<double>(src[d]);
    }
    CHECK(std::sqrt(mse / ref_e) < 0.16, "qwen4 rotg4 roundtrip rel L2 too high");

    uint16_t plain_bf[256] = {};
    CHECK(mongrelkv_pack_qwen4_bf16_256(src, plain_bf, err), "qwen4 bf16 pack: " + err);
    for (int d = 0; d < 256; ++d) {
      CHECK(std::fabs(yskn::prim::bf16_to_f32(plain_bf[d]) - src[d]) < 1.5e-2f, "qwen4 bf16 value mismatch");
    }
  }

  // 3. Qwen4 FP8-E4M3 indexer row packer + circular 64-entry ring tail sum extraction
  {
    float idx_row[128];
    for (int d = 0; d < 128; ++d) idx_row[d] = std::sin(0.17f * static_cast<float>(d + 1)) * 3.0f;
    uint8_t fp8[128] = {};
    float sc = 0.0f;
    CHECK(mongrelkv_pack_qwen4_idx_fp8_128(idx_row, fp8, sc, err), "qwen4 idx fp8 pack: " + err);
    CHECK(sc > 0.0f && std::isfinite(sc), "qwen4 idx fp8 scale finite positive");
    for (int d = 0; d < 128; ++d) CHECK((fp8[d] & 0x7Fu) != 0x7Fu, "qwen4 idx fp8 must not emit NaN");

    // Circular 64-entry wrap test: n_pos = 67, pool_stride = 4 -> rem = 3, positions 64, 65, 66 -> ring slots 0, 1, 2!
    constexpr uint32_t kHd = 8;
    std::vector<float> ring(64u * kHd, 0.0f);
    for (uint32_t s = 0; s < 64u; ++s) {
      for (uint32_t d = 0; d < kHd; ++d) ring[s * kHd + d] = static_cast<float>(s + 1u) * 10.0f + static_cast<float>(d);
    }
    std::vector<float> tail_k;
    int32_t tail_pos0 = -1, tail_len = -1;
    CHECK(mongrelkv_extract_qwen4_idx_tail(ring, 67u, 4u, kHd, tail_k, tail_pos0, tail_len, err),
          "qwen4 idx tail wrap: " + err);
    CHECK(tail_pos0 == 64 && tail_len == 3, "qwen4 idx tail pos0/len wrap");
    for (uint32_t d = 0; d < kHd; ++d) {
      const float expect = (10.0f + d) + (20.0f + d) + (30.0f + d);  // ring slots 0, 1, 2
      CHECK(std::fabs(tail_k[d] - expect) < 1e-6f, "qwen4 idx tail running sum wrap mismatch");
    }
    // Exact multiple n_pos = 64 -> rem = 0, tail_k all zeros
    CHECK(mongrelkv_extract_qwen4_idx_tail(ring, 64u, 4u, kHd, tail_k, tail_pos0, tail_len, err),
          "qwen4 idx tail exact multiple: " + err);
    CHECK(tail_pos0 == 64 && tail_len == 0, "qwen4 idx tail exact multiple pos0/len");
    for (float v : tail_k) CHECK(v == 0.0f, "qwen4 idx tail exact multiple must be zero");
  }

  // 4. Qwen4 GDN [NV,DV,DK]->[NV,DK,DV], GDN conv [3,C]->[C,3], PLE conv [9,C]->[C,9]
  {
    const size_t nv = 3, dv = 4, dk = 5;
    std::vector<float> src(nv * dv * dk), dst(nv * dk * dv);
    for (size_t h = 0; h < nv; ++h)
      for (size_t j = 0; j < dv; ++j)
        for (size_t i = 0; i < dk; ++i)
          src[(h * dv + j) * dk + i] = static_cast<float>(h * 1000 + j * 100 + i);
    CHECK(mongrelkv_mhsp_gdn_state_to_qwen4(src.data(), nv, dv, dk, dst.data(), err), "gdn state transpose: " + err);
    for (size_t h = 0; h < nv; ++h)
      for (size_t i = 0; i < dk; ++i)
        for (size_t j = 0; j < dv; ++j)
          CHECK(dst[(h * dk + i) * dv + j] == static_cast<float>(h * 1000 + j * 100 + i), "gdn state element mismatch");

    const size_t k_rows = 3, ch = 16;
    std::vector<float> csrc(k_rows * ch), cdst(ch * k_rows);
    for (size_t r = 0; r < k_rows; ++r)
      for (size_t c = 0; c < ch; ++c) csrc[r * ch + c] = static_cast<float>(r * 100 + c);
    CHECK(mongrelkv_mhsp_gdn_conv_to_qwen4(csrc.data(), k_rows, ch, cdst.data(), err), "gdn conv transpose: " + err);
    for (size_t c = 0; c < ch; ++c)
      for (size_t r = 0; r < k_rows; ++r)
        CHECK(cdst[c * k_rows + r] == static_cast<float>(r * 100 + c), "gdn conv element mismatch");

    const size_t prows = 9, pch = 12;
    std::vector<float> psrc(prows * pch), pdst(pch * prows);
    for (size_t r = 0; r < prows; ++r)
      for (size_t c = 0; c < pch; ++c) psrc[r * pch + c] = static_cast<float>(r * 100 + c);
    CHECK(mongrelkv_mhsp_ple_conv_to_qwen4(psrc.data(), prows, pch, pdst.data(), err), "ple conv transpose: " + err);
    for (size_t c = 0; c < pch; ++c)
      for (size_t r = 0; r < prows; ++r)
        CHECK(pdst[c * prows + r] == static_cast<float>(r * 100 + c), "ple conv element mismatch");
  }
}

void test_official_conformance(const fs::path& conf_dir) {
  std::vector<uint8_t> vec_bytes;
  CHECK(read_all_bytes(conf_dir / "vectors.json", vec_bytes), "read conformance/vectors.json");
  const json vjson = json::parse(vec_bytes.begin(), vec_bytes.end());

  // 1. Positive MKKV / MHSP / CHSP vectors
  MongrelKvConfig cfg;
  cfg.allowed_dirs.push_back(conf_dir.string());

  for (const json& vec : vjson.at("positive")) {
    const std::string id = vec.at("id").get<std::string>();
    const std::string fmt = vec.at("format").get<std::string>();
    const std::string rel = vec.at("path").get<std::string>();
    const std::string exp_sha = vec.at("sha256").get<std::string>();
    const uint32_t exp_crc = vec.at("crc32").get<uint32_t>();

    MongrelKvRequest req;
    req.page_path = rel;
    req.expected_sha256_hex = exp_sha;
    req.expected_crc32 = exp_crc;
    StagedMongrelKv staged;
    std::string err;

    if (fmt == "CHSP") {
      CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "CHSP must fail closed on YASAKANI: " + id);
      CHECK(err.find("unsupported architecture") != std::string::npos, "CHSP error should state unsupported architecture");
      continue;
    }

    CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "positive load failed (" + id + "): " + err);
    CHECK(staged.page_sha256_hex == exp_sha, "SHA-256 mismatch: " + id);
    CHECK(staged.crc32 == exp_crc, "CRC32 mismatch: " + id);

    if (fmt == "MKKV") {
      CHECK(staged.format == MK_FORMAT_MKKV, "format MKKV: " + id);
      if (vec.contains("layers")) {
        const auto& exp_layers = vec.at("layers");
        CHECK(staged.mkkv.layers.size() == exp_layers.size(), "MKKV layer count: " + id);
        for (size_t i = 0; i < staged.mkkv.layers.size(); ++i) {
          const auto& lv = staged.mkkv.layers[i];
          const std::string k_sha = sha256_hex(lv.k_f32.data(), lv.k_f32.size() * sizeof(float));
          const std::string v_sha = sha256_hex(lv.v_f32.data(), lv.v_f32.size() * sizeof(float));
          CHECK(k_sha == exp_layers[i].at("k_f32_le_sha256").get<std::string>(), "MKKV K FP32 SHA mismatch: " + id);
          CHECK(v_sha == exp_layers[i].at("v_f32_le_sha256").get<std::string>(), "MKKV V FP32 SHA mismatch: " + id);
        }
      }
    } else if (fmt == "MHSP") {
      CHECK(staged.format == MK_FORMAT_MHSP, "format MHSP: " + id);
      CHECK(staged.mhsp.envelope.n_pos == vec.at("n_pos").get<uint32_t>(), "MHSP n_pos: " + id);
      if (vec.contains("ple_conv_f32_le_sha256")) {
        const std::string ple_sha = sha256_hex(staged.mhsp.ple_conv.data(), staged.mhsp.ple_conv.size() * sizeof(float));
        CHECK(ple_sha == vec.at("ple_conv_f32_le_sha256").get<std::string>(), "MHSP ple_conv SHA mismatch: " + id);
      }
      if (vec.contains("gdn_layer0_state_f32_le_sha256")) {
        for (const auto& lr : staged.mhsp.layers) {
          if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN && !lr.gdn_state.empty()) {
            const std::string gsha = sha256_hex(lr.gdn_state.data(), lr.gdn_state.size() * sizeof(float));
            CHECK(gsha == vec.at("gdn_layer0_state_f32_le_sha256").get<std::string>(), "MHSP gdn0 SHA mismatch: " + id);
            break;
          }
        }
      }
    }
  }

  // 2. Negative vectors: EVERY negative fixture MUST fail closed
  for (const json& vec : vjson.at("negative")) {
    const std::string id = vec.at("id").get<std::string>();
    MongrelKvRequest req;
    req.page_path = vec.at("path").get<std::string>();
    StagedMongrelKv staged;
    std::string err;
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "negative fixture MUST fail closed: " + id);
  }
  if (vjson.contains("negative_security")) {
    for (const json& vec : vjson.at("negative_security")) {
      if (vec.at("id").get<std::string>() == "corrupt_crc32") {
        MongrelKvRequest req;
        req.page_path = vec.at("page_path").get<std::string>();
        req.expected_crc32 = vec.at("expected_crc32").get<uint32_t>();
        StagedMongrelKv staged;
        std::string err;
        CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "corrupt_crc32 must fail closed");
      }
    }
  }

  // 3. Official FP64 RoPE vectors + unrotated exact preservation + §6 fail-closed guards
  for (const json& vec : vjson.at("rope")) {
    const std::string id = vec.at("id").get<std::string>();
    const std::string style_s = vec.at("style").get<std::string>();
    const mk_rope_style_t style = style_s == "gemma4_proportional" ? MK_ROPE_PROPORTIONAL
                                : style_s == "neox"                ? MK_ROPE_NEOX
                                                                   : MK_ROPE_NORM;
    std::vector<uint8_t> in_b, exp_b;
    CHECK(read_all_bytes(conf_dir / vec.at("input_f32_path").get<std::string>(), in_b), "read rope in: " + id);
    CHECK(read_all_bytes(conf_dir / vec.at("expected_f32_path").get<std::string>(), exp_b), "read rope exp: " + id);
    const size_t n_floats = in_b.size() / sizeof(float);
    std::vector<float> orig(n_floats), exp_f(n_floats);
    std::memcpy(orig.data(), in_b.data(), in_b.size());
    std::memcpy(exp_f.data(), exp_b.data(), exp_b.size());

    StagedMkkvPage sp;
    sp.n_tokens = vec.at("n_vectors").get<uint32_t>();
    sp.n_kv_heads = 1;
    sp.captured_token_origin = 0;
    StagedMkkvLayer sl;
    sl.layer_id = 5;
    sl.head_dim = vec.at("head_dim").get<uint16_t>();
    sl.is_global = true;
    sl.k_f32 = orig;
    sl.v_f32 = orig;
    sp.layers.push_back(std::move(sl));

    std::string err;
    const int64_t delta = vec.at("delta_pos").get<int64_t>();
    CHECK(mongrelkv_rebase_mkkv_rope(sp, delta, style, vec.at("rope_dim").get<size_t>(),
                                     vec.at("rope_base").get<double>(), vec.at("freq_scale").get<double>(),
                                     false, 0.0, err),
          "RoPE rebase failed (" + id + "): " + err);
    double max_err = 0.0;
    for (size_t i = 0; i < n_floats; ++i) {
      max_err = std::max(max_err, std::fabs(static_cast<double>(sp.layers[0].k_f32[i]) - static_cast<double>(exp_f[i])));
    }
    CHECK(max_err < vec.at("max_abs_tol").get<double>(), "RoPE max_err too large (" + id + "): " + std::to_string(max_err));

    const size_t hd = vec.at("head_dim").get<size_t>();
    for (const json& rng : vec.at("unrotated_exact_ranges")) {
      const size_t lo = rng[0].get<size_t>(), hi = rng[1].get<size_t>();
      for (uint32_t v = 0; v < sp.n_tokens; ++v) {
        for (size_t d = lo; d < hi; ++d) {
          uint32_t b0 = 0, b1 = 0;
          std::memcpy(&b0, &orig[v * hd + d], 4);
          std::memcpy(&b1, &sp.layers[0].k_f32[v * hd + d], 4);
          CHECK(b0 == b1, "unrotated RoPE dim mutated: " + id);
        }
      }
    }

    // §6 guards: local SWA, post-RoPE K-norm, YaRN ext_factor != 0 must fail closed on delta_pos != 0
    StagedMkkvPage local_p = sp;
    local_p.has_local_swa_layers = true;
    CHECK(!mongrelkv_rebase_mkkv_rope(local_p, 8, style, vec.at("rope_dim").get<size_t>(),
                                      vec.at("rope_base").get<double>(), 1.0, false, 0.0, err),
          "local SWA delta != 0 must fail closed");
    CHECK(!mongrelkv_rebase_mkkv_rope(sp, 8, style, vec.at("rope_dim").get<size_t>(),
                                      vec.at("rope_base").get<double>(), 1.0, true, 0.0, err),
          "k_norm_after_rope delta != 0 must fail closed");
    CHECK(!mongrelkv_rebase_mkkv_rope(sp, 8, style, vec.at("rope_dim").get<size_t>(),
                                      vec.at("rope_base").get<double>(), 1.0, false, 1.0, err),
          "YaRN ext_factor != 0 delta != 0 must fail closed");
  }

  // 4. Security: golden HMAC, cache_salt_golden, bound bundle
  const json& sec = vjson.at("security");
  if (sec.contains("cache_salt_golden")) {
    const json& cs = sec.at("cache_salt_golden");
    std::vector<std::string> shas;
    for (const json& d : cs.at("page_sha256s")) shas.push_back(d.get<std::string>());
    const std::string got = mongrelkv_compute_cache_salt(
        cs.at("tenant_id").get<std::string>(), cs.at("pos_offset").get<uint32_t>(),
        cs.at("system_prompt_sha256").get<std::string>(), cs.at("base_fingerprint").get<std::string>(), shas);
    CHECK(got == cs.at("expected_salt").get<std::string>(), "cache_salt_golden mismatch: got=" + got);
  }
  {
    const json& hg = sec.at("hmac_golden");
    std::vector<uint8_t> mf_bytes;
    CHECK(read_all_bytes(conf_dir / hg.at("manifest_path").get<std::string>(), mf_bytes), "read golden_manifest.json");
    const std::string key = hg.at("hmac_key_utf8").get<std::string>();
    CHECK(mk_verify_manifest_json_hmac(mf_bytes.data(), mf_bytes.size(),
                                       reinterpret_cast<const uint8_t*>(key.data()), key.size()) == MK_OK,
          "golden HMAC verify failed");
  }
  {
    const json& bb = sec.at("bound_bundle");
    const fs::path tmp_key = fs::temp_directory_path() / "yskn_mk_bundle_hmac_key.txt";
    write_text(tmp_key, bb.at("hmac_key_utf8").get<std::string>() + "\n");

    MongrelKvConfig bcfg;
    bcfg.allowed_dirs.push_back(conf_dir.string());
    bcfg.hmac_key_file = tmp_key.string();
    bcfg.base_fingerprint_file = (conf_dir / bb.at("base_fingerprint_path").get<std::string>()).string();

    MongrelKvRequest req;
    req.page_path = bb.at("page_path").get<std::string>();
    req.manifest_path = bb.at("manifest_path").get<std::string>();
    req.expected_sha256_hex = bb.at("expected_page_sha256").get<std::string>();
    req.expected_crc32 = bb.at("expected_crc32").get<uint32_t>();
    req.expected_system_prompt_sha256 = bb.at("expected_system_prompt_sha256").get<std::string>();
    req.expected_is_oscar_rv_folded = bb.at("expected_is_oscar_rv_folded").get<bool>();
    StagedMongrelKv staged;
    std::string err;
    fs::permissions(tmp_key, fs::perms::owner_read | fs::perms::owner_write | fs::perms::group_read | fs::perms::others_read,
                    fs::perm_options::replace);
    CHECK(!mongrelkv_load_and_stage(bcfg, req, staged, err), "group/world-readable HMAC key file must fail closed");
    fs::permissions(tmp_key, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace);
    CHECK(mongrelkv_load_and_stage(bcfg, req, staged, err), "bound bundle load failed: " + err);

    MongrelKvRequest bad_sys = req;
    bad_sys.expected_system_prompt_sha256 = std::string(64, '0');
    CHECK(!mongrelkv_load_and_stage(bcfg, bad_sys, staged, err), "wrong system_prompt_sha256 must fail closed");

    MongrelKvRequest bad_fold = req;
    bad_fold.expected_is_oscar_rv_folded = !bb.at("expected_is_oscar_rv_folded").get<bool>();
    CHECK(!mongrelkv_load_and_stage(bcfg, bad_fold, staged, err), "mismatched is_oscar_rv_folded must fail closed");

    std::error_code ec;
    fs::remove(tmp_key, ec);
  }
}

void test_security_adversarial(const fs::path& conf_dir) {
  const fs::path tmp = fs::temp_directory_path() / "yskn_mongrelkv_sec_test";
  std::error_code ec;
  fs::remove_all(tmp, ec);
  const fs::path allowed = tmp / "allowed";
  const fs::path outside = tmp / "outside";
  fs::create_directories(allowed / "sub");
  fs::create_directories(outside);

  std::vector<uint8_t> valid_mkkv;
  CHECK(read_all_bytes(conf_dir / "positive" / "mkkv_v2_mixed_l23q8_restq4.mkkv", valid_mkkv),
        "read mkkv_v2_mixed_l23q8_restq4.mkkv");
  write_all_bytes(allowed / "good.mkkv", valid_mkkv.data(), valid_mkkv.size());
  write_all_bytes(outside / "secret.mkkv", valid_mkkv.data(), valid_mkkv.size());

  // 1. Disabled by default & opt-in inline
  {
    MongrelKvConfig cfg;
    MongrelKvRequest req;
    req.page_path = "good.mkkv";
    StagedMongrelKv staged;
    std::string err;
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "empty allowlist must fail closed");

    req.page_path.clear();
    req.inline_b64 = b64_encode(valid_mkkv);
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "inline disabled by default must fail closed");
    cfg.allow_inline = true;
    CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "opt-in inline failed: " + err);
  }

  // 2. Traversal, absolute, NUL, directory, leaf symlink, intermediate dir symlink
  {
    fs::create_symlink(outside / "secret.mkkv", allowed / "leaf_sym.mkkv");
    fs::create_symlink(outside, allowed / "dir_sym");
    MongrelKvConfig cfg;
    cfg.allowed_dirs.push_back(allowed.string());
    StagedMongrelKv staged;
    std::string err;
    for (const std::string& bad : {std::string("../outside/secret.mkkv"), (outside / "secret.mkkv").string(),
                                   std::string("good.mkkv\0extra", 15), std::string("sub"),
                                   std::string("leaf_sym.mkkv"), std::string("dir_sym/secret.mkkv")}) {
      MongrelKvRequest req;
      req.page_path = bad;
      CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "adversarial path must fail closed");
    }
  }

  // 3. Optional POSIX FIFO non-blocking test (via MONGRELKV_TEST_FIFO)
  if (const char* fifo_env = std::getenv("MONGRELKV_TEST_FIFO"); fifo_env != nullptr && fifo_env[0] != '\0') {
    fs::path fp(fifo_env);
    MongrelKvConfig cfg;
    cfg.allowed_dirs.push_back(fp.parent_path().string());
    MongrelKvRequest req;
    req.page_path = fp.filename().string();
    StagedMongrelKv staged;
    std::string err;
    CHECK(!mongrelkv_load_and_stage(cfg, req, staged, err), "POSIX FIFO must fail closed non-blocking");
  }

  // 4. Strict booleans, manifest-less bypass, TOCTOU, salt escaping, > 4 MiB .raw sidecar
  {
    MongrelKvBaseFingerprint bfp;
    std::string err;
    CHECK(!mongrelkv_parse_base_fingerprint_json(
              "{\"schema\":\"mindfall.base_vo_fingerprint.v2\",\"vo_basis_sha256\":\"" + std::string(64, 'a') +
                  "\",\"is_oscar_rv_folded\":\"false\"}",
              bfp, err),
          "non-boolean is_oscar_rv_folded must fail closed");

    auto make_canon_mf = [](const std::string& extra, const std::string& chash = "", const std::string& csum = "") {
      std::string s =
          "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
          "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1700000000,"
          "\"valid_to_ts\":1900000000,\"content_hash\":\"" + chash + "\",\"source_byte_ranges\":[[0,1]],"
          "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
          "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
          "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
          "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
          "\"position_contract\":\"rope_delta\",\"payload_reference\":\"bigraw.mkkv\","
          "\"checksum\":\"" + csum + "\"";
      if (!extra.empty()) s += "," + extra;
      s += "}";
      return s;
    };

    MongrelKvManifest mf;
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":true"), mf, err),
          "enable_thinking=true must fail");
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":1"), mf, err),
          "enable_thinking=1 must fail");
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":false,\"enable_thinking\":false"), mf, err),
          "duplicate JSON keys must fail closed");
    CHECK(!mongrelkv_parse_manifest_json(make_canon_mf("\"vo_basis_sha256\":\"" + std::string(64, 'c') + "\""), mf, err),
          "unsigned top-level vo_basis_sha256 alias must fail closed");
    CHECK(mongrelkv_parse_manifest_json(make_canon_mf("\"enable_thinking\":false"), mf, err),
          "canonical manifest should parse: " + err);

    CHECK(mongrelkv_escape_standard_cache_salt("tenant-a") == "tenant-a", "plain salt preserved");
    CHECK(mongrelkv_escape_standard_cache_salt("mongrelkv:forged") == "standard:mongrelkv:forged",
          "caller mongrelkv: prefix must be escaped");
    {
      const std::string nul_forged("mongrelkv:forged\0tail", 21);
      const std::string esc = mongrelkv_escape_standard_cache_salt(nul_forged);
      CHECK(esc.rfind("standard:mongrelkv:", 0) == 0 && esc.size() == nul_forged.size() + 9u,
            "embedded-NUL mongrelkv: salt must be escaped without truncation");
    }

    // Hybrid MHSP: enable_thinking != 0 AND manifest<->envelope n_pos/family mismatch MUST fail closed!
    std::vector<uint8_t> valid_mhsp;
    CHECK(read_all_bytes(conf_dir / "positive" / "mhsp_v1.mhsp", valid_mhsp), "read mhsp_v1.mhsp");
    {
      std::vector<uint8_t> bad_th = valid_mhsp;
      if (bad_th.size() > 226u) bad_th[226u] = 1u;
      StagedMongrelKv st_th;
      CHECK(!mongrelkv_stage_wire_bytes(bad_th.data(), bad_th.size(), 0, 0, st_th, err),
            "MHSP enable_thinking != 0 must fail closed");
    }
    {
      write_all_bytes(allowed / "hyb_bad.mhsp", valid_mhsp.data(), valid_mhsp.size());
      write_text(allowed / "hyb_bad.manifest.json",
                 "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
                 "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":1,\"valid_to_ts\":0,"
                 "\"content_hash\":\"\",\"source_byte_ranges\":[],\"tokenizer_fingerprint\":\"\",\"token_ids\":[],"
                 "\"byte_token_map\":[],\"embedder_fingerprint\":\"none\",\"representation_kind\":\"hybrid_state_page\","
                 "\"model_fingerprint\":\"\",\"adapter_fingerprint\":null,\"layer_set\":[0],\"shape\":[1],"
                 "\"dtype\":\"f16\",\"quantization\":\"f16\",\"position_contract\":\"full_prefix\","
                 "\"payload_reference\":\"hyb_bad.mhsp\",\"checksum\":\"\",\"n_pos\":999999}");
      MongrelKvConfig hcfg;
      hcfg.allowed_dirs.push_back(allowed.string());
      MongrelKvRequest hreq;
      hreq.page_path = "hyb_bad.mhsp";
      StagedMongrelKv hst;
      CHECK(!mongrelkv_load_and_stage(hcfg, hreq, hst, err), "hybrid manifest n_pos mismatch must fail closed");
    }

    // > 4 MiB .raw sidecar must succeed under 256 MiB ceiling
    write_all_bytes(allowed / "bigraw.mkkv", valid_mkkv.data(), valid_mkkv.size());
    std::vector<uint8_t> raw5m(5u * 1024u * 1024u, 0x3Cu);
    write_all_bytes(allowed / "bigraw.raw", raw5m.data(), raw5m.size());
    uint8_t cdig[32] = {};
    CHECK(mk_combined_page_checksum(raw5m.data(), raw5m.size(), valid_mkkv.data(), valid_mkkv.size(), cdig) == MK_OK,
          "combined checksum 5 MiB");
    write_text(allowed / "bigraw.manifest.json",
               make_canon_mf("\"enable_thinking\":false", sha256_hex(raw5m.data(), raw5m.size()),
                             to_hex_lower(cdig, 32)));
    MongrelKvConfig cfg;
    cfg.allowed_dirs.push_back(allowed.string());
    MongrelKvRequest req;
    req.page_path = "bigraw.mkkv";
    req.manifest_path = "bigraw.manifest.json";
    StagedMongrelKv staged;
    CHECK(mongrelkv_load_and_stage(cfg, req, staged, err), "5 MiB .raw sidecar must load: " + err);

    // Manifest valid_from_ts / valid_to_ts enforcement on C++ load path (0 = unbounded)
    auto make_ts_mf = [](int64_t vfrom, int64_t vto) {
      return "{\"memory_id\":1,\"revision_id\":1,\"parent_id\":null,\"lineage_id\":1,\"principal_scope\":[1,1],"
             "\"policy_generation\":1,\"transaction_generation\":1,\"valid_from_ts\":" +
             std::to_string(vfrom) + ",\"valid_to_ts\":" + std::to_string(vto) +
             ",\"content_hash\":\"\",\"source_byte_ranges\":[[0,1]],"
             "\"tokenizer_fingerprint\":\"tok\",\"token_ids\":[1],\"byte_token_map\":[[0,0]],"
             "\"embedder_fingerprint\":\"none\",\"representation_kind\":\"mongrel_kv\","
             "\"model_fingerprint\":\"mod\",\"adapter_fingerprint\":null,\"layer_set\":[5],"
             "\"shape\":[1,1,1],\"dtype\":\"mixed_v2\",\"quantization\":\"mixed_v2\","
             "\"position_contract\":\"rope_delta\",\"payload_reference\":\"ts_page.mkkv\",\"checksum\":\"\"}";
    };
    write_all_bytes(allowed / "ts_page.mkkv", valid_mkkv.data(), valid_mkkv.size());
    MongrelKvRequest ts_req;
    ts_req.page_path = "ts_page.mkkv";
    write_text(allowed / "ts_page.manifest.json", make_ts_mf(1, 1000));
    CHECK(!mongrelkv_load_and_stage(cfg, ts_req, staged, err), "expired valid_to_ts must fail closed");
    write_text(allowed / "ts_page.manifest.json", make_ts_mf(4102444800LL, 0));
    CHECK(!mongrelkv_load_and_stage(cfg, ts_req, staged, err), "future valid_from_ts must fail closed");
    write_text(allowed / "ts_page.manifest.json", make_ts_mf(1, 0));
    CHECK(mongrelkv_load_and_stage(cfg, ts_req, staged, err),
          "unbounded valid_to_ts == 0 must succeed: " + err);
  }

  fs::remove_all(tmp, ec);
}

void test_gemma4_coverage_and_qwen4_slot_indexing() {
  std::string err;

  // [P0-1] Gemma 4 coverage & is_global symmetry
  {
    const std::vector<bool> sched = {false, true, false, true};  // 2 SWA (0, 2), 2 global (1, 3)
    auto make_layer = [](uint16_t lid, bool is_gl, uint16_t hd) {
      StagedMkkvLayer l;
      l.layer_id = lid;
      l.is_global = is_gl;
      l.head_dim = hd;
      return l;
    };
    bool any_swa = false, any_uncov_swa = false;

    // Valid sparse global-only (all global covered, zero SWA)
    StagedMkkvPage ok_sparse;
    ok_sparse.n_kv_heads = 4;
    ok_sparse.layers = {make_layer(1, true, 512), make_layer(3, true, 512)};
    CHECK(mongrelkv_validate_gemma4_coverage(ok_sparse, sched, 4, 512, 16, 256, any_swa, any_uncov_swa, err),
          "full global sparse should pass: " + err);
    CHECK(!any_swa && any_uncov_swa, "sparse flags mismatch");

    // Incomplete global coverage (only layer 1, missing layer 3) -> MUST FAIL
    StagedMkkvPage inc_global;
    inc_global.n_kv_heads = 4;
    inc_global.layers = {make_layer(1, true, 512)};
    CHECK(!mongrelkv_validate_gemma4_coverage(inc_global, sched, 4, 512, 16, 256, any_swa, any_uncov_swa, err),
          "incomplete global coverage must fail closed");

    // is_global mismatch (layer 1 marked is_global=false) -> MUST FAIL
    StagedMkkvPage bad_flag;
    bad_flag.n_kv_heads = 4;
    bad_flag.layers = {make_layer(1, false, 512), make_layer(3, true, 512)};
    CHECK(!mongrelkv_validate_gemma4_coverage(bad_flag, sched, 4, 512, 16, 256, any_swa, any_uncov_swa, err),
          "mismatched is_global flag must fail closed");

    // Partial SWA coverage (all global + only 1 of 2 SWA layers) -> MUST FAIL
    StagedMkkvPage partial_swa;
    partial_swa.n_kv_heads = 4;
    partial_swa.layers = {make_layer(0, false, 256), make_layer(1, true, 512), make_layer(3, true, 512)};
    CHECK(!mongrelkv_validate_gemma4_coverage(partial_swa, sched, 4, 512, 4, 256, any_swa, any_uncov_swa, err),
          "partial SWA coverage must fail closed");

    // Full coverage (all global + all SWA) -> PASS with any_swa=true, any_uncov_swa=false
    StagedMkkvPage full_cov;
    full_cov.n_kv_heads = 4;
    full_cov.layers = {make_layer(0, false, 256), make_layer(1, true, 512), make_layer(2, false, 256),
                       make_layer(3, true, 512)};
    CHECK(mongrelkv_validate_gemma4_coverage(full_cov, sched, 4, 512, 4, 256, any_swa, any_uncov_swa, err),
          "full global+SWA coverage should pass: " + err);
    CHECK(any_swa && !any_uncov_swa, "full coverage flags mismatch");
  }

  // [P0-2] Qwen4 MHSP reversed-order layer slot indexing & tok_hist bounds
  {
    const std::vector<int> gdn_idx = {0, -1, 1, -1};  // layers 0, 2 -> GDN slots 0, 1
    const std::vector<int> qsa_idx = {-1, 0, -1, 1};  // layers 1, 3 -> QSA slots 0, 1
    auto make_row = [](uint16_t lid, uint8_t ltype) {
      StagedMhspLayer lr;
      lr.row.layer_id = lid;
      lr.row.layer_type = ltype;
      return lr;
    };

    // Reversed wire order: layers [3(QSA), 2(GDN), 1(QSA), 0(GDN)]
    StagedMhspPage rev;
    rev.tok_hist = {0, 17, 99};
    rev.layers = {
        make_row(3, MK_MHSP_LAYER_TYPE_QSA),
        make_row(2, MK_MHSP_LAYER_TYPE_GDN),
        make_row(1, MK_MHSP_LAYER_TYPE_QSA),
        make_row(0, MK_MHSP_LAYER_TYPE_GDN),
    };
    std::vector<const StagedMhspLayer*> gdn_by_slot, qsa_by_slot;
    CHECK(mongrelkv_index_qwen4_mhsp_layers(rev, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "reversed wire order must map to exact gdn_idx/qsa_idx slots: " + err);
    CHECK(gdn_by_slot.size() == 2u && gdn_by_slot[0]->row.layer_id == 0u && gdn_by_slot[1]->row.layer_id == 2u,
          "GDN slots scrambled");
    CHECK(qsa_by_slot.size() == 2u && qsa_by_slot[0]->row.layer_id == 1u && qsa_by_slot[1]->row.layer_id == 3u,
          "QSA slots scrambled");

    // Out-of-range tok_hist -> MUST FAIL
    StagedMhspPage bad_tok = rev;
    bad_tok.tok_hist.push_back(100);
    CHECK(!mongrelkv_index_qwen4_mhsp_layers(bad_tok, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "tok_hist >= vocab_size must fail closed");
    bad_tok.tok_hist.back() = -1;
    CHECK(!mongrelkv_index_qwen4_mhsp_layers(bad_tok, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "negative tok_hist must fail closed");

    // Duplicate GDN slot -> MUST FAIL
    StagedMhspPage dup = rev;
    dup.layers[3] = make_row(2, MK_MHSP_LAYER_TYPE_GDN);
    CHECK(!mongrelkv_index_qwen4_mhsp_layers(dup, gdn_idx, qsa_idx, 2, 2, 100, gdn_by_slot, qsa_by_slot, err),
          "duplicate GDN slot must fail closed");
  }
}

}  // namespace

int main() {
  test_native_packers_and_transposes();
  test_gemma4_coverage_and_qwen4_slot_indexing();
  const fs::path conf = find_conformance_dir();
  if (!conf.empty()) {
    std::printf("test_mongrelkv_core: running conformance + security suite against %s\n", conf.string().c_str());
    test_official_conformance(conf);
    test_security_adversarial(conf);
  } else {
    std::printf("test_mongrelkv_core: MONGRELKV_CONFORMANCE_DIR not found; ran native packer tests only\n");
  }
  if (g_failures > 0) {
    std::fprintf(stderr, "test_mongrelkv_core: %d failure(s)\n", g_failures);
    return 1;
  }
  std::printf("test_mongrelkv_core: ALL PASSED\n");
  return 0;
}
