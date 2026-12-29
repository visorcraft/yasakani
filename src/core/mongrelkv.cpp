// SPDX-License-Identifier: Apache-2.0
// Fail-closed Mindfall MongrelKV staging, security verification, RoPE rebasing, and native YASAKANI layout packers.
#include "core/mongrelkv.hpp"

#include "kv/rotg4_codec.cuh"
#include "prim/bf16_math.cuh"
#include "prim/quant_fp4_fp8.cuh"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <string>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace yskn::core {
namespace {

bool normalize_hex64(const std::string& raw, std::string& out) {
  if (raw.size() != 64u) return false;
  out.resize(64u);
  for (size_t i = 0; i < 64u; ++i) {
    const unsigned char c = static_cast<unsigned char>(raw[i]);
    if (!std::isxdigit(c)) return false;
    out[i] = static_cast<char>(std::tolower(c));
  }
  return true;
}

void split_parent_and_name(const std::string& path, std::string& dir, std::string& name) {
  const size_t pos = path.find_last_of("/\\");
  if (pos == std::string::npos) {
    dir.clear();
    name = path;
  } else if (pos == 0) {
    dir = path.substr(0, 1);
    name = path.substr(1u);
  } else {
    dir = path.substr(0, pos);
    name = path.substr(pos + 1u);
  }
}

bool read_file_from_dir(const std::string& dir, const std::string& rel_path, size_t max_bytes,
                        std::vector<uint8_t>& out, mk_status_t& st_out) {
  uint8_t* ptr = nullptr;
  size_t len = 0;
  st_out = mk_read_file_confined(dir.c_str(), rel_path.c_str(), max_bytes, &ptr, &len);
  if (st_out != MK_OK) {
    if (ptr) std::free(ptr);
    return false;
  }
  out.assign(ptr, ptr + len);
  std::free(ptr);
  return true;
}

bool read_hmac_key_file_strict(const std::string& path, std::string& out_key, std::string& err) {
  out_key.clear();
  if (path.empty() || path.find('\0') != std::string::npos) {
    err = "mongrelkv: invalid empty or NUL-containing HMAC key file path";
    return false;
  }
#if defined(_WIN32)
  std::string kdir, kname;
  split_parent_and_name(path, kdir, kname);
  std::vector<uint8_t> key_bytes;
  mk_status_t st = MK_OK;
  if (!read_file_from_dir(kdir.empty() ? "." : kdir, kname, 65536u, key_bytes, st)) {
    err = std::string("mongrelkv: cannot read HMAC key file (") + mk_status_str(st) + ")";
    return false;
  }
  out_key.assign(key_bytes.begin(), key_bytes.end());
#else
  int flags = O_RDONLY | O_NOFOLLOW | O_NONBLOCK;
#ifdef O_CLOEXEC
  flags |= O_CLOEXEC;
#endif
  const int fd = ::open(path.c_str(), flags);
  if (fd < 0) {
    err = std::string("mongrelkv: cannot open HMAC key file: ") + std::strerror(errno);
    return false;
  }
  struct stat st {};
  if (::fstat(fd, &st) != 0) {
    const int e = errno;
    ::close(fd);
    err = std::string("mongrelkv: fstat failed on HMAC key file: ") + std::strerror(e);
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    ::close(fd);
    err = "mongrelkv: HMAC key file must be a regular non-symlink file";
    return false;
  }
  if ((st.st_mode & 0077) != 0) {
    ::close(fd);
    err = "mongrelkv: HMAC key file must not be accessible to group or other (chmod 0600)";
    return false;
  }
  if (st.st_size <= 0 || st.st_size > 65536) {
    ::close(fd);
    err = "mongrelkv: HMAC key file size must be in [1, 65536] bytes";
    return false;
  }
  out_key.reserve(static_cast<size_t>(st.st_size));
  char buf[4096];
  for (;;) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      const int e = errno;
      ::close(fd);
      out_key.clear();
      err = std::string("mongrelkv: read failed on HMAC key file: ") + std::strerror(e);
      return false;
    }
    if (n == 0) break;
    if (out_key.size() + static_cast<size_t>(n) > 65536u) {
      ::close(fd);
      out_key.clear();
      err = "mongrelkv: HMAC key file exceeds 64 KiB limit";
      return false;
    }
    out_key.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
#endif
  while (!out_key.empty() && (out_key.back() == '\n' || out_key.back() == '\r')) out_key.pop_back();
  if (out_key.empty()) {
    err = "mongrelkv: configured HMAC key file is empty";
    return false;
  }
  return true;
}

std::string mk_str_to_string(const mk_str_t& s) {
  return (s.ptr && s.len > 0u) ? std::string(s.ptr, s.len) : std::string();
}

bool has_nul(const std::string& s) {
  return s.find('\0') != std::string::npos;
}

bool check_finite_f32(const float* p, size_t n, const char* label, std::string& err) {
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(p[i])) {
      err = std::string("mongrelkv: non-finite float in ") + label;
      return false;
    }
  }
  return true;
}

bool stage_decoded_wire(const uint8_t* raw, size_t raw_len, int64_t pos_offset, int64_t captured_token_origin,
                        const MongrelKvRequest* req_opt, StagedMongrelKv& out, std::string& err) {
  out.format = mk_detect_format(raw, raw_len);
  if (out.format == MK_FORMAT_MKKV) {
    mk_mkkv_page_t page{};
    const mk_status_t pst = mk_mkkv_parse(raw, raw_len, /*strict_bolt_geometry=*/0, &page);
    if (pst != MK_OK) {
      err = std::string("mongrelkv: invalid MKKV page (") + mk_status_str(pst) + ")";
      return false;
    }
    struct Guard {
      mk_mkkv_page_t* p;
      ~Guard() { mk_mkkv_page_free(p); }
    } guard{&page};

    out.mkkv.version = page.version;
    out.mkkv.scope = page.scope;
    out.mkkv.n_kv_heads = page.n_kv_heads;
    out.mkkv.n_tokens = page.n_tokens;
    out.mkkv.captured_token_origin = captured_token_origin;
    out.mkkv.layers.reserve(page.n_layers);

    bool any_local = false;
    size_t total_f32_bytes = 0;
    for (size_t i = 0; i < page.n_layers; ++i) {
      const mk_mkkv_layer_view_t& lv = page.layers[i];
      if (!lv.is_global) any_local = true;
      const uint64_t elems64 = static_cast<uint64_t>(page.n_tokens) * page.n_kv_heads * lv.head_dim;
      if (elems64 == 0 || elems64 > kMongrelKvMaxPageBytes / (2u * sizeof(float))) {
        err = "mongrelkv: MKKV layer expanded FP32 size exceeds 256 MiB ceiling";
        return false;
      }
      const size_t elems = static_cast<size_t>(elems64);
      const size_t layer_f32_bytes = elems * 2u * sizeof(float);
      if (layer_f32_bytes > kMongrelKvMaxPageBytes - total_f32_bytes) {
        err = "mongrelkv: MKKV total expanded FP32 size exceeds 256 MiB ceiling";
        return false;
      }
      total_f32_bytes += layer_f32_bytes;

      StagedMkkvLayer sl;
      sl.layer_id = lv.layer_id;
      sl.head_dim = lv.head_dim;
      sl.is_global = lv.is_global != 0;
      sl.quant = lv.quant;
      sl.k_f32.resize(elems);
      sl.v_f32.resize(elems);
      const mk_status_t dst = mk_mkkv_dequantize_layer(&page, i, sl.k_f32.data(), sl.v_f32.data(), elems);
      if (dst != MK_OK) {
        err = std::string("mongrelkv: MKKV layer dequantize failed (") + mk_status_str(dst) + ")";
        return false;
      }
      out.mkkv.layers.push_back(std::move(sl));
    }
    out.mkkv.has_local_swa_layers = any_local;
    out.mkkv.is_sparse_global_only = !any_local && page.n_layers > 0;
    if (any_local && (pos_offset > 0 || captured_token_origin != 0)) {
      err = "mongrelkv: MKKV pages containing local SWA layers require pos_offset == 0 and captured_token_origin == 0";
      return false;
    }
    return true;
  }

  if (out.format == MK_FORMAT_MHSP) {
    if (pos_offset != 0 || captured_token_origin != 0) {
      err = "mongrelkv: MHSP pages require pos_offset == 0 and captured_token_origin == 0";
      return false;
    }
    mk_mhsp_page_t page{};
    const mk_status_t mst = mk_mhsp_decode(raw, raw_len, &page);
    if (mst != MK_OK) {
      err = std::string("mongrelkv: invalid MHSP page (") + mk_status_str(mst) + ")";
      return false;
    }
    struct Guard {
      mk_mhsp_page_t* p;
      ~Guard() { mk_mhsp_page_free(p); }
    } guard{&page};

    if (page.header.enable_thinking != 0u) {
      err = "mongrelkv: MHSP header enable_thinking must be 0 (thinking mode forbidden)";
      return false;
    }

    auto verify_prefix_sha = [&](const int32_t* toks, size_t n_toks, const char* label) -> bool {
      if (!toks || n_toks < page.envelope.n_pos) {
        err = label;
        return false;
      }
      mk_sha256_ctx_t pctx;
      mk_sha256_init(&pctx);
      for (uint32_t i = 0; i < page.envelope.n_pos; ++i) {
        const uint32_t u = static_cast<uint32_t>(toks[i]);
        const uint8_t le[4] = {
            static_cast<uint8_t>(u & 0xFFu),
            static_cast<uint8_t>((u >> 8) & 0xFFu),
            static_cast<uint8_t>((u >> 16) & 0xFFu),
            static_cast<uint8_t>((u >> 24) & 0xFFu),
        };
        mk_sha256_update(&pctx, le, 4u);
      }
      uint8_t pdig[MK_SHA256_BYTES];
      mk_sha256_final(&pctx, pdig);
      if (!mk_ct_eq(pdig, page.envelope.prefix_token_sha256, MK_SHA256_BYTES)) {
        err = label;
        return false;
      }
      return true;
    };
    if (!verify_prefix_sha(page.tok_hist, page.tok_hist_len, "mongrelkv: MHSP tok_hist prefix_token_sha256 mismatch")) {
      return false;
    }

    if (req_opt != nullptr) {
      if (req_opt->expected_model_fp.has_value() && req_opt->expected_tokenizer_fp.has_value()) {
        const uint8_t* exp_a = req_opt->expected_adapter_fp ? req_opt->expected_adapter_fp->data() : nullptr;
        const mk_status_t fst = mk_hybrid_envelope_verify_fingerprints(
            &page.envelope, req_opt->expected_model_fp->data(), req_opt->expected_tokenizer_fp->data(), exp_a);
        if (fst != MK_OK) {
          err = std::string("mongrelkv: MHSP envelope fingerprint mismatch (") + mk_status_str(fst) + ")";
          return false;
        }
      } else {
        if (req_opt->expected_model_fp.has_value() &&
            !mk_ct_eq(page.envelope.model_fingerprint, req_opt->expected_model_fp->data(), MK_FINGERPRINT_BYTES)) {
          err = "mongrelkv: MHSP envelope model_fingerprint mismatch";
          return false;
        }
        if (req_opt->expected_tokenizer_fp.has_value() &&
            !mk_ct_eq(page.envelope.tokenizer_fingerprint, req_opt->expected_tokenizer_fp->data(),
                      MK_FINGERPRINT_BYTES)) {
          err = "mongrelkv: MHSP envelope tokenizer_fingerprint mismatch";
          return false;
        }
        if (req_opt->expected_adapter_fp.has_value() &&
            !mk_ct_eq(page.envelope.adapter_fingerprint, req_opt->expected_adapter_fp->data(), MK_FINGERPRINT_BYTES)) {
          err = "mongrelkv: MHSP envelope adapter_fingerprint mismatch";
          return false;
        }
      }
      if (!req_opt->prefix_tokens.empty() &&
          !verify_prefix_sha(req_opt->prefix_tokens.data(), req_opt->prefix_tokens.size(),
                             "mongrelkv: MHSP prefix_token_sha256 mismatch")) {
        return false;
      }
    }

    out.mhsp.envelope = page.envelope;
    out.mhsp.header = page.header;
    out.mhsp.layers.reserve(page.n_layer_rows);
    for (size_t i = 0; i < page.n_layer_rows; ++i) {
      const mk_mhsp_layer_t& src = page.layers[i];
      StagedMhspLayer dst;
      dst.row = src.row;
      if (src.k_bytes && src.kv_bytes_len) dst.k_bytes.assign(src.k_bytes, src.k_bytes + src.kv_bytes_len);
      if (src.v_bytes && src.kv_bytes_len) dst.v_bytes.assign(src.v_bytes, src.v_bytes + src.kv_bytes_len);
      if (src.indexer_ring && src.indexer_ring_len)
        dst.indexer_ring.assign(src.indexer_ring, src.indexer_ring + src.indexer_ring_len);
      if (src.indexer_pooled_keys && src.indexer_pooled_len)
        dst.indexer_pooled_keys.assign(src.indexer_pooled_keys, src.indexer_pooled_keys + src.indexer_pooled_len);
      if (src.gdn_conv_state && src.gdn_conv_len)
        dst.gdn_conv_state.assign(src.gdn_conv_state, src.gdn_conv_state + src.gdn_conv_len);
      if (src.gdn_state && src.gdn_state_len)
        dst.gdn_state.assign(src.gdn_state, src.gdn_state + src.gdn_state_len);
      out.mhsp.layers.push_back(std::move(dst));
    }
    if (page.ple_conv && page.ple_conv_len) out.mhsp.ple_conv.assign(page.ple_conv, page.ple_conv + page.ple_conv_len);
    if (page.tok_hist && page.tok_hist_len) out.mhsp.tok_hist.assign(page.tok_hist, page.tok_hist + page.tok_hist_len);
    if (page.last_h_nextn && page.last_h_nextn_len)
      out.mhsp.last_h_nextn.assign(page.last_h_nextn, page.last_h_nextn + page.last_h_nextn_len);
    return true;
  }

  if (out.format == MK_FORMAT_CHSP) {
    mk_chsp_page_t page{};
    const mk_status_t cst = mk_chsp_decode(raw, raw_len, &page);
    if (cst != MK_OK) {
      err = std::string("mongrelkv: invalid CHSP page (") + mk_status_str(cst) + ")";
      return false;
    }
    mk_chsp_page_free(&page);
    err = "mongrelkv: unsupported architecture: CHSP (Cascade 3 Mamba-2) is not supported by YASAKANI";
    return false;
  }

  err = "mongrelkv: unknown or unsupported binary page magic";
  return false;
}

}  // namespace

std::string mongrelkv_compute_cache_salt(const std::string& tenant_id, uint32_t pos_offset,
                                         const std::string& system_prompt_sha256, const std::string& base_fingerprint,
                                         const std::vector<std::string>& page_sha256s) {
  std::vector<const char*> ptrs;
  ptrs.reserve(page_sha256s.size());
  for (const std::string& d : page_sha256s) ptrs.push_back(d.c_str());
  char salt[MK_CACHE_SALT_BUF_LEN] = {};
  const mk_status_t st = mk_derive_cache_salt(tenant_id.c_str(), pos_offset, system_prompt_sha256.c_str(),
                                              base_fingerprint.c_str(), ptrs.empty() ? nullptr : ptrs.data(),
                                              ptrs.size(), salt);
  return st == MK_OK ? std::string(salt) : std::string();
}

std::string mongrelkv_escape_standard_cache_salt(const std::string& caller_salt) {
  if (has_nul(caller_salt)) {
    if (caller_salt.rfind("mongrelkv:", 0) == 0) {
      return "standard:" + caller_salt;
    }
    return caller_salt;
  }
  std::string out(caller_salt.size() + 16u, '\0');
  size_t written = 0u;
  if (mk_escape_standard_cache_salt(caller_salt.c_str(), out.data(), out.size(), &written) != MK_OK) {
    return "standard:" + caller_salt;
  }
  out.resize(written);
  return out;
}

bool mongrelkv_decode_base64(const std::string& b64, size_t max_bytes, std::vector<uint8_t>& out, std::string& err) {
  out.clear();
  if (b64.empty() || (b64.size() & 3u) != 0u) {
    err = "mongrelkv: invalid base64 payload length";
    return false;
  }
  const size_t approx = (b64.size() / 4u) * 3u;
  if (approx > max_bytes + 2u) {
    err = "mongrelkv: inline base64 payload exceeds max_inline_bytes ceiling";
    return false;
  }
  auto val = [](unsigned char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  out.reserve(approx);
  for (size_t i = 0; i < b64.size(); i += 4u) {
    const unsigned char c0 = static_cast<unsigned char>(b64[i]);
    const unsigned char c1 = static_cast<unsigned char>(b64[i + 1u]);
    const unsigned char c2 = static_cast<unsigned char>(b64[i + 2u]);
    const unsigned char c3 = static_cast<unsigned char>(b64[i + 3u]);
    const int v0 = val(c0), v1 = val(c1);
    if (v0 < 0 || v1 < 0) {
      err = "mongrelkv: invalid base64 character";
      return false;
    }
    const bool pad2 = (c2 == '=');
    const bool pad3 = (c3 == '=');
    if (pad2 && (!pad3 || i + 4u != b64.size())) {
      err = "mongrelkv: malformed base64 padding";
      return false;
    }
    if (pad3 && i + 4u != b64.size()) {
      err = "mongrelkv: malformed base64 padding";
      return false;
    }
    const int v2 = pad2 ? 0 : val(c2);
    const int v3 = pad3 ? 0 : val(c3);
    if (v2 < 0 || v3 < 0) {
      err = "mongrelkv: invalid base64 character";
      return false;
    }
    if (pad2 && (v1 & 0x0F) != 0) {
      err = "mongrelkv: non-canonical base64 padding bits";
      return false;
    }
    if (!pad2 && pad3 && (v2 & 0x03) != 0) {
      err = "mongrelkv: non-canonical base64 padding bits";
      return false;
    }
    out.push_back(static_cast<uint8_t>((v0 << 2) | (v1 >> 4)));
    if (!pad2) out.push_back(static_cast<uint8_t>(((v1 & 0x0F) << 4) | (v2 >> 2)));
    if (!pad3) out.push_back(static_cast<uint8_t>(((v2 & 0x03) << 6) | v3));
    if (out.size() > max_bytes) {
      err = "mongrelkv: decoded inline payload exceeds max_inline_bytes ceiling";
      return false;
    }
  }
  return !out.empty();
}

bool mongrelkv_parse_base_fingerprint_json(const std::string& text, MongrelKvBaseFingerprint& out, std::string& err) {
  out = {};
  mk_base_fingerprint_t bf{};
  const mk_status_t st = mk_base_fingerprint_parse(reinterpret_cast<const uint8_t*>(text.data()), text.size(),
                                                   /*require_schema=*/1, &bf);
  if (st != MK_OK) {
    err = std::string("mongrelkv: invalid base_fingerprint JSON (") + mk_status_str(st) + ")";
    return false;
  }
  struct Guard {
    mk_base_fingerprint_t* p;
    ~Guard() { mk_base_fingerprint_free(p); }
  } guard{&bf};
  if (!bf.has_schema || !bf.has_vo_basis_sha256 || !bf.has_is_oscar_rv_folded ||
      !normalize_hex64(mk_str_to_string(bf.vo_basis_sha256), out.vo_basis_sha256)) {
    err = "mongrelkv: base_fingerprint missing valid schema, vo_basis_sha256, or is_oscar_rv_folded";
    return false;
  }
  out.is_oscar_rv_folded = bf.is_oscar_rv_folded != 0u;
  return true;
}

bool mongrelkv_parse_manifest_json(const std::string& text, MongrelKvManifest& out, std::string& err) {
  out = {};
  mk_manifest_t m{};
  const mk_status_t st = mk_manifest_parse(reinterpret_cast<const uint8_t*>(text.data()), text.size(), &m);
  if (st != MK_OK) {
    err = std::string("mongrelkv: invalid manifest JSON (") + mk_status_str(st) + ")";
    return false;
  }
  struct Guard {
    mk_manifest_t* p;
    ~Guard() { mk_manifest_free(p); }
  } guard{&m};
  if (m.has_enable_thinking && m.enable_thinking != 0u) {
    err = "mongrelkv: manifest enable_thinking must be strict boolean false";
    return false;
  }
  auto opt_hex64 = [&](const mk_str_t& s, const char* label, std::string& dst) -> bool {
    const std::string v = mk_str_to_string(s);
    if (!v.empty() && !normalize_hex64(v, dst)) {
      err = std::string("mongrelkv: manifest.") + label + " must be 64 hex chars";
      return false;
    }
    return true;
  };
  if (!opt_hex64(m.content_hash, "content_hash", out.content_hash) ||
      !opt_hex64(m.checksum, "checksum", out.checksum)) {
    return false;
  }
  if (m.has_system_prompt_sha256 &&
      !opt_hex64(m.system_prompt_sha256, "system_prompt_sha256", out.system_prompt_sha256)) {
    return false;
  }
  if (m.has_manifest_hmac_hex && !opt_hex64(m.manifest_hmac_hex, "manifest_hmac_hex", out.hmac_sha256)) {
    return false;
  }
  if (m.has_captured_token_origin) out.captured_token_origin = static_cast<int64_t>(m.captured_token_origin);
  out.valid_from_ts = m.valid_from_ts;
  out.valid_to_ts = m.valid_to_ts;
  if (m.has_base_fingerprint) {
    if (!m.base_fingerprint.has_vo_basis_sha256 || !m.base_fingerprint.has_is_oscar_rv_folded ||
        !normalize_hex64(mk_str_to_string(m.base_fingerprint.vo_basis_sha256), out.vo_basis_sha256)) {
      err = "mongrelkv: invalid manifest.base_fingerprint provenance";
      return false;
    }
    out.is_oscar_rv_folded = m.base_fingerprint.is_oscar_rv_folded != 0u;
    out.has_base_fingerprint = true;
  }
  return true;
}

bool mongrelkv_read_confined_multi(const std::vector<std::string>& allowed_dirs, const std::string& rel_path,
                                   size_t max_bytes, std::vector<uint8_t>& out, std::string& err,
                                   std::string* matched_dir) {
  out.clear();
  if (matched_dir) matched_dir->clear();
  if (allowed_dirs.empty()) {
    err = "mongrelkv: disk page loading is disabled (--enable-mongrel-kv-dir required)";
    return false;
  }
  if (rel_path.empty() || rel_path.find('\0') != std::string::npos) {
    err = "mongrelkv: invalid empty or NUL-containing path";
    return false;
  }
  mk_status_t last_st = MK_ERR_IO;
  for (const std::string& dir : allowed_dirs) {
    if (dir.empty()) continue;
    mk_status_t st = MK_OK;
    if (read_file_from_dir(dir, rel_path, max_bytes, out, st)) {
      if (matched_dir) *matched_dir = dir;
      return true;
    }
    if (st == MK_ERR_SECURITY || st == MK_ERR_SIZE_LIMIT || st == MK_ERR_INVALID_ARG) {
      err = std::string("mongrelkv: confined path rejected (") + mk_status_str(st) + ")";
      return false;
    }
    last_st = st;
  }
  err = std::string("mongrelkv: page not found in allowlisted directories (") + mk_status_str(last_st) + ")";
  return false;
}

bool mongrelkv_stage_wire_bytes(const uint8_t* raw, size_t raw_len, int64_t pos_offset, int64_t captured_token_origin,
                                StagedMongrelKv& out, std::string& err) {
  out = {};
  if (!raw || raw_len == 0 || raw_len > kMongrelKvMaxPageBytes) {
    err = "mongrelkv: wire buffer empty or exceeds 256 MiB ceiling";
    return false;
  }
  if (pos_offset < 0 || pos_offset > static_cast<int64_t>(UINT32_MAX) || captured_token_origin < 0 ||
      captured_token_origin > static_cast<int64_t>(UINT32_MAX)) {
    err = "mongrelkv: pos_offset or captured_token_origin out of range";
    return false;
  }
  out.crc32 = mk_crc32(raw, raw_len);
  uint8_t sha_dig[MK_SHA256_BYTES];
  mk_sha256(raw, raw_len, sha_dig);
  char sha_hex[MK_SHA256_HEX_LEN + 1];
  mk_hex_encode(sha_dig, MK_SHA256_BYTES, sha_hex);
  out.page_sha256_hex = sha_hex;
  out.pos_offset = pos_offset;
  if (!stage_decoded_wire(raw, raw_len, pos_offset, captured_token_origin, nullptr, out, err)) return false;
  std::string salt_bf;
  if (out.format == MK_FORMAT_MHSP) {
    char mfp_hex[MK_SHA256_HEX_LEN + 1];
    mk_hex_encode(out.mhsp.envelope.model_fingerprint, MK_FINGERPRINT_BYTES, mfp_hex);
    salt_bf = mfp_hex;
  }
  out.cache_salt = mongrelkv_compute_cache_salt("", static_cast<uint32_t>(pos_offset), "", salt_bf,
                                                {out.page_sha256_hex});
  return true;
}

bool mongrelkv_load_and_stage(const MongrelKvConfig& cfg, const MongrelKvRequest& req, StagedMongrelKv& out,
                              std::string& err) {
  out = {};
  if (!req.active()) {
    err = "mongrelkv: request carries neither page_path nor inline_b64";
    return false;
  }
  if (!req.page_path.empty() && !req.inline_b64.empty()) {
    err = "mongrelkv: specify either page_path or inline_b64, not both";
    return false;
  }
  if (req.pos_offset < 0 || req.pos_offset > static_cast<int64_t>(UINT32_MAX)) {
    err = "mongrelkv: pos_offset out of range";
    return false;
  }
  if (has_nul(req.tenant_id) || has_nul(req.expected_system_prompt_sha256) ||
      has_nul(req.expected_base_fingerprint_hex)) {
    err = "mongrelkv: embedded NUL byte forbidden in request metadata";
    return false;
  }

  std::string effective_expected_vo = cfg.expected_vo_basis_sha256;
  std::optional<bool> effective_expected_folded = cfg.expected_is_oscar_rv_folded;
  if (!cfg.base_fingerprint_file.empty()) {
    std::vector<uint8_t> bf_bytes;
    std::string bf_dir, bf_name;
    split_parent_and_name(cfg.base_fingerprint_file, bf_dir, bf_name);
    const std::vector<std::string> bf_roots = bf_dir.empty() ? cfg.allowed_dirs : std::vector<std::string>{bf_dir};
    if (!mongrelkv_read_confined_multi(bf_roots, bf_name, kMongrelKvMaxManifestBytes, bf_bytes, err)) return false;
    MongrelKvBaseFingerprint bf;
    if (!mongrelkv_parse_base_fingerprint_json(std::string(bf_bytes.begin(), bf_bytes.end()), bf, err)) return false;
    effective_expected_vo = bf.vo_basis_sha256;
    effective_expected_folded = bf.is_oscar_rv_folded;
  }

  std::string hmac_key = cfg.hmac_key_raw;
  if (!cfg.hmac_key_file.empty()) {
    if (!read_hmac_key_file_strict(cfg.hmac_key_file, hmac_key, err)) return false;
  }

  std::vector<uint8_t> raw;
  std::vector<uint8_t> manifest_bytes;
  std::vector<uint8_t> sidecar_raw;
  bool has_sidecar_raw = false;
  if (!req.page_path.empty()) {
    if (cfg.allowed_dirs.empty()) {
      err = "mongrelkv: disk page loading is disabled (--enable-mongrel-kv-dir required)";
      return false;
    }
    if (has_nul(req.page_path)) {
      err = "mongrelkv: invalid empty or NUL-containing path";
      return false;
    }
    bool found = false;
    mk_status_t last_st = MK_ERR_IO;
    for (const std::string& dir : cfg.allowed_dirs) {
      if (dir.empty()) continue;
      mk_confined_bundle_t bundle{};
      const mk_status_t bst = mk_read_confined_bundle(dir.c_str(), req.page_path.c_str(), kMongrelKvMaxPageBytes, &bundle);
      if (bst == MK_OK) {
        struct BundleGuard {
          mk_confined_bundle_t* b;
          ~BundleGuard() { mk_confined_bundle_free(b); }
        } bguard{&bundle};
        raw.assign(bundle.page_bytes, bundle.page_bytes + bundle.page_len);
        if (bundle.has_manifest && bundle.manifest_json) {
          manifest_bytes.assign(bundle.manifest_json, bundle.manifest_json + bundle.manifest_len);
        }
        if (bundle.has_raw && bundle.raw_bytes) {
          sidecar_raw.assign(bundle.raw_bytes, bundle.raw_bytes + bundle.raw_len);
          has_sidecar_raw = true;
        }
        found = true;
        break;
      }
      if (bst == MK_ERR_SECURITY || bst == MK_ERR_SIZE_LIMIT || bst == MK_ERR_INVALID_ARG) {
        err = std::string("mongrelkv: confined bundle rejected (") + mk_status_str(bst) + ")";
        return false;
      }
      last_st = bst;
    }
    if (!found) {
      err = std::string("mongrelkv: page not found in allowlisted directories (") + mk_status_str(last_st) + ")";
      return false;
    }
  } else {
    if (!cfg.allow_inline) {
      err = "mongrelkv: inline page payloads are disabled (--mongrel-kv-allow-inline required)";
      return false;
    }
    if (!mongrelkv_decode_base64(req.inline_b64, cfg.max_inline_bytes, raw, err)) return false;
  }

  out.crc32 = mk_crc32(raw.data(), raw.size());
  uint8_t sha_dig[MK_SHA256_BYTES];
  mk_sha256(raw.data(), raw.size(), sha_dig);
  char sha_hex[MK_SHA256_HEX_LEN + 1];
  mk_hex_encode(sha_dig, MK_SHA256_BYTES, sha_hex);
  out.page_sha256_hex = sha_hex;
  out.pos_offset = req.pos_offset;

  if (req.expected_crc32.has_value() && out.crc32 != *req.expected_crc32) {
    err = "mongrelkv: CRC32 mismatch";
    return false;
  }
  if (!req.expected_sha256_hex.empty()) {
    std::string norm_sha;
    if (!normalize_hex64(req.expected_sha256_hex, norm_sha) ||
        !mk_ct_eq_hex32(out.page_sha256_hex.c_str(), norm_sha.c_str())) {
      err = "mongrelkv: page SHA-256 mismatch";
      return false;
    }
  }

  if (!req.manifest_path.empty()) {
    manifest_bytes.clear();
    if (!mongrelkv_read_confined_multi(cfg.allowed_dirs, req.manifest_path, kMongrelKvMaxManifestBytes, manifest_bytes,
                                       err)) {
      return false;
    }
  }

  if (!manifest_bytes.empty()) {
    const mk_format_t det_fmt = mk_detect_format(raw.data(), raw.size());
    mk_bundle_policy_t bpol{};
    bpol.check_crc32 = req.expected_crc32.has_value() ? 1 : 0;
    bpol.expected_crc32 = req.expected_crc32.value_or(0u);
    bpol.expected_page_sha256 = req.expected_sha256_hex.empty() ? nullptr : req.expected_sha256_hex.c_str();
    if (!hmac_key.empty()) {
      bpol.hmac_key = reinterpret_cast<const uint8_t*>(hmac_key.data());
      bpol.hmac_key_len = hmac_key.size();
      bpol.require_manifest = 1;
      bpol.require_checksum = 1;
    }
    bpol.is_hybrid_page = (det_fmt == MK_FORMAT_MHSP || det_fmt == MK_FORMAT_CHSP) ? 1 : 0;
    bpol.check_valid_ts = 1;
    bpol.current_unix_ts = static_cast<int64_t>(std::time(nullptr));

    const mk_status_t bst = mk_verify_manifest_bundle(
        raw.data(), raw.size(), manifest_bytes.data(), manifest_bytes.size(),
        has_sidecar_raw ? sidecar_raw.data() : nullptr, has_sidecar_raw ? sidecar_raw.size() : 0u,
        has_sidecar_raw ? 1 : 0, &bpol, nullptr);
    if (bst != MK_OK) {
      err = std::string("mongrelkv: manifest bundle verification failed (") + mk_status_str(bst) + ")";
      return false;
    }
    MongrelKvManifest mf;
    if (!mongrelkv_parse_manifest_json(std::string(manifest_bytes.begin(), manifest_bytes.end()), mf, err)) {
      return false;
    }
    out.manifest = std::move(mf);
  } else if (!hmac_key.empty()) {
    err = "mongrelkv: HMAC verification configured but sidecar manifest is missing";
    return false;
  }

  // Mandatory provenance checks (BOTH server policy and request expectations enforced; neither shadows a mismatch).
  const bool need_sys = cfg.require_system_prompt_sha256 || !cfg.expected_system_prompt_sha256.empty() ||
                        !req.expected_system_prompt_sha256.empty();
  if (need_sys) {
    if (!out.manifest.has_value() || out.manifest->system_prompt_sha256.empty()) {
      err = "mongrelkv: missing verified manifest system_prompt_sha256 provenance";
      return false;
    }
    auto check_sys = [&](const std::string& exp_s) -> bool {
      if (exp_s.empty()) return true;
      std::string norm;
      if (!normalize_hex64(exp_s, norm) || !mk_ct_eq_hex32(out.manifest->system_prompt_sha256.c_str(), norm.c_str())) {
        err = "mongrelkv: system_prompt_sha256 mismatch";
        return false;
      }
      return true;
    };
    if (!check_sys(cfg.expected_system_prompt_sha256) || !check_sys(req.expected_system_prompt_sha256)) return false;
  }

  const bool need_bf = cfg.require_base_fingerprint || !effective_expected_vo.empty() ||
                       !req.expected_base_fingerprint_hex.empty() || effective_expected_folded.has_value() ||
                       req.expected_is_oscar_rv_folded.has_value();
  if (need_bf) {
    if (!out.manifest.has_value() || !out.manifest->has_base_fingerprint) {
      err = "mongrelkv: missing verified manifest base_fingerprint provenance";
      return false;
    }
    auto check_vo = [&](const std::string& exp_v) -> bool {
      if (exp_v.empty()) return true;
      std::string norm;
      if (!normalize_hex64(exp_v, norm) || !mk_ct_eq_hex32(out.manifest->vo_basis_sha256.c_str(), norm.c_str())) {
        err = "mongrelkv: base_fingerprint vo_basis_sha256 mismatch";
        return false;
      }
      return true;
    };
    if (!check_vo(effective_expected_vo) || !check_vo(req.expected_base_fingerprint_hex)) return false;
    if ((effective_expected_folded.has_value() && out.manifest->is_oscar_rv_folded != effective_expected_folded) ||
        (req.expected_is_oscar_rv_folded.has_value() &&
         out.manifest->is_oscar_rv_folded != req.expected_is_oscar_rv_folded)) {
      err = "mongrelkv: base_fingerprint is_oscar_rv_folded mismatch";
      return false;
    }
  }

  const int64_t origin = out.manifest ? out.manifest->captured_token_origin : 0;
  if (!stage_decoded_wire(raw.data(), raw.size(), req.pos_offset, origin, &req, out, err)) return false;

  const std::string salt_sys = !req.expected_system_prompt_sha256.empty()
                                   ? req.expected_system_prompt_sha256
                                   : (out.manifest ? out.manifest->system_prompt_sha256 : std::string());
  std::string salt_bf = !effective_expected_vo.empty()
                            ? effective_expected_vo
                            : (!req.expected_base_fingerprint_hex.empty()
                                   ? req.expected_base_fingerprint_hex
                                   : (out.manifest ? out.manifest->vo_basis_sha256 : std::string()));
  if (salt_bf.empty() && out.format == MK_FORMAT_MHSP) {
    char mfp_hex[MK_SHA256_HEX_LEN + 1];
    mk_hex_encode(out.mhsp.envelope.model_fingerprint, MK_FINGERPRINT_BYTES, mfp_hex);
    salt_bf = mfp_hex;
  }
  out.cache_salt = mongrelkv_compute_cache_salt(req.tenant_id, static_cast<uint32_t>(req.pos_offset), salt_sys,
                                                salt_bf, {out.page_sha256_hex});
  return true;
}

bool mongrelkv_rebase_mkkv_rope(StagedMkkvPage& page, int64_t pos_offset, mk_rope_style_t style, size_t rope_dim,
                                double rope_base, double freq_scale, bool has_k_norm_after_rope, double yarn_ext_factor,
                                std::string& err) {
  const int64_t delta_pos = pos_offset - page.captured_token_origin;
  if (delta_pos == 0) return true;
  if (page.has_local_swa_layers) {
    err = "mongrelkv: non-zero RoPE delta_pos is forbidden for pages containing local SWA layers";
    return false;
  }
  if (has_k_norm_after_rope) {
    err = "mongrelkv: non-zero RoPE delta_pos is forbidden when K-norm is applied after RoPE";
    return false;
  }
  if (yarn_ext_factor != 0.0) {
    err = "mongrelkv: non-zero RoPE delta_pos is forbidden under YaRN (ext_factor != 0)";
    return false;
  }
  for (StagedMkkvLayer& layer : page.layers) {
    if (!layer.is_global) {
      err = "mongrelkv: non-zero RoPE delta_pos is forbidden on local SWA layers";
      return false;
    }
    mk_rope_params_t params{};
    params.style = style;
    params.head_dim = layer.head_dim;
    params.rope_dim = rope_dim;
    params.rope_base = rope_base;
    params.freq_scale = freq_scale;
    params.has_k_norm_after_rope = has_k_norm_after_rope ? 1 : 0;
    const size_t n_vecs = static_cast<size_t>(page.n_tokens) * page.n_kv_heads;
    const mk_status_t st =
        mk_rope_rebase_keys_f32_checked(layer.k_f32.data(), layer.k_f32.size(), n_vecs, delta_pos, &params);
    if (st != MK_OK) {
      err = std::string("mongrelkv: RoPE rebase failed (") + mk_status_str(st) + ")";
      return false;
    }
  }
  return true;
}

bool mongrelkv_pack_gemma4_rotg4_512(const float* src512, uint8_t out_pay256[256], uint16_t out_scl8[8],
                                     uint16_t out_bf16_512[512], std::string& err) {
  if (!src512 || !out_pay256 || !out_scl8 || !out_bf16_512) {
    err = "mongrelkv: null pointer in mongrelkv_pack_gemma4_rotg4_512";
    return false;
  }
  if (!check_finite_f32(src512, 512u, "Gemma 4 global KV head", err)) return false;
  for (size_t d = 0; d < 512u; ++d) {
    const uint16_t bf = yskn::prim::f32_to_bf16_rne(src512[d]);
    if ((bf & 0x7F80u) == 0x7F80u) {
      err = "mongrelkv: BF16 overflow packing Gemma 4 global KV head";
      return false;
    }
    out_bf16_512[d] = bf;
  }
  for (int half = 0; half < 2; ++half) {
    float x[256];
    for (int d = 0; d < 256; ++d) x[d] = src512[half * 256 + d];
    yskn::kv::RotG4Gemma4::rotate_host(x);
    uint64_t pk = 0;
    yskn::kv::RotG4Gemma4::encode_row_host(x, /*kmode=*/0, out_pay256 + half * 128, pk);
    std::memcpy(out_scl8 + half * 4, &pk, sizeof(pk));
  }
  return true;
}

bool mongrelkv_pack_qwen4_rotg4_256(const float* src256, uint8_t out_pay128[128], uint64_t& out_scl,
                                    uint16_t out_rot_bf16_256[256], std::string& err) {
  if (!src256 || !out_pay128 || !out_rot_bf16_256) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_rotg4_256";
    return false;
  }
  if (!check_finite_f32(src256, 256u, "Qwen4 QSA KV head", err)) return false;
  float x[256];
  std::memcpy(x, src256, sizeof(x));
  yskn::kv::RotG4Qwen4::rotate_host(x);
  for (int d = 0; d < 256; ++d) {
    const uint16_t bf = yskn::prim::f32_to_bf16_rne(x[d]);
    if ((bf & 0x7F80u) == 0x7F80u) {
      err = "mongrelkv: BF16 overflow packing Qwen4 rotated QSA KV head";
      return false;
    }
    out_rot_bf16_256[d] = bf;
  }
  yskn::kv::RotG4Qwen4::encode_row_host(x, /*kmode=*/0, out_pay128, out_scl);
  return true;
}

bool mongrelkv_pack_qwen4_bf16_256(const float* src256, uint16_t out_bf16_256[256], std::string& err) {
  if (!src256 || !out_bf16_256) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_bf16_256";
    return false;
  }
  if (!check_finite_f32(src256, 256u, "Qwen4 BF16 QSA KV head", err)) return false;
  for (int d = 0; d < 256; ++d) {
    const uint16_t bf = yskn::prim::f32_to_bf16_rne(src256[d]);
    if ((bf & 0x7F80u) == 0x7F80u) {
      err = "mongrelkv: BF16 overflow packing Qwen4 QSA KV head";
      return false;
    }
    out_bf16_256[d] = bf;
  }
  return true;
}

bool mongrelkv_pack_qwen4_idx_fp8_128(const float* src128, uint8_t out_fp8_128[128], float& out_scale,
                                      std::string& err) {
  if (!src128 || !out_fp8_128) {
    err = "mongrelkv: null pointer in mongrelkv_pack_qwen4_idx_fp8_128";
    return false;
  }
  if (!check_finite_f32(src128, 128u, "Qwen4 pooled indexer key", err)) return false;
  float vmax = 0.0f;
  for (int d = 0; d < 128; ++d) {
    vmax = std::max(vmax, std::fabs(src128[d]));
  }
  const float sc = std::max(vmax * (1.0f / 448.0f), 1e-12f);
  const float inv = 1.0f / sc;
  for (int d = 0; d < 128; ++d) {
    out_fp8_128[d] = yskn::prim::f32_to_e4m3_rn(src128[d] * inv);
  }
  out_scale = sc;
  return true;
}

bool mongrelkv_extract_qwen4_idx_tail(const std::vector<float>& ring, uint32_t n_pos, uint32_t pool_stride,
                                      uint32_t idx_hd, std::vector<float>& out_tail_k, int32_t& out_tail_pos0,
                                      int32_t& out_tail_len, std::string& err) {
  if (pool_stride == 0u || idx_hd == 0u) {
    err = "mongrelkv: invalid indexer pool_stride or idx_hd";
    return false;
  }
  const size_t expected_ring = static_cast<size_t>(MK_MHSP_INDEXER_RING_ENTRIES) * idx_hd;
  if (ring.size() != expected_ring) {
    err = "mongrelkv: MHSP indexer_ring length mismatch";
    return false;
  }
  if (!check_finite_f32(ring.data(), ring.size(), "MHSP indexer_ring", err)) return false;

  const uint32_t rem = n_pos % pool_stride;
  out_tail_k.assign(idx_hd, 0.0f);
  out_tail_pos0 = static_cast<int32_t>(n_pos - rem);
  out_tail_len = static_cast<int32_t>(rem);
  for (uint32_t m = 0; m < rem; ++m) {
    const size_t slot = static_cast<size_t>((n_pos - rem + m) & (MK_MHSP_INDEXER_RING_ENTRIES - 1u));
    const float* row = ring.data() + slot * idx_hd;
    for (uint32_t d = 0; d < idx_hd; ++d) {
      out_tail_k[d] += row[d];
    }
  }
  return true;
}

bool mongrelkv_mhsp_gdn_state_to_qwen4(const float* src_nv_dv_dk, size_t nv, size_t dv, size_t dk, float* dst_nv_dk_dv,
                                       std::string& err) {
  if (!src_nv_dv_dk || !dst_nv_dk_dv || nv == 0u || dv == 0u || dk == 0u) {
    err = "mongrelkv: invalid GDN state dimensions";
    return false;
  }
  if (!check_finite_f32(src_nv_dv_dk, nv * dv * dk, "MHSP GDN state", err)) return false;
  for (size_t h = 0; h < nv; ++h) {
    const float* sh = src_nv_dv_dk + h * dv * dk;
    float* dh = dst_nv_dk_dv + h * dk * dv;
    for (size_t v = 0; v < dv; ++v) {
      for (size_t k = 0; k < dk; ++k) {
        dh[k * dv + v] = sh[v * dk + k];
      }
    }
  }
  return true;
}

bool mongrelkv_mhsp_gdn_conv_to_qwen4(const float* src_k_c, size_t k_rows, size_t channels, float* dst_c_k,
                                      std::string& err) {
  if (!src_k_c || !dst_c_k || k_rows == 0u || channels == 0u) {
    err = "mongrelkv: invalid GDN conv_state dimensions";
    return false;
  }
  if (!check_finite_f32(src_k_c, k_rows * channels, "MHSP GDN conv_state", err)) return false;
  for (size_t k = 0; k < k_rows; ++k) {
    for (size_t c = 0; c < channels; ++c) {
      dst_c_k[c * k_rows + k] = src_k_c[k * channels + c];
    }
  }
  return true;
}

bool mongrelkv_mhsp_ple_conv_to_qwen4(const float* src_rows_c, size_t rows, size_t channels, float* dst_c_rows,
                                      std::string& err) {
  if (!src_rows_c || !dst_c_rows || rows == 0u || channels == 0u) {
    err = "mongrelkv: invalid PLE conv_state dimensions";
    return false;
  }
  if (!check_finite_f32(src_rows_c, rows * channels, "MHSP PLE conv_state", err)) return false;
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < channels; ++c) {
      dst_c_rows[c * rows + r] = src_rows_c[r * channels + c];
    }
  }
  return true;
}

bool mongrelkv_validate_gemma4_coverage(const StagedMkkvPage& work,
                                        const std::vector<bool>& model_layer_is_global,
                                        uint16_t gl_kvh,
                                        uint16_t gl_hd,
                                        uint16_t sl_kvh,
                                        uint16_t sl_hd,
                                        bool& out_any_swa_in_page,
                                        bool& out_any_uncovered_swa,
                                        std::string& err) {
  out_any_swa_in_page = false;
  out_any_uncovered_swa = false;
  const size_t n_layers = model_layer_is_global.size();
  if (n_layers == 0u) {
    err = "mongrelkv: model has zero layers";
    return false;
  }
  size_t total_global = 0u;
  size_t total_swa = 0u;
  for (bool is_gl : model_layer_is_global) {
    if (is_gl) {
      ++total_global;
    } else {
      ++total_swa;
    }
  }
  std::vector<bool> covered(n_layers, false);
  size_t covered_global = 0u;
  size_t covered_swa = 0u;
  for (const StagedMkkvLayer& lv : work.layers) {
    if (static_cast<size_t>(lv.layer_id) >= n_layers) {
      err = "mongrelkv: MKKV layer_id exceeds Gemma 4 layer count";
      return false;
    }
    const size_t lid = static_cast<size_t>(lv.layer_id);
    if (covered[lid]) {
      err = "mongrelkv: duplicate layer_id in MKKV page";
      return false;
    }
    const bool model_global = model_layer_is_global[lid];
    if (lv.is_global != model_global) {
      err = "mongrelkv: MKKV layer is_global flag disagrees with Gemma 4 layer schedule";
      return false;
    }
    if (model_global) {
      if (work.n_kv_heads != gl_kvh || lv.head_dim != gl_hd) {
        err = "mongrelkv: MKKV global layer geometry mismatch with Gemma 4";
        return false;
      }
      ++covered_global;
    } else {
      if (work.n_kv_heads != sl_kvh || lv.head_dim != sl_hd) {
        err = "mongrelkv: MKKV sliding layer geometry mismatch with Gemma 4";
        return false;
      }
      ++covered_swa;
    }
    covered[lid] = true;
  }
  if (covered_global != total_global) {
    err = "mongrelkv: MKKV page must cover all Gemma 4 global layers (incomplete global coverage is forbidden)";
    return false;
  }
  if (covered_swa != 0u && covered_swa != total_swa) {
    err = "mongrelkv: MKKV page must cover either zero SWA layers (sparse global-only) or all SWA layers";
    return false;
  }
  out_any_swa_in_page = (covered_swa > 0u);
  out_any_uncovered_swa = (covered_swa == 0u && total_swa > 0u);
  return true;
}

bool mongrelkv_index_qwen4_mhsp_layers(const StagedMhspPage& page,
                                       const std::vector<int>& layer_gdn_idx,
                                       const std::vector<int>& layer_qsa_idx,
                                       int n_gdn_base,
                                       int n_qsa_base,
                                       int vocab_size,
                                       std::vector<const StagedMhspLayer*>& out_gdn_by_slot,
                                       std::vector<const StagedMhspLayer*>& out_qsa_by_slot,
                                       std::string& err) {
  out_gdn_by_slot.clear();
  out_qsa_by_slot.clear();
  if (layer_gdn_idx.size() != layer_qsa_idx.size() || n_gdn_base < 0 || n_qsa_base < 0 || vocab_size <= 0) {
    err = "mongrelkv: invalid Qwen4 layer index table or vocab size";
    return false;
  }
  for (int32_t tok : page.tok_hist) {
    if (tok < 0 || tok >= vocab_size) {
      err = "mongrelkv: MHSP tok_hist contains out-of-range token id";
      return false;
    }
  }
  const size_t n_layers = layer_gdn_idx.size();
  out_gdn_by_slot.assign(static_cast<size_t>(n_gdn_base), nullptr);
  out_qsa_by_slot.assign(static_cast<size_t>(n_qsa_base), nullptr);
  int gdn_seen = 0;
  int qsa_seen = 0;
  for (const StagedMhspLayer& lr : page.layers) {
    if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_GDN) {
      if (static_cast<size_t>(lr.row.layer_id) >= n_layers) {
        err = "mongrelkv: MHSP GDN row targets an out-of-range layer";
        return false;
      }
      const int slot = layer_gdn_idx[static_cast<size_t>(lr.row.layer_id)];
      if (slot < 0 || slot >= n_gdn_base || layer_qsa_idx[static_cast<size_t>(lr.row.layer_id)] >= 0) {
        err = "mongrelkv: MHSP GDN row targets a QSA or unmapped layer";
        return false;
      }
      if (out_gdn_by_slot[static_cast<size_t>(slot)] != nullptr) {
        err = "mongrelkv: duplicate MHSP GDN layer_id slot";
        return false;
      }
      out_gdn_by_slot[static_cast<size_t>(slot)] = &lr;
      ++gdn_seen;
    } else if (lr.row.layer_type == MK_MHSP_LAYER_TYPE_QSA) {
      if (static_cast<size_t>(lr.row.layer_id) >= n_layers) {
        err = "mongrelkv: MHSP QSA row targets an out-of-range layer";
        return false;
      }
      const int slot = layer_qsa_idx[static_cast<size_t>(lr.row.layer_id)];
      if (slot < 0 || slot >= n_qsa_base || layer_gdn_idx[static_cast<size_t>(lr.row.layer_id)] >= 0) {
        err = "mongrelkv: MHSP QSA row targets a GDN or unmapped layer";
        return false;
      }
      if (out_qsa_by_slot[static_cast<size_t>(slot)] != nullptr) {
        err = "mongrelkv: duplicate MHSP QSA layer_id slot";
        return false;
      }
      out_qsa_by_slot[static_cast<size_t>(slot)] = &lr;
      ++qsa_seen;
    }
  }
  if (gdn_seen != n_gdn_base || qsa_seen != n_qsa_base) {
    err = "mongrelkv: MHSP layer counts do not match Qwen4 GDN/QSA counts";
    return false;
  }
  for (const StagedMhspLayer* p : out_gdn_by_slot) {
    if (!p) {
      err = "mongrelkv: MHSP GDN layer slot coverage incomplete";
      return false;
    }
  }
  for (const StagedMhspLayer* p : out_qsa_by_slot) {
    if (!p) {
      err = "mongrelkv: MHSP QSA layer slot coverage incomplete";
      return false;
    }
  }
  return true;
}

}  // namespace yskn::core
