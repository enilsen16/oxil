#import "oxil_mistral5_hyprex.hpp"
#import "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_m5.rs.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace oxil::metal {

namespace {

inline std::size_t align64_h(std::size_t n) noexcept {
  return (n + 63u) & ~std::size_t(63u);
}

std::uint64_t parse_env_budget_bytes() noexcept {
  if (const char* mb = std::getenv("OXIL_HYPREX_BUDGET_MB"); mb && mb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(mb, &end);
    if (end != mb && std::isfinite(v) && v > 0.0 && v < 1e7) {
      return static_cast<std::uint64_t>(v * double(1ULL << 20));
    }
  }
  if (const char* gb = std::getenv("OXIL_HYPREX_BUDGET_GB"); gb && gb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(gb, &end);
    if (end != gb && std::isfinite(v) && v > 0.0 && v < 1e4) {
      return static_cast<std::uint64_t>(v * double(1ULL << 30));
    }
  }
  return 0ULL;
}

std::uint64_t parse_env_slab_override_bytes() noexcept {
  if (const char* kb = std::getenv("OXIL_HYPREX_SLAB_KB"); kb && kb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(kb, &end);
    if (end != kb && std::isfinite(v) && v > 0.0 && v < 1e8) {
      return static_cast<std::uint64_t>(v * 1024.0);
    }
  }
  if (const char* mb = std::getenv("OXIL_HYPREX_SLAB_MB"); mb && mb[0] != '\0') {
    char* end = nullptr;
    const double v = std::strtod(mb, &end);
    if (end != mb && std::isfinite(v) && v > 0.0 && v < 1e6) {
      return static_cast<std::uint64_t>(v * double(1ULL << 20));
    }
  }
  return 0ULL;
}

bool hyprex_env_disabled() noexcept {
  const char* v = std::getenv("OXIL_NO_HYPREX");
  return v && v[0] != '\0' && v[0] != '0';
}

bool parse_env_u32(const char* name, std::uint32_t& out) noexcept {
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return false;
  char* end = nullptr;
  const unsigned long val = std::strtoul(v, &end, 10);
  if (end == v || *end != '\0') return false;
  out = static_cast<std::uint32_t>(val);
  return true;
}

std::uint64_t estimate_linear_bytes(const M5LinearDesc& d, bool quant_fp8) noexcept {
  if (d.out_dim == 0u || d.in_dim == 0u) return 0ULL;
  const std::uint64_t N = d.out_dim;
  const std::uint64_t K = d.in_dim;
  if ((d.format & kM5LinearGgmlFlag) != 0u) {
    const std::size_t rb = oxil_ggml_row_bytes_cpu(d.format & 0xFFu, d.in_dim);
    return N * std::uint64_t(rb);
  }
  if ((d.format & kM5LinearAffineFlag) != 0u) {
    const std::uint32_t bits = d.format & 0x0Fu;
    const std::uint32_t gs = 1u << ((d.format >> 4u) & 0x0Fu);
    return N * ((K * bits) / 8ULL) + 2ULL * N * (K / std::max<std::uint32_t>(gs, 1u)) * 2ULL;
  }
  if (d.format == 1u || (d.format == 2u && quant_fp8)) {
    return N * K + N * (K / 32ULL);
  }
  if (d.format == 3u) return N * K + 2ULL * N * (K / 64ULL) * 2ULL;
  if (d.format == 4u) return N * (K / 2ULL) + 2ULL * N * (K / 64ULL) * 2ULL;
  return N * K * 2ULL;
}

bool hyprex_expert_format_supported(std::uint8_t fmt) noexcept {
  return fmt == 0u || fmt == 1u || fmt == kM5ExpertGgml;
}

std::uint64_t expert_slot_bytes_for_block(
    const Mistral5EngineImpl& eng, const M5BlockDesc& bd) noexcept {
  const std::size_t inter = eng.moe_inter_dim;
  const std::size_t lat = eng.moe_latent_dim;
  if (bd.expert_format == 0u) {
    const std::size_t w1 = inter * (lat / 2u);
    const std::size_t s1 = inter * (lat / 32u);
    const std::size_t w2 = lat * (inter / 2u);
    const std::size_t s2 = lat * (inter / 32u);
    return align64_h(w1) + align64_h(s1) + align64_h(w2) + align64_h(s2);
  }
  if (bd.expert_format == 1u) {
    const std::size_t w1q = inter * (lat / 64u) * 24u;
    const std::size_t w1sb = inter * (lat / 64u) * 2u;
    const std::size_t w2q = lat * (inter / 64u) * 24u;
    const std::size_t w2sb = lat * (inter / 64u) * 2u;
    return align64_h(w1q) + 2u * align64_h(w1sb) + align64_h(w2q) + 2u * align64_h(w2sb);
  }
  if (bd.expert_format == kM5ExpertGgml) {
    const std::uint32_t t1 = bd.expert_meta & 0xFFFFu;
    const std::uint32_t t2 = bd.expert_meta >> 16u;
    const std::size_t rb1 = oxil_ggml_row_bytes_cpu(t1, eng.moe_latent_dim);
    const std::size_t rb2 = oxil_ggml_row_bytes_cpu(t2, eng.moe_inter_dim);
    return align64_h(inter * rb1) + align64_h(lat * rb2);
  }
  return 0ULL;
}

}  // namespace

M5HyprexPlan m5_hyprex_plan_init(
    const Mistral5EngineImpl& eng, const M5EngineInitDesc& init) {
  M5HyprexPlan plan{};
  if (hyprex_env_disabled()) return plan;

  const bool q_fp8 = init.quantize_trunk_fp8;
  std::uint64_t est_dense = estimate_linear_bytes(init.lm_head, false);
  std::uint64_t est_experts = 0ULL;
  std::uint64_t max_slot_bytes = 0ULL;
  std::uint32_t n_moe = 0u;

  for (const auto& bd : init.blocks) {
    if (!bd.is_dsa) {
      est_dense += estimate_linear_bytes(bd.gdp_wq, false);
      est_dense += estimate_linear_bytes(bd.gdp_wk, false);
      est_dense += estimate_linear_bytes(bd.gdp_wv, false);
      est_dense += estimate_linear_bytes(bd.gdp_wo_gate, false);
      est_dense += estimate_linear_bytes(bd.gdp_w_decay, false);
      est_dense += estimate_linear_bytes(bd.gdp_w_beta, false);
      est_dense += estimate_linear_bytes(bd.gdp_wo, false);
    } else {
      est_dense += estimate_linear_bytes(bd.dsa_wq, q_fp8);
      est_dense += estimate_linear_bytes(bd.dsa_wk, q_fp8);
      est_dense += estimate_linear_bytes(bd.dsa_wv, q_fp8);
      est_dense += estimate_linear_bytes(bd.dsa_wo, q_fp8);
      if (bd.has_indexer) {
        est_dense += estimate_linear_bytes(bd.idx_wq_b, q_fp8);
        est_dense += estimate_linear_bytes(bd.idx_wk, false);
        est_dense += estimate_linear_bytes(bd.idx_w_proj, false);
      }
    }
    if (bd.ffn_kind == 1u) {
      est_dense += estimate_linear_bytes(bd.dense_w1, q_fp8);
      est_dense += estimate_linear_bytes(bd.dense_w2, q_fp8);
    } else if (bd.ffn_kind == 2u) {
      est_dense += estimate_linear_bytes(bd.moe_gate, false);
      est_dense += estimate_linear_bytes(bd.moe_down, false);
      est_dense += estimate_linear_bytes(bd.moe_up, false);
      est_dense += estimate_linear_bytes(bd.shared_w1, q_fp8);
      est_dense += estimate_linear_bytes(bd.shared_w2, q_fp8);
      if (!hyprex_expert_format_supported(bd.expert_format)) {
        return plan;
      }
      const std::uint64_t sb = expert_slot_bytes_for_block(eng, bd);
      if (sb == 0ULL) return plan;
      max_slot_bytes = std::max(max_slot_bytes, sb);
      est_experts += std::uint64_t(eng.moe_num_experts) * sb;
      ++n_moe;
    }
  }
  if (n_moe == 0u || max_slot_bytes == 0ULL) return plan;

  const std::uint64_t ws_hw = OxilContext::instance().caps().recommended_working_set_bytes;
  const std::uint64_t single_budget = static_cast<std::uint64_t>(double(ws_hw) * 0.92);
  const std::uint64_t explicit_budget = parse_env_budget_bytes();
  std::uint32_t explicit_pinned = 0u;
  std::uint32_t explicit_slots = 0u;
  const bool has_explicit_pinned = parse_env_u32("OXIL_HYPREX_PINNED_LAYERS", explicit_pinned);
  const bool has_explicit_slots = parse_env_u32("OXIL_HYPREX_ARENA_SLOTS", explicit_slots);
  const std::uint64_t est_total = est_dense + est_experts + (256ULL << 20);

  // Deterministic override for tests / tuning (`OXIL_HYPREX_PINNED_LAYERS` + `OXIL_HYPREX_ARENA_SLOTS`).
  if (has_explicit_pinned || has_explicit_slots) {
    const std::uint32_t pinned = has_explicit_pinned
        ? std::min<std::uint32_t>(explicit_pinned, n_moe - 1u)
        : 0u;
    const std::uint32_t tiered = n_moe - pinned;
    plan.enabled = true;
    plan.total_moe_layers = n_moe;
    plan.pinned_moe_layers = pinned;
    plan.tiered_moe_layers = tiered;
    plan.total_budget_bytes = explicit_budget;
    plan.max_slab_bytes_override = parse_env_slab_override_bytes();
    plan.arena_slots_override = has_explicit_slots
        ? explicit_slots
        : (tiered * eng.moe_num_experts) / 2u;
    plan.has_arena_slots_override = true;
    return plan;
  }

  // Zero-overhead invariant: when the entire model fits in 92% working set and no explicit
  // `OXIL_HYPREX_BUDGET_{GB,MB}` override is requested, stay on the untouched full-RAM path.
  if (explicit_budget == 0ULL && est_total <= single_budget) {
    return plan;
  }

  std::uint64_t total_budget = explicit_budget;
  if (total_budget == 0ULL) {
    const std::uint64_t avail = OxilContext::avail_ram_bytes();
    const std::uint64_t os_reserve = (avail >= (48ULL << 30)) ? (6ULL << 30) : (4ULL << 30);
    // Reserve MTP + KV + 512 MiB PrefillBypass headroom so tiered runs stay swap-free.
    const std::uint64_t mtp_kv_reserve =
        (init.mtp.enabled ? (2560ULL << 20) : (1024ULL << 20)) + (2560ULL << 20) + (512ULL << 20);
    const std::uint64_t ws_cap = static_cast<std::uint64_t>(double(ws_hw) * 0.84);
    const std::uint64_t avail_cap = (avail > os_reserve + mtp_kv_reserve)
        ? (avail - os_reserve - mtp_kv_reserve)
        : (avail / 2ULL);
    total_budget = (avail > 0ULL) ? std::min(ws_cap, avail_cap) : ws_cap;
  }

  // Reserve a small alignment margin for large production models; skip for tiny synthetic budgets.
  const std::uint64_t margin =
      (explicit_budget > 0ULL && explicit_budget < (1ULL << 30)) ? 0ULL : (256ULL << 20);
  const std::uint64_t expert_budget =
      (total_budget > est_dense + margin) ? (total_budget - est_dense - margin) : 0ULL;

  const HyprexSplitPlan split = hyprex_plan_asymmetric_split(
      n_moe, eng.moe_num_experts, max_slot_bytes, expert_budget);
  if (split.tiered_layers == 0u) {
    return plan;
  }

  plan.enabled = true;
  plan.total_moe_layers = n_moe;
  plan.pinned_moe_layers = split.pinned_layers;
  plan.tiered_moe_layers = split.tiered_layers;
  plan.total_budget_bytes = total_budget;
  plan.max_slab_bytes_override = parse_env_slab_override_bytes();
  return plan;
}

id<MTLBuffer> m5_hyprex_register_tiered_block(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5BlockDesc& bd,
    M5GpuBlock& gb,
    std::uint32_t tiered_layer_idx,
    std::vector<HyprexExpertSpec>& specs_out) {
  if (bd.experts.size() != eng.moe_num_experts) {
    throw std::runtime_error("oxil-hyprex: block expert descriptor count mismatch");
  }
  const std::size_t inter = eng.moe_inter_dim;
  const std::size_t lat = eng.moe_latent_dim;
  std::size_t ptr_entry_bytes = 32u;

  if (bd.expert_format == 0u) {
    ptr_entry_bytes = 32u;  // GpuMxfp4 { u64 w1, s1, w2, s2 }
    const std::uint32_t w1_b = static_cast<std::uint32_t>(inter * (lat / 2u));
    const std::uint32_t s1_b = static_cast<std::uint32_t>(inter * (lat / 32u));
    const std::uint32_t w2_b = static_cast<std::uint32_t>(lat * (inter / 2u));
    const std::uint32_t s2_b = static_cast<std::uint32_t>(lat * (inter / 32u));
    const std::uint32_t o_s1 = static_cast<std::uint32_t>(align64_h(w1_b));
    const std::uint32_t o_w2 = static_cast<std::uint32_t>(o_s1 + align64_h(s1_b));
    const std::uint32_t o_s2 = static_cast<std::uint32_t>(o_w2 + align64_h(w2_b));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o_s2 + align64_h(s2_b));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 4u;
      sp.slot_bytes = slot_b;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1_b, 0u};
      sp.subs[1] = HyprexSubTensor{ex.s1_shard, ex.s1_off, s1_b, o_s1};
      sp.subs[2] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2_b, o_w2};
      sp.subs[3] = HyprexSubTensor{ex.s2_shard, ex.s2_off, s2_b, o_s2};
      specs_out.push_back(sp);
    }
  } else if (bd.expert_format == 1u) {
    ptr_entry_bytes = 48u;  // GpuQ3 { u64 w1q, w1s, w1b, w2q, w2s, w2b }
    const std::uint32_t w1q = static_cast<std::uint32_t>(inter * (lat / 64u) * 24u);
    const std::uint32_t w1sb = static_cast<std::uint32_t>(inter * (lat / 64u) * 2u);
    const std::uint32_t w2q = static_cast<std::uint32_t>(lat * (inter / 64u) * 24u);
    const std::uint32_t w2sb = static_cast<std::uint32_t>(lat * (inter / 64u) * 2u);
    const std::uint32_t o1 = static_cast<std::uint32_t>(align64_h(w1q));
    const std::uint32_t o2 = static_cast<std::uint32_t>(o1 + align64_h(w1sb));
    const std::uint32_t o3 = static_cast<std::uint32_t>(o2 + align64_h(w1sb));
    const std::uint32_t o4 = static_cast<std::uint32_t>(o3 + align64_h(w2q));
    const std::uint32_t o5 = static_cast<std::uint32_t>(o4 + align64_h(w2sb));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o5 + align64_h(w2sb));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 6u;
      sp.slot_bytes = slot_b;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1q, 0u};
      sp.subs[1] = HyprexSubTensor{ex.s1_shard, ex.s1_off, w1sb, o1};
      sp.subs[2] = HyprexSubTensor{ex.b1_shard, ex.b1_off, w1sb, o2};
      sp.subs[3] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2q, o3};
      sp.subs[4] = HyprexSubTensor{ex.s2_shard, ex.s2_off, w2sb, o4};
      sp.subs[5] = HyprexSubTensor{ex.b2_shard, ex.b2_off, w2sb, o5};
      specs_out.push_back(sp);
    }
  } else if (bd.expert_format == kM5ExpertGgml) {
    ptr_entry_bytes = 24u;  // GpuGgmlExpert { u64 w1, w2; u32 t1, t2 }
    const std::uint32_t t1 = bd.expert_meta & 0xFFFFu;
    const std::uint32_t t2 = bd.expert_meta >> 16u;
    const std::size_t rb1 = oxil_ggml_row_bytes_cpu(t1, eng.moe_latent_dim);
    const std::size_t rb2 = oxil_ggml_row_bytes_cpu(t2, eng.moe_inter_dim);
    if (rb1 == 0u || rb2 == 0u) {
      throw std::runtime_error("oxil-hyprex: unsupported GGML expert type");
    }
    (void)m5_ggml_type_psos(t1);
    (void)m5_ggml_type_psos(t2);
    gb.fitq_w1_code = static_cast<int>(t1);
    gb.fitq_w2_code = static_cast<int>(t2);
    const std::uint32_t w1_b = static_cast<std::uint32_t>(inter * rb1);
    const std::uint32_t w2_b = static_cast<std::uint32_t>(lat * rb2);
    const std::uint32_t o_w2 = static_cast<std::uint32_t>(align64_h(w1_b));
    const std::uint32_t slot_b = static_cast<std::uint32_t>(o_w2 + align64_h(w2_b));
    for (const auto& ex : bd.experts) {
      HyprexExpertSpec sp{};
      sp.n_sub = 2u;
      sp.slot_bytes = slot_b;
      sp.meta0 = t1;
      sp.meta1 = t2;
      sp.subs[0] = HyprexSubTensor{ex.w1_shard, ex.w1_off, w1_b, 0u};
      sp.subs[1] = HyprexSubTensor{ex.w2_shard, ex.w2_off, w2_b, o_w2};
      specs_out.push_back(sp);
    }
  } else {
    throw std::runtime_error("oxil-hyprex: unsupported expert_format");
  }

  const std::size_t tbl_bytes = std::size_t(eng.moe_num_experts) * ptr_entry_bytes;
  id<MTLBuffer> ptrs_buf = [dev newBufferWithLength:tbl_bytes options:MTLResourceStorageModeShared];
  if (!ptrs_buf) {
    throw std::runtime_error("oxil-hyprex: tiered expert_ptrs_buf alloc failed");
  }
  std::memset(ptrs_buf.contents, 0, tbl_bytes);
  eng.owned_weight_bytes += tbl_bytes;
  gb.hyprex_layer_idx = static_cast<std::int32_t>(tiered_layer_idx);
  gb.stream_experts_ondemand = true;
  return ptrs_buf;
}

void m5_hyprex_finalize_arena(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5EngineInitDesc& init,
    const M5HyprexPlan& plan,
    std::vector<HyprexExpertSpec> specs,
    const std::vector<id<MTLBuffer>>& fixed_and_pinned_bufs) {
  std::vector<id<MTLBuffer>> dedup = fixed_and_pinned_bufs;
  m5_dedup_bufs(dedup);
  std::uint64_t fixed_plus_pinned = 0ULL;
  for (id<MTLBuffer> b : dedup) fixed_plus_pinned += static_cast<std::uint64_t>(b.length);

  std::uint64_t arena_budget = (plan.total_budget_bytes > fixed_plus_pinned)
      ? (plan.total_budget_bytes - fixed_plus_pinned)
      : 0ULL;
  if (plan.has_arena_slots_override && !specs.empty()) {
    std::uint64_t max_slot = 0ULL;
    for (const auto& sp : specs) max_slot = std::max<std::uint64_t>(max_slot, sp.slot_bytes);
    arena_budget = std::uint64_t(plan.arena_slots_override) * align64_h(max_slot);
  }

  std::vector<std::string> paths;
  paths.reserve(init.shard_paths.size());
  for (const auto& sp : init.shard_paths) {
    paths.emplace_back(sp.data(), sp.size());
  }

  eng.hyprex = std::make_unique<HyprexArena>(
      dev, paths, plan.tiered_moe_layers, eng.moe_num_experts,
      std::move(specs), arena_budget, plan.pinned_moe_layers,
      plan.max_slab_bytes_override);

  const auto st = eng.hyprex->stats();
  eng.owned_weight_bytes += st.arena_bytes;
  if (st.arena_slots == 0u) {
    std::fprintf(
        stderr,
        "[oxil-hyprex] WARNING: arena_slots=0 (fixed+pinned=%.2f GiB >= budget=%.2f GiB); "
        "all tiered expert loads will stream through PrefillBypass!\n",
        double(fixed_plus_pinned) / double(1ULL << 30),
        double(plan.total_budget_bytes) / double(1ULL << 30));
  }
  std::fprintf(
      stderr,
      "[oxil-hyprex] active: pinned=%u/%u MoE layers (fixed+pinned=%.2f GiB), "
      "tiered=%u layers, arena=%u/%u experts (%.2f GiB in %zu slabs, F_NOCACHE QD=8)\n",
      st.pinned_layers,
      plan.total_moe_layers,
      double(fixed_plus_pinned) / double(1ULL << 30),
      st.tiered_layers,
      st.arena_slots,
      st.total_tiered_experts,
      double(st.arena_bytes) / double(1ULL << 30),
      eng.hyprex->slab_count());
}

void m5_hyprex_run_moe_block(
    Mistral5EngineImpl& eng,
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const M5GpuBlock& b,
    std::size_t stage_idx,
    const std::uint32_t* slot_ids,
    std::size_t n_slots,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool is_prefill,
    bool any_probe) {
  id<MTLBuffer> sc = eng.scratch_buf;
  m5_encode_moe_router_and_shared(
      s, psos, eng,
      b.moe_gate, b.moe_router_bias_f32, b.moe_down, b.shared_w1, b.shared_w2,
      sc, L.norm1, sc, L.norm2, sc, L.upd2, L, T);
  s.commit_and_wait();
  if (any_probe) m5_cal_record_pre_moe(b.block_idx, b.shared_w1.out_dim, eng, L, T);

  const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
      static_cast<const std::uint8_t*>(sc.contents) + L.ws9);
  const std::size_t total_slots = std::size_t(T) * eng.moe_top_k;
  std::uint8_t seen[512] = {};
  std::uint32_t uniq[512];
  std::size_t u_cnt = 0u;
  for (std::size_t i = 0u; i < total_slots; ++i) {
    const std::uint32_t eid = topk_ids[i];
    if (eid < eng.moe_num_experts && !seen[eid]) {
      seen[eid] = 1u;
      uniq[u_cnt++] = eid;
    }
  }

  std::uint64_t gpu_addrs[512];
  const std::uint32_t tli = static_cast<std::uint32_t>(b.hyprex_layer_idx);
  const bool bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, is_prefill, gpu_addrs);
  if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }

  if (b.expert_format == 0u) {
    struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
    auto* eptrs = static_cast<GpuMxfp4*>(b.expert_ptrs_buf.contents);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuMxfp4{
          base + sp.subs[0].dst_off,
          base + sp.subs[1].dst_off,
          base + sp.subs[2].dst_off,
          base + sp.subs[3].dst_off,
      };
    }
  } else if (b.expert_format == kM5ExpertGgml) {
    struct GpuGgmlExpert { std::uint64_t w1, w2; std::uint32_t t1, t2; };
    auto* eptrs = static_cast<GpuGgmlExpert*>(b.expert_ptrs_buf.contents);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuGgmlExpert{
          base + sp.subs[0].dst_off,
          base + sp.subs[1].dst_off,
          sp.meta0,
          sp.meta1,
      };
    }
  } else if (b.expert_format == 1u) {
    struct GpuQ3 { std::uint64_t w1q, w1s, w1b, w2q, w2s, w2b; };
    auto* eptrs = static_cast<GpuQ3*>(b.expert_ptrs_buf.contents);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuQ3{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off, base + sp.subs[2].dst_off,
          base + sp.subs[3].dst_off, base + sp.subs[4].dst_off, base + sp.subs[5].dst_off,
      };
    }
  }

  s.begin();
  eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  m5_encode_moe_routed_tail(
      s, psos, eng,
      b.moe_up, b.moe_latent_norm,
      b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
      b.fitq_shared_w1_isign,
      sc, L.upd1, L, T);
  if (any_probe) {
    s.commit_and_wait();
    m5_cal_record_post_moe(b.block_idx, b.expert_format, eng, L, T);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  }
}

M5HyprexStats oxil_metal_m5_hyprex_stats(std::uint64_t handle) {
  HyprexStatsSnapshot st{};
  std::uint64_t resident_b = 0u;
  if (!m5_read_hyprex_stats_lockfree(handle, st, resident_b)) {
    return M5HyprexStats{};
  }
  return M5HyprexStats{
      .active = st.active,
      .pinned_layers = st.pinned_layers,
      .tiered_layers = st.tiered_layers,
      .arena_slots = st.arena_slots,
      .total_tiered_experts = st.total_tiered_experts,
      .arena_bytes = st.arena_bytes,
      .bypass_bytes = st.bypass_bytes,
      .resident_weight_bytes = resident_b,
      .hits = st.hits,
      .misses = st.misses,
      .prefill_bypass_loads = st.prefill_bypass_loads,
      .ssd_read_bytes = st.ssd_read_bytes,
      .ssd_read_ms = st.ssd_read_ms,
  };
}

void oxil_metal_hyprex_selftest() {
  @autoreleasepool {
    // 1. Verify asymmetric split planner matches Step 0B empirical optima across budgets.
    {
      const auto p73 = hyprex_plan_asymmetric_split(28u, 512u, 3342336ULL, 10465ULL * 3342336ULL);
      if (p73.pinned_layers != 16u || p73.tiered_layers != 12u || p73.arena_slots != 2273u) {
        throw std::runtime_error("oxil-hyprex selftest: 73% split mismatch");
      }
      const auto p50 = hyprex_plan_asymmetric_split(28u, 512u, 3342336ULL, 7168ULL * 3342336ULL);
      if (p50.pinned_layers != 7u || p50.tiered_layers != 21u || p50.arena_slots != 3584u) {
        throw std::runtime_error("oxil-hyprex selftest: 50% split mismatch");
      }
      const auto p100 = hyprex_plan_asymmetric_split(28u, 512u, 3342336ULL, 14336ULL * 3342336ULL);
      if (p100.pinned_layers != 28u || p100.tiered_layers != 0u) {
        throw std::runtime_error("oxil-hyprex selftest: 100% split mismatch");
      }
    }

    // 2. Write a synthetic unaligned multi-sub-tensor shard file (including EOF tail) and verify
    //    multi-slab HyprexArena bit-exact reads, DLFU eviction churn, and PrefillBypass protection.
    const std::string tmp = "/tmp/oxil_hyprex_selftest_" + std::to_string(getpid()) + ".bin";
    constexpr std::uint32_t kLayers = 2u;
    constexpr std::uint32_t kExperts = 16u;
    constexpr std::uint32_t kSub0 = 4096u;
    constexpr std::uint32_t kSub1 = 384u;
    constexpr std::uint32_t kSub2 = 4096u;
    constexpr std::uint32_t kSub3 = 384u;
    constexpr std::uint32_t kSlotBytes = 4096u + 384u + 4096u + 384u;  // 8960 B (64B aligned)
    const std::size_t file_bytes = 4169u + std::size_t(kLayers * kExperts) * (kSlotBytes + 137u);
    std::vector<std::uint8_t> raw(file_bytes);
    for (std::size_t i = 0u; i < raw.size(); ++i) {
      raw[i] = static_cast<std::uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }
    {
      int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd < 0) throw std::runtime_error("oxil-hyprex selftest: open temp file failed");
      std::size_t written = 0u;
      while (written < raw.size()) {
        ssize_t n = ::write(fd, raw.data() + written, raw.size() - written);
        if (n <= 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("write failed"); }
        written += static_cast<std::size_t>(n);
      }
      ::close(fd);
    }

    struct Cleanup {
      std::string p;
      ~Cleanup() { ::unlink(p.c_str()); }
    } cleanup{tmp};

    std::vector<HyprexExpertSpec> specs;
    specs.reserve(kLayers * kExperts);
    std::uint64_t off = 4169u;  // Deliberately unaligned start!
    for (std::uint32_t i = 0u; i < kLayers * kExperts; ++i) {
      HyprexExpertSpec sp{};
      sp.n_sub = 4u;
      sp.slot_bytes = kSlotBytes;
      sp.subs[0] = HyprexSubTensor{0u, off, kSub0, 0u};
      sp.subs[1] = HyprexSubTensor{0u, off + kSub0, kSub1, kSub0};
      sp.subs[2] = HyprexSubTensor{0u, off + kSub0 + kSub1, kSub2, kSub0 + kSub1};
      sp.subs[3] = HyprexSubTensor{0u, off + kSub0 + kSub1 + kSub2, kSub3, kSub0 + kSub1 + kSub2};
      specs.push_back(sp);
      off += kSlotBytes + 137u;
    }

    id<MTLDevice> dev = OxilContext::instance().device();
    // 10 arena slots capped to 3 slots/slab -> forces 4 distinct MTLBuffer slabs!
    HyprexArena arena(
        dev, {tmp}, kLayers, kExperts, specs,
        10ULL * kSlotBytes, /*pinned=*/1u, /*max_slab_override=*/3ULL * kSlotBytes);
    if (arena.slab_count() != 4u || arena.arena_slots() != 10u) {
      throw std::runtime_error("oxil-hyprex selftest: multi-slab count mismatch");
    }

    auto verify_gpu_addr_bytes = [&](std::uint32_t li, std::uint32_t eid, std::uint64_t gaddr) {
      const auto& sp = arena.spec(li, eid);
      std::vector<id<MTLBuffer>> all;
      arena.append_arena_buffers(all);
      arena.append_bypass_buffers(all);
      const std::uint8_t* found = nullptr;
      for (id<MTLBuffer> b : all) {
        const std::uint64_t base = b.gpuAddress;
        const std::uint64_t end = base + b.length;
        if (gaddr >= base && gaddr + sp.slot_bytes <= end) {
          found = static_cast<const std::uint8_t*>(b.contents) + (gaddr - base);
          break;
        }
      }
      if (!found) throw std::runtime_error("oxil-hyprex selftest: gpuAddress not in any slab");
      for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
        const auto& sub = sp.subs[k];
        if (std::memcmp(found + sub.dst_off, raw.data() + sub.file_off, sub.bytes) != 0) {
          throw std::runtime_error("oxil-hyprex selftest: bit-exact byte mismatch");
        }
      }
    };

    // Warm decode cache with experts 0..7 in layer 0 (4 decode hits each so they are hot).
    const std::uint32_t hot[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::uint64_t addrs[16] = {};
    for (int rep = 0; rep < 4; ++rep) {
      (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
      for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);
    }
    const auto st_warm = arena.stats();
    if (st_warm.hits != 24u || st_warm.misses != 8u) {
      throw std::runtime_error("oxil-hyprex selftest: warm hit/miss count mismatch");
    }

    // Run a prefill touching ALL 16 experts in layer 1 -> MUST route to PrefillBypass and
    // preserve ALL 8 hot decode experts in layer 0 without a single eviction!
    const std::uint32_t all16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const bool grew = arena.resolve_layer(1u, all16, 16u, /*is_prefill=*/true, addrs);
    if (!grew || arena.bypass_slab_count() == 0u) {
      throw std::runtime_error("oxil-hyprex selftest: PrefillBypass did not activate");
    }
    for (int i = 0; i < 16; ++i) verify_gpu_addr_bytes(1u, all16[i], addrs[i]);

    // Re-query the 8 hot decode experts in layer 0: MUST be 8/8 hits (0 misses)!
    const auto before_recheck = arena.stats();
    (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
    const auto after_recheck = arena.stats();
    if (after_recheck.hits != before_recheck.hits + 8u || after_recheck.misses != before_recheck.misses) {
      throw std::runtime_error("oxil-hyprex selftest: PrefillBypass evicted hot decode experts!");
    }

    // Trigger heavy decode eviction churn across layer 1 (8 experts > 2 remaining free slots).
    (void)arena.resolve_layer(1u, hot, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(1u, hot[i], addrs[i]);

    // Transactional rollback test: truncate the backing file so pread fails mid-eviction, verify
    // `resolve_layer` throws WITHOUT marking failed misses as resident, then restore the file and
    // verify both the failed misses and previously-evicted victims reload bit-exact bytes.
    const std::uint32_t cold8[8] = {8, 9, 10, 11, 12, 13, 14, 15};
    if (::truncate(tmp.c_str(), 0) != 0) {
      throw std::runtime_error("oxil-hyprex selftest: truncate failed");
    }
    bool threw = false;
    try {
      (void)arena.resolve_layer(1u, cold8, 8u, /*is_prefill=*/false, addrs);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      throw std::runtime_error("oxil-hyprex selftest: expected throw on truncated shard read");
    }
    {
      int fd = ::open(tmp.c_str(), O_WRONLY | O_TRUNC, 0600);
      if (fd < 0) throw std::runtime_error("oxil-hyprex selftest: reopen temp file failed");
      std::size_t written = 0u;
      while (written < raw.size()) {
        ssize_t n = ::write(fd, raw.data() + written, raw.size() - written);
        if (n <= 0) { ::close(fd); throw std::runtime_error("rewrite failed"); }
        written += static_cast<std::size_t>(n);
      }
      ::close(fd);
    }
    (void)arena.resolve_layer(1u, cold8, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(1u, cold8[i], addrs[i]);
    (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);
  }
}

}  // namespace oxil::metal
