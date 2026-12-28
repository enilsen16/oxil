#import "oxil_mistral5_hyprex.hpp"
#import "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "oxil-metal/src/ffi_m5.rs.h"

#include <cstdlib>
#include <cstring>

namespace oxil::metal {

namespace {

inline BufRef mk_hx_buf(id<MTLBuffer> b, std::size_t off = 0u) noexcept {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
}

inline BufRef mk_hx_ref(const M5BufRef& r) noexcept {
  return mk_hx_buf(r.buf, r.off);
}

struct M5HxRouterParamsHost {
  std::uint32_t T, num_experts, top_k, bias_on_score;
  float routed_scale, pad0;
};

struct M5HxWideFusedParamsHost {
  std::uint32_t T, D, num_streams, has_extra, has_read2, pad0;
  float max_forget, eps;
};

void fill_hyprex_expert_ptrs(
    const Mistral5EngineImpl& eng,
    const M5GpuBlock& b,
    std::uint32_t tli,
    const std::uint32_t* uniq,
    std::size_t u_cnt,
    const std::uint64_t* gpu_addrs) {
  if (b.expert_format == 0u) {
    struct GpuMxfp4 { std::uint64_t w1, s1, w2, s2; };
    auto* eptrs = static_cast<GpuMxfp4*>(b.expert_ptrs_buf.contents);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuMxfp4{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off,
          base + sp.subs[2].dst_off, base + sp.subs[3].dst_off,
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
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off, sp.meta0, sp.meta1,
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
  } else if (b.expert_format == 2u) {
    struct GpuFitq {
      std::uint64_t w1w, w1r, w1i, w1o, w2w, w2r, w2i, w2o;
      std::uint32_t w1_code, w1_rot_in, w2_code, w2_rot_in;
    };
    auto* eptrs = static_cast<GpuFitq*>(b.expert_ptrs_buf.contents);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuFitq{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off,
          base + sp.subs[2].dst_off, base + sp.subs[3].dst_off,
          base + sp.subs[4].dst_off, base + sp.subs[5].dst_off,
          base + sp.subs[6].dst_off, base + sp.subs[7].dst_off,
          sp.meta0 & 0xFFFFu, sp.meta0 >> 16u, sp.meta1 & 0xFFFFu, sp.meta1 >> 16u,
      };
    }
  } else if (b.expert_format == kM5ExpertAffine) {
    struct GpuAffine { std::uint64_t w1, s1, b1, w2, s2, b2; std::uint32_t m1, m2; };
    auto* eptrs = static_cast<GpuAffine*>(b.expert_ptrs_buf.contents);
    for (std::size_t ui = 0u; ui < u_cnt; ++ui) {
      const std::uint32_t eid = uniq[ui];
      const auto& sp = eng.hyprex->spec(tli, eid);
      const std::uint64_t base = gpu_addrs[ui];
      eptrs[eid] = GpuAffine{
          base + sp.subs[0].dst_off, base + sp.subs[1].dst_off, base + sp.subs[2].dst_off,
          base + sp.subs[3].dst_off, base + sp.subs[4].dst_off, base + sp.subs[5].dst_off,
          sp.meta0, sp.meta1,
      };
    }
  }
}

std::size_t dedup_topk_ids(
    const std::uint32_t* topk_ids,
    std::size_t total_slots,
    std::uint32_t num_experts,
    std::uint32_t* uniq_out) noexcept {
  std::uint8_t seen[512] = {};
  std::size_t u_cnt = 0u;
  for (std::size_t i = 0u; i < total_slots; ++i) {
    const std::uint32_t eid = topk_ids[i];
    if (eid < num_experts && !seen[eid]) {
      seen[eid] = 1u;
      uniq_out[u_cnt++] = eid;
    }
  }
  return u_cnt;
}

}  // namespace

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
  std::uint32_t uniq[512];
  const std::size_t u_cnt =
      dedup_topk_ids(topk_ids, std::size_t(T) * eng.moe_top_k, eng.moe_num_experts, uniq);

  std::uint64_t gpu_addrs[512];
  const std::uint32_t tli = static_cast<std::uint32_t>(b.hyprex_layer_idx);
  const bool bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, is_prefill, gpu_addrs);
  if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);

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

bool m5_hyprex_async_mode_a_enabled() noexcept {
  const char* v = std::getenv("OXIL_HYPREX_SYNC");
  return !(v && v[0] != '\0' && v[0] != '0');
}

void m5_hyprex_run_block_async_mode_a(
    Mistral5EngineImpl& eng,
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const M5GpuBlock& b,
    std::size_t stage_idx,
    const std::uint32_t* slot_ids,
    std::size_t n_slots,
    const M5ScratchLayout& L,
    std::uint32_t T,
    const std::function<void(OxilCommandStream&)>& encode_mixer) {
  id<MTLBuffer> sc = eng.scratch_buf;

  // 1. Append early shortcut router (`L.norm2 -> L.mws_{gate,lat,ids,w}`) onto the already-open
  //    command buffer `s`, then sync to read `topk_ids` before GDP/DSA starts.
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_gate, sc, L.mws_gate, T, false, true, eng.relu2_clamp);
  m5_encode_linear(s, psos, sc, L.norm2, b.moe_down, sc, L.mws_lat, T, false, false, eng.relu2_clamp);
  s.barrier();
  {
    const M5HxRouterParamsHost rp{
        T, eng.moe_num_experts, eng.moe_top_k, eng.moe_bias_on_score ? 1u : 0u,
        eng.moe_routed_scale, 0u};
    s.set_pipeline(psos.moe_router);
    s.set_buffer(mk_hx_buf(sc, L.mws_gate), 0u);
    s.set_buffer(mk_hx_ref(b.moe_router_bias_f32), 1u);
    s.set_buffer(mk_hx_buf(sc, L.mws_ids), 2u);
    s.set_buffer(mk_hx_buf(sc, L.mws_w), 3u);
    s.set_bytes(&rp, sizeof(rp), 4u);
    s.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
  }
  s.commit_and_wait();

  const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(
      static_cast<const std::uint8_t*>(sc.contents) + L.mws_ids);
  std::uint32_t uniq[512];
  const std::size_t u_cnt =
      dedup_topk_ids(topk_ids, std::size_t(T) * eng.moe_top_k, eng.moe_num_experts, uniq);

  if (eng.hyprex->maybe_shrink_bypass_on_decode()) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }

  M5ScratchLayout L_tail = L;
  L_tail.ws0 = L.mws_lat;
  L_tail.ws9 = L.mws_ids;
  L_tail.ws10 = L.mws_w;

  auto encode_mixer_and_shared = [&](OxilCommandStream& st) {
    encode_mixer(st);
    const M5HxWideFusedParamsHost wfp{
        T, eng.dim, eng.num_residuals, 0u, 0u, 0u, eng.wide_max_forget, eng.norm_eps};
    st.set_pipeline(psos.wide_write_read_norm);
    st.set_buffer(mk_hx_buf(sc, L.streams), 0u);
    st.set_buffer(mk_hx_buf(sc, L.upd1), 1u);
    st.set_buffer(mk_hx_buf(sc, L.upd1), 2u);
    st.set_buffer(mk_hx_ref(b.attn_write_logit), 3u);
    st.set_buffer(mk_hx_ref(b.attn_ret_logit), 4u);
    st.set_buffer(mk_hx_ref(b.ffn_read_logit), 5u);
    st.set_buffer(mk_hx_ref(b.ffn_norm), 6u);
    st.set_buffer(mk_hx_buf(sc, L.norm1), 7u);
    st.set_buffer(mk_hx_ref(b.ffn_read_logit), 8u);
    st.set_buffer(mk_hx_ref(b.ffn_norm), 9u);
    st.set_buffer(mk_hx_buf(sc, L.upd2), 10u);
    st.set_bytes(&wfp, sizeof(wfp), 11u);
    st.dispatch(MTLSizeMake(T, 1u, 1u), MTLSizeMake(256u, 1u, 1u));
    st.barrier();

    m5_encode_linear(st, psos, sc, L.norm1, b.shared_w1, sc, L.ws1, T, true, false, eng.relu2_clamp);
    st.barrier();
    m5_encode_linear(st, psos, sc, L.ws1, b.shared_w2, sc, L.upd2, T, false, false, eng.relu2_clamp);
    st.barrier();
  };

  std::uint64_t gpu_addrs[512];
  const std::uint32_t tli = static_cast<std::uint32_t>(b.hyprex_layer_idx);

  // 2a. 100% cache hit fast path: single fused CB for Mixer + Shared + Routed Tail!
  if (eng.hyprex->try_resolve_hits_only(tli, uniq, u_cnt, gpu_addrs)) {
    fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
    encode_mixer_and_shared(s);
    m5_encode_moe_routed_tail(
        s, psos, eng,
        b.moe_up, b.moe_latent_norm,
        b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
        b.fitq_shared_w1_isign,
        sc, L.upd1, L_tail, T);
    return;
  }

  // 2b. Zero-2nd-wait 2-stream Mode A Overlap (>= 1 miss on Metal 4):
  //     Submit Mixer + Shared asynchronously on `aux`, immediately run `F_NOCACHE QD=8` miss fetch
  //     on the calling thread (ZERO nested GCD!), then chain Routed Tail on `s` via GPU-side
  //     `wait_for(aux)` + `barrier_queue_dispatch()` — ZERO extra CPU-GPU wait per layer!
  const bool use_2stream =
      s.using_metal4() && eng.hyprex_aux_stream && eng.hyprex_aux_stream->using_metal4();
  if (use_2stream) {
    OxilCommandStream& aux = *eng.hyprex_aux_stream;
    aux.wait_and_check_committed();
    aux.begin();
    eng.sync_residency_and_attach_stage_slots(aux, stage_idx, slot_ids, n_slots);
    encode_mixer_and_shared(aux);
    aux.commit();

    bool bypass_changed = false;
    try {
      bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, false, gpu_addrs);
    } catch (...) {
      aux.wait_and_check_committed();
      throw;
    }
    if (bypass_changed) {
      aux.wait_and_check_committed();
#if OXIL_HAS_METAL32_SDK
      eng.engine_res_dirty = true;
#endif
    }
    fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);

    s.wait_for(aux);
    s.begin();
    eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
    s.barrier_queue_dispatch();
    m5_encode_moe_routed_tail(
        s, psos, eng,
        b.moe_up, b.moe_latent_norm,
        b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
        b.fitq_shared_w1_isign,
        sc, L.upd1, L_tail, T);
    return;
  }

  // Metal 3 fallback: commit async Mixer+Shared, run F_NOCACHE miss fetch on main thread, join.
  s.begin();
  eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  encode_mixer_and_shared(s);
  s.commit();
  bool bypass_changed = false;
  try {
    bypass_changed = eng.hyprex->resolve_layer(tli, uniq, u_cnt, false, gpu_addrs);
  } catch (...) {
    s.wait_and_check_committed();
    throw;
  }
  s.wait_and_check_committed();
  if (bypass_changed) {
#if OXIL_HAS_METAL32_SDK
    eng.engine_res_dirty = true;
#endif
  }
  fill_hyprex_expert_ptrs(eng, b, tli, uniq, u_cnt, gpu_addrs);
  s.begin();
  eng.sync_residency_and_attach_stage_slots(s, stage_idx, slot_ids, n_slots);
  m5_encode_moe_routed_tail(
      s, psos, eng,
      b.moe_up, b.moe_latent_norm,
      b.expert_ptrs_buf, b.expert_format, b.fitq_w1_code, b.fitq_w2_code,
      b.fitq_shared_w1_isign,
      sc, L.upd1, L_tail, T);
}

}  // namespace oxil::metal
