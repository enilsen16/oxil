#pragma once

#include <cstdint>

namespace oxil::metal {

// Decode-time Inkling 2 attention descriptor (B=1, L=1, D=128, d_rel=16).
// All buffers are raw `id<MTLBuffer>` handles + byte offsets into unified memory.
struct InklingAttnDesc {
  std::uint64_t q_buf = 0;
  std::uint64_t q_off = 0;
  std::uint64_t k_buf = 0;
  std::uint64_t k_off = 0;
  std::uint64_t v_buf = 0;
  std::uint64_t v_off = 0;
  std::uint64_t r_buf = 0;
  std::uint64_t r_off = 0;
  std::uint64_t gate_buf = 0;
  std::uint64_t gate_off = 0;
  std::uint64_t sinks_buf = 0;
  std::uint64_t sinks_off = 0;
  std::uint64_t q_scale_buf = 0;
  std::uint64_t q_scale_off = 0;
  std::uint64_t r_scale_buf = 0;
  std::uint64_t r_scale_off = 0;
  std::uint64_t rel_proj_buf = 0;
  std::uint64_t rel_proj_off = 0;
  std::uint64_t old_k_buf = 0;
  std::uint64_t old_k_off = 0;
  std::uint64_t old_v_buf = 0;
  std::uint64_t old_v_off = 0;
  std::uint64_t new_k_buf = 0;
  std::uint64_t new_k_off = 0;
  std::uint64_t new_v_buf = 0;
  std::uint64_t new_v_off = 0;
  std::uint64_t out_buf = 0;
  std::uint64_t out_off = 0;
  std::uint32_t n_heads = 0;
  std::uint32_t n_kv = 0;
  std::uint32_t head_dim = 0;
  std::uint32_t d_rel = 0;
  std::uint32_t old_s = 0;
  std::uint32_t new_s = 0;
  std::uint32_t rel_extent = 0;
  std::uint32_t window = 0;
  std::uint32_t sliding = 0;
  std::uint32_t pad0 = 0;
  float qk_clip = 0.0f;
  float r_clip = 0.0f;
  float eps = 0.0f;
  float scale = 0.0f;
  float tau = 1.0f;
  std::uint32_t pad1 = 0;
};

// Executes fused Inkling QKV preparation + cache append + relative-bias attention + output gate
// through OxilCommandStream on `slot` (0..63), optionally waiting on / signaling external Metal
// shared events for zero-CPU-wait MLX pipelining.
void oxil_metal_inkling_attn_step(
    const InklingAttnDesc& desc,
    std::uint32_t slot,
    std::uint64_t wait_event_ptr,
    std::uint64_t wait_val,
    std::uint64_t signal_event_ptr,
    std::uint64_t signal_val);

// Whether the direct Inkling attention slice is enabled on this host (Apple7/8 default; env
// overrides `OXIL_INKLING_DIRECT_METAL=1|0` / `OXIL_NO_INKLING_DIRECT_METAL=1`).
bool oxil_metal_inkling_direct_enabled();

// Monotonic count of direct Inkling attention dispatches (diagnostics / benchmark activation).
std::uint64_t oxil_metal_inkling_direct_steps();

}  // namespace oxil::metal
