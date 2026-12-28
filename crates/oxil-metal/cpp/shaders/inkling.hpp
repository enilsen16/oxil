#pragma once

namespace oxil::metal {

// Fused Inkling 2 decode attention slice (Apple7/8 Metal 3.1, software BF16 storage):
// 1. `inkling_prepare`: q L2-clip (+tau), r L2-clip (+tau), k L2-clip, v unit-RMS; writes
//    prepared q/r scratch and the new K/V row directly into the appended cache.
// 2. `inkling_cache_copy`: vectorized old-cache copy into the new cache (disjoint rows).
// 3. `inkling_attn_split`: split-K online-softmax decode attention with BF16-rounded relative bias.
// 4. `inkling_attn_reduce`: combines splits + learned sink, rounds attention to BF16, applies
//    the sigmoid output gate and writes BF16 gated output.
inline const char* kInklingDirectAttnSource = R"(
#include <metal_stdlib>
using namespace metal;

inline float ink_bf_ld(ushort v) { return as_type<float>(uint(v) << 16u); }
inline ushort ink_bf_st(float v) {
  if ((as_type<uint>(v) & 0x7FFFFFFFu) > 0x7F800000u) return ushort(0x7FC0u);
  uint u = as_type<uint>(v);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return ushort(u >> 16u);
}

struct InklingPrepParams {
  uint nh;
  uint nkv;
  uint head_dim;
  uint d_rel;
  uint new_s;
  uint new_row;
  float qk_clip;
  float r_clip;
  float eps;
  float tau;
};

struct InklingCopyParams {
  uint nkv;
  uint old_s;
  uint new_s;
  uint old_drop;
  uint copy_old;
  uint d_vecs;
};

struct InklingAttnParams {
  uint nh;
  uint nkv;
  uint head_dim;
  uint d_rel;
  uint s_len;
  uint rel_extent;
  uint splits;
  uint gqa;
  uint sliding;
  uint pad0;
  float scale;
  uint pad1;
};

// Grid: {1, 2*nh + 2*nkv, 1}, TG: {32, 1, 1}. One warp per head group.
kernel void inkling_prepare(
    const device ushort* q_raw [[buffer(0)]],
    const device ushort* k_raw [[buffer(1)]],
    const device ushort* v_raw [[buffer(2)]],
    const device ushort* r_raw [[buffer(3)]],
    const device ushort* q_scale [[buffer(4)]],
    const device ushort* r_scale [[buffer(5)]],
    device ushort* q_out [[buffer(6)]],
    device ushort* r_out [[buffer(7)]],
    device ushort* new_k [[buffer(8)]],
    device ushort* new_v [[buffer(9)]],
    constant InklingPrepParams& p [[buffer(10)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint g = tgp.y;
  const uint D = p.head_dim;
  const uint DR = p.d_rel;
  const uint nh = p.nh;
  if (g < nh) {
    const uint h = g;
    const uint base = h * D;
    float vals[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float v = ink_bf_ld(q_raw[base + d]) * ink_bf_ld(q_scale[base + d]);
        vals[i] = v;
        ss = fma(v, v, ss);
      } else {
        vals[i] = 0.0f;
      }
    }
    const float total = simd_sum(ss);
    const float ratio = metal::min(p.qk_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float clipped = ink_bf_ld(ink_bf_st(vals[i] * ratio));
        q_out[base + d] = ink_bf_st(clipped * p.tau);
      }
    }
    return;
  }
  if (g < 2u * nh) {
    const uint h = g - nh;
    const uint base = h * DR;
    float v = 0.0f;
    if (lane < DR) {
      v = ink_bf_ld(r_raw[base + lane]) * ink_bf_ld(r_scale[base + lane]);
    }
    const float total = simd_sum(v * v);
    const float ratio = metal::min(p.r_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    if (lane < DR) {
      const float clipped = ink_bf_ld(ink_bf_st(v * ratio));
      r_out[base + lane] = ink_bf_st(clipped * p.tau);
    }
    return;
  }
  if (g < 2u * nh + p.nkv) {
    const uint h = g - 2u * nh;
    const uint base = h * D;
    float vals[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float v = ink_bf_ld(k_raw[base + d]);
        vals[i] = v;
        ss = fma(v, v, ss);
      } else {
        vals[i] = 0.0f;
      }
    }
    const float total = simd_sum(ss);
    const float ratio = metal::min(p.qk_clip / (metal::sqrt(total) + 1e-6f), 1.0f);
    const size_t dst = (size_t(h) * size_t(p.new_s) + size_t(p.new_row)) * size_t(D);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) new_k[dst + d] = ink_bf_st(vals[i] * ratio);
    }
    return;
  }
  {
    const uint h = g - 2u * nh - p.nkv;
    if (h >= p.nkv) return;
    const uint base = h * D;
    float vals[4];
    float ss = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        const float v = ink_bf_ld(v_raw[base + d]);
        vals[i] = v;
        ss = fma(v, v, ss);
      } else {
        vals[i] = 0.0f;
      }
    }
    const float total = simd_sum(ss);
    const float inv = metal::rsqrt(total / float(D) + p.eps);
    const size_t dst = (size_t(h) * size_t(p.new_s) + size_t(p.new_row)) * size_t(D);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) new_v[dst + d] = ink_bf_st(vals[i] * inv);
    }
  }
}

kernel void inkling_cache_copy(
    const device uint4* old_k [[buffer(0)]],
    const device uint4* old_v [[buffer(1)]],
    device uint4* new_k [[buffer(2)]],
    device uint4* new_v [[buffer(3)]],
    constant InklingCopyParams& p [[buffer(4)]],
    uint idx [[thread_position_in_grid]]) {
  const uint total = p.nkv * p.copy_old * p.d_vecs;
  if (idx >= total) return;
  const uint v = idx % p.d_vecs;
  const uint t = idx / p.d_vecs;
  const uint s = t % p.copy_old;
  const uint h = t / p.copy_old;
  const uint src = ((h * p.old_s + p.old_drop + s) * p.d_vecs) + v;
  const uint dst = ((h * p.new_s + s) * p.d_vecs) + v;
  new_k[dst] = old_k[src];
  new_v[dst] = old_v[src];
}

// Grid: {splits, nh, 1}, TG: {32, 1, 1}. One warp per (head, split).
kernel void inkling_attn_split(
    const device ushort* q [[buffer(0)]],
    const device ushort* r [[buffer(1)]],
    const device ushort* rel_proj [[buffer(2)]],
    const device ushort* keys [[buffer(3)]],
    const device ushort* values [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant InklingAttnParams& p [[buffer(6)]],
    uint2 tgp [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint h = tgp.y;
  const uint split = tgp.x;
  if (h >= p.nh) return;
  const uint D = p.head_dim;
  const uint per = (p.s_len + p.splits - 1u) / p.splits;
  const uint begin = split * per;
  const uint end = min(p.s_len, begin + per);
  device float* part = partials + (h * p.splits + split) * 130u;
  if (begin >= end) {
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) part[d] = 0.0f;
    }
    if (lane == 0u) {
      part[128] = -FLT_MAX;
      part[129] = 0.0f;
    }
    return;
  }
  const uint kvh = h / p.gqa;
  const uint qbase = h * D;
  float qv[4];
  for (uint i = 0u; i < 4u; ++i) {
    const uint d = lane + i * 32u;
    qv[i] = (d < D) ? ink_bf_ld(q[qbase + d]) : 0.0f;
  }
  const float rv = (lane < p.d_rel) ? ink_bf_ld(r[h * p.d_rel + lane]) : 0.0f;
  const device ushort* proj_row =
      (lane < p.d_rel) ? (rel_proj + size_t(lane) * size_t(p.rel_extent)) : rel_proj;
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float m = -FLT_MAX;
  float z = 0.0f;
  for (uint j = begin; j < end; ++j) {
    const size_t kbase = (size_t(kvh) * size_t(p.s_len) + size_t(j)) * size_t(D);
    float dacc = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) dacc = fma(qv[i], ink_bf_ld(keys[kbase + d]), dacc);
    }
    const float dot = simd_sum(dacc);
    const uint dist = p.s_len - 1u - j;
    float bacc = 0.0f;
    if (lane < p.d_rel && dist < p.rel_extent) {
      bacc = rv * ink_bf_ld(proj_row[dist]);
    }
    const float bias = ink_bf_ld(ink_bf_st(simd_sum(bacc)));
    const float score = dot * p.scale + bias;
    const float next_m = max(m, score);
    const float old_scale = (z == 0.0f) ? 0.0f : metal::exp(m - next_m);
    const float w = metal::exp(score - next_m);
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane + i * 32u;
      if (d < D) {
        acc[i] = acc[i] * old_scale + w * ink_bf_ld(values[kbase + d]);
      }
    }
    z = z * old_scale + w;
    m = next_m;
  }
  for (uint i = 0u; i < 4u; ++i) {
    const uint d = lane + i * 32u;
    if (d < D) part[d] = acc[i];
  }
  if (lane == 0u) {
    part[128] = m;
    part[129] = z;
  }
}

// Grid: {nh, 1, 1}, TG: {32, 1, 1}. Combines <= 32 splits + sink + output gate.
kernel void inkling_attn_reduce(
    const device float* partials [[buffer(0)]],
    const device ushort* sinks [[buffer(1)]],
    const device ushort* gate [[buffer(2)]],
    device ushort* out [[buffer(3)]],
    constant InklingAttnParams& p [[buffer(4)]],
    uint h [[threadgroup_position_in_grid.x]],
    uint lane [[thread_index_in_threadgroup]]) {
  if (h >= p.nh) return;
  const uint D = p.head_dim;
  const uint splits = p.splits;
  const float m = (lane < splits) ? partials[(h * splits + lane) * 130u + 128u] : -FLT_MAX;
  const float d = (lane < splits) ? partials[(h * splits + lane) * 130u + 129u] : 0.0f;
  const float max_m = simd_max(m);
  const float sink = ink_bf_ld(sinks[h]);
  const float gmax = max(sink, max_m);
  const float w = (lane < splits && m != -FLT_MAX) ? metal::exp(m - gmax) : 0.0f;
  const float sink_w = metal::exp(sink - gmax);
  const float denom = sink_w + simd_sum(w * d);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint split = 0u; split < splits; ++split) {
    const float ws = simd_shuffle(w, ushort(split & 31u));
    const device float* part = partials + (h * splits + split) * 130u;
    for (uint i = 0u; i < 4u; ++i) {
      const uint dim = lane + i * 32u;
      if (dim < D) acc[i] = fma(ws, part[dim], acc[i]);
    }
  }
  const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
  const uint base = h * D;
  for (uint i = 0u; i < 4u; ++i) {
    const uint dim = lane + i * 32u;
    if (dim < D) {
      const float attention = ink_bf_ld(ink_bf_st(acc[i] * inv));
      const float g = ink_bf_ld(gate[base + dim]);
      out[base + dim] = ink_bf_st(attention / (1.0f + metal::exp(-g)));
    }
  }
}
)";

}  // namespace oxil::metal
