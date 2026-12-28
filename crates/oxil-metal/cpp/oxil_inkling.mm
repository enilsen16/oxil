#import "oxil_inkling_api.hpp"
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#include "shaders/inkling.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kInklingSlots = 64u;
constexpr std::uint64_t kSlotWorkspace = 512ULL * 1024ULL;
constexpr std::uint64_t kQScratchOff = 0ULL;
constexpr std::uint64_t kRScratchOff = 8192ULL;
constexpr std::uint64_t kPartialsOff = 16384ULL;

std::atomic<std::uint64_t> g_inkling_direct_steps{0};

struct InklingPrepParams {
  std::uint32_t nh;
  std::uint32_t nkv;
  std::uint32_t head_dim;
  std::uint32_t d_rel;
  std::uint32_t new_s;
  std::uint32_t new_row;
  float qk_clip;
  float r_clip;
  float eps;
  float tau;
};

struct InklingCopyParams {
  std::uint32_t nkv;
  std::uint32_t old_s;
  std::uint32_t new_s;
  std::uint32_t old_drop;
  std::uint32_t copy_old;
  std::uint32_t d_vecs;
};

struct InklingAttnParams {
  std::uint32_t nh;
  std::uint32_t nkv;
  std::uint32_t head_dim;
  std::uint32_t d_rel;
  std::uint32_t s_len;
  std::uint32_t rel_extent;
  std::uint32_t splits;
  std::uint32_t gqa;
  std::uint32_t sliding;
  std::uint32_t pad0;
  float scale;
  std::uint32_t pad1;
};

struct InklingDirectEngine {
  explicit InklingDirectEngine(id<MTLDevice> dev)
      : arena(dev, static_cast<std::uint64_t>(kInklingSlots) * kSlotWorkspace, 4096ULL),
        device(dev) {}

  OxilCommandStream& stream(std::uint32_t slot) {
    auto& ptr = streams[slot];
    if (!ptr) ptr = std::make_unique<OxilCommandStream>(/*prefer_metal4=*/false, false);
    return *ptr;
  }

  BufRef workspace(std::uint32_t slot, std::uint64_t off, std::uint64_t nbytes) const {
    const std::uint64_t base = static_cast<std::uint64_t>(slot) * kSlotWorkspace + off;
    const BufRef whole = OxilArena::wrap(arena.private_buf(), base, nbytes);
    return whole;
  }

  OxilArena arena;
  id<MTLDevice> device = nil;
  std::array<std::unique_ptr<OxilCommandStream>, kInklingSlots> streams;
};

InklingDirectEngine& direct_engine() {
  thread_local std::unique_ptr<InklingDirectEngine> engine;
  if (!engine) {
    auto& ctx = OxilContext::instance();
    if (!ctx.device()) {
      throw std::runtime_error("oxil-metal inkling: Metal device unavailable");
    }
    engine = std::make_unique<InklingDirectEngine>(ctx.device());
  }
  return *engine;
}

id<MTLEvent> event_from_u64(std::uint64_t ptr) noexcept {
  if (ptr == 0ULL) return nil;
  return (__bridge id<MTLEvent>)reinterpret_cast<void*>(ptr);
}

std::uint32_t split_count(std::uint32_t s_len) noexcept {
  const std::uint32_t s = std::max(1u, (s_len + 127u) / 128u);
  return std::min(32u, s);
}

}  // namespace

bool oxil_metal_inkling_direct_enabled() {
  const char* no = std::getenv("OXIL_NO_INKLING_DIRECT_METAL");
  if (no && no[0] != '\0' && std::strcmp(no, "0") != 0) return false;
  const char* yes = std::getenv("OXIL_INKLING_DIRECT_METAL");
  if (yes && yes[0] != '\0') {
    if (std::strcmp(yes, "1") == 0 || std::strcmp(yes, "true") == 0) return true;
    if (std::strcmp(yes, "0") == 0 || std::strcmp(yes, "false") == 0) return false;
  }
  // Opt-in until the direct slice is parity-verified; MLX remains the default path.
  return false;
}

std::uint64_t oxil_metal_inkling_direct_steps() {
  return g_inkling_direct_steps.load(std::memory_order_relaxed);
}

void oxil_metal_inkling_attn_step(
    const InklingAttnDesc& d,
    std::uint32_t slot,
    std::uint64_t wait_event_ptr,
    std::uint64_t wait_val,
    std::uint64_t signal_event_ptr,
    std::uint64_t signal_val) {
  if (slot >= kInklingSlots) {
    throw std::invalid_argument("oxil-metal inkling: slot out of range");
  }
  if (d.head_dim != 128u || d.d_rel != 16u || d.n_heads == 0u || d.n_kv == 0u ||
      d.n_heads % d.n_kv != 0u || d.n_heads > 32u || d.new_s == 0u || d.old_s == 0u ||
      d.new_s > d.old_s + 1u) {
    throw std::invalid_argument("oxil-metal inkling: unsupported attention geometry");
  }
  if (d.new_s > 1u && d.old_s != d.new_s && d.old_s != d.new_s - 1u) {
    throw std::invalid_argument("oxil-metal inkling: cache size transition unsupported");
  }
  if (d.q_buf == 0ULL || d.k_buf == 0ULL || d.v_buf == 0ULL || d.r_buf == 0ULL ||
      d.gate_buf == 0ULL || d.sinks_buf == 0ULL || d.q_scale_buf == 0ULL ||
      d.r_scale_buf == 0ULL || d.rel_proj_buf == 0ULL || d.old_k_buf == 0ULL ||
      d.old_v_buf == 0ULL || d.new_k_buf == 0ULL || d.new_v_buf == 0ULL || d.out_buf == 0ULL) {
    throw std::invalid_argument("oxil-metal inkling: null buffer binding");
  }

  auto& ctx = OxilContext::instance();
  auto& eng = direct_engine();
  auto& stream = eng.stream(slot);
  struct Guard {
    OxilCommandStream* s;
    bool armed = true;
    ~Guard() {
      if (armed && s) s->abort();
    }
  } guard{&stream};

  id<MTLComputePipelineState> pso_prep = ctx.get_pipeline(
      "oxil_inkling_prepare_v1", kInklingDirectAttnSource, "inkling_prepare", 31u);
  id<MTLComputePipelineState> pso_copy = ctx.get_pipeline(
      "oxil_inkling_cache_copy_v1", kInklingDirectAttnSource, "inkling_cache_copy", 31u);
  id<MTLComputePipelineState> pso_split = ctx.get_pipeline(
      "oxil_inkling_attn_split_v1", kInklingDirectAttnSource, "inkling_attn_split", 31u);
  id<MTLComputePipelineState> pso_reduce = ctx.get_pipeline(
      "oxil_inkling_attn_reduce_v1", kInklingDirectAttnSource, "inkling_attn_reduce", 31u);
  if (!pso_prep || !pso_copy || !pso_split || !pso_reduce) {
    throw std::runtime_error("oxil-metal inkling: pipeline creation failed");
  }

  const bool sliding = d.sliding != 0u;
  const std::uint32_t copy_old =
      (sliding && d.new_s == d.window && d.old_s >= d.window) ? (d.new_s - 1u) : d.old_s;
  const std::uint32_t old_drop = d.old_s - copy_old;
  const std::uint32_t new_row = d.new_s - 1u;
  const std::uint32_t splits = split_count(d.new_s);

  const BufRef q_scratch = eng.workspace(
      slot, kQScratchOff, static_cast<std::uint64_t>(d.n_heads) * d.head_dim * 2ULL);
  const BufRef r_scratch = eng.workspace(
      slot, kRScratchOff, static_cast<std::uint64_t>(d.n_heads) * d.d_rel * 2ULL);
  const std::uint64_t partials_bytes =
      static_cast<std::uint64_t>(d.n_heads) * splits * 130ULL * 4ULL;
  const BufRef partials = eng.workspace(slot, kPartialsOff, partials_bytes);

  const BufRef q_raw{d.q_buf, d.q_off, 0};
  const BufRef k_raw{d.k_buf, d.k_off, 0};
  const BufRef v_raw{d.v_buf, d.v_off, 0};
  const BufRef r_raw{d.r_buf, d.r_off, 0};
  const BufRef gate{d.gate_buf, d.gate_off, 0};
  const BufRef sinks{d.sinks_buf, d.sinks_off, 0};
  const BufRef q_scale{d.q_scale_buf, d.q_scale_off, 0};
  const BufRef r_scale{d.r_scale_buf, d.r_scale_off, 0};
  const BufRef rel_proj{d.rel_proj_buf, d.rel_proj_off, 0};
  const BufRef old_k{d.old_k_buf, d.old_k_off, 0};
  const BufRef old_v{d.old_v_buf, d.old_v_off, 0};
  const BufRef new_k{d.new_k_buf, d.new_k_off, 0};
  const BufRef new_v{d.new_v_buf, d.new_v_off, 0};
  const BufRef out{d.out_buf, d.out_off, 0};

  id<MTLEvent> wait_ev = event_from_u64(wait_event_ptr);
  id<MTLEvent> signal_ev = event_from_u64(signal_event_ptr);
  stream.begin(false, wait_ev, wait_ev ? wait_val : 0ULL);

  InklingPrepParams pp{};
  pp.nh = d.n_heads;
  pp.nkv = d.n_kv;
  pp.head_dim = d.head_dim;
  pp.d_rel = d.d_rel;
  pp.new_s = d.new_s;
  pp.new_row = new_row;
  pp.qk_clip = d.qk_clip;
  pp.r_clip = d.r_clip;
  pp.eps = d.eps;
  pp.tau = d.tau;
  stream.set_pipeline(pso_prep);
  stream.set_buffer(q_raw, 0);
  stream.set_buffer(k_raw, 1);
  stream.set_buffer(v_raw, 2);
  stream.set_buffer(r_raw, 3);
  stream.set_buffer(q_scale, 4);
  stream.set_buffer(r_scale, 5);
  stream.set_buffer(q_scratch, 6);
  stream.set_buffer(r_scratch, 7);
  stream.set_buffer(new_k, 8);
  stream.set_buffer(new_v, 9);
  stream.set_bytes(&pp, sizeof(pp), 10);
  stream.dispatch(
      MTLSizeMake(1, static_cast<NSUInteger>(2u * d.n_heads + 2u * d.n_kv), 1),
      MTLSizeMake(32, 1, 1));

  if (copy_old > 0u) {
    InklingCopyParams cp{};
    cp.nkv = d.n_kv;
    cp.old_s = d.old_s;
    cp.new_s = d.new_s;
    cp.old_drop = old_drop;
    cp.copy_old = copy_old;
    cp.d_vecs = d.head_dim / 8u;
    const std::uint64_t total =
        static_cast<std::uint64_t>(d.n_kv) * copy_old * cp.d_vecs;
    const NSUInteger grid = static_cast<NSUInteger>((total + 255ULL) / 256ULL);
    stream.set_pipeline(pso_copy);
    stream.set_buffer(old_k, 0);
    stream.set_buffer(old_v, 1);
    stream.set_buffer(new_k, 2);
    stream.set_buffer(new_v, 3);
    stream.set_bytes(&cp, sizeof(cp), 4);
    stream.dispatch(MTLSizeMake(grid, 1, 1), MTLSizeMake(256, 1, 1));
  }
  stream.barrier();

  InklingAttnParams ap{};
  ap.nh = d.n_heads;
  ap.nkv = d.n_kv;
  ap.head_dim = d.head_dim;
  ap.d_rel = d.d_rel;
  ap.s_len = d.new_s;
  ap.rel_extent = d.rel_extent;
  ap.splits = splits;
  ap.gqa = d.n_heads / d.n_kv;
  ap.sliding = d.sliding;
  ap.scale = d.scale;

  stream.set_pipeline(pso_split);
  stream.set_buffer(q_scratch, 0);
  stream.set_buffer(r_scratch, 1);
  stream.set_buffer(rel_proj, 2);
  stream.set_buffer(new_k, 3);
  stream.set_buffer(new_v, 4);
  stream.set_buffer(partials, 5);
  stream.set_bytes(&ap, sizeof(ap), 6);
  stream.dispatch(
      MTLSizeMake(splits, static_cast<NSUInteger>(d.n_heads), 1),
      MTLSizeMake(32, 1, 1));
  stream.barrier();

  stream.set_pipeline(pso_reduce);
  stream.set_buffer(partials, 0);
  stream.set_buffer(sinks, 1);
  stream.set_buffer(gate, 2);
  stream.set_buffer(out, 3);
  stream.set_bytes(&ap, sizeof(ap), 4);
  stream.dispatch(
      MTLSizeMake(static_cast<NSUInteger>(d.n_heads), 1, 1),
      MTLSizeMake(32, 1, 1));

  if (signal_ev) {
    stream.commit_with_external_signal(signal_ev, signal_val);
  } else {
    stream.commit();
  }
  guard.armed = false;
  g_inkling_direct_steps.fetch_add(1ULL, std::memory_order_relaxed);
}

}  // namespace oxil::metal
