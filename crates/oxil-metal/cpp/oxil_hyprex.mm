#import "oxil_hyprex.hpp"
#import "oxil_context.hpp"

#import <Foundation/Foundation.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace oxil::metal {

namespace {

std::atomic<bool> g_hyprex_cli_disabled{false};
std::atomic<std::uint64_t> g_hyprex_cli_budget_bytes{0ULL};

constexpr std::size_t kIoPage = 16384u;
constexpr std::size_t kMaxIoWorkers = 8u;         // Step 0A sweet spot: 6.46 GB/s, +0 MB page cache
constexpr std::size_t kThermalIoWorkers = 4u;     // Fanless / Low-Power guardrail: halves peak SSD heat

std::size_t effective_io_workers() noexcept {
  static std::atomic<std::uint64_t> check_cnt{0u};
  static std::atomic<std::size_t> cached_qd{kMaxIoWorkers};
  static std::atomic<bool> logged_throttle{false};
  const std::uint64_t n = check_cnt.fetch_add(1u, std::memory_order_relaxed);
  if ((n & 63u) == 0u) {
    NSProcessInfo* pi = [NSProcessInfo processInfo];
    const bool throttled =
        pi.lowPowerModeEnabled || (pi.thermalState >= NSProcessInfoThermalStateSerious);
    const std::size_t qd = throttled ? kThermalIoWorkers : kMaxIoWorkers;
    cached_qd.store(qd, std::memory_order_relaxed);
    if (throttled && !logged_throttle.exchange(true, std::memory_order_relaxed)) {
      std::fprintf(
          stderr,
          "[oxil-hyprex] thermal/low-power guardrail active: capping SSD I/O workers %zu -> %zu\n",
          kMaxIoWorkers, kThermalIoWorkers);
    }
  }
  return cached_qd.load(std::memory_order_relaxed);
}
constexpr std::uint64_t kDefaultMaxSlab = 1ULL << 30;  // 1 GiB slabs (well below maxBufferLength)
constexpr std::uint64_t kDefaultBypassSlab = 256ULL << 20;
constexpr std::uint64_t kBypassShrinkThreshold = 256ULL << 20;
constexpr float kDlfuDecay16 = 0.92292976f;       // 0.995^16 applied every 16 decode steps

inline std::size_t align64(std::size_t n) noexcept {
  return (n + 63u) & ~std::size_t(63u);
}

inline std::size_t align_page(std::size_t n) noexcept {
  return (n + kIoPage - 1u) & ~(kIoPage - 1u);
}

struct AlignedBounce {
  void* ptr = nullptr;
  std::size_t cap = 0u;

  ~AlignedBounce() { std::free(ptr); }

  std::uint8_t* ensure(std::size_t need) {
    if (cap >= need && ptr != nullptr) {
      return static_cast<std::uint8_t*>(ptr);
    }
    const std::size_t alloc_len = std::max<std::size_t>(align_page(need), 2ULL << 20);
    void* fresh = nullptr;
    if (::posix_memalign(&fresh, kIoPage, alloc_len) != 0 || !fresh) {
      return nullptr;
    }
    std::free(ptr);
    ptr = fresh;
    cap = alloc_len;
    return static_cast<std::uint8_t*>(ptr);
  }
};

bool pread_exact_span(int fd, void* dst, std::size_t want_at_least, std::size_t req_len,
                      std::uint64_t off) noexcept {
  std::size_t done = 0u;
  auto* out = static_cast<std::uint8_t*>(dst);
  while (done < want_at_least) {
    const std::size_t rem = req_len - done;
    const ssize_t n = ::pread(fd, out + done, rem, static_cast<off_t>(off + done));
    if (n > 0) {
      done += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

}  // namespace

HyprexSplitPlan hyprex_plan_asymmetric_split(
    std::uint32_t total_moe_layers,
    std::uint32_t experts_per_layer,
    std::uint64_t expert_slot_bytes,
    std::uint64_t total_expert_budget_bytes) noexcept {
  HyprexSplitPlan plan{};
  if (total_moe_layers == 0u || experts_per_layer == 0u || expert_slot_bytes == 0u) {
    return plan;
  }
  const std::uint64_t total_all =
      std::uint64_t(total_moe_layers) * std::uint64_t(experts_per_layer);
  const std::uint64_t total_slots = total_expert_budget_bytes / expert_slot_bytes;
  if (total_slots >= total_all) {
    plan.pinned_layers = total_moe_layers;
    plan.tiered_layers = 0u;
    return plan;
  }

  // Empirical Step 0B law: keep at least ~33% of experts per tiered layer in the global DLFU pool
  // (`168/512` for Mistral 5) so Zipfian tail layers sustain 90-97% hit rates without thrashing,
  // and pin the maximum number of high-entropy early MoE layers `0..P-1` 100% resident in RAM.
  const std::uint64_t E = experts_per_layer;
  const std::uint64_t min_per_tiered =
      (E > 1u) ? std::max<std::uint64_t>(1u, std::min<std::uint64_t>(E - 1u, (E * 33u) / 100u))
               : 0u;
  const std::uint64_t floor_all = std::uint64_t(total_moe_layers) * min_per_tiered;
  std::uint32_t pinned = 0u;
  if (total_slots > floor_all && E > min_per_tiered) {
    const std::uint64_t p_raw = (total_slots - floor_all) / (E - min_per_tiered);
    pinned = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(p_raw, std::uint64_t(total_moe_layers - 1u)));
  }

  const std::uint64_t pinned_slots = std::uint64_t(pinned) * E;
  const std::uint64_t arena_slots =
      (total_slots > pinned_slots) ? (total_slots - pinned_slots) : 0u;
  const std::uint32_t tiered = total_moe_layers - pinned;
  const std::uint64_t max_tiered_slots = std::uint64_t(tiered) * E;
  const std::uint32_t clamped_arena = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(arena_slots, max_tiered_slots));

  plan.pinned_layers = pinned;
  plan.tiered_layers = tiered;
  plan.arena_slots = clamped_arena;
  plan.arena_bytes = std::uint64_t(clamped_arena) * expert_slot_bytes;
  return plan;
}

HyprexArena::HyprexArena(
    id<MTLDevice> dev,
    const std::vector<std::string>& shard_paths,
    std::uint32_t n_tiered_layers,
    std::uint32_t experts_per_layer,
    std::vector<HyprexExpertSpec> specs,
    std::uint64_t arena_budget_bytes,
    std::uint32_t pinned_layers_count,
    std::uint64_t max_slab_bytes_override)
    : dev_(dev),
      n_tiered_layers_(n_tiered_layers),
      experts_per_layer_(experts_per_layer),
      pinned_layers_(pinned_layers_count),
      specs_(std::move(specs)) {
  const std::size_t total_experts =
      std::size_t(n_tiered_layers_) * std::size_t(experts_per_layer_);
  if (!dev_ || n_tiered_layers_ == 0u || experts_per_layer_ == 0u ||
      specs_.size() != total_experts) {
    throw std::runtime_error("oxil-hyprex: invalid arena dimensions or specs count");
  }

  // Open dedicated O_RDONLY FDs with F_NOCACHE so tiered expert reads never pollute macOS page cache.
  shard_fds_.reserve(shard_paths.size());
  for (const auto& path : shard_paths) {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      throw std::runtime_error("oxil-hyprex: failed to open shard: " + path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
      ::close(fd);
      throw std::runtime_error("oxil-hyprex: failed to fstat shard: " + path);
    }
    (void)::fcntl(fd, F_NOCACHE, 1);
    shard_fds_.push_back(ShardFd{fd, static_cast<std::uint64_t>(st.st_size)});
  }

  // Validate every sub-tensor against shard bounds and determine uniform aligned slot stride.
  std::size_t max_slot = 0u;
  for (const auto& sp : specs_) {
    if (sp.n_sub == 0u || sp.n_sub > HyprexExpertSpec::kMaxSub || sp.slot_bytes == 0u) {
      throw std::runtime_error("oxil-hyprex: invalid expert spec sub-tensor count");
    }
    for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
      const auto& sub = sp.subs[k];
      if (sub.shard_idx >= shard_fds_.size()) {
        throw std::runtime_error("oxil-hyprex: expert sub-tensor shard_idx out of range");
      }
      const std::uint64_t fsz = shard_fds_[sub.shard_idx].file_size;
      if (sub.file_off > fsz || std::uint64_t(sub.bytes) > fsz - sub.file_off) {
        throw std::runtime_error("oxil-hyprex: expert sub-tensor exceeds shard file size");
      }
      if (std::uint64_t(sub.dst_off) + std::uint64_t(sub.bytes) > std::uint64_t(sp.slot_bytes)) {
        throw std::runtime_error("oxil-hyprex: expert sub-tensor exceeds slot_bytes");
      }
    }
    max_slot = std::max<std::size_t>(max_slot, sp.slot_bytes);
  }
  slot_stride_ = align64(max_slot);

  const std::uint64_t hw_half = static_cast<std::uint64_t>(dev_.maxBufferLength) / 2ULL;
  const std::uint64_t default_cap = std::min<std::uint64_t>(kDefaultMaxSlab, std::max<std::uint64_t>(hw_half, slot_stride_));
  max_slab_bytes_ = (max_slab_bytes_override > 0ULL)
      ? std::max<std::uint64_t>(max_slab_bytes_override, slot_stride_)
      : default_cap;

  const std::uint32_t target_slots = static_cast<std::uint32_t>(
      std::min<std::uint64_t>(arena_budget_bytes / slot_stride_, std::uint64_t(total_experts)));
  if (target_slots > 0u) {
    alloc_slabs_for_slots(
        dev_, target_slots, max_slab_bytes_, slabs_, slots_per_slab_, num_slots_, arena_bytes_,
        @"oxil.hyprex.slab");
  }

  expert_to_slot_.assign(total_experts, -1);
  slot_to_expert_.assign(num_slots_, -1);
  scores_.assign(total_experts, 0.0f);
  last_tick_.assign(total_experts, 0u);
  pinned_step_.assign(num_slots_, 0u);
}

HyprexArena::~HyprexArena() {
  for (auto& s : shard_fds_) {
    if (s.fd >= 0) {
      ::close(s.fd);
      s.fd = -1;
    }
  }
  shard_fds_.clear();

  // PR #90 safety: if Metal 4 was poisoned by a timeout, quarantine MTLBuffers instead of releasing.
  if (OxilContext::instance().m4_poisoned()) {
    auto retired = std::make_shared<std::vector<id<MTLBuffer>>>();
    retired->reserve(slabs_.size() + bypass_slabs_.size());
    for (auto& sl : slabs_) {
      if (sl.buf) {
        retired->push_back(sl.buf);
        sl.buf = nil;
      }
    }
    for (auto& sl : bypass_slabs_) {
      if (sl.buf) {
        retired->push_back(sl.buf);
        sl.buf = nil;
      }
    }
    if (!retired->empty()) {
      OxilContext::instance().retire_owned(std::move(retired));
    }
  }
  slabs_.clear();
  bypass_slabs_.clear();
}

void HyprexArena::alloc_slabs_for_slots(
    id<MTLDevice> dev,
    std::uint32_t target_slots,
    std::uint64_t max_slab_bytes,
    std::vector<Slab>& out_slabs,
    std::uint32_t& out_slots_per_slab,
    std::uint32_t& out_total_slots,
    std::uint64_t& out_total_bytes,
    NSString* label_prefix) {
  const std::uint32_t sps = static_cast<std::uint32_t>(
      std::max<std::uint64_t>(1u, max_slab_bytes / slot_stride_));
  out_slots_per_slab = sps;
  std::uint32_t rem = target_slots;
  while (rem > 0u) {
    const std::uint32_t cnt = std::min<std::uint32_t>(rem, sps);
    const std::size_t bytes = std::size_t(cnt) * slot_stride_;
    id<MTLBuffer> buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) {
      throw std::runtime_error("oxil-hyprex: MTLBuffer slab allocation failed");
    }
    buf.label = [NSString stringWithFormat:@"%@.%zu", label_prefix, out_slabs.size()];
    out_slabs.push_back(Slab{
        buf,
        static_cast<std::uint8_t*>(buf.contents),
        buf.gpuAddress,
        cnt,
    });
    out_total_slots += cnt;
    out_total_bytes += bytes;
    rem -= cnt;
  }
}

bool HyprexArena::ensure_bypass_capacity(std::uint32_t needed_slots) {
  if (bypass_total_slots_ >= needed_slots) return false;
  const std::uint64_t cap_b = std::min<std::uint64_t>(max_slab_bytes_, kDefaultBypassSlab);
  const std::uint32_t sps = static_cast<std::uint32_t>(
      std::max<std::uint64_t>(1u, cap_b / slot_stride_));
  if (bypass_slots_per_slab_ == 0u) bypass_slots_per_slab_ = sps;
  while (bypass_total_slots_ < needed_slots) {
    const std::uint32_t rem = needed_slots - bypass_total_slots_;
    const std::uint32_t cnt = std::min<std::uint32_t>(
        bypass_slots_per_slab_, std::max<std::uint32_t>(rem, std::min<std::uint32_t>(16u, bypass_slots_per_slab_)));
    const std::size_t bytes = std::size_t(cnt) * slot_stride_;
    id<MTLBuffer> buf = [dev_ newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) {
      throw std::runtime_error("oxil-hyprex: PrefillBypass MTLBuffer allocation failed");
    }
    buf.label = [NSString stringWithFormat:@"oxil.hyprex.bypass.%zu", bypass_slabs_.size()];
    bypass_slabs_.push_back(Slab{
        buf,
        static_cast<std::uint8_t*>(buf.contents),
        buf.gpuAddress,
        cnt,
    });
    bypass_total_slots_ += cnt;
    bypass_bytes_.fetch_add(bytes, std::memory_order_relaxed);
  }
  return true;
}

void HyprexArena::append_arena_buffers(std::vector<id<MTLBuffer>>& dst) const {
  for (const auto& sl : slabs_) {
    if (sl.buf) dst.push_back(sl.buf);
  }
}

void HyprexArena::append_bypass_buffers(std::vector<id<MTLBuffer>>& dst) const {
  for (const auto& sl : bypass_slabs_) {
    if (sl.buf) dst.push_back(sl.buf);
  }
}

const HyprexExpertSpec& HyprexArena::spec(
    std::uint32_t tiered_layer_idx, std::uint32_t eid) const {
  if (tiered_layer_idx >= n_tiered_layers_ || eid >= experts_per_layer_) {
    throw std::runtime_error("oxil-hyprex: spec index out of range");
  }
  return specs_[std::size_t(tiered_layer_idx) * experts_per_layer_ + eid];
}

void HyprexArena::execute_io_batch(const std::vector<IoTask>& tasks) {
  if (tasks.empty()) return;
  const auto t0 = std::chrono::steady_clock::now();
  std::uint64_t total_b = 0u;
  for (const auto& t : tasks) total_b += t.bytes;

  struct WorkerCtx {
    const IoTask* tasks = nullptr;
    std::size_t count = 0u;
    std::atomic<std::size_t> cursor{0u};
    std::atomic<std::size_t> failures{0u};
  };

  WorkerCtx wctx;
  wctx.tasks = tasks.data();
  wctx.count = tasks.size();

  auto worker_fn = [](void* raw_ctx, std::size_t /*worker_idx*/) {
    auto* c = static_cast<WorkerCtx*>(raw_ctx);
    thread_local AlignedBounce bounce;
    while (true) {
      const std::size_t idx = c->cursor.fetch_add(1u, std::memory_order_relaxed);
      if (idx >= c->count) break;
      const auto& t = c->tasks[idx];
      const bool direct_aligned =
          ((t.file_off & (kIoPage - 1u)) == 0u) &&
          ((t.bytes & (kIoPage - 1u)) == 0u) &&
          ((reinterpret_cast<std::uintptr_t>(t.dst) & (kIoPage - 1u)) == 0u);
      if (direct_aligned) {
        if (!pread_exact_span(t.fd, t.dst, t.bytes, t.bytes, t.file_off)) {
          c->failures.fetch_add(1u, std::memory_order_relaxed);
        }
      } else {
        const std::uint64_t a0 = t.file_off & ~std::uint64_t(kIoPage - 1u);
        const std::size_t lead = static_cast<std::size_t>(t.file_off - a0);
        const std::size_t need = lead + t.bytes;
        const std::size_t alen = align_page(need);
        std::uint8_t* tmp = bounce.ensure(alen);
        if (!tmp) {
          c->failures.fetch_add(1u, std::memory_order_relaxed);
          continue;
        }
        const std::size_t req_len =
            static_cast<std::size_t>(std::min<std::uint64_t>(alen, t.file_size - a0));
        if (!pread_exact_span(t.fd, tmp, need, req_len, a0)) {
          c->failures.fetch_add(1u, std::memory_order_relaxed);
          continue;
        }
        std::memcpy(t.dst, tmp + lead, t.bytes);
      }
    }
  };

  const std::size_t n_workers = std::min<std::size_t>(tasks.size(), effective_io_workers());
  if (n_workers <= 1u) {
    worker_fn(&wctx, 0u);
  } else {
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    dispatch_apply_f(n_workers, q, &wctx, worker_fn);
  }

  const auto elapsed_us = static_cast<std::uint64_t>(
      std::max<std::int64_t>(0, std::chrono::duration_cast<std::chrono::microseconds>(
          std::chrono::steady_clock::now() - t0).count()));
  ssd_read_bytes_.fetch_add(total_b, std::memory_order_relaxed);
  ssd_read_us_.fetch_add(elapsed_us, std::memory_order_relaxed);

  if (wctx.failures.load(std::memory_order_relaxed) > 0u) {
    throw std::runtime_error("oxil-hyprex: F_NOCACHE pread failed during expert load");
  }
}

bool HyprexArena::maybe_shrink_bypass_on_decode() noexcept {
  if (bypass_bytes_.load(std::memory_order_relaxed) > kBypassShrinkThreshold &&
      !OxilContext::instance().m4_poisoned()) {
    bypass_slabs_.clear();
    bypass_total_slots_ = 0u;
    bypass_bytes_.store(0u, std::memory_order_relaxed);
    return true;
  }
  return false;
}

bool HyprexArena::try_resolve_hits_only(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* uniq_eids,
    std::size_t n_uniq,
    std::uint64_t* out_gpu_addrs) noexcept {
  if (tiered_layer_idx >= n_tiered_layers_) return false;
  if (n_uniq == 0u) return true;
  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::uint32_t eid = uniq_eids[i];
    if (eid >= experts_per_layer_ || expert_to_slot_[layer_base + eid] < 0) {
      return false;
    }
  }
  ++step_id_;
  ++decode_ticks_;
  if ((decode_ticks_ & 15u) == 0u) {
    for (float& sc : scores_) sc *= kDlfuDecay16;
  }
  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::size_t gidx = layer_base + uniq_eids[i];
    scores_[gidx] += 1.0f;
    last_tick_[gidx] = step_id_;
    const std::uint32_t slot = static_cast<std::uint32_t>(expert_to_slot_[gidx]);
    pinned_step_[slot] = step_id_;
    const std::uint32_t si = slot / slots_per_slab_;
    const std::uint32_t li = slot % slots_per_slab_;
    out_gpu_addrs[i] = slabs_[si].gpu_addr + std::uint64_t(li) * slot_stride_;
  }
  hits_.fetch_add(n_uniq, std::memory_order_relaxed);
  return true;
}

bool HyprexArena::resolve_layer(
    std::uint32_t tiered_layer_idx,
    const std::uint32_t* uniq_eids,
    std::size_t n_uniq,
    bool is_prefill,
    std::uint64_t* out_gpu_addrs) {
  if (tiered_layer_idx >= n_tiered_layers_) {
    throw std::runtime_error("oxil-hyprex: tiered_layer_idx out of range");
  }
  if (n_uniq == 0u) return false;

  // Reclaim large cold-prefill `PrefillBypass` slabs (> 256 MiB) as soon as decode resumes.
  const bool bypass_shrank = !is_prefill && maybe_shrink_bypass_on_decode();
  bool bypass_changed = bypass_shrank;

  ++step_id_;
  if (!is_prefill) {
    ++decode_ticks_;
    if ((decode_ticks_ & 15u) == 0u) {
      for (float& sc : scores_) sc *= kDlfuDecay16;
    }
  }

  const std::size_t layer_base = std::size_t(tiered_layer_idx) * std::size_t(experts_per_layer_);
  std::vector<std::uint32_t> miss_pos;
  miss_pos.reserve(n_uniq);
  std::uint64_t step_hits = 0u;

  // Pass 1: Pin every currently resident HIT for this layer so miss admissions never evict them.
  for (std::size_t i = 0u; i < n_uniq; ++i) {
    const std::uint32_t eid = uniq_eids[i];
    if (eid >= experts_per_layer_) {
      throw std::runtime_error("oxil-hyprex: expert id out of range");
    }
    const std::size_t gidx = layer_base + eid;
    if (!is_prefill) {
      scores_[gidx] += 1.0f;
      last_tick_[gidx] = step_id_;
    }
    const std::int32_t slot = expert_to_slot_[gidx];
    if (slot >= 0) {
      pinned_step_[static_cast<std::size_t>(slot)] = step_id_;
      const std::uint32_t si = static_cast<std::uint32_t>(slot) / slots_per_slab_;
      const std::uint32_t li = static_cast<std::uint32_t>(slot) % slots_per_slab_;
      out_gpu_addrs[i] = slabs_[si].gpu_addr + std::uint64_t(li) * slot_stride_;
      ++step_hits;
    } else {
      miss_pos.push_back(static_cast<std::uint32_t>(i));
    }
  }

  if (step_hits > 0u) hits_.fetch_add(step_hits, std::memory_order_relaxed);
  if (miss_pos.empty()) return bypass_changed;
  misses_.fetch_add(miss_pos.size(), std::memory_order_relaxed);

  // Pass 2 (Transactional Plan): Choose arena or `PrefillBypass` slots WITHOUT mutating the
  // cache directory yet. If bypass allocation or F_NOCACHE I/O fails, no unpopulated expert is
  // ever marked resident!
  const bool allow_evict = !is_prefill;
  const bool allow_free_fill = (!is_prefill || decode_ticks_ == 0u);

  struct PlannedLoad {
    std::uint32_t pos;
    std::uint32_t slot;
    std::uint32_t new_gidx;
    std::int32_t old_gidx;
  };
  std::vector<PlannedLoad> arena_loads;
  arena_loads.reserve(miss_pos.size());
  std::vector<std::uint32_t> bypass_miss_indices;

  std::uint32_t next_free = free_cursor_;
  std::size_t m_idx = 0u;
  if (allow_free_fill) {
    while (m_idx < miss_pos.size() && next_free < num_slots_) {
      const std::uint32_t pos = miss_pos[m_idx++];
      const std::uint32_t eid = uniq_eids[pos];
      const std::uint32_t slot = next_free++;
      arena_loads.push_back(PlannedLoad{
          pos, slot, static_cast<std::uint32_t>(layer_base + eid), -1});
    }
  }

  // Remaining misses: evict lowest-(score, last_tick) unpinned previously-used slots on decode.
  const std::size_t rem_misses = miss_pos.size() - m_idx;
  if (rem_misses > 0u) {
    if (allow_evict && free_cursor_ > 0u) {
      struct Victim {
        float score;
        std::uint64_t tick;
        std::uint32_t slot;
      };
      std::vector<Victim> cands;
      cands.reserve(free_cursor_);
      for (std::uint32_t s = 0u; s < free_cursor_; ++s) {
        if (pinned_step_[s] == step_id_) continue;
        const std::int32_t old_g = slot_to_expert_[s];
        const float sc = (old_g >= 0) ? scores_[static_cast<std::size_t>(old_g)] : -1.0f;
        const std::uint64_t tk = (old_g >= 0) ? last_tick_[static_cast<std::size_t>(old_g)] : 0u;
        cands.push_back(Victim{sc, tk, s});
      }
      const std::size_t take = std::min<std::size_t>(rem_misses, cands.size());
      if (take > 0u) {
        auto cmp = [](const Victim& a, const Victim& b) {
          return (a.score != b.score) ? (a.score < b.score) : (a.tick < b.tick);
        };
        if (take < cands.size()) {
          std::nth_element(
              cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(take), cands.end(), cmp);
        }
        for (std::size_t k = 0u; k < take; ++k) {
          const std::uint32_t slot = cands[k].slot;
          const std::uint32_t pos = miss_pos[m_idx++];
          const std::uint32_t eid = uniq_eids[pos];
          arena_loads.push_back(PlannedLoad{
              pos, slot, static_cast<std::uint32_t>(layer_base + eid), slot_to_expert_[slot]});
        }
      }
    }
    while (m_idx < miss_pos.size()) {
      bypass_miss_indices.push_back(miss_pos[m_idx++]);
    }
  }

  if (!bypass_miss_indices.empty()) {
    if (ensure_bypass_capacity(static_cast<std::uint32_t>(bypass_miss_indices.size()))) {
      bypass_changed = true;
    }
    prefill_bypass_loads_.fetch_add(bypass_miss_indices.size(), std::memory_order_relaxed);
  }

  // Pass 3: Flatten all sub-tensor I/O tasks and execute in parallel with F_NOCACHE QD=8.
  std::vector<IoTask> tasks;
  tasks.reserve((arena_loads.size() + bypass_miss_indices.size()) * 4u);

  auto enqueue_expert = [&](std::uint32_t pos, std::uint8_t* dst_host, std::uint64_t dst_gpu) {
    out_gpu_addrs[pos] = dst_gpu;
    const auto& sp = specs_[layer_base + uniq_eids[pos]];
    for (std::uint32_t k = 0u; k < sp.n_sub; ++k) {
      const auto& sub = sp.subs[k];
      const auto& sf = shard_fds_[sub.shard_idx];
      tasks.push_back(IoTask{
          sf.fd,
          sub.file_off,
          sf.file_size,
          sub.bytes,
          dst_host + sub.dst_off,
      });
    }
  };

  for (const auto& pl : arena_loads) {
    const std::uint32_t si = pl.slot / slots_per_slab_;
    const std::uint32_t li = pl.slot % slots_per_slab_;
    const std::size_t byte_off = std::size_t(li) * slot_stride_;
    enqueue_expert(pl.pos, slabs_[si].host_ptr + byte_off, slabs_[si].gpu_addr + byte_off);
  }

  // Locate each bypass slot across chunked `bypass_slabs_` (slabs may have varying slot counts).
  std::size_t b_slab = 0u;
  std::uint32_t b_local = 0u;
  for (std::uint32_t pos : bypass_miss_indices) {
    while (b_slab < bypass_slabs_.size() && b_local >= bypass_slabs_[b_slab].slot_count) {
      ++b_slab;
      b_local = 0u;
    }
    const std::size_t byte_off = std::size_t(b_local) * slot_stride_;
    enqueue_expert(
        pos,
        bypass_slabs_[b_slab].host_ptr + byte_off,
        bypass_slabs_[b_slab].gpu_addr + byte_off);
    ++b_local;
  }

  try {
    execute_io_batch(tasks);
  } catch (...) {
    // Rollback: any evicted victim slot whose bytes may have been overwritten is invalidated;
    // newly planned experts are never marked resident.
    for (const auto& pl : arena_loads) {
      if (pl.old_gidx >= 0) {
        expert_to_slot_[static_cast<std::size_t>(pl.old_gidx)] = -1;
        slot_to_expert_[pl.slot] = -1;
      }
    }
    throw;
  }

  // Commit directory mutations ONLY after every sub-tensor pread succeeded.
  free_cursor_ = next_free;
  for (const auto& pl : arena_loads) {
    if (pl.old_gidx >= 0) {
      expert_to_slot_[static_cast<std::size_t>(pl.old_gidx)] = -1;
    }
    expert_to_slot_[pl.new_gidx] = static_cast<std::int32_t>(pl.slot);
    slot_to_expert_[pl.slot] = static_cast<std::int32_t>(pl.new_gidx);
    pinned_step_[pl.slot] = step_id_;
  }
  return bypass_changed;
}

HyprexStatsSnapshot HyprexArena::stats() const noexcept {
  return HyprexStatsSnapshot{
      .active = true,
      .pinned_layers = pinned_layers_,
      .tiered_layers = n_tiered_layers_,
      .arena_slots = num_slots_,
      .total_tiered_experts = n_tiered_layers_ * experts_per_layer_,
      .arena_bytes = arena_bytes_,
      .bypass_bytes = bypass_bytes_.load(std::memory_order_relaxed),
      .hits = hits_.load(std::memory_order_relaxed),
      .misses = misses_.load(std::memory_order_relaxed),
      .prefill_bypass_loads = prefill_bypass_loads_.load(std::memory_order_relaxed),
      .ssd_read_bytes = ssd_read_bytes_.load(std::memory_order_relaxed),
      .ssd_read_ms = double(ssd_read_us_.load(std::memory_order_relaxed)) / 1000.0,
  };
}

void oxil_metal_hyprex_set_policy(bool disabled, std::uint64_t budget_bytes) noexcept {
  g_hyprex_cli_disabled.store(disabled, std::memory_order_relaxed);
  g_hyprex_cli_budget_bytes.store(disabled ? 0ULL : budget_bytes, std::memory_order_relaxed);
}

bool oxil_metal_hyprex_is_disabled() noexcept {
  if (g_hyprex_cli_disabled.load(std::memory_order_relaxed)) return true;
  const char* v = std::getenv("OXIL_NO_HYPREX");
  return v && v[0] != '\0' && v[0] != '0';
}

std::uint64_t hyprex_policy_budget_bytes() noexcept {
  if (g_hyprex_cli_disabled.load(std::memory_order_relaxed)) return 0ULL;
  const std::uint64_t cli_b = g_hyprex_cli_budget_bytes.load(std::memory_order_relaxed);
  if (cli_b > 0ULL) return cli_b;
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

}  // namespace oxil::metal
