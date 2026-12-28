#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unistd.h>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

// Format-agnostic sub-tensor descriptor inside a shard file (MXFP4=4, GGML=2, Q3/Affine=6, FITQ=8, Qwen4=9).
struct HyprexSubTensor {
  std::uint32_t shard_idx = 0u;
  std::uint64_t file_off = 0u;
  std::uint32_t bytes = 0u;
  std::uint32_t dst_off = 0u;
};

struct HyprexExpertSpec {
  static constexpr std::uint32_t kMaxSub = 10u;
  std::uint32_t n_sub = 0u;
  std::uint32_t slot_bytes = 0u;
  std::uint32_t meta0 = 0u;
  std::uint32_t meta1 = 0u;
  HyprexSubTensor subs[kMaxSub] = {};
};

struct HyprexSplitPlan {
  std::uint32_t pinned_layers = 0u;
  std::uint32_t tiered_layers = 0u;
  std::uint32_t arena_slots = 0u;
  std::uint64_t arena_bytes = 0u;
};

struct HyprexStatsSnapshot {
  bool active = false;
  std::uint32_t pinned_layers = 0u;
  std::uint32_t tiered_layers = 0u;
  std::uint32_t arena_slots = 0u;
  std::uint32_t total_tiered_experts = 0u;
  std::uint64_t arena_bytes = 0u;
  std::uint64_t bypass_bytes = 0u;
  std::uint64_t hits = 0u;
  std::uint64_t misses = 0u;
  std::uint64_t prefill_bypass_loads = 0u;
  std::uint64_t ssd_read_bytes = 0u;
  double ssd_read_ms = 0.0;
};

// Computes the empirically optimal asymmetric early-layer pinning vs global decayed-LFU pool split.
// Preserves at least ~33% residency per tiered layer so hot Zipfian tail experts avoid thrashing.
HyprexSplitPlan hyprex_plan_asymmetric_split(
    std::uint32_t total_moe_layers,
    std::uint32_t experts_per_layer,
    std::uint64_t expert_slot_bytes,
    std::uint64_t total_expert_budget_bytes) noexcept;

// Process-wide HYPREX policy configured from CLI flags (`--hyprex auto|off`, `--hyprex-budget-gb`).
// Applies uniformly to both Mistral 5 and Qwen 4 engines; env vars remain active when unset.
void oxil_metal_hyprex_set_policy(bool disabled, std::uint64_t budget_bytes) noexcept;
bool oxil_metal_hyprex_is_disabled() noexcept;
std::uint64_t hyprex_policy_budget_bytes() noexcept;

#ifdef __OBJC__

// Format-agnostic GPU-resident expert cache backed by chunked `StorageModeShared` MTLBuffer slabs
// (respecting `device.maxBufferLength`), global decayed-LFU eviction, `PrefillBypass` protection,
// and 16 KiB-aligned `F_NOCACHE` parallel `pread` (zero OS page-cache pollution, zero swap).
class HyprexArena {
 public:
  HyprexArena(
      id<MTLDevice> dev,
      const std::vector<std::string>& shard_paths,
      std::uint32_t n_tiered_layers,
      std::uint32_t experts_per_layer,
      std::vector<HyprexExpertSpec> specs,
      std::uint64_t arena_budget_bytes,
      std::uint32_t pinned_layers_count,
      std::uint64_t max_slab_bytes_override = 0ULL);

  ~HyprexArena();

  HyprexArena(const HyprexArena&) = delete;
  HyprexArena& operator=(const HyprexArena&) = delete;

  // Appends immutable Tier-1 arena slab buffers to `dst` for `MTLResidencySet` / Metal 3 tracking.
  void append_arena_buffers(std::vector<id<MTLBuffer>>& dst) const;

  // Appends lazy `PrefillBypass` slab buffers to `dst` for Tier-2 scratch residency / Metal 3.
  void append_bypass_buffers(std::vector<id<MTLBuffer>>& dst) const;

  // Reclaims large `PrefillBypass` slabs (> 256 MiB) on decode. Call from the main thread before
  // spawning async overlap I/O so residency updates never race with `bypass_slabs_`.
  bool maybe_shrink_bypass_on_decode() noexcept;

  // Lock-free-I/O fast path for decode: returns `true` iff EVERY expert in `uniq_eids` is already
  // resident in the Tier-1 arena (updating DLFU scores/hits and `out_gpu_addrs` in-place).
  // Returns `false` with zero state mutations if at least one expert misses.
  bool try_resolve_hits_only(
      std::uint32_t tiered_layer_idx,
      const std::uint32_t* uniq_eids,
      std::size_t n_uniq,
      std::uint64_t* out_gpu_addrs) noexcept;

  // Resolves `uniq_eids[0..n_uniq-1]` for `tiered_layer_idx`, loading any cache misses from SSD
  // via `F_NOCACHE` parallel aligned `pread` directly into `MTLBuffer.contents`.
  // Writes each expert's 64-bit GPU base address into `out_gpu_addrs[0..n_uniq-1]`.
  // Returns `true` if `PrefillBypass` allocated or reclaimed a slab (caller marks residency dirty).
  bool resolve_layer(
      std::uint32_t tiered_layer_idx,
      const std::uint32_t* uniq_eids,
      std::size_t n_uniq,
      bool is_prefill,
      std::uint64_t* out_gpu_addrs);

  const HyprexExpertSpec& spec(std::uint32_t tiered_layer_idx, std::uint32_t eid) const;
  HyprexStatsSnapshot stats() const noexcept;
  std::uint32_t arena_slots() const noexcept { return num_slots_; }
  std::size_t slab_count() const noexcept { return slabs_.size(); }
  std::size_t bypass_slab_count() const noexcept { return bypass_slabs_.size(); }

 private:
  struct Slab {
    id<MTLBuffer> buf = nil;
    std::uint8_t* host_ptr = nullptr;
    std::uint64_t gpu_addr = 0u;
    std::uint32_t slot_count = 0u;
  };

  struct ShardFd {
    int fd = -1;
    std::uint64_t file_size = 0u;
    ShardFd() = default;
    ShardFd(int f, std::uint64_t sz) noexcept : fd(f), file_size(sz) {}
    ~ShardFd() {
      if (fd >= 0) ::close(fd);
    }
    ShardFd(const ShardFd&) = delete;
    ShardFd& operator=(const ShardFd&) = delete;
    ShardFd(ShardFd&& o) noexcept : fd(o.fd), file_size(o.file_size) {
      o.fd = -1;
      o.file_size = 0u;
    }
    ShardFd& operator=(ShardFd&& o) noexcept {
      if (this != &o) {
        if (fd >= 0) ::close(fd);
        fd = o.fd;
        file_size = o.file_size;
        o.fd = -1;
        o.file_size = 0u;
      }
      return *this;
    }
  };

  struct IoTask {
    int fd = -1;
    std::uint64_t file_off = 0u;
    std::uint64_t file_size = 0u;
    std::size_t bytes = 0u;
    std::uint8_t* dst = nullptr;
  };

  void alloc_slabs_for_slots(
      id<MTLDevice> dev,
      std::uint32_t target_slots,
      std::uint64_t max_slab_bytes,
      std::vector<Slab>& out_slabs,
      std::uint32_t& out_slots_per_slab,
      std::uint32_t& out_total_slots,
      std::uint64_t& out_total_bytes,
      NSString* label_prefix);

  bool ensure_bypass_capacity(std::uint32_t needed_slots);
  void execute_io_batch(const std::vector<IoTask>& tasks);

  id<MTLDevice> dev_ = nil;
  std::vector<ShardFd> shard_fds_;
  std::uint32_t n_tiered_layers_ = 0u;
  std::uint32_t experts_per_layer_ = 0u;
  std::uint32_t pinned_layers_ = 0u;
  std::size_t slot_stride_ = 0u;
  std::uint64_t max_slab_bytes_ = 0u;
  std::vector<HyprexExpertSpec> specs_;

  // Chunked Tier-1 arena slabs (immutable after init).
  std::vector<Slab> slabs_;
  std::uint32_t slots_per_slab_ = 0u;
  std::uint32_t num_slots_ = 0u;
  std::uint64_t arena_bytes_ = 0u;

  // Lazy chunked `PrefillBypass` slabs (protects hot decode cache from cold prefill churn).
  std::vector<Slab> bypass_slabs_;
  std::uint32_t bypass_slots_per_slab_ = 0u;
  std::uint32_t bypass_total_slots_ = 0u;
  std::atomic<std::uint64_t> bypass_bytes_{0u};

  // Global decayed-LFU directory over `n_tiered_layers_ * experts_per_layer_` logical experts.
  std::vector<std::int32_t> expert_to_slot_;
  std::vector<std::int32_t> slot_to_expert_;
  std::vector<float> scores_;
  std::vector<std::uint64_t> last_tick_;
  std::vector<std::uint64_t> pinned_step_;
  std::uint32_t free_cursor_ = 0u;
  std::uint64_t step_id_ = 0u;
  std::uint64_t decode_ticks_ = 0u;

  // Live lock-free telemetry counters (read safely from `/health` without locking engine mutex).
  std::atomic<std::uint64_t> hits_{0u};
  std::atomic<std::uint64_t> misses_{0u};
  std::atomic<std::uint64_t> prefill_bypass_loads_{0u};
  std::atomic<std::uint64_t> ssd_read_bytes_{0u};
  std::atomic<std::uint64_t> ssd_read_us_{0u};
};

#endif

}  // namespace oxil::metal
