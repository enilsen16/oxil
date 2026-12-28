#pragma once

#include "oxil_hyprex.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

struct M5HyprexStats;
struct M5EngineInitDesc;
struct M5BlockDesc;

// FFI entrypoints exposed via `ffi_m5.rs`.
M5HyprexStats oxil_metal_m5_hyprex_stats(std::uint64_t handle);
void oxil_metal_hyprex_selftest();

#ifdef __OBJC__

struct Mistral5EngineImpl;
struct Mistral5PsoTable;
struct M5GpuBlock;
struct M5ScratchLayout;
class OxilCommandStream;

struct M5HyprexPlan {
  bool enabled = false;
  std::uint32_t total_moe_layers = 0u;
  std::uint32_t pinned_moe_layers = 0u;
  std::uint32_t tiered_moe_layers = 0u;
  std::uint64_t total_budget_bytes = 0u;
  std::uint64_t max_slab_bytes_override = 0u;
  std::uint32_t arena_slots_override = 0u;
  bool has_arena_slots_override = false;
};

// Decides before weight resolution whether HYPREX activates for this Mistral 5 checkpoint.
// Returns `enabled = false` with zero overhead when the full model fits in 92% working set
// and no explicit `OXIL_HYPREX_BUDGET_{GB,MB}` override is set.
M5HyprexPlan m5_hyprex_plan_init(
    const Mistral5EngineImpl& eng,
    const M5EngineInitDesc& init);

// Registers one HYPREX-tiered MoE block without touching `mmap` windows, populating
// `specs_out` with exact `(shard_idx, file_off, bytes, dst_off)` descriptors and returning
// the small `[moe_num_experts]` GPU pointer table updated per step.
id<MTLBuffer> m5_hyprex_register_tiered_block(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5BlockDesc& bd,
    M5GpuBlock& gb,
    std::uint32_t tiered_layer_idx,
    std::vector<HyprexExpertSpec>& specs_out);

// Instantiates `eng.hyprex` sized to the exact remaining budget after fixed + pinned weights.
void m5_hyprex_finalize_arena(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5EngineInitDesc& init,
    const M5HyprexPlan& plan,
    std::vector<HyprexExpertSpec> specs,
    const std::vector<id<MTLBuffer>>& fixed_and_pinned_bufs);

// Unified synchronous HYPREX MoE execution path shared by solo (`exec`), batch (`batch`),
// and batch-MTP (`batch_mtp`): router+shared -> sync -> F_NOCACHE miss fetch -> routed tail.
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
    bool any_probe);

#endif

}  // namespace oxil::metal
