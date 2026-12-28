#import "oxil_mistral5_hyprex.hpp"
#import "oxil_context.hpp"

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace oxil::metal {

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

    // 2. Write a synthetic unaligned multi-sub-tensor shard file and verify multi-slab
    //    HyprexArena bit-exact reads, hit-only fast path, DLFU eviction, PrefillBypass, and
    //    transactional rollback on truncated read failure.
    const std::string tmp = "/tmp/oxil_hyprex_selftest_" + std::to_string(getpid()) + ".bin";
    constexpr std::uint32_t kLayers = 2u;
    constexpr std::uint32_t kExperts = 16u;
    constexpr std::uint32_t kSub0 = 4096u;
    constexpr std::uint32_t kSub1 = 384u;
    constexpr std::uint32_t kSub2 = 4096u;
    constexpr std::uint32_t kSub3 = 384u;
    constexpr std::uint32_t kSlotBytes = 4096u + 384u + 4096u + 384u;
    const std::size_t file_bytes = 4169u + std::size_t(kLayers * kExperts) * (kSlotBytes + 137u);
    std::vector<std::uint8_t> raw(file_bytes);
    for (std::size_t i = 0u; i < raw.size(); ++i) {
      raw[i] = static_cast<std::uint8_t>((i * 131u + 17u) ^ (i >> 7u));
    }
    auto write_raw = [&]() {
      int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd < 0) throw std::runtime_error("oxil-hyprex selftest: open temp file failed");
      std::size_t written = 0u;
      while (written < raw.size()) {
        ssize_t n = ::write(fd, raw.data() + written, raw.size() - written);
        if (n <= 0) { ::close(fd); ::unlink(tmp.c_str()); throw std::runtime_error("write failed"); }
        written += static_cast<std::size_t>(n);
      }
      ::close(fd);
    };
    write_raw();

    struct Cleanup {
      std::string p;
      ~Cleanup() { ::unlink(p.c_str()); }
    } cleanup{tmp};

    std::vector<HyprexExpertSpec> specs;
    specs.reserve(kLayers * kExperts);
    std::uint64_t off = 4169u;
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

    const std::uint32_t hot[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    std::uint64_t addrs[16] = {};
    if (arena.try_resolve_hits_only(0u, hot, 8u, addrs)) {
      throw std::runtime_error("oxil-hyprex selftest: cold try_resolve_hits_only must fail");
    }
    for (int rep = 0; rep < 4; ++rep) {
      (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
      for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);
    }
    const auto st_warm = arena.stats();
    if (st_warm.hits != 24u || st_warm.misses != 8u) {
      throw std::runtime_error("oxil-hyprex selftest: warm hit/miss count mismatch");
    }
    if (!arena.try_resolve_hits_only(0u, hot, 8u, addrs)) {
      throw std::runtime_error("oxil-hyprex selftest: hot try_resolve_hits_only must succeed");
    }
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);

    const std::uint32_t all16[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const bool grew = arena.resolve_layer(1u, all16, 16u, /*is_prefill=*/true, addrs);
    if (!grew || arena.bypass_slab_count() == 0u) {
      throw std::runtime_error("oxil-hyprex selftest: PrefillBypass did not activate");
    }
    for (int i = 0; i < 16; ++i) verify_gpu_addr_bytes(1u, all16[i], addrs[i]);

    const auto before_recheck = arena.stats();
    (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
    const auto after_recheck = arena.stats();
    if (after_recheck.hits != before_recheck.hits + 8u || after_recheck.misses != before_recheck.misses) {
      throw std::runtime_error("oxil-hyprex selftest: PrefillBypass evicted hot decode experts!");
    }

    (void)arena.resolve_layer(1u, hot, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(1u, hot[i], addrs[i]);

    // Transactional rollback test on truncated backing shard.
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
    write_raw();
    (void)arena.resolve_layer(1u, cold8, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(1u, cold8[i], addrs[i]);
    (void)arena.resolve_layer(0u, hot, 8u, /*is_prefill=*/false, addrs);
    for (int i = 0; i < 8; ++i) verify_gpu_addr_bytes(0u, hot[i], addrs[i]);
  }
}

}  // namespace oxil::metal
