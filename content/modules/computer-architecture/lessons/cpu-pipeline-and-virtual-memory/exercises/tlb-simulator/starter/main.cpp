// Run: read 64 MiB once per cache line, then hop through it one access per 4 KiB page, with small and huge pages.
#include <cstdint>
#include <cstdio>

#include "mmu.hpp"

namespace {

constexpr std::uint64_t kBase = std::uint64_t{0x7f00} << 32;
constexpr std::uint64_t kRegion = std::uint64_t{64} << 20;
constexpr std::size_t kSets = 16, kWays = 16;  // a 256-entry TLB

void report(const char* name, PageSize size, std::uint64_t stride, int passes) {
    Mmu mmu(size, Tlb(kSets, kWays));
    for (int pass = 0; pass < passes; ++pass) {
        for (std::uint64_t at = 0; at < kRegion; at += stride) mmu.access(kBase + at);
    }
    const Counters& c = mmu.counters();
    std::printf("%-22s %-5s %9ld %9ld %9ld %7ld %7zu\n", name, size == PageSize::k2M ? "2 MiB" : "4 KiB", c.accesses,
                c.tlb_misses, c.walk_reads, c.page_faults, mmu.table().table_pages());
}

}  // namespace

int main() {
    std::printf("%-22s %-5s %9s %9s %9s %7s %7s\n", "pattern (64 MiB)", "page", "accesses", "TLB miss", "PTE reads",
                "faults", "tables");
    for (const PageSize size : {PageSize::k4K, PageSize::k2M}) {
        report("every 64 B, 1 pass", size, 64, 1);
        report("every 4 KiB, 4 passes", size, 4096, 4);
    }
}
