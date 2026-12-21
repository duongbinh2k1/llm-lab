// Hidden tests for Arena: alignment of the address, no overlap, exact capacity, overflow-safe checks, markers.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "arena.hpp"
#include "check.hpp"

using check::expect;

namespace {

std::uintptr_t addr(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }

template <class E, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

void random_allocations() {
    std::mt19937 rng(7);
    for (std::size_t capacity : {std::size_t{1000}, std::size_t{4096}, std::size_t{100'003}, std::size_t{1u << 20}}) {
        Arena arena(capacity);
        std::vector<std::pair<std::uintptr_t, std::size_t>> blocks;
        std::size_t total = 0;
        for (int i = 0; i < 400; ++i) {
            const std::size_t align = std::size_t{1} << (rng() % 13);  // 1 .. 4096
            const std::size_t size = rng() % 300;
            const std::size_t before = arena.used();
            void* p = arena.allocate(size, align);
            if (p == nullptr) {
                expect(arena.used() == before, "a failed allocate must not change used()");
                continue;
            }
            expect(addr(p) % align == 0, "allocate(" + std::to_string(size) + ", " + std::to_string(align) +
                                             ") returned an address that is not a multiple of " +
                                             std::to_string(align) + ": align the address, not the offset");
            expect(arena.used() >= before + size && arena.used() <= capacity, "used() must grow by size plus padding");
            std::memset(p, i & 0xff, size);
            blocks.emplace_back(addr(p), size);
            total += size;
        }
        std::sort(blocks.begin(), blocks.end());
        for (std::size_t i = 1; i < blocks.size(); ++i) {
            expect(blocks[i - 1].first + blocks[i - 1].second <= blocks[i].first, "two allocations overlap");
        }
        if (capacity == std::size_t{1u << 20}) {
            expect(blocks.size() == 400, "all 400 requests fit in 1 MiB, but only " + std::to_string(blocks.size()) +
                                             " allocations succeeded");
        }
        expect(arena.high_water() == arena.used(), "nothing was freed, so high_water() equals used()");
        expect(total <= capacity, "more bytes handed out than the capacity");
    }
}

void large_alignment() {
    for (std::size_t capacity : {std::size_t{5000}, std::size_t{70'000}, std::size_t{300'000}, std::size_t{1u << 21}}) {
        Arena arena(capacity);
        expect(arena.allocate(1, 1) != nullptr, "1 byte must fit");
        for (std::size_t align : {std::size_t{64}, std::size_t{256}, std::size_t{4096}}) {
            void* p = arena.allocate(8, align);
            expect(p != nullptr, "8 bytes aligned to " + std::to_string(align) + " must fit in " +
                                     std::to_string(capacity) + " bytes");
            expect(addr(p) % align == 0, "allocate(8, " + std::to_string(align) +
                                             ") is misaligned: the arena's base address is only aligned to " +
                                             std::to_string(alignof(std::max_align_t)));
        }
    }
}

void exact_capacity() {
    Arena arena(256);
    expect(arena.allocate(200, 1) != nullptr, "200 of 256 bytes must fit");
    expect(arena.allocate(56, 1) != nullptr, "the last 56 bytes must fit exactly");
    expect(arena.used() == 256, "used() is 256 after handing out every byte");
    expect(arena.allocate(1, 1) == nullptr, "a full arena returns nullptr");
    expect(arena.allocate(0, 1) != nullptr, "a zero-byte request always fits at the end");
    expect(arena.used() == 256, "used() is unchanged by failed or empty requests");
}

void padding_that_does_not_fit() {
    Arena arena(256);
    const std::uintptr_t base = addr(arena.allocate(0, 1));
    // Move the cursor to an address that is 1 past a multiple of 64, so the next 64-aligned slot is 63 bytes on.
    const std::size_t skip = (65 - base % 64) % 64;
    expect(arena.allocate(skip, 1) != nullptr, "the first bytes must fit");
    const std::size_t left = 256 - skip;
    const std::size_t before = arena.used();
    expect(arena.allocate(left - 10, 64) == nullptr,
           std::to_string(left - 10) + " bytes fit in the " + std::to_string(left) +
               " bytes left, but not after the 63 bytes of padding that align them to 64");
    expect(arena.used() == before, "a failed allocate must not move the arena");
    expect(arena.allocate(left - 10, 1) != nullptr, "without padding the same request fits");
}

void no_overflow_in_the_check() {
    Arena arena(1024);
    expect(arena.allocate(16, 1) != nullptr, "16 bytes must fit");
    expect(arena.allocate(std::numeric_limits<std::size_t>::max() - 8, 1) == nullptr,
           "a huge size must be rejected: offset + size overflowed and wrapped around");
    expect(arena.allocate(std::numeric_limits<std::size_t>::max(), 16) == nullptr, "SIZE_MAX must be rejected");
    expect(arena.used() == 16, "rejected requests change nothing");
}

void invalid_alignment() {
    Arena arena(1024);
    for (std::size_t align : {std::size_t{0}, std::size_t{3}, std::size_t{48}, std::size_t{100}}) {
        expect(throws<std::invalid_argument>([&] { arena.allocate(8, align); }),
               "align " + std::to_string(align) + " is not a power of two: throw std::invalid_argument");
    }
}

struct alignas(64) CacheLine {
    float values[16];
};

void typed_arrays() {
    Arena arena(1 << 16);
    expect(arena.allocate(3, 1) != nullptr, "3 bytes must fit");
    auto* lines = arena.allocate_array<CacheLine>(10);
    expect(lines != nullptr && addr(lines) % 64 == 0, "allocate_array<T> must use alignof(T), here 64");
    expect(arena.allocate(1, 1) != nullptr, "1 byte after the cache lines must fit");
    auto* ints = arena.allocate_array<std::int32_t>(100);
    expect(addr(ints) == addr(lines) + 10 * sizeof(CacheLine) + 4,
           "one byte after the cache lines, the int array needs 3 bytes of padding: allocate_array uses alignof(T), "
           "not more");
    expect(ints != nullptr && addr(ints) % 4 == 0, "int32 arrays are 4-aligned");
    expect(addr(ints) >= addr(lines) + 10 * sizeof(CacheLine), "the int array must come after the 10 cache lines");
    expect(arena.allocate_array<double>(1 << 20) == nullptr, "8 MiB does not fit in 64 KiB");
    expect(throws<std::length_error>([&] { arena.allocate_array<double>(std::numeric_limits<std::size_t>::max() / 4); }),
           "n * sizeof(T) overflows: throw std::length_error instead of allocating a wrapped-around size");
}

void markers() {
    Arena arena(4096);
    arena.allocate(100, 1);
    const Arena::Marker start = arena.mark();
    void* first = arena.allocate(500, 16);
    arena.allocate(1000, 8);
    expect(arena.high_water() >= 1600, "high_water() counts the peak");
    const std::size_t peak = arena.high_water();
    arena.rewind(start);
    expect(arena.used() == 100, "rewind returns to the marker's position");
    expect(arena.allocate(500, 16) == first, "after rewind the same request reuses the same address");
    expect(arena.high_water() == peak, "rewind does not lower high_water()");
    const Arena::Marker later = arena.mark();
    arena.rewind(start);
    expect(throws<std::invalid_argument>([&] { arena.rewind(later); }),
           "a marker ahead of the current position is invalid: throw std::invalid_argument");
    arena.reset();
    expect(arena.used() == 0 && arena.capacity() == 4096, "reset frees everything");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("random allocations are aligned and disjoint", random_allocations);
    check::run("large alignments align the address", large_alignment);
    check::run("exact capacity", exact_capacity);
    check::run("padding that does not fit", padding_that_does_not_fit);
    check::run("no overflow in the capacity check", no_overflow_in_the_check);
    check::run("invalid alignment", invalid_alignment);
    check::run("typed arrays", typed_arrays);
    check::run("markers and high water", markers);
}
