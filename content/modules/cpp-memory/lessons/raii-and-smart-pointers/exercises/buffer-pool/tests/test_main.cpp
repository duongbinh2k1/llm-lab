// Hidden tests for BufferPool. DeviceMemory counts every allocation and release; each case runs in its own
// process (with AddressSanitizer and UBSan), so counters start at zero and a double free fails only that case.
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "pool.hpp"

using check::expect;

namespace {

std::string counts() {
    return "allocations " + std::to_string(DeviceMemory::allocations) + ", releases " +
           std::to_string(DeviceMemory::releases) + ", live bytes " + std::to_string(DeviceMemory::live_bytes);
}

void reuses_blocks() {
    BufferPool pool(4096, 4);
    std::byte* first = nullptr;
    {
        BufferPool::Buffer a = pool.acquire();
        expect(a != nullptr, "acquire returns a buffer");
        std::memset(a.get(), 1, 4096);
        first = a.get();
        expect(pool.in_use() == 1 && pool.free_blocks() == 0, "one block in use");
    }
    expect(pool.in_use() == 0 && pool.free_blocks() == 1, "a buffer that goes out of scope returns to the pool");
    BufferPool::Buffer b = pool.acquire();
    expect(b.get() == first, "the next acquire reuses the returned block");
    expect(DeviceMemory::allocations == 1 && DeviceMemory::releases == 0,
           "one device allocation in total: " + counts());
}

void allocates_only_up_to_the_peak() {
    BufferPool pool(1024, 8);
    for (int round = 0; round < 50; ++round) {
        std::vector<BufferPool::Buffer> live;
        for (int i = 0; i < 1 + round % 5; ++i) live.push_back(pool.acquire());
    }
    expect(DeviceMemory::allocations == 5, "50 rounds of at most 5 buffers need 5 device allocations: " + counts());
    expect(pool.free_blocks() == 5 && pool.in_use() == 0, "all 5 blocks are back in the pool");
}

void limit() {
    BufferPool pool(256, 2);
    auto a = pool.acquire();
    auto b = pool.acquire();
    bool threw = false;
    try {
        auto c = pool.acquire();
    } catch (const std::runtime_error&) {
        threw = true;
    }
    expect(threw, "a third acquire with max_blocks = 2 throws std::runtime_error");
    expect(pool.in_use() == 2 && DeviceMemory::allocations == 2 && DeviceMemory::live_bytes == 512,
           "a failed acquire allocates nothing: " + counts());
    a.reset();
    auto c = pool.acquire();
    expect(c != nullptr && pool.free_blocks() == 0, "after one buffer is returned, acquire reuses it");

}

void exception_safety() {
    BufferPool pool(512, 4);
    auto request = [&pool] {
        auto activations = pool.acquire();
        auto scratch = pool.acquire();
        throw std::invalid_argument("bad input");
    };
    for (int i = 0; i < 10; ++i) {
        try {
            request();
        } catch (const std::invalid_argument&) {
        }
    }
    expect(pool.in_use() == 0, "buffers held by a request that threw are returned during stack unwinding");
    expect(DeviceMemory::allocations == 2, "ten failing requests reuse the same two blocks: " + counts());
}

void moving_transfers_ownership() {
    BufferPool pool(128, 2);
    BufferPool::Buffer a = pool.acquire();
    std::byte* block = a.get();
    BufferPool::Buffer b = std::move(a);
    expect(a == nullptr && b.get() == block, "moving a buffer leaves the source empty");
    b = nullptr;
    expect(pool.in_use() == 0 && pool.free_blocks() == 1, "assigning nullptr returns the block once");
    BufferPool::Buffer empty;
    empty.reset();
    expect(pool.free_blocks() == 1, "an empty buffer returns nothing");
}

void pool_frees_its_blocks() {
    {
        BufferPool pool(2048, 4);
        auto a = pool.acquire();
        auto b = pool.acquire();
        auto c = pool.acquire();
    }
    expect(DeviceMemory::allocations == 3 && DeviceMemory::releases == 3 && DeviceMemory::live_bytes == 0,
           "destroying the pool releases every free block: " + counts());
}

void buffers_outlive_the_pool() {
    std::vector<BufferPool::Buffer> survivors;
    {
        BufferPool pool(1000, 4);
        survivors.push_back(pool.acquire());
        survivors.push_back(pool.acquire());
        auto returned = pool.acquire();
    }
    expect(DeviceMemory::releases == 1, "the pool released only its one free block: " + counts());
    std::memset(survivors[0].get(), 7, 1000);  // still owned by the buffer, so still valid
    survivors.clear();
    expect(DeviceMemory::releases == 3 && DeviceMemory::live_bytes == 0,
           "a buffer returned after its pool died frees its block directly: " + counts());
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("reuses returned blocks", reuses_blocks);
    check::run("allocates only up to the peak", allocates_only_up_to_the_peak);
    check::run("max_blocks limit", limit);
    check::run("exception safety", exception_safety);
    check::run("moving transfers ownership", moving_transfers_ownership);
    check::run("the pool frees its blocks", pool_frees_its_blocks);
    check::run("buffers outlive the pool", buffers_outlive_the_pool);
}
