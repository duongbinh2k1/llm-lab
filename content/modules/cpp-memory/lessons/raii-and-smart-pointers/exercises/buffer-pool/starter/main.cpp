// Run: 1000 requests, each needing two buffers; every seventh request fails half way with an exception.
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "pool.hpp"

namespace {

void serve(BufferPool& pool, int id) {
    BufferPool::Buffer activations = pool.acquire();
    std::memset(activations.get(), 0, pool.block_bytes());
    if (id % 7 == 0) throw std::invalid_argument("request " + std::to_string(id) + ": prompt too long");
    BufferPool::Buffer logits = pool.acquire();
    std::memset(logits.get(), 0, pool.block_bytes());
}

}  // namespace

int main() {
    int failed = 0;
    {
        BufferPool pool(1 << 20, 4);  // 1 MiB blocks, at most 4 at once
        for (int id = 1; id <= 1000; ++id) {
            try {
                serve(pool, id);
            } catch (const std::invalid_argument&) {
                ++failed;
            }
        }
        std::printf("1000 requests (%d failed), blocks in use after the loop: %zu, free: %zu\n", failed,
                    pool.in_use(), pool.free_blocks());
        std::printf("device allocations: %ld\n", DeviceMemory::allocations);
    }
    std::printf("after the pool is destroyed: %ld releases, %zu live bytes\n", DeviceMemory::releases,
                DeviceMemory::live_bytes);
}
