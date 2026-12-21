// The allocator under Tensor. It counts every buffer and can be told to fail, so tests can see copies, moves,
// leaks and what happens when an allocation throws. Do not change this file.
#pragma once

#include <cstddef>
#include <new>

struct FloatBuffer {
    static inline long allocations = 0;  // buffers handed out so far
    static inline long live = 0;         // buffers not yet released
    static inline long fail_at = -1;     // when allocations reaches this value, allocate throws std::bad_alloc

    static float* allocate(std::size_t count) {
        if (allocations == fail_at) throw std::bad_alloc();
        float* p = new float[count];
        ++allocations;
        ++live;
        return p;
    }

    static void release(float* p) noexcept {
        if (p == nullptr) return;
        delete[] p;
        --live;
    }
};
