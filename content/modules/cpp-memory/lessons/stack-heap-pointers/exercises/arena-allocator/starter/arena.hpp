// A bump (arena) allocator: one block of memory, handed out front to back, freed all at once.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <new>
#include <stdexcept>

class Arena {
public:
    // Where the arena stood at some moment; rewind(marker) frees everything allocated after it.
    struct Marker {
        std::size_t offset;
    };

    explicit Arena(std::size_t capacity) : base_(new std::byte[capacity]), capacity_(capacity) {}
    ~Arena() { delete[] base_; }

    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;

    // size bytes at an address that is a multiple of align (a power of two), or nullptr if they do not fit.
    // A failed call changes nothing.
    void* allocate(std::size_t size, std::size_t align = alignof(std::max_align_t)) {
        // TODO
        (void)size;
        (void)align;
        return nullptr;
    }

    // Room for n objects of type T (not constructed). std::length_error if n * sizeof(T) overflows.
    template <class T>
    T* allocate_array(std::size_t n) {
        // TODO
        (void)n;
        return nullptr;
    }

    Marker mark() const { return Marker{offset_}; }

    // Frees everything allocated after marker. std::invalid_argument if marker is ahead of the current position.
    void rewind(Marker marker) {
        // TODO
        (void)marker;
    }

    void reset() { offset_ = 0; }

    std::size_t used() const { return offset_; }
    std::size_t capacity() const { return capacity_; }
    std::size_t high_water() const { return high_water_; }  // the most bytes ever in use at once

private:
    std::byte* base_;
    std::size_t capacity_;
    std::size_t offset_ = 0;
    std::size_t high_water_ = 0;
};
