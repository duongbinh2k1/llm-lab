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
        if (align == 0 || (align & (align - 1)) != 0) throw std::invalid_argument("align must be a power of two");
        // Align the address, not the offset: base_ itself is only aligned to alignof(std::max_align_t).
        const auto start = reinterpret_cast<std::uintptr_t>(base_);
        const std::uintptr_t current = start + offset_;
        const std::uintptr_t aligned = (current + (align - 1)) & ~static_cast<std::uintptr_t>(align - 1);
        const std::size_t begin = aligned - start;
        if (begin > capacity_ || size > capacity_ - begin) return nullptr;  // written so that nothing overflows
        offset_ = begin + size;
        if (offset_ > high_water_) high_water_ = offset_;
        return base_ + begin;
    }

    // Room for n objects of type T (not constructed). std::length_error if n * sizeof(T) overflows.
    template <class T>
    T* allocate_array(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::length_error("array size overflows");
        return static_cast<T*>(allocate(n * sizeof(T), alignof(T)));
    }

    Marker mark() const { return Marker{offset_}; }

    // Frees everything allocated after marker. std::invalid_argument if marker is ahead of the current position.
    void rewind(Marker marker) {
        if (marker.offset > offset_) throw std::invalid_argument("marker is ahead of the arena");
        offset_ = marker.offset;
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
