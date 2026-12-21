// Lock-free building blocks: a single-producer single-consumer ring, the kind that carries tokens from a decoding
// thread to a streaming thread, and an atomic maximum for peak statistics.
#pragma once

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <optional>
#include <utility>

// The size of a cache line on the machines we target; std::hardware_destructive_interference_size is not yet
// usable everywhere.
inline constexpr std::size_t kCacheLine = 64;

// Exactly one thread may call try_push and exactly one (other) thread may call try_pop.
template <class T, std::size_t Capacity>
    requires std::default_initializable<T> && std::movable<T> && (Capacity > 0) && ((Capacity & (Capacity - 1)) == 0)
class SpscRing {
public:
    // Producer only. Returns false, leaving value untouched, if the ring is full.
    bool try_push(T& value) {
        const std::size_t tail = tail_.load(std::memory_order_relaxed);  // only this thread writes tail_
        if (tail - head_.load(std::memory_order_acquire) == Capacity) return false;
        slots_[tail & (Capacity - 1)] = std::move(value);
        tail_.store(tail + 1, std::memory_order_release);  // publishes the slot written above
        return true;
    }

    bool try_push(T&& value) { return try_push(value); }

    // Consumer only. Returns std::nullopt if the ring is empty.
    std::optional<T> try_pop() {
        const std::size_t head = head_.load(std::memory_order_relaxed);  // only this thread writes head_
        if (head == tail_.load(std::memory_order_acquire)) return std::nullopt;  // sees the slot once tail_ moved
        T value = std::move(slots_[head & (Capacity - 1)]);
        head_.store(head + 1, std::memory_order_release);  // hands the slot back to the producer
        return value;
    }

    // Exact only when called from the producer or the consumer while the other is idle. head_ is read first: it
    // never passes tail_, so the difference cannot wrap around even when a third thread calls this.
    std::size_t size_approx() const {
        const std::size_t head = head_.load(std::memory_order_acquire);
        return tail_.load(std::memory_order_acquire) - head;
    }

private:
    // Counters grow forever (wrapping after 2^64 operations is harmless with unsigned arithmetic); the slot is the
    // counter modulo Capacity. Each counter has its own cache line so the two threads do not false-share.
    alignas(kCacheLine) std::atomic<std::size_t> head_{0};  // next slot to read; written by the consumer
    alignas(kCacheLine) std::atomic<std::size_t> tail_{0};  // next slot to write; written by the producer
    alignas(kCacheLine) std::array<T, Capacity> slots_{};
};

// Raises target to at least value and returns the value target held before, like the fetch_max of C++26.
inline long fetch_max(std::atomic<long>& target, long value) {
    long current = target.load(std::memory_order_relaxed);
    while (current < value && !target.compare_exchange_weak(current, value, std::memory_order_relaxed)) {
        // compare_exchange_weak reloaded current; try again while it is still smaller
    }
    return current;
}
