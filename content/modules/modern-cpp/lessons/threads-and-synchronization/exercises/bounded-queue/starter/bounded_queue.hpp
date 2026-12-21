// A blocking multi-producer multi-consumer queue with a fixed capacity: the hand-off between the threads that
// accept requests and the thread that batches them for the model.
#pragma once

#include <concepts>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

template <std::movable T>
class BoundedQueue {
public:
    explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {
        if (capacity == 0) throw std::invalid_argument("BoundedQueue capacity must be positive");
    }

    BoundedQueue(const BoundedQueue&) = delete;
    BoundedQueue& operator=(const BoundedQueue&) = delete;

    // Waits while the queue is full. Returns false, dropping value, if the queue is or becomes closed.
    bool push(T value) {
        // TODO
        (void)value;
        return false;
    }

    // Waits while the queue is empty and open. Returns std::nullopt once it is closed and drained.
    std::optional<T> pop() {
        // TODO
        return std::nullopt;
    }

    // Waits like pop() for the first item, then takes every item already queued, up to max_items, without waiting
    // for more. Returns an empty vector only once the queue is closed and drained (or at once if max_items is 0).
    std::vector<T> pop_batch(std::size_t max_items) {
        // TODO
        (void)max_items;
        return {};
    }

    // Wakes every waiting thread. Later pushes fail; pops drain what is left.
    void close() {
        // TODO
    }

    std::size_t size() const {
        std::lock_guard lock(mutex_);
        return items_.size();
    }

    bool closed() const {
        std::lock_guard lock(mutex_);
        return closed_;
    }

private:
    const std::size_t capacity_;
    mutable std::mutex mutex_;
    std::condition_variable not_full_;
    std::condition_variable not_empty_;
    std::deque<T> items_;
    bool closed_ = false;
};
