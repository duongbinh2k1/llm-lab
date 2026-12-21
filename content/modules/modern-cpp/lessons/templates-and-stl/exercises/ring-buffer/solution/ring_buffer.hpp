// A fixed-capacity FIFO that overwrites its oldest element when full: the shape of a sliding-window cache,
// a rolling metrics window or a streaming token buffer.
#pragma once

#include <concepts>
#include <cstddef>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

template <std::movable T>
class RingBuffer {
    template <bool Const>
    class Iterator;

public:
    using value_type = T;
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;

    explicit RingBuffer(std::size_t capacity) : slots_(capacity) {
        if (capacity == 0) throw std::invalid_argument("RingBuffer capacity must be positive");
    }

    std::size_t capacity() const noexcept { return slots_.size(); }
    std::size_t size() const noexcept { return size_; }
    bool empty() const noexcept { return size_ == 0; }
    bool full() const noexcept { return size_ == capacity(); }

    // Appends value. When the buffer is full, the oldest element is removed and returned.
    std::optional<T> push(T value) {
        std::optional<T> evicted;
        if (full()) {
            evicted = std::move(slots_[head_]);
            slots_[head_] = std::move(value);
            head_ = wrap(head_ + 1);
            return evicted;
        }
        slots_[wrap(head_ + size_)] = std::move(value);
        ++size_;
        return evicted;
    }

    // Removes and returns the oldest element. std::out_of_range if empty.
    T pop_front() {
        if (empty()) throw std::out_of_range("pop_front on an empty RingBuffer");
        T value = std::move(*slots_[head_]);
        slots_[head_].reset();
        head_ = wrap(head_ + 1);
        --size_;
        return value;
    }

    // i = 0 is the oldest element. Unchecked, like std::vector::operator[].
    T& operator[](std::size_t i) noexcept { return *slots_[wrap(head_ + i)]; }
    const T& operator[](std::size_t i) const noexcept { return *slots_[wrap(head_ + i)]; }

    T& front() noexcept { return (*this)[0]; }
    T& back() noexcept { return (*this)[size_ - 1]; }
    const T& front() const noexcept { return (*this)[0]; }
    const T& back() const noexcept { return (*this)[size_ - 1]; }

    iterator begin() noexcept { return iterator(this, 0); }
    iterator end() noexcept { return iterator(this, size_); }
    const_iterator begin() const noexcept { return const_iterator(this, 0); }
    const_iterator end() const noexcept { return const_iterator(this, size_); }

private:
    std::size_t wrap(std::size_t i) const noexcept { return i % capacity(); }

    std::vector<std::optional<T>> slots_;  // optional: T needs no default constructor
    std::size_t head_ = 0;                 // slot of the oldest element
    std::size_t size_ = 0;
};

// Walks the elements oldest to newest. Holds a position (0 .. size), not a slot, so begin() != end() when full.
template <std::movable T>
template <bool Const>
class RingBuffer<T>::Iterator {
    using Owner = std::conditional_t<Const, const RingBuffer, RingBuffer>;

public:
    using value_type = T;
    using difference_type = std::ptrdiff_t;
    using reference = std::conditional_t<Const, const T&, T&>;
    using pointer = std::conditional_t<Const, const T*, T*>;
    using iterator_category = std::forward_iterator_tag;

    Iterator() = default;
    Iterator(Owner* owner, std::size_t position) noexcept : owner_(owner), position_(position) {}

    // An iterator converts to a const_iterator, never the other way.
    operator Iterator<true>() const noexcept
        requires(!Const)
    {
        return Iterator<true>(owner_, position_);
    }

    reference operator*() const noexcept { return (*owner_)[position_]; }
    pointer operator->() const noexcept { return &**this; }

    Iterator& operator++() noexcept {
        ++position_;
        return *this;
    }
    Iterator operator++(int) noexcept {
        Iterator before = *this;
        ++*this;
        return before;
    }

    bool operator==(const Iterator&) const = default;

private:
    Owner* owner_ = nullptr;
    std::size_t position_ = 0;
};
