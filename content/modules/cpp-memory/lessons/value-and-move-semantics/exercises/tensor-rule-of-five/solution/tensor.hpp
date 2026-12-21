// A row-major float matrix that owns its buffer: the five special members written by hand.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>

#include "buffer.hpp"

class Tensor {
public:
    Tensor() noexcept = default;

    Tensor(std::size_t rows, std::size_t cols, float fill = 0.0f)
        : rows_(rows), cols_(cols), data_(rows * cols == 0 ? nullptr : FloatBuffer::allocate(rows * cols)) {
        std::fill_n(data_, size(), fill);
    }

    ~Tensor() { FloatBuffer::release(data_); }

    // Copy: a new buffer with the same values.
    Tensor(const Tensor& other)
        : rows_(other.rows_), cols_(other.cols_), data_(other.empty() ? nullptr : FloatBuffer::allocate(other.size())) {
        std::copy_n(other.data_, size(), data_);
    }

    // Move: take the buffer and leave the source empty (0 x 0, no buffer).
    Tensor(Tensor&& other) noexcept
        : rows_(std::exchange(other.rows_, 0)),
          cols_(std::exchange(other.cols_, 0)),
          data_(std::exchange(other.data_, nullptr)) {}

    // Strong guarantee: build the copy first; if that throws, *this is untouched.
    Tensor& operator=(const Tensor& other) {
        if (this != &other) {
            Tensor copy(other);
            swap(copy);
        }
        return *this;
    }

    Tensor& operator=(Tensor&& other) noexcept {
        if (this != &other) {
            Tensor taken(std::move(other));
            swap(taken);  // the old buffer leaves with taken
        }
        return *this;
    }

    void swap(Tensor& other) noexcept {
        std::swap(rows_, other.rows_);
        std::swap(cols_, other.cols_);
        std::swap(data_, other.data_);
    }

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }
    std::size_t size() const noexcept { return rows_ * cols_; }
    bool empty() const noexcept { return size() == 0; }
    const float* data() const noexcept { return data_; }

    float& operator()(std::size_t r, std::size_t c) noexcept { return data_[r * cols_ + c]; }
    float operator()(std::size_t r, std::size_t c) const noexcept { return data_[r * cols_ + c]; }

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    float* data_ = nullptr;
};

inline void swap(Tensor& a, Tensor& b) noexcept { a.swap(b); }
