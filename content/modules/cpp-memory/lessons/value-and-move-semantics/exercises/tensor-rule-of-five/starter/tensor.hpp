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

    // TODO: the copy constructor, the move constructor, the copy assignment and the move assignment.
    // Each stub below compiles but copies and moves nothing.
    Tensor(const Tensor& other) { (void)other; }

    Tensor(Tensor&& other) { (void)other; }

    Tensor& operator=(const Tensor& other) {
        (void)other;
        return *this;
    }

    Tensor& operator=(Tensor&& other) {
        (void)other;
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
