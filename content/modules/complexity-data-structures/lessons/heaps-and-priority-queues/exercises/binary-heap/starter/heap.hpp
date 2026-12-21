#pragma once

#include <cstddef>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

// A binary min-heap stored in a vector: the parent of index i is (i - 1) / 2, its children 2i + 1 and 2i + 2.
// "Min" is with respect to `less`: top() is an element e such that less(x, e) is false for every x.
template <class T, class Less = std::less<T>>
class MinHeap {
public:
    explicit MinHeap(Less less = Less{}) : less_(std::move(less)) {}

    // Build a heap from items in O(n): at most 2n comparisons.
    explicit MinHeap(std::vector<T> items, Less less = Less{}) : data_(std::move(items)), less_(std::move(less)) {
        // TODO: turn data_ into a heap.
    }

    [[nodiscard]] bool empty() const { return data_.empty(); }
    [[nodiscard]] std::size_t size() const { return data_.size(); }

    [[nodiscard]] const T& top() const {
        if (data_.empty()) throw std::out_of_range("top() on an empty heap");
        return data_.front();
    }

    void push(T value) {
        data_.push_back(std::move(value));
        sift_up(data_.size() - 1);
    }

    T pop() {
        if (data_.empty()) throw std::out_of_range("pop() on an empty heap");
        T result = std::move(data_.front());
        if (data_.size() > 1) {
            data_.front() = std::move(data_.back());
        }
        data_.pop_back();
        if (!data_.empty()) sift_down(0);
        return result;
    }

    // Replace the top by value and restore the heap: one sift down instead of a pop and a push.
    T replace_top(T value) {
        if (data_.empty()) throw std::out_of_range("replace_top() on an empty heap");
        T result = std::exchange(data_.front(), std::move(value));
        sift_down(0);
        return result;
    }

private:
    // Move data_[i] up while it is less than its parent.
    void sift_up(std::size_t i) {
        (void)i;
        throw std::logic_error("sift_up is not implemented");
    }

    // Move data_[i] down while one of its children is less than it, always swapping with the smaller child.
    void sift_down(std::size_t i) {
        (void)i;
        throw std::logic_error("sift_down is not implemented");
    }

    std::vector<T> data_;
    Less less_;
};

// The k greatest items (by `less`), greatest first, in O(n log k) time and O(k) extra memory.
template <class T, class Less = std::less<T>>
std::vector<T> top_k(const std::vector<T>& items, std::size_t k, Less less = Less{}) {
    (void)items;
    (void)k;
    (void)less;
    throw std::logic_error("top_k is not implemented");
}

// Merge sorted (ascending) lists into one sorted list in O(N log k), N items in k lists.
inline std::vector<int> merge_sorted(const std::vector<std::vector<int>>& lists) {
    (void)lists;
    throw std::logic_error("merge_sorted is not implemented");
}
