#pragma once

#include <cstddef>
#include <functional>
#include <algorithm>
#include <stdexcept>
#include <utility>
#include <vector>

// A binary min-heap stored in a vector: the parent of index i is (i - 1) / 2, its children 2i + 1 and 2i + 2.
// "Min" is with respect to `less`: top() is an element e such that less(x, e) is false for every x.
template <class T, class Less = std::less<T>>
class MinHeap {
public:
    explicit MinHeap(Less less = Less{}) : less_(std::move(less)) {}

    // Bottom-up heapify: sift down every non-leaf, last one first. At most 2n comparisons.
    explicit MinHeap(std::vector<T> items, Less less = Less{}) : data_(std::move(items)), less_(std::move(less)) {
        for (std::size_t i = data_.size() / 2; i-- > 0;) {
            sift_down(i);
        }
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
    void sift_up(std::size_t i) {
        while (i > 0) {
            const std::size_t parent = (i - 1) / 2;
            if (!less_(data_[i], data_[parent])) return;
            std::swap(data_[i], data_[parent]);
            i = parent;
        }
    }

    void sift_down(std::size_t i) {
        const std::size_t n = data_.size();
        while (true) {
            const std::size_t left = 2 * i + 1;
            if (left >= n) return;
            const std::size_t right = left + 1;
            const std::size_t child = (right < n && less_(data_[right], data_[left])) ? right : left;
            if (!less_(data_[child], data_[i])) return;
            std::swap(data_[i], data_[child]);
            i = child;
        }
    }

    std::vector<T> data_;
    Less less_;
};

// The k greatest items (by `less`), greatest first. A min-heap of the k best so far: each new item is compared
// with the weakest of them and replaces it only if greater. O(n log k) time, O(k) extra memory.
template <class T, class Less = std::less<T>>
std::vector<T> top_k(const std::vector<T>& items, std::size_t k, Less less = Less{}) {
    if (k == 0) return {};
    MinHeap<T, Less> best(less);
    for (const T& item : items) {
        if (best.size() < k) {
            best.push(item);
        } else if (less(best.top(), item)) {
            best.replace_top(item);
        }
    }
    std::vector<T> result;
    result.reserve(best.size());
    while (!best.empty()) {
        result.push_back(best.pop());  // weakest first
    }
    std::reverse(result.begin(), result.end());
    return result;
}

// Merge sorted (ascending) lists into one sorted list with a heap of at most lists.size() cursors.
inline std::vector<int> merge_sorted(const std::vector<std::vector<int>>& lists) {
    struct Cursor {
        int value;
        std::size_t list;
        std::size_t index;
    };
    const auto by_value = [](const Cursor& a, const Cursor& b) {
        return a.value < b.value || (a.value == b.value && a.list < b.list);
    };
    MinHeap<Cursor, decltype(by_value)> heap(by_value);
    std::size_t total = 0;
    for (std::size_t l = 0; l < lists.size(); ++l) {
        total += lists[l].size();
        if (!lists[l].empty()) heap.push({lists[l][0], l, 0});
    }
    std::vector<int> merged;
    merged.reserve(total);
    while (!heap.empty()) {
        const Cursor smallest = heap.top();
        merged.push_back(smallest.value);
        const std::size_t next = smallest.index + 1;
        if (next < lists[smallest.list].size()) {
            heap.replace_top({lists[smallest.list][next], smallest.list, next});
        } else {
            heap.pop();
        }
    }
    return merged;
}
