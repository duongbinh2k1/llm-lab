// Hidden tests: results against std::sort and a sorted model; comparisons counted through the comparator.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <random>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "heap.hpp"

namespace {

struct Failure {
    std::string why;
};

void expect(bool ok, const std::string& why) {
    if (!ok) throw Failure{why};
}

template <class F>
void run(const char* name, F&& body) {
    try {
        body();
        std::printf("[PASS] %s\n", name);
    } catch (const Failure& failure) {
        std::printf("[FAIL] %s: %s\n", name, failure.why.c_str());
    } catch (const std::exception& error) {
        std::printf("[FAIL] %s: exception: %s\n", name, error.what());
    }
}

struct CountingLess {
    long* count;
    bool operator()(int a, int b) const {
        ++*count;
        return a < b;
    }
};

std::vector<int> random_ints(std::size_t n, int high, std::mt19937& rng) {
    std::uniform_int_distribution<int> pick(0, high);
    std::vector<int> v(n);
    for (int& x : v) x = pick(rng);
    return v;
}

std::string str(const std::vector<int>& v, std::size_t limit = 8) {
    std::ostringstream out;
    out << "[";
    for (std::size_t i = 0; i < v.size() && i < limit; ++i) out << (i ? ", " : "") << v[i];
    out << (v.size() > limit ? ", ...]" : "]");
    return out.str();
}

// Source text without // and /* */ comments, so that comments may mention anything.
std::string strip_comments(const std::string& source) {
    std::string out;
    for (std::size_t i = 0; i < source.size(); ++i) {
        if (source.compare(i, 2, "//") == 0) {
            while (i < source.size() && source[i] != '\n') ++i;
            out += '\n';
        } else if (source.compare(i, 2, "/*") == 0) {
            const std::size_t end = source.find("*/", i + 2);
            i = end == std::string::npos ? source.size() : end + 1;
        } else {
            out += source[i];
        }
    }
    return out;
}

template <class F>
double seconds(F&& f) {
    const auto start = std::chrono::steady_clock::now();
    f();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

int floor_log2(std::size_t n) { return n <= 1 ? 0 : static_cast<int>(std::floor(std::log2(static_cast<double>(n)))); }

template <class Heap>
std::vector<int> drain(Heap& heap) {
    std::vector<int> out;
    while (!heap.empty()) out.push_back(heap.pop());
    return out;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep finished results if a later test crashes
    std::mt19937 rng(7);

    run("push then pop gives sorted order", [&] {
        for (const std::size_t n : {1u, 2u, 3u, 10u, 1000u}) {
            auto values = random_ints(n, 50, rng);
            MinHeap<int> heap;
            for (int x : values) heap.push(x);
            expect(heap.size() == n, "size() after pushes");
            auto got = drain(heap);
            std::sort(values.begin(), values.end());
            expect(got == values, "n=" + std::to_string(n) + ": got " + str(got) + ", expected " + str(values));
        }
    });

    run("interleaved push and pop", [&] {
        MinHeap<int> heap;
        std::vector<int> model;  // kept sorted
        std::uniform_int_distribution<int> coin(0, 2);
        for (int step = 0; step < 20000; ++step) {
            if (model.empty() || coin(rng) > 0) {
                const int x = random_ints(1, 1000, rng)[0];
                heap.push(x);
                model.insert(std::upper_bound(model.begin(), model.end(), x), x);
            } else {
                const int got = heap.pop();
                expect(got == model.front(), "pop() returned " + std::to_string(got) + ", the minimum was " +
                                                 std::to_string(model.front()));
                model.erase(model.begin());
            }
            expect(heap.size() == model.size(), "size() differs from the number of items");
            if (!model.empty()) expect(heap.top() == model.front(), "top() is not the minimum");
        }
    });

    run("empty heap throws out_of_range", [&] {
        MinHeap<int> heap;
        for (int which = 0; which < 3; ++which) {
            bool thrown = false;
            try {
                if (which == 0) (void)heap.top();
                if (which == 1) (void)heap.pop();
                if (which == 2) (void)heap.replace_top(1);
            } catch (const std::out_of_range&) {
                thrown = true;
            }
            expect(thrown, "top, pop and replace_top on an empty heap must throw std::out_of_range");
        }
    });

    run("custom comparator makes a max-heap", [&] {
        auto values = random_ints(500, 100, rng);
        MinHeap<int, std::greater<int>> heap(values);
        auto got = drain(heap);
        std::sort(values.begin(), values.end(), std::greater<int>());
        expect(got == values, "with std::greater the heap must pop the largest first");
    });

    run("move-only elements", [&] {
        const auto by_value = [](const std::unique_ptr<int>& a, const std::unique_ptr<int>& b) { return *a < *b; };
        MinHeap<std::unique_ptr<int>, decltype(by_value)> heap(by_value);
        for (int x : {5, 1, 4, 2, 3}) heap.push(std::make_unique<int>(x));
        std::vector<int> got;
        while (!heap.empty()) got.push_back(*heap.pop());
        expect(got == std::vector<int>({1, 2, 3, 4, 5}), "got " + str(got));
    });

    run("heapify is correct", [&] {
        for (const std::size_t n : {0u, 1u, 2u, 5u, 64u, 1000u}) {
            auto values = random_ints(n, 30, rng);
            MinHeap<int> heap(values);
            expect(heap.size() == n, "size() after heapify");
            auto got = drain(heap);
            std::sort(values.begin(), values.end());
            expect(got == values, "n=" + std::to_string(n) + ": got " + str(got) + ", expected " + str(values));
        }
    });

    run("heapify uses at most 2n comparisons", [&] {
        for (const std::size_t n : {1000u, 100000u}) {
            auto descending = random_ints(n, 1 << 30, rng);
            std::sort(descending.begin(), descending.end(), std::greater<int>());
            for (const auto& input : {random_ints(n, 1 << 30, rng), descending}) {
                long count = 0;
                MinHeap<int, CountingLess> heap(input, CountingLess{&count});
                expect(count <= static_cast<long>(2 * n),
               "n=" + std::to_string(n) + ": " + std::to_string(count) +
                   " comparisons; heapify bottom-up needs at most 2n (sift_down: smaller child first, then one "
                   "comparison with the parent)");
                expect(heap.top() == *std::min_element(input.begin(), input.end()), "top() is not the minimum");
            }
        }
    });

    run("push and pop are logarithmic", [&] {
        const std::size_t n = 1 << 16;
        long count = 0;
        MinHeap<int, CountingLess> heap(CountingLess{&count});
        long worst_push = 0, worst_pop = 0;
        auto descending = random_ints(n, 1 << 30, rng);
        std::sort(descending.begin(), descending.end(), std::greater<int>());
        for (int x : descending) {  // every new item is a new minimum: it rises to the root
            const long before = count;
            heap.push(x);
            worst_push = std::max(worst_push, count - before);
        }
        while (!heap.empty()) {
            const long before = count;
            heap.pop();
            worst_pop = std::max(worst_pop, count - before);
        }
        const int h = floor_log2(n);
        expect(worst_push <= h + 1, "a push made " + std::to_string(worst_push) + " comparisons, the height is " +
                                        std::to_string(h));
        expect(worst_pop <= 2 * h + 2, "a pop made " + std::to_string(worst_pop) + " comparisons, the height is " +
                                           std::to_string(h) + "; sift_down should use 2 comparisons per level");
    });

    run("top_k matches sorting", [&] {
        for (const auto& [n, k] : std::vector<std::pair<std::size_t, std::size_t>>{
                 {0, 3}, {5, 0}, {5, 5}, {5, 9}, {1000, 1}, {1000, 10}, {1000, 999}}) {
            auto values = random_ints(n, 40, rng);
            auto got = top_k(values, k);
            std::sort(values.begin(), values.end(), std::greater<int>());
            values.resize(std::min(n, k));
            expect(got == values, "n=" + std::to_string(n) + " k=" + std::to_string(k) + ": got " + str(got) +
                                      ", expected " + str(values));
        }
        std::vector<int> ascending(2000);
        for (int i = 0; i < 2000; ++i) ascending[i] = i;
        expect(top_k(ascending, 3) == std::vector<int>({1999, 1998, 1997}), "ascending input");
        expect(top_k(ascending, 3, std::greater<int>()) == std::vector<int>({0, 1, 2}),
               "with std::greater, top_k returns the 3 smallest");
    });

    run("top_k compares each item about once", [&] {
        const std::size_t n = 200000, k = 10;
        const auto values = random_ints(n, 1 << 30, rng);
        long count = 0;
        const auto got = top_k(values, k, CountingLess{&count});
        expect(got.size() == k, "wrong size");
        expect(count <= static_cast<long>(n + n / 10), std::to_string(count) + " comparisons for n=200000, k=10; "
                                                           "compare each item with the weakest of the best k");
    });

    run("merge_sorted", [&] {
        std::vector<std::vector<int>> lists;
        std::vector<int> all;
        std::uniform_int_distribution<int> length(0, 40);
        for (int l = 0; l < 300; ++l) {
            auto list = random_ints(static_cast<std::size_t>(length(rng)), 500, rng);
            std::sort(list.begin(), list.end());
            all.insert(all.end(), list.begin(), list.end());
            lists.push_back(std::move(list));
        }
        lists.emplace_back();
        std::sort(all.begin(), all.end());
        const auto got = merge_sorted(lists);
        expect(got == all, "merged list differs from sorting everything: got " + str(got));
        expect(merge_sorted({}).empty() && merge_sorted({{}, {}}).empty(), "no items: empty result");
        expect(merge_sorted({{1, 4}, {2}, {0, 3, 5}}) == std::vector<int>({0, 1, 2, 3, 4, 5}), "small case");
    });

    run("merge_sorted is O(N log k)", [&] {
        std::vector<std::vector<int>> lists(2000);
        std::vector<int> all;
        for (auto& list : lists) {
            list = random_ints(50, 1 << 30, rng);
            std::sort(list.begin(), list.end());
            all.insert(all.end(), list.begin(), list.end());
        }
        // Baseline in the same run: sorting all 100 000 items, O(N log N).
        double sort_time = 1e300, merge_time = 1e300;
        std::vector<int> merged;
        for (int round = 0; round < 3 && merge_time <= 10 * sort_time; ++round) {
            auto copy = all;
            sort_time = std::min(sort_time, seconds([&] { std::sort(copy.begin(), copy.end()); }));
            merge_time = std::min(merge_time, seconds([&] { merged = merge_sorted(lists); }));
        }
        std::sort(all.begin(), all.end());
        expect(merged == all, "wrong result for 2000 lists");
        char why[160];
        std::snprintf(why, sizeof why, "%.1f ms, %.0fx the time of sorting everything (%.1f ms); allowed 10x",
                      merge_time * 1e3, merge_time / sort_time, sort_time * 1e3);
        expect(merge_time <= 10 * sort_time, why);
    });

    run("no library heaps or sorting", [&] {
        std::ifstream file("heap.hpp");
        std::stringstream buffer;
        buffer << file.rdbuf();
        expect(!buffer.str().empty(), "could not read heap.hpp");
        const std::string code = strip_comments(buffer.str());
        const std::regex banned(
            R"(\b(priority_queue|make_heap|push_heap|pop_heap|sort_heap|partial_sort|nth_element|stable_sort|sort|)"
            R"(set|multiset|map|multimap)\b)");
        std::smatch found;
        for (auto it = code.cbegin(); std::regex_search(it, code.cend(), found, banned); it = found.suffix().first) {
            const auto start = found.position(0) + (it - code.cbegin());
            const bool from_std = start >= 2 && code.compare(start - 2, 2, "::") == 0;
            expect(!from_std, "heap.hpp uses std::" + found.str(0));
        }
    });
}
