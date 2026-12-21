// Hidden tests for RingBuffer<T>. Each case runs in its own process with AddressSanitizer and UBSan.
#include <algorithm>
#include <deque>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "check.hpp"
#include "ring_buffer.hpp"

using check::expect;

namespace {

template <class E, class F>
bool throws(F f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

template <class R>
std::string join(const R& range) {
    std::string out;
    for (const auto& x : range) out += (out.empty() ? "" : " ") + std::to_string(x);
    return out;
}

// Counts copies; moves are free.
struct Token {
    static inline int copies = 0;
    int id;
    explicit Token(int i) : id(i) {}  // no default constructor
    Token(const Token& o) : id(o.id) { ++copies; }
    Token(Token&&) noexcept = default;
    Token& operator=(const Token& o) {
        id = o.id;
        ++copies;
        return *this;
    }
    Token& operator=(Token&&) noexcept = default;
};

void capacity() {
    expect(throws<std::invalid_argument>([] { RingBuffer<int> r(0); }), "capacity 0 throws std::invalid_argument");
    RingBuffer<int> r(3);
    expect(r.capacity() == 3 && r.size() == 0 && r.empty() && !r.full(), "a new buffer is empty");
}

void push_and_evict() {
    RingBuffer<int> r(3);
    expect(!r.push(1) && !r.push(2) && !r.push(3), "pushing into free space evicts nothing");
    expect(r.full() && r[0] == 1 && r[2] == 3, "r[0] is the oldest, r[2] the newest");
    const auto evicted = r.push(4);
    expect(evicted && *evicted == 1, "pushing into a full buffer returns the oldest element (1)");
    expect(r.size() == 3 && r[0] == 2 && r[1] == 3 && r[2] == 4, "after the eviction the order is 2 3 4");
    expect(r.front() == 2 && r.back() == 4, "front() is 2, back() is 4");
}

void pop_front() {
    RingBuffer<int> r(4);
    for (int i = 1; i <= 6; ++i) r.push(i);
    expect(r.pop_front() == 3 && r.pop_front() == 4, "pop_front returns 3 then 4 after 6 pushes into 4 slots");
    r.push(7);
    expect(r.size() == 3 && r[0] == 5 && r[2] == 7, "then 5 6 7 remain");
    r.pop_front();
    r.pop_front();
    r.pop_front();
    expect(r.empty(), "empty after popping everything");
    expect(throws<std::out_of_range>([&] { r.pop_front(); }), "pop_front on an empty buffer throws std::out_of_range");
}

void matches_a_deque() {
    std::mt19937 rng(11);
    for (std::size_t cap : {1u, 2u, 5u, 64u}) {
        RingBuffer<int> r(cap);
        std::deque<int> model;
        for (int step = 0; step < 20'000; ++step) {
            if (rng() % 3 != 0 || model.empty()) {
                const auto evicted = r.push(step);
                std::optional<int> expected;
                if (model.size() == cap) {
                    expected = model.front();
                    model.pop_front();
                }
                model.push_back(step);
                expect(evicted == expected, "push evicted the wrong element at step " + std::to_string(step));
            } else {
                expect(r.pop_front() == model.front(), "pop_front returned the wrong element");
                model.pop_front();
            }
            expect(r.size() == model.size(), "size() disagrees with a std::deque after the same operations");
            if (!model.empty()) expect(r.front() == model.front() && r.back() == model.back(), "front or back is wrong");
        }
    }
}

void iterators() {
    static_assert(std::forward_iterator<RingBuffer<int>::iterator>, "iterator must model std::forward_iterator");
    static_assert(std::forward_iterator<RingBuffer<int>::const_iterator>);
    RingBuffer<int> r(4);
    for (int i = 1; i <= 7; ++i) r.push(i);  // wrapped: slots hold 5 6 7 4, oldest first is 4 5 6 7
    expect(join(r) == "4 5 6 7", "range-for visits 4 5 6 7 oldest first, got \"" + join(r) + "\"");
    expect(std::distance(r.begin(), r.end()) == 4, "a full buffer has 4 elements between begin() and end()");
    expect(std::accumulate(r.begin(), r.end(), 0) == 22, "std::accumulate over the buffer is 22");
    expect(std::ranges::find(r, 6) != r.end() && *std::ranges::find(r, 6) == 6, "std::ranges::find finds 6");
    for (int& x : r) x *= 10;
    const RingBuffer<int>& view = r;
    expect(join(view) == "40 50 60 70", "writes through iterator are visible through a const view");
    RingBuffer<int>::const_iterator it = r.begin();  // iterator converts to const_iterator
    expect(*it++ == 40 && *it == 50, "post-increment returns the old position");
    static_assert(!std::is_assignable_v<decltype(*view.begin()), int>, "a const_iterator must not allow writes");
}

void iterators_after_pops() {
    struct Request {
        int id;
    };
    RingBuffer<Request> r(4);
    for (int i = 1; i <= 6; ++i) r.push(Request{i});  // wrapped: 3 4 5 6
    r.pop_front();
    r.pop_front();  // 5 6, not full, starting mid-array
    std::string seen;
    for (auto it = r.begin(); it != r.end(); ++it) seen += std::to_string(it->id) + " ";
    expect(seen == "5 6 ", "iterating 2 elements after 2 pops gives \"5 6 \", got \"" + seen + "\"");
    r.push(Request{7});
    r.push(Request{8});  // 5 6 7 8, wrapping again
    expect(std::distance(r.begin(), r.end()) == 4 && r.begin()->id == 5, "after refilling, 4 elements from id 5");
    std::deque<int> model;
    RingBuffer<int> q(5);
    std::mt19937 rng(3);
    for (int step = 0; step < 2000; ++step) {
        if (rng() % 3 != 0 || q.empty()) {
            q.push(step);
            model.push_back(step);
            if (model.size() > 5) model.pop_front();
        } else {
            q.pop_front();
            model.pop_front();
        }
        expect(std::equal(q.begin(), q.end(), model.begin(), model.end()),
               "iteration differs from a deque at step " + std::to_string(step));
    }
}

void move_only_elements() {
    RingBuffer<std::unique_ptr<int>> r(2);
    r.push(std::make_unique<int>(1));
    r.push(std::make_unique<int>(2));
    std::optional<std::unique_ptr<int>> evicted = r.push(std::make_unique<int>(3));
    expect(evicted && *evicted && **evicted == 1, "a unique_ptr can be evicted and handed back");
    const std::unique_ptr<int> first = r.pop_front();
    expect(*first == 2 && *r.front() == 3, "and popped");
}

void no_copies() {
    RingBuffer<Token> r(8);
    for (int i = 0; i < 100; ++i) {
        Token t(i);
        r.push(std::move(t));
    }
    while (r.size() > 1) r.pop_front();
    expect(r.front().id == 99, "the newest token is left");
    expect(Token::copies == 0, "elements are moved, never copied: " + std::to_string(Token::copies) + " copies");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("capacity", capacity);
    check::run("push and evict", push_and_evict);
    check::run("pop front", pop_front);
    check::run("matches a deque", matches_a_deque);
    check::run("iterators", iterators);
    check::run("iterators after pops", iterators_after_pops);
    check::run("move-only elements", move_only_elements);
    check::run("no copies", no_copies);
}
