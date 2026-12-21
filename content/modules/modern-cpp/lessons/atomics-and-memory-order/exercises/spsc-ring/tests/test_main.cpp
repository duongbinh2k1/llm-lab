// Hidden tests for SpscRing and fetch_max, built with ThreadSanitizer: a slot read without a happens-before edge
// from the write that filled it is reported as a data race. Each case runs in its own process.
#include <algorithm>
#include <atomic>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "check.hpp"
#include "spsc.hpp"

using check::expect;

namespace {

void single_thread() {
    SpscRing<int, 4> ring;
    expect(!ring.try_pop(), "a new ring is empty");
    for (int i = 0; i < 4; ++i) expect(ring.try_push(i), "4 pushes fit in a ring of capacity 4");
    int extra = 99;
    expect(!ring.try_push(extra), "the fifth push fails: every one of the 4 slots is usable, no more");
    expect(ring.size_approx() == 4, "size_approx() is 4");
    for (int i = 0; i < 4; ++i) expect(ring.try_pop() == i, "pop returns items in FIFO order");
    expect(!ring.try_pop(), "empty again after 4 pops");
}

void wraps_around() {
    SpscRing<int, 8> ring;
    int next_in = 0, next_out = 0;
    std::mt19937 rng(2);
    for (int step = 0; step < 100'000; ++step) {
        if (rng() % 2) {
            int v = next_in;
            if (ring.try_push(v)) ++next_in;
        } else if (auto v = ring.try_pop()) {
            expect(*v == next_out, "wrong item after wrapping around: expected " + std::to_string(next_out) + ", got " +
                                       std::to_string(*v));
            ++next_out;
        }
        expect(ring.size_approx() == static_cast<std::size_t>(next_in - next_out), "size_approx() is wrong");
    }
}

void failed_push_keeps_the_value() {
    SpscRing<std::unique_ptr<int>, 1> ring;
    auto first = std::make_unique<int>(1);
    auto second = std::make_unique<int>(2);
    expect(ring.try_push(first) && first == nullptr, "a successful push moves the value in");
    expect(!ring.try_push(second) && second && *second == 2, "a failed push leaves the value with the caller");
}

void two_threads_in_order() {
    constexpr int kItems = 200'000;
    SpscRing<long, 64> ring;
    std::atomic<bool> ordered{true};
    std::thread consumer([&] {
        long expected = 0;
        while (expected < kItems) {
            if (auto v = ring.try_pop()) {
                if (*v != expected) ordered = false;
                ++expected;
            } else {
                std::this_thread::yield();  // lets the producer run when both share one core
            }
        }
    });
    for (long i = 0; i < kItems;) {
        long v = i;
        if (ring.try_push(v)) {
            ++i;
        } else {
            std::this_thread::yield();
        }
    }
    consumer.join();
    expect(ordered.load(), "the consumer saw 200000 items out of order or changed");
}

void payloads_are_published() {
    // Strings live on the heap: reading one before the producer finished writing it is a race TSan reports.
    constexpr int kItems = 20'000;
    SpscRing<std::string, 16> ring;
    std::atomic<int> wrong{0};
    std::thread consumer([&] {
        for (int i = 0; i < kItems;) {
            if (auto s = ring.try_pop()) {
                if (*s != "token-" + std::to_string(i) + "-with-a-long-enough-suffix") wrong.fetch_add(1);
                ++i;
            } else {
                std::this_thread::yield();
            }
        }
    });
    for (int i = 0; i < kItems;) {
        std::string s = "token-" + std::to_string(i) + "-with-a-long-enough-suffix";
        if (ring.try_push(s)) {
            ++i;
        } else {
            std::this_thread::yield();
        }
    }
    consumer.join();
    expect(wrong.load() == 0, std::to_string(wrong.load()) + " strings arrived damaged");
}

void fetch_max_single_thread() {
    std::atomic<long> peak{10};
    expect(fetch_max(peak, 5) == 10 && peak.load() == 10, "fetch_max(5) on 10 returns 10 and changes nothing");
    expect(fetch_max(peak, 42) == 10 && peak.load() == 42, "fetch_max(42) on 10 returns 10 and stores 42");
    expect(fetch_max(peak, 42) == 42 && peak.load() == 42, "fetch_max(42) on 42 returns 42");
    expect(fetch_max(peak, -7) == 42 && peak.load() == 42, "a smaller value never lowers the maximum");
}

void fetch_max_concurrent() {
    // Four threads raise the same maximum with interleaved, growing values: 0, 4, 8, ... for thread 0, 1, 5, 9, ...
    // for thread 1, and so on. A read-then-write update lets a thread overwrite a larger value with a smaller one.
    // Several rounds, so that a lost update shows up even when one round happens to interleave harmlessly.
    constexpr long kThreads = 4, kSteps = 25'000, kRounds = 8;
    const long expected = kSteps * kThreads - 1;
    for (long round = 0; round < kRounds; ++round) {
        std::atomic<long> peak{-1};
        std::atomic<long> lowered{0};
        std::atomic<long> bad_previous{0};
        std::vector<std::thread> threads;
        for (long t = 0; t < kThreads; ++t) {
            threads.emplace_back([&, t] {
                for (long i = 0; i < kSteps; ++i) {
                    const long value = i * kThreads + t;
                    const long previous = fetch_max(peak, value);
                    if (previous < -1 || previous > expected) bad_previous.fetch_add(1);
                    if (peak.load() < value) lowered.fetch_add(1);  // the maximum can never drop below our value
                }
            });
        }
        for (auto& th : threads) th.join();
        expect(bad_previous.load() == 0, "fetch_max returned a value target never held");
        expect(lowered.load() == 0 && peak.load() == expected,
               "4 threads raising one maximum: final " + std::to_string(peak.load()) + " (expected " +
                   std::to_string(expected) + "), and " + std::to_string(lowered.load()) +
                   " times the maximum dropped below a value already stored: update it with a compare-exchange loop");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("single thread", single_thread);
    check::run("wraps around", wraps_around);
    check::run("failed push keeps the value", failed_push_keeps_the_value);
    check::run("two threads in order", two_threads_in_order);
    check::run("payloads are published", payloads_are_published);
    check::run("fetch_max single thread", fetch_max_single_thread);
    check::run("fetch_max concurrent", fetch_max_concurrent);
}
