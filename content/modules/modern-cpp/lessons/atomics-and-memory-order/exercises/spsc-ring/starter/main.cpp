// Run: a decoding thread streams 100000 tokens to a writer thread through the ring, and both track the peak
// number of tokens waiting in it.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <thread>

#include "spsc.hpp"

int main() {
    constexpr int kTokens = 100'000;
    SpscRing<int, 1024> ring;
    std::atomic<long> peak_backlog{0};
    const auto start = std::chrono::steady_clock::now();

    std::thread writer([&] {
        long checksum = 0;
        for (int received = 0; received < kTokens;) {
            if (auto token = ring.try_pop()) {
                checksum += *token;
                ++received;
            } else {
                std::this_thread::yield();  // nothing to do: give the core to the producer
            }
        }
        std::printf("writer: %d tokens, checksum %ld\n", kTokens, checksum);
    });
    for (int token = 0; token < kTokens;) {
        fetch_max(peak_backlog, static_cast<long>(ring.size_approx()));
        int t = token;
        if (ring.try_push(t)) {
            ++token;
        } else {
            std::this_thread::yield();
        }
    }
    writer.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    std::printf("%.1f ms, %.0f ns per token, peak backlog %ld of 1024\n", ms, ms * 1e6 / kTokens, peak_backlog.load());
}
