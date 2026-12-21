// Run: keep the last 8 step latencies of a decoding loop and print their running mean and maximum.
#include <algorithm>
#include <cstdio>
#include <numeric>

#include "ring_buffer.hpp"

int main() {
    RingBuffer<double> window(8);
    for (int step = 1; step <= 20; ++step) {
        const double latency_ms = 20.0 + (step % 5) * 1.5 + (step == 13 ? 40.0 : 0.0);  // one slow step
        window.push(latency_ms);
        const double mean = std::accumulate(window.begin(), window.end(), 0.0) / static_cast<double>(window.size());
        const double worst = *std::max_element(window.begin(), window.end());
        std::printf("step %2d  latency %5.1f ms  mean of last %zu %5.1f  max %5.1f\n", step, latency_ms,
                    window.size(), mean, worst);
    }
}
