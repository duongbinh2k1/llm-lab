// Run: speed of three products of n x n matrices. All three read the same A and B.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "matmul.hpp"

namespace {

// Loop order i-p-j over panels of `panel` rows of B; panel = n is the plain i-p-j order.
void matmul_panels(const float* A, const float* B, float* C, int n, int panel) {
    std::fill(C, C + static_cast<std::size_t>(n) * n, 0.0f);
    for (int start = 0; start < n; start += panel)
        for (int i = 0; i < n; ++i)
            for (int p = start; p < std::min(n, start + panel); ++p) {
                const float a = A[static_cast<std::size_t>(i) * n + p];
                const float* b_row = B + static_cast<std::size_t>(p) * n;
                float* c_row = C + static_cast<std::size_t>(i) * n;
                for (int j = 0; j < n; ++j) c_row[j] += a * b_row[j];
            }
}

template <class F>
double elapsed_ms(F&& run) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
    return took.count();
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::printf("GFLOP/s, best of 3\n%6s %10s %10s %10s\n", "n", "i-p-j", "tiled", "yours");
    for (const int n : {512, 1024, 1536}) {
        std::vector<float> A(static_cast<std::size_t>(n) * n), B(A.size()), C(A.size());
        for (float& x : A) x = uniform(rng);
        for (float& x : B) x = uniform(rng);
        double plain = 1e300, tiled = 1e300, yours = 1e300;
        for (int round = 0; round < 3; ++round) {
            plain = std::min(plain, elapsed_ms([&] { matmul_panels(A.data(), B.data(), C.data(), n, n); }));
            tiled = std::min(tiled, elapsed_ms([&] { matmul_panels(A.data(), B.data(), C.data(), n, 128); }));
            yours = std::min(yours, elapsed_ms([&] { matmul_blocked(A.data(), B.data(), C.data(), n, n, n); }));
        }
        const double mflop = 2e-6 * n * n * n;
        std::printf("%6d %10.1f %10.1f %10.1f\n", n, mflop / plain, mflop / tiled, mflop / yours);
    }
}
