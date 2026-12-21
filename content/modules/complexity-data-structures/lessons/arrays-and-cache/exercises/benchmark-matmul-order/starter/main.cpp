// Run: compare your matmul with the textbook i-j-p order at a few sizes.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#include "matmul.hpp"

namespace {

void matmul_ijp(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < n; ++p) sum += A[i * n + p] * B[p * n + j];
            C[i * n + j] = sum;
        }
}

template <class F>
double best_ms(F&& run, int repeats) {
    double best = 1e300;
    for (int r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        run();
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - start;
        best = std::min(best, took.count());
    }
    return best;
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::printf("%6s %14s %12s %10s\n", "n", "i-j-p GFLOP/s", "yours", "speedup");
    for (const int n : {128, 256, 512}) {
        std::vector<float> A(n * n), B(n * n), C(n * n);
        for (float& x : A) x = uniform(rng);
        for (float& x : B) x = uniform(rng);
        const double flops = 2.0 * n * n * n;
        const double base = best_ms([&] { matmul_ijp(A.data(), B.data(), C.data(), n); }, 3);
        const double yours = best_ms([&] { matmul(A.data(), B.data(), C.data(), n); }, 3);
        std::printf("%6d %14.2f %12.2f %9.1fx\n", n, flops / base / 1e6, flops / yours / 1e6, base / yours);
    }
}
