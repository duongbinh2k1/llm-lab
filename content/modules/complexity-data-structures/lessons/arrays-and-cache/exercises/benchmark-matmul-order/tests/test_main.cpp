// Hidden tests: correctness against the i-j-p reference, then speed against it in the same run.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "matmul.hpp"

namespace {

void reference(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;
            for (int p = 0; p < n; ++p) sum += static_cast<double>(A[i * n + p]) * B[p * n + j];
            C[i * n + j] = static_cast<float>(sum);
        }
}

void baseline_ijk(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < n; ++p) sum += A[i * n + p] * B[p * n + j];
            C[i * n + j] = sum;
        }
}

std::vector<float> random_matrix(int n, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> m(static_cast<size_t>(n) * n);
    for (float& x : m) x = uniform(rng);
    return m;
}

void report(bool ok, const std::string& name, const std::string& why) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else std::printf("[FAIL] %s: %s\n", name.c_str(), why.c_str());
}

void check_correct(int n, std::mt19937& rng) {
    const auto A = random_matrix(n, rng), B = random_matrix(n, rng);
    std::vector<float> expected(A.size()), got(A.size(), 12345.0f);  // garbage: C must be overwritten
    const auto a_copy = A, b_copy = B;
    reference(A.data(), B.data(), expected.data(), n);
    matmul(A.data(), B.data(), got.data(), n);
    double worst = 0.0;
    for (size_t k = 0; k < got.size(); ++k) {
        const double err = std::fabs(static_cast<double>(got[k]) - expected[k]);
        if (!(err <= worst)) worst = std::isnan(err) ? INFINITY : err;
    }
    const double tolerance = 1e-4 * n;
    char why[160];
    std::snprintf(why, sizeof why, "largest error %.3g (tolerance %.3g); is C zeroed before you add into it?",
                  worst, tolerance);
    report(worst <= tolerance, "correct n=" + std::to_string(n), why);
    report(A == a_copy && B == b_copy, "inputs unchanged n=" + std::to_string(n), "A or B was modified");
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

void check_speed(int n, double required, std::mt19937& rng) {
    const auto A = random_matrix(n, rng), B = random_matrix(n, rng);
    std::vector<float> C(A.size());
    // Interleave the two so that a slow moment on the machine hits both.
    double base = 1e300, yours = 1e300;
    for (int round = 0; round < 3; ++round) {
        base = std::min(base, best_ms([&] { baseline_ijk(A.data(), B.data(), C.data(), n); }, 1));
        yours = std::min(yours, best_ms([&] { matmul(A.data(), B.data(), C.data(), n); }, 1));
    }
    volatile float sink = 0.0f;  // read the result so the timed stores cannot be dropped
    for (const float x : C) sink = sink + x;
    const double speedup = base / yours;
    char why[160];
    std::snprintf(why, sizeof why, "%.1fx faster than i-j-p (%.1f ms vs %.1f ms), need %.0fx", speedup, yours, base,
                  required);
    report(speedup >= required, "speed n=" + std::to_string(n), why);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep finished results if a later test crashes
    std::mt19937 rng(2024);
    for (const int n : {1, 2, 7, 33, 64, 129}) check_correct(n, rng);
    check_speed(512, 3.0, rng);
}
