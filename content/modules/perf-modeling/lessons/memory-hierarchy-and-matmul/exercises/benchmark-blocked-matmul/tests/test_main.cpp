// Hidden tests: the packed layout, the micro-kernel alone, whole products, then speed against a tiled i-p-j loop.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "matmul.hpp"

namespace {

constexpr float kGuard = 777.0f;  // written where the code under test must not write
constexpr float kZeroGuard = -0.0f;  // adding the 0 of a padded row or column makes it +0, so even that shows

void report(bool ok, const std::string& name, const std::string& why) {
    if (ok) std::printf("[PASS] %s\n", name.c_str());
    else std::printf("[FAIL] %s: %s\n", name.c_str(), why.c_str());
}

std::vector<float> random_matrix(int rows, int cols, std::mt19937& rng) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> m(static_cast<std::size_t>(rows) * cols);
    for (float& x : m) x = uniform(rng);
    return m;
}

int round_up(int value, int multiple) { return (value + multiple - 1) / multiple * multiple; }

// Element (row, column) of the source has the value 100 * row + column + 1, so a mistake is easy to read.
std::vector<float> numbered(int rows, int ld) {
    std::vector<float> m(static_cast<std::size_t>(rows) * ld);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < ld; ++j) m[static_cast<std::size_t>(i) * ld + j] = static_cast<float>(100 * i + j + 1);
    return m;
}

std::string first_difference(const std::vector<float>& got, const std::vector<float>& expected) {
    for (std::size_t at = 0; at < got.size(); ++at)
        if (got[at] != expected[at]) {
            char why[160];
            std::snprintf(why, sizeof why, "out[%zu] is %g, expected %g (source element (i, j) holds 100 i + j + 1)",
                          at, got[at], expected[at]);
            return why;
        }
    return "";
}

void check_pack_a(int mc, int kc, int lda) {
    const auto source = numbered(mc + 1, lda);  // one row more than the block: packing it by mistake shows
    const int strips = round_up(mc, kMR) / kMR;
    std::vector<float> expected(static_cast<std::size_t>(strips) * kMR * kc + 1, kGuard), got(expected.size(), kGuard);
    for (int s = 0; s < strips; ++s)
        for (int p = 0; p < kc; ++p)
            for (int r = 0; r < kMR; ++r) {
                const int i = s * kMR + r;
                expected[(static_cast<std::size_t>(s) * kc + p) * kMR + r] =
                    i < mc ? source[static_cast<std::size_t>(i) * lda + p] : 0.0f;
            }
    pack_a(source.data(), lda, mc, kc, got.data());
    const std::string why = first_difference(got, expected);
    report(why.empty(), "pack_a " + std::to_string(mc) + "x" + std::to_string(kc), why);
}

void check_pack_b(int kc, int nc, int ldb) {
    const auto source = numbered(kc, ldb);
    const int strips = round_up(nc, kNR) / kNR;
    std::vector<float> expected(static_cast<std::size_t>(strips) * kNR * kc + 1, kGuard), got(expected.size(), kGuard);
    for (int s = 0; s < strips; ++s)
        for (int p = 0; p < kc; ++p)
            for (int c = 0; c < kNR; ++c) {
                const int j = s * kNR + c;
                expected[(static_cast<std::size_t>(s) * kc + p) * kNR + c] =
                    j < nc ? source[static_cast<std::size_t>(p) * ldb + j] : 0.0f;
            }
    pack_b(source.data(), ldb, kc, nc, got.data());
    const std::string why = first_difference(got, expected);
    report(why.empty(), "pack_b " + std::to_string(kc) + "x" + std::to_string(nc), why);
}

// Runs the micro-kernel on strips filled everywhere (also where padding would be) and a tile of 3s among guards.
void check_micro_kernel(int kc, int mr, int nr, std::mt19937& rng) {
    const auto a = random_matrix(kc, kMR, rng), b = random_matrix(kc, kNR, rng);
    const int ldc = kNR + 3;
    std::vector<float> c(static_cast<std::size_t>(kMR + 1) * ldc, kGuard);
    for (int i = 0; i < mr; ++i)
        for (int j = 0; j < nr; ++j) c[static_cast<std::size_t>(i) * ldc + j] = 3.0f;
    micro_kernel(kc, a.data(), b.data(), c.data(), ldc, mr, nr);

    double worst = 0.0;
    bool outside_untouched = true;
    for (int i = 0; i <= kMR; ++i)
        for (int j = 0; j < ldc; ++j) {
            const float got = c[static_cast<std::size_t>(i) * ldc + j];
            if (i >= mr || j >= nr) {
                outside_untouched = outside_untouched && got == kGuard;
                continue;
            }
            double sum = 3.0;
            for (int p = 0; p < kc; ++p)
                sum += static_cast<double>(a[static_cast<std::size_t>(p) * kMR + i]) *
                       b[static_cast<std::size_t>(p) * kNR + j];
            const double error = std::fabs(got - sum);
            worst = std::isnan(error) ? INFINITY : std::max(worst, error);
        }
    const std::string size = std::to_string(mr) + "x" + std::to_string(nr) + " kc=" + std::to_string(kc);
    char why[160];
    std::snprintf(why, sizeof why, "largest error %.3g; the kernel must add the product to what C already holds", worst);
    report(worst <= 1e-4, "micro_kernel adds " + size, why);
    report(outside_untouched, "micro_kernel stays inside " + size, "wrote to C outside the first mr rows, nr columns");
}

void check_product(int m, int k, int n, std::mt19937& rng) {
    const auto A = random_matrix(m, k, rng), B = random_matrix(k, n, rng);
    const auto a_copy = A, b_copy = B;
    const std::size_t size_c = static_cast<std::size_t>(m) * n;
    std::vector<float> C(size_c, kGuard);  // garbage inside, then room for a whole tile written past the last row
    C.resize(size_c + static_cast<std::size_t>(kMR) * n + kNR, kZeroGuard);
    matmul_blocked(A.data(), B.data(), C.data(), m, k, n);

    double worst = 0.0;
    std::vector<double> row(n);
    for (int i = 0; i < m; ++i) {
        std::fill(row.begin(), row.end(), 0.0);
        for (int p = 0; p < k; ++p)
            for (int j = 0; j < n; ++j)
                row[j] += static_cast<double>(A[static_cast<std::size_t>(i) * k + p]) *
                          B[static_cast<std::size_t>(p) * n + j];
        for (int j = 0; j < n; ++j) {
            const double error = std::fabs(C[static_cast<std::size_t>(i) * n + j] - row[j]);
            worst = std::isnan(error) ? INFINITY : std::max(worst, error);
        }
    }
    const std::string size = std::to_string(m) + "x" + std::to_string(k) + "x" + std::to_string(n);
    const double tolerance = 1e-5 * (k + 10);
    char why[160];
    std::snprintf(why, sizeof why, "largest error %.3g (tolerance %.3g)", worst, tolerance);
    report(worst <= tolerance, "product " + size, why);
    const bool guards = std::all_of(C.begin() + static_cast<std::ptrdiff_t>(size_c), C.end(),
                                    [](float x) { return x == 0.0f && std::signbit(x); });
    report(guards, "no write past C " + size, "wrote behind the end of C: pass the real mr and nr at the edges");
    report(A == a_copy && B == b_copy, "inputs unchanged " + size, "A or B was modified");
}

// The faster of the two loops the lesson starts from: i-p-j over panels of 128 rows of B.
void tiled_ipj(const float* A, const float* B, float* C, int n) {
    std::fill(C, C + static_cast<std::size_t>(n) * n, 0.0f);
    for (int start = 0; start < n; start += 128)
        for (int i = 0; i < n; ++i)
            for (int p = start; p < std::min(n, start + 128); ++p) {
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

void check_speed(int n, double required, std::mt19937& rng) {
    const auto A = random_matrix(n, n, rng), B = random_matrix(n, n, rng);
    std::vector<float> C(A.size());
    volatile float sink = 0.0f;  // reads the results so that no timed store can be dropped
    double base = 1e300, yours = 1e300;
    for (int round = 0; round < 5; ++round) {  // interleaved: a slow moment on the machine hits both
        base = std::min(base, elapsed_ms([&] { tiled_ipj(A.data(), B.data(), C.data(), n); }));
        sink = sink + C[static_cast<std::size_t>(round)];
        yours = std::min(yours, elapsed_ms([&] { matmul_blocked(A.data(), B.data(), C.data(), n, n, n); }));
        sink = sink + C[static_cast<std::size_t>(round)];
    }
    char why[160];
    std::snprintf(why, sizeof why, "%.2fx faster than tiled i-p-j (%.1f ms vs %.1f ms), need %.1fx", base / yours, yours,
                  base, required);
    report(base / yours >= required, "speed n=" + std::to_string(n), why);
    std::printf("speed n=%d - %.2fx\n", n, base / yours);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);  // keep finished results if a later test crashes
    std::mt19937 rng(2024);
    check_pack_a(kMR, 3, 3);
    check_pack_a(2 * kMR, 4, 9);
    check_pack_a(kMR + 1, 5, 7);
    check_pack_b(3, kNR, kNR);
    check_pack_b(4, 2 * kNR, 2 * kNR + 5);
    check_pack_b(5, kNR + 3, kNR + 6);
    check_micro_kernel(1, kMR, kNR, rng);
    check_micro_kernel(40, kMR, kNR, rng);
    check_micro_kernel(7, kMR - 1, kNR, rng);
    check_micro_kernel(7, kMR, kNR - 3, rng);
    check_micro_kernel(5, 1, 1, rng);
    check_product(1, 1, 1, rng);
    check_product(kMR, 5, kNR, rng);
    check_product(kMR + 1, 3, kNR + 1, rng);
    check_product(5, 600, 1, rng);
    check_product(kMC, kKC, 3 * kNR, rng);
    check_product(kMC + 1, kKC + 1, 2 * kNR + 1, rng);
    check_product(300, 70, 513, rng);
    check_speed(1024, 1.5, rng);
}
