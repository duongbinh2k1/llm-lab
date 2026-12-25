#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

// Matrices are row-major floats: element (i, j) is at index i * ld + j, where ld (the leading dimension) is the
// distance in floats between the starts of two consecutive rows.

inline constexpr int kMR = 6;    // rows of C the micro-kernel keeps in registers
inline constexpr int kNR = 8;    // columns of C the micro-kernel keeps in registers
inline constexpr int kKC = 256;  // depth of a panel: a kKC x kNR strip of B fits in L1
inline constexpr int kMC = 126;  // rows of a packed block of A: kMC x kKC floats fit in L2 (a multiple of kMR)

// Copies the mc x kc block at a into strips of kMR rows. Inside a strip the elements go column by column, so the kMR
// numbers the micro-kernel needs next are always adjacent. Rows missing from the last strip are written as 0.
// out has room for mc rounded up to a multiple of kMR, times kc.
inline void pack_a(const float* a, int lda, int mc, int kc, float* out) {
    for (int strip = 0; strip < mc; strip += kMR) {
        for (int p = 0; p < kc; ++p) {
            for (int i = strip; i < strip + kMR; ++i) {
                *out++ = i < mc ? a[static_cast<std::size_t>(i) * lda + p] : 0.0f;
            }
        }
    }
}

// Copies the kc x nc block at b into strips of kNR columns, row by row inside a strip. Columns missing from the last
// strip are written as 0. out has room for kc times nc rounded up to a multiple of kNR.
inline void pack_b(const float* b, int ldb, int kc, int nc, float* out) {
    for (int strip = 0; strip < nc; strip += kNR) {
        const int width = std::min(kNR, nc - strip);
        for (int p = 0; p < kc; ++p) {
            const float* row = b + static_cast<std::size_t>(p) * ldb + strip;
            std::copy(row, row + width, out);
            std::fill(out + width, out + kNR, 0.0f);
            out += kNR;
        }
    }
}

// Adds the product of one packed strip of A and one packed strip of B, both kc deep, to the tile of C at c.
// Only the first mr rows and nr columns of the tile are read or written; the rest was padding.
inline void micro_kernel(int kc, const float* a, const float* b, float* c, int ldc, int mr, int nr) {
    float tile[kMR][kNR] = {};  // local, so the compiler can keep it in registers for the whole loop
    for (int p = 0; p < kc; ++p) {
        for (int i = 0; i < kMR; ++i) {
            for (int j = 0; j < kNR; ++j) {
                tile[i][j] += a[i] * b[j];
            }
        }
        a += kMR;
        b += kNR;
    }
    for (int i = 0; i < mr; ++i) {
        for (int j = 0; j < nr; ++j) {
            c[static_cast<std::size_t>(i) * ldc + j] += tile[i][j];
        }
    }
}

// C = A * B with A of size m x k, B of size k x n and C of size m x n, all stored without gaps between rows.
// C is fully overwritten; A and B are not modified.
inline void matmul_blocked(const float* A, const float* B, float* C, int m, int k, int n) {
    std::fill(C, C + static_cast<std::size_t>(m) * n, 0.0f);
    const std::size_t padded_n = static_cast<std::size_t>((n + kNR - 1) / kNR) * kNR;
    std::vector<float> packed_a(static_cast<std::size_t>(kMC) * kKC);
    std::vector<float> packed_b(padded_n * std::min(kKC, k));

    for (int p = 0; p < k; p += kKC) {
        const int kc = std::min(kKC, k - p);
        pack_b(B + static_cast<std::size_t>(p) * n, n, kc, n, packed_b.data());
        for (int i = 0; i < m; i += kMC) {
            const int mc = std::min(kMC, m - i);
            pack_a(A + static_cast<std::size_t>(i) * k + p, k, mc, kc, packed_a.data());
            for (int j = 0; j < n; j += kNR) {
                const float* strip_b = packed_b.data() + static_cast<std::size_t>(j) * kc;
                for (int r = 0; r < mc; r += kMR) {
                    const float* strip_a = packed_a.data() + static_cast<std::size_t>(r) * kc;
                    float* tile = C + static_cast<std::size_t>(i + r) * n + j;
                    micro_kernel(kc, strip_a, strip_b, tile, n, std::min(kMR, mc - r), std::min(kNR, n - j));
                }
            }
        }
    }
}
