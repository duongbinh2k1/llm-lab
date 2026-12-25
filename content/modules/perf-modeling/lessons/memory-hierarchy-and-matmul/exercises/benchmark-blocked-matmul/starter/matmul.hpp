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
inline void pack_a([[maybe_unused]] const float* a, [[maybe_unused]] int lda, [[maybe_unused]] int mc,
                   [[maybe_unused]] int kc, [[maybe_unused]] float* out) {
    // TODO
}

// Copies the kc x nc block at b into strips of kNR columns, row by row inside a strip. Columns missing from the last
// strip are written as 0. out has room for kc times nc rounded up to a multiple of kNR.
inline void pack_b([[maybe_unused]] const float* b, [[maybe_unused]] int ldb, [[maybe_unused]] int kc,
                   [[maybe_unused]] int nc, [[maybe_unused]] float* out) {
    // TODO
}

// Adds the product of one packed strip of A and one packed strip of B, both kc deep, to the tile of C at c.
// Only the first mr rows and nr columns of the tile are read or written; the rest was padding.
inline void micro_kernel([[maybe_unused]] int kc, [[maybe_unused]] const float* a, [[maybe_unused]] const float* b,
                         [[maybe_unused]] float* c, [[maybe_unused]] int ldc, [[maybe_unused]] int mr,
                         [[maybe_unused]] int nr) {
    // TODO
}

// C = A * B with A of size m x k, B of size k x n and C of size m x n, all stored without gaps between rows.
// C is fully overwritten; A and B are not modified.
//
// This version is correct: loop order i-p-j, with p cut into panels of 128 rows of B. Replace it with packed panels
// and the micro-kernel.
inline void matmul_blocked(const float* A, const float* B, float* C, int m, int k, int n) {
    constexpr int kPanel = 128;
    std::fill(C, C + static_cast<std::size_t>(m) * n, 0.0f);
    for (int start = 0; start < k; start += kPanel) {
        const int end = std::min(k, start + kPanel);
        for (int i = 0; i < m; ++i) {
            float* c_row = C + static_cast<std::size_t>(i) * n;
            for (int p = start; p < end; ++p) {
                const float a = A[static_cast<std::size_t>(i) * k + p];
                const float* b_row = B + static_cast<std::size_t>(p) * n;
                for (int j = 0; j < n; ++j) {
                    c_row[j] += a * b_row[j];
                }
            }
        }
    }
}
