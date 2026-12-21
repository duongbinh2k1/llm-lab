#pragma once

#include <algorithm>
#include <cstddef>

// C = A * B for n x n matrices of float stored row-major: element (i, j) is at index i * n + j.
// C is fully overwritten; A and B are not modified.
//
// Loop order i-p-j: the innermost loop walks one row of B and one row of C, both contiguous, while
// A[i][p] stays in a register. Consecutive C[i][j] are independent, so the compiler can use SIMD.
inline void matmul(const float* A, const float* B, float* C, int n) {
    std::fill(C, C + static_cast<std::size_t>(n) * n, 0.0f);
    for (int i = 0; i < n; ++i) {
        float* c_row = C + static_cast<std::size_t>(i) * n;
        for (int p = 0; p < n; ++p) {
            const float a = A[static_cast<std::size_t>(i) * n + p];
            const float* b_row = B + static_cast<std::size_t>(p) * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a * b_row[j];
            }
        }
    }
}
