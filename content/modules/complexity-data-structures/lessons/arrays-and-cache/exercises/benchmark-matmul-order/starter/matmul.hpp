#pragma once

// C = A * B for n x n matrices of float stored row-major: element (i, j) is at index i * n + j.
// C is fully overwritten; A and B are not modified.
inline void matmul(const float* A, const float* B, float* C, int n) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            float sum = 0.0f;
            for (int p = 0; p < n; ++p) {
                sum += A[i * n + p] * B[p * n + j];
            }
            C[i * n + j] = sum;
        }
    }
}
