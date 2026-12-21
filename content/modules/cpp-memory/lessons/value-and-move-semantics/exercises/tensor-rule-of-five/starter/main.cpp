// Run: build a batch of 64 activations, copy one, move the rest, and count the buffers.
#include <cstdio>
#include <utility>
#include <vector>

#include "tensor.hpp"

int main() {
    std::vector<Tensor> activations;
    for (int layer = 0; layer < 64; ++layer) activations.emplace_back(128, 256, static_cast<float>(layer));
    std::printf("after building 64 tensors: %ld allocations\n", FloatBuffer::allocations);

    const Tensor snapshot = activations[10];          // a copy
    std::vector<Tensor> kept = std::move(activations);  // moves the whole vector
    Tensor last = std::move(kept.back());               // moves one tensor
    kept.pop_back();
    std::printf("snapshot %zux%zu value %.0f, last %zux%zu value %.0f\n", snapshot.rows(), snapshot.cols(),
                snapshot(0, 0), last.rows(), last.cols(), last(0, 0));
    std::printf("allocations %ld, live buffers %ld\n", FloatBuffer::allocations, FloatBuffer::live);
}
