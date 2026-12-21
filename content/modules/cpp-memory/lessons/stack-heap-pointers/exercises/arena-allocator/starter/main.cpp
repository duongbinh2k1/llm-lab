// Run: scratch memory for a forward pass. Each layer's temporaries live in the arena only until the layer ends.
#include <cstddef>
#include <cstdio>

#include "arena.hpp"

int main() {
    constexpr std::size_t tokens = 512, d_model = 1024, layers = 24;
    Arena arena(64u << 20);  // 64 MiB

    float* hidden = arena.allocate_array<float>(tokens * d_model);  // lives for the whole pass
    std::size_t requested = tokens * d_model * sizeof(float);
    for (std::size_t layer = 0; layer < layers; ++layer) {
        const Arena::Marker layer_start = arena.mark();
        float* qkv = arena.allocate_array<float>(tokens * 3 * d_model);
        float* scores = static_cast<float*>(arena.allocate(tokens * tokens * sizeof(float), 64));
        float* mlp = arena.allocate_array<float>(tokens * 4 * d_model);
        requested += (tokens * 3 * d_model + tokens * tokens + tokens * 4 * d_model) * sizeof(float);
        if (hidden == nullptr || qkv == nullptr || scores == nullptr || mlp == nullptr) {
            std::printf("layer %zu: out of arena memory\n", layer);
            return 1;
        }
        arena.rewind(layer_start);  // the layer's temporaries are gone; hidden stays
    }
    std::printf("requested over the pass: %6.1f MiB\n", requested / 1048576.0);
    std::printf("arena high water:        %6.1f MiB\n", arena.high_water() / 1048576.0);
    std::printf("in use after the pass:   %6.1f MiB\n", arena.used() / 1048576.0);
}
