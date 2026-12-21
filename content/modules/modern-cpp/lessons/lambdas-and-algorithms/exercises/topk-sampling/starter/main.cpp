// Run: filter the candidates of one decoding step with top-k, then nucleus, on a toy vocabulary.
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "sampling.hpp"

int main() {
    const std::vector<std::string> vocab{"the", "a", "cat", "dog", "sat", "ran", "on", "mat", "rug", "<eos>"};
    const std::vector<float> logits{2.1f, 1.3f, 3.2f, 3.0f, 0.2f, -0.5f, 0.9f, 1.8f, 1.8f, -2.0f};

    std::vector<float> probs(logits.size());
    float total = 0.0f;
    for (std::size_t i = 0; i < logits.size(); ++i) total += probs[i] = std::exp(logits[i] - 3.2f);
    for (float& p : probs) p /= total;

    std::printf("top-5:");
    for (std::size_t i : top_k(std::span<const float>(logits), 5)) std::printf("  %s %.3f", vocab[i].c_str(), probs[i]);
    std::printf("\nnucleus p=0.9:");
    for (std::size_t i : nucleus(probs, 0.9)) std::printf("  %s %.3f", vocab[i].c_str(), probs[i]);
    std::printf("\n");
}
