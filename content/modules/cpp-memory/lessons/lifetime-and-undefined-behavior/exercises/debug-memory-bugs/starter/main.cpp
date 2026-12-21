// Run: encode three prompts, pad them into one batch and count the slots of a large serving batch.
#include <cstdio>
#include <string>

#include "batch.hpp"

// Also report reads of a stack frame that has already returned (off by default in GCC).
extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=1"; }

int main() {
    Vocab vocab;
    Batch batch;
    for (const char* prompt : {"Explain KV CACHE paging", "what is the CAPITAL of france", "Hi"}) {
        batch.add(encode(prompt, vocab));
    }
    const std::vector<int> matrix = batch.padded(-1);
    const std::size_t width = batch.longest().size();
    for (std::size_t r = 0; r < batch.rows(); ++r) {
        std::string line;
        for (std::size_t j = 0; j < width; ++j) line += std::to_string(matrix[r * width + j]) + " ";
        std::printf("row %zu: %s\n", r, line.c_str());
    }
    std::printf("vocabulary: %zu words\n", vocab.size());
    std::printf("slots in a 65536 x 32768 batch: %lld\n", static_cast<long long>(padded_slots(65536, 32768)));
}
