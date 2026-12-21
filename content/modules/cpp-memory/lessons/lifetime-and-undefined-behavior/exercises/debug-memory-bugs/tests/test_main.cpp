// Hidden tests for the batch builder. Built with AddressSanitizer and UndefinedBehaviorSanitizer; each case runs
// in its own process, so a memory error fails that case with the sanitizer's one-line summary.
#include <climits>
#include <cstdint>
#include <string>
#include <vector>

#include "batch.hpp"
#include "check.hpp"

using check::expect;

// Also report reads of a stack frame that has already returned (off by default in GCC).
extern "C" const char* __asan_default_options() { return "detect_stack_use_after_return=1"; }

namespace {

std::string join(const std::vector<int>& v) {
    std::string out;
    for (std::size_t i = 0; i < v.size(); ++i) out += (i ? " " : "") + std::to_string(v[i]);
    return out;
}

void split() {
    const std::string text = "  the  quick brown   fox ";
    const auto words = split_words(text);
    expect(words.size() == 4 && words[0] == "the" && words[3] == "fox", "split_words keeps the four words");
    expect(words[1].data() == text.data() + 7, "the views point into the original text, without copying");
}

void lowercase_short_words() {
    expect(std::string(lowercase("ABC")) == "abc", "lowercase(\"ABC\") is \"abc\"");
    expect(std::string(lowercase("MiXeD")) == "mixed", "lowercase(\"MiXeD\") is \"mixed\"");
}

void lowercase_long_words() {
    const std::string word = "INTERNATIONALIZATION-READY";  // longer than the small-string buffer: on the heap
    expect(std::string(lowercase(word)) == "internationalization-ready", "lowercase of a long word");
}

void encode_reuses_ids() {
    Vocab vocab;
    const auto ids = encode("The CAT sat on the cat MAT", vocab);
    expect(join(ids) == "0 1 2 3 0 1 4", "encode gives \"0 1 2 3 0 1 4\", got \"" + join(ids) + "\"");
    expect(vocab.size() == 5, "five distinct lowercase words");
    const auto more = encode("SUPERCALIFRAGILISTIC supercalifragilistic", vocab);
    expect(join(more) == "5 5", "a long word and its lowercase form share an id");
}

void longest_row_survives_growth() {
    Batch batch;
    for (int r = 0; r < 5000; ++r) {
        std::vector<int> row(static_cast<std::size_t>(r % 37 + 1), r);
        batch.add(std::move(row));
    }
    expect(batch.rows() == 5000, "5000 rows");
    expect(batch.longest().size() == 37 && batch.longest().front() == 36,
           "the longest row is the first of length 37 (row 36), even after the batch grew many times");
}

void padded_matrix() {
    Batch batch;
    batch.add(std::vector<int>{1, 2});
    batch.add(std::vector<int>{3, 4, 5, 6});
    batch.add(std::vector<int>{7});
    const auto m = batch.padded(-1);
    expect(join(m) == "1 2 -1 -1 3 4 5 6 7 -1 -1 -1",
           "padded(-1) is \"1 2 -1 -1 3 4 5 6 7 -1 -1 -1\", got \"" + join(m) + "\"");
}

void slot_counts() {
    // volatile: the compiler must not compute these at build time, where the sanitizer cannot see them
    volatile int rows = 70'000, len = 40'000, small_rows = 8, small_len = 512, big = INT_MAX;
    expect(padded_slots(small_rows, small_len) == 4096, "8 x 512 = 4096");
    // Stored first: compared directly, the compiler may fold the whole check away together with the overflow.
    volatile std::int64_t large = padded_slots(rows, len);
    expect(large == std::int64_t{2'800'000'000}, "70000 x 40000 = 2.8e9 does not fit in int");
    volatile std::int64_t largest = padded_slots(big, 2);
    expect(largest == std::int64_t{INT_MAX} * 2, "INT_MAX x 2");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("split words", split);
    check::run("lowercase short words", lowercase_short_words);
    check::run("lowercase long words", lowercase_long_words);
    check::run("encode reuses ids", encode_reuses_ids);
    check::run("longest row survives growth", longest_row_survives_growth);
    check::run("padded matrix", padded_matrix);
    check::run("slot counts", slot_counts);
}
