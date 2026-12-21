// Hidden tests for top_k and nucleus. Each case runs in its own process with AddressSanitizer and UBSan.
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "check.hpp"
#include "sampling.hpp"

using check::expect;

namespace {

std::string join(const std::vector<std::size_t>& v) {
    std::string out;
    for (std::size_t x : v) out += (out.empty() ? "" : " ") + std::to_string(x);
    return out;
}

// Reference: a stable sort of every index, best first, then the first k.
template <class T, class Less = std::less<T>>
std::vector<std::size_t> brute_top_k(const std::vector<T>& s, std::size_t k, Less less = {}) {
    std::vector<std::size_t> order(s.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](std::size_t i, std::size_t j) { return less(s[j], s[i]); });
    order.resize(std::min(k, s.size()));
    return order;
}

void small_example() {
    const std::vector<float> s{0.1f, 0.9f, 0.5f, 0.9f, 0.3f};
    const auto got = top_k(std::span<const float>(s), 3);
    expect(join(got) == "1 3 2", "top_k(3) of {0.1, 0.9, 0.5, 0.9, 0.3} is \"1 3 2\", got \"" + join(got) + "\"");
    expect(top_k(std::span<const float>(s), 0).empty(), "k = 0 returns nothing");
    expect(join(top_k(std::span<const float>(s), 99)) == "1 3 2 4 0", "k > n returns every index, best first");
}

void matches_brute_force_with_ties() {
    std::mt19937 rng(21);
    for (int round = 0; round < 300; ++round) {
        const std::size_t n = rng() % 60;
        std::vector<int> s(n);
        for (int& x : s) x = static_cast<int>(rng() % 6);  // many ties
        const std::size_t k = rng() % (n + 3);
        const auto got = top_k(std::span<const int>(s), k);
        const auto want = brute_top_k(s, k);
        expect(got == want, "n = " + std::to_string(n) + ", k = " + std::to_string(k) + ": expected \"" + join(want) +
                                "\", got \"" + join(got) + "\" (equal scores go to the lower index)");
    }
}

void custom_order() {
    const std::vector<float> s{3.0f, -1.0f, 2.0f, -1.0f, 0.0f};
    const auto lowest = top_k(std::span<const float>(s), 2, std::greater<float>{});
    expect(join(lowest) == "1 3", "with std::greater the \"best\" are the smallest: \"1 3\", got \"" + join(lowest) + "\"");
    const std::vector<std::string> words{"kv", "attention", "cache", "rope", "transformer"};
    const auto longest = top_k(std::span<const std::string>(words), 2,
                               [](const std::string& a, const std::string& b) { return a.size() < b.size(); });
    expect(join(longest) == "4 1", "a lambda ordering by length picks \"transformer\" then \"attention\"");
}

void comparison_budget() {
    std::mt19937 rng(8);
    std::normal_distribution<float> logit(0.0f, 3.0f);
    const std::size_t n = 100'000;
    std::vector<float> s(n);
    for (float& x : s) x = logit(rng);
    for (std::size_t k : {std::size_t{1}, std::size_t{50}}) {
        long calls = 0;
        const auto got = top_k(std::span<const float>(s), k, [&calls](float a, float b) {
            ++calls;
            return a < b;
        });
        expect(got == brute_top_k(s, k), "wrong result for n = 100000, k = " + std::to_string(k));
        expect(calls <= static_cast<long>(8 * n),
               "top_k(100000 logits, k = " + std::to_string(k) + ") called less " + std::to_string(calls) +
                   " times; sorting everything costs about 20 n = 2000000, the budget is 8 n = 800000");
    }
}

void nucleus_examples() {
    const std::vector<float> p{0.5f, 0.2f, 0.2f, 0.1f};
    const std::span<const float> probs(p);
    expect(join(nucleus(probs, 0.6)) == "0 1", "p = 0.6 keeps tokens 0 and 1 (0.5 + 0.2 >= 0.6), got \"" +
                                                    join(nucleus(probs, 0.6)) + "\"");
    expect(join(nucleus(probs, 0.5)) == "0", "p = 0.5 keeps only token 0: its mass already reaches p");
    expect(join(nucleus(probs, 1.0)) == "0 1 2 3", "p = 1 keeps every token");
    const std::vector<float> short_of_one{0.6f, 0.3999f};
    expect(join(nucleus(std::span<const float>(short_of_one), 1.0)) == "0 1",
           "if the total stays below p, every token is kept");
    // 0.7f + 0.2f in double is exactly p, but in float it rounds below it: summing in float keeps a third token.
    const std::vector<float> rounding{0.7f, 0.2f, 0.1f};
    const double p_exact = static_cast<double>(0.7f) + static_cast<double>(0.2f);
    expect(join(nucleus(std::span<const float>(rounding), p_exact)) == "0 1",
           "sum the mass in double: with p = 0.7f + 0.2f exactly, tokens 0 and 1 reach p, got \"" +
               join(nucleus(std::span<const float>(rounding), p_exact)) + "\"");
}

void nucleus_rejects_bad_p() {
    const std::vector<float> p{1.0f};
    for (double bad : {0.0, -0.1, 1.5, std::numeric_limits<double>::quiet_NaN()}) {
        bool threw = false;
        try {
            nucleus(std::span<const float>(p), bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        expect(threw, "p = " + std::to_string(bad) + " throws std::invalid_argument");
    }
}

void nucleus_matches_brute_force() {
    std::mt19937 rng(4);
    for (int round = 0; round < 200; ++round) {
        const std::size_t n = 1 + rng() % 40;
        std::vector<float> w(n);
        for (float& x : w) x = static_cast<float>(rng() % 5);  // ties, and some zeros
        const float total = std::accumulate(w.begin(), w.end(), 0.0f);
        if (total == 0.0f) continue;
        for (float& x : w) x /= total;
        const double p = 0.05 + 0.9 * (rng() % 1000) / 1000.0;
        const auto order = brute_top_k(w, n);
        std::vector<std::size_t> want;
        double mass = 0.0;
        for (std::size_t i : order) {
            want.push_back(i);
            mass += w[i];
            if (mass >= p) break;
        }
        const auto got = nucleus(std::span<const float>(w), p);
        expect(got == want, "nucleus(p = " + std::to_string(p) + ") expected \"" + join(want) + "\", got \"" +
                                join(got) + "\"");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("small example", small_example);
    check::run("matches brute force with ties", matches_brute_force_with_ties);
    check::run("custom order", custom_order);
    check::run("comparison budget", comparison_budget);
    check::run("nucleus examples", nucleus_examples);
    check::run("nucleus rejects bad p", nucleus_rejects_bad_p);
    check::run("nucleus matches brute force", nucleus_matches_brute_force);
}
