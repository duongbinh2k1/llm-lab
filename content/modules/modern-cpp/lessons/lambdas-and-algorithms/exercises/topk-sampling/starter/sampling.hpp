// The candidate filters of an LLM sampler: top-k and nucleus (top-p), written with standard algorithms.
#pragma once

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

// Indices of the k highest-ranked scores, best first. a ranks above b when less(b, a); equal scores go to the lower
// index. k larger than scores.size() returns every index. Average cost O(n + k log k) calls to less.
template <class T, class Less = std::less<T>>
    requires std::strict_weak_order<Less&, const T&, const T&>
std::vector<std::size_t> top_k(std::span<const T> scores, std::size_t k, Less less = {}) {
    // TODO
    (void)scores;
    (void)k;
    (void)less;
    return {};
}

// Nucleus (top-p) filter: the smallest set of the most probable tokens whose probabilities add up to at least p,
// most probable first (ties to the lower index). p must be in (0, 1]; if rounding keeps the total below p, every
// token is returned.
inline std::vector<std::size_t> nucleus(std::span<const float> probs, double p) {
    // TODO
    (void)probs;
    (void)p;
    return {};
}
