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
    std::vector<std::size_t> order(scores.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    k = std::min(k, order.size());
    if (k == 0) return {};

    const auto better = [&](std::size_t i, std::size_t j) {
        if (less(scores[j], scores[i])) return true;
        if (less(scores[i], scores[j])) return false;
        return i < j;
    };
    const auto kth = order.begin() + static_cast<std::ptrdiff_t>(k);
    std::nth_element(order.begin(), kth - 1, order.end(), better);  // the best k now come first, in any order
    std::sort(order.begin(), kth, better);
    order.resize(k);
    return order;
}

// Nucleus (top-p) filter: the smallest set of the most probable tokens whose probabilities add up to at least p,
// most probable first (ties to the lower index). p must be in (0, 1]; if rounding keeps the total below p, every
// token is returned.
inline std::vector<std::size_t> nucleus(std::span<const float> probs, double p) {
    if (!(p > 0.0 && p <= 1.0)) throw std::invalid_argument("nucleus: p must be in (0, 1]");
    std::vector<std::size_t> order = top_k(probs, probs.size());
    double mass = 0.0;
    const auto last = std::find_if(order.begin(), order.end(), [&](std::size_t i) {
        mass += probs[i];
        return mass >= p;
    });
    if (last != order.end()) order.erase(last + 1, order.end());
    return order;
}
