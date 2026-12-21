// Run: a small scheduler. Requests carry a priority (lower runs first) and arrive in order; ties run in arrival order.
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>

#include "heap.hpp"

struct Request {
    int priority;
    long arrival;  // tie-break: equal priorities leave in arrival order
    std::string name;
};

struct ByPriority {
    bool operator()(const Request& a, const Request& b) const {
        return std::tie(a.priority, a.arrival) < std::tie(b.priority, b.arrival);
    }
};

int main() {
    MinHeap<Request, ByPriority> queue;
    long clock = 0;
    for (const auto& [priority, name] : std::vector<std::pair<int, std::string>>{
             {2, "batch-embed"}, {0, "chat-alice"}, {1, "summarize"}, {0, "chat-bob"}, {2, "batch-eval"}}) {
        queue.push({priority, clock++, name});
    }
    while (!queue.empty()) {
        const Request next = queue.pop();
        std::printf("run %-12s priority %d, arrived %ld\n", next.name.c_str(), next.priority, next.arrival);
    }

    const std::vector<int> scores{12, 87, 3, 55, 91, 40, 67, 78, 23, 99, 5};
    std::printf("top 3 scores:");
    for (int s : top_k(scores, 3)) std::printf(" %d", s);
    std::printf("\nmerged:");
    for (int x : merge_sorted({{1, 7, 9}, {2, 3}, {}, {4, 8}})) std::printf(" %d", x);
    std::printf("\n");
}
