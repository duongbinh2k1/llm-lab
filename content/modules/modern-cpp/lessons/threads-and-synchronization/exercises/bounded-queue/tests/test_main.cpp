// Hidden tests for BoundedQueue, built with ThreadSanitizer. Each case runs in its own process, which is killed
// after a few seconds, so a deadlock or a lost wake-up fails only its case.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <ctime>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "bounded_queue.hpp"
#include "check.hpp"

using check::expect;
using namespace std::chrono_literals;

// Checks are recorded while threads run and asserted after they are joined: an exception thrown past a joinable
// std::thread would call std::terminate. A thread that never wakes up makes its case time out instead.
namespace {

// True if pred() holds within the timeout; checked every millisecond.
template <class Pred>
bool eventually(Pred pred, std::chrono::milliseconds timeout = 2000ms) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!pred()) {
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(1ms);
    }
    return true;
}

void single_thread_fifo() {
    bool threw = false;
    try {
        BoundedQueue<int> q(0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    expect(threw, "capacity 0 throws std::invalid_argument");
    BoundedQueue<std::unique_ptr<int>> q(3);
    expect(q.push(std::make_unique<int>(1)) && q.push(std::make_unique<int>(2)), "push into free space returns true");
    expect(q.size() == 2, "size() is 2 after two pushes");
    const auto a = q.pop();
    const auto b = q.pop();
    expect(a && *a && **a == 1 && b && *b && **b == 2, "pop returns items in FIFO order (move-only items work)");
}

void many_producers_and_consumers() {
    constexpr int kProducers = 4, kConsumers = 6, kPerProducer = 5000;
    BoundedQueue<int> q(4);
    std::vector<std::atomic<int>> seen(kProducers * kPerProducer);
    std::atomic<int> received{0};
    std::atomic<bool> closing{false};
    std::atomic<int> early_exits{0};
    std::vector<std::thread> consumers;
    for (int c = 0; c < kConsumers; ++c) {
        consumers.emplace_back([&] {
            while (auto item = q.pop()) {
                seen[static_cast<std::size_t>(*item)].fetch_add(1);
                received.fetch_add(1);
            }
            if (!closing.load()) early_exits.fetch_add(1);  // nullopt before close(): a wake-up was not re-checked
        });
    }
    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p] {
            for (int i = 0; i < kPerProducer; ++i) q.push(p * kPerProducer + i);
        });
    }
    for (auto& t : producers) t.join();
    closing = true;
    q.close();
    for (auto& t : consumers) t.join();
    expect(early_exits.load() == 0, std::to_string(early_exits.load()) +
                                        " consumers got std::nullopt from pop() before close(): after waking up, check "
                                        "the condition again (another thread may have taken the item)");
    expect(received.load() == kProducers * kPerProducer,
           "20000 items pushed, " + std::to_string(received.load()) + " received");
    expect(std::all_of(seen.begin(), seen.end(), [](const std::atomic<int>& n) { return n.load() == 1; }),
           "every item is received exactly once");
}

void push_waits_while_full() {
    BoundedQueue<int> q(2);
    q.push(1);
    q.push(2);
    std::atomic<bool> done{false};
    std::thread producer([&] {
        q.push(3);
        done = true;
    });
    std::this_thread::sleep_for(150ms);
    const bool waited = !done.load();
    const bool oldest = q.pop() == 1;
    const bool woke = eventually([&] { return done.load(); });
    producer.join();
    expect(waited, "a push into a full queue waits instead of returning");
    expect(oldest, "pop returns the oldest item");
    expect(woke, "a pop frees a slot and wakes the waiting push");
    expect(q.pop() == 2 && q.pop() == 3, "the waiting item was added after the others");
}

void pop_waits_while_empty() {
    BoundedQueue<std::string> q(4);
    std::atomic<bool> done{false};
    std::string got;
    std::thread consumer([&] {
        got = q.pop().value_or("<none>");
        done = true;
    });
    std::this_thread::sleep_for(150ms);
    const bool waited = !done.load();
    q.push("token");
    const bool woke = eventually([&] { return done.load(); });
    consumer.join();
    expect(waited, "a pop from an empty queue waits");
    expect(woke, "a push wakes the waiting pop");
    expect(got == "token", "the waiting pop receives the pushed item");
}

void waiting_does_not_burn_cpu() {
    BoundedQueue<int> q(1);
    std::thread consumer([&] { q.pop(); });
    std::this_thread::sleep_for(50ms);
    const std::clock_t start = std::clock();
    std::this_thread::sleep_for(500ms);
    const double cpu_ms = 1000.0 * static_cast<double>(std::clock() - start) / CLOCKS_PER_SEC;
    q.push(1);
    consumer.join();
    expect(cpu_ms < 150.0, "a thread blocked in pop() used " + std::to_string(static_cast<int>(cpu_ms)) +
                               " ms of CPU in 500 ms: wait on a condition variable instead of spinning");
}

void close_wakes_everyone() {
    BoundedQueue<int> empty(2);
    std::atomic<int> consumers_done{0};
    std::vector<std::thread> consumers;
    for (int i = 0; i < 3; ++i) {
        consumers.emplace_back([&] {
            if (!empty.pop()) consumers_done.fetch_add(1);
        });
    }
    BoundedQueue<int> full(1);
    full.push(7);
    std::atomic<int> producers_failed{0};
    std::vector<std::thread> producers;
    for (int i = 0; i < 3; ++i) {
        producers.emplace_back([&] {
            if (!full.push(8)) producers_failed.fetch_add(1);
        });
    }
    std::this_thread::sleep_for(100ms);
    empty.close();
    full.close();
    for (auto& t : consumers) t.join();
    for (auto& t : producers) t.join();
    expect(consumers_done.load() == 3, "close() wakes every waiting pop, which returns std::nullopt");
    expect(producers_failed.load() == 3, "close() wakes every waiting push, which returns false");
    expect(!full.push(9), "push after close returns false");
    expect(full.pop() == 7 && !full.pop(), "pop drains what was queued before close, then returns std::nullopt");
}

void pop_batch() {
    BoundedQueue<int> q(16);
    for (int i = 0; i < 10; ++i) q.push(i);
    const auto first = q.pop_batch(4);
    expect(first == std::vector<int>({0, 1, 2, 3}), "pop_batch(4) takes the 4 oldest items");
    const auto rest = q.pop_batch(100);
    expect(rest.size() == 6 && rest.front() == 4 && rest.back() == 9, "pop_batch(100) takes the 6 left, no more");
    std::atomic<bool> done{false};
    std::vector<int> late;
    std::thread batcher([&] {
        late = q.pop_batch(8);
        done = true;
    });
    std::this_thread::sleep_for(100ms);
    const bool waited = !done.load();
    q.push(42);
    const bool woke = eventually([&] { return done.load(); });
    batcher.join();
    expect(waited, "pop_batch on an empty queue waits for the first item");
    expect(woke, "one item is enough to wake pop_batch");
    expect(late == std::vector<int>({42}), "pop_batch does not wait for a full batch");
    q.close();
    expect(q.pop_batch(8).empty(), "pop_batch returns an empty batch once closed and drained");
}

void batches_free_waiting_producers() {
    BoundedQueue<int> q(4);
    std::atomic<int> pushed{0};
    std::vector<std::thread> producers;
    for (int p = 0; p < 4; ++p) {
        producers.emplace_back([&] {
            for (int i = 0; i < 2000; ++i) {
                q.push(i);
                pushed.fetch_add(1);
            }
        });
    }
    long total = 0;
    while (total < 8000) total += static_cast<long>(q.pop_batch(3).size());
    for (auto& t : producers) t.join();
    expect(total == 8000 && pushed.load() == 8000, "a batching consumer drains 4 producers without a deadlock");

    // One batch frees three slots: all three blocked producers must wake, not just one.
    BoundedQueue<int> full(3);
    for (int i = 0; i < 3; ++i) full.push(i);
    std::atomic<int> finished{0};
    std::vector<std::thread> blocked;
    for (int p = 0; p < 3; ++p) {
        blocked.emplace_back([&] {
            full.push(9);
            finished.fetch_add(1);
        });
    }
    std::this_thread::sleep_for(150ms);
    const bool all_blocked = finished.load() == 0;
    const std::size_t taken = full.pop_batch(3).size();
    const bool all_woke = eventually([&] { return finished.load() == 3; });
    if (!all_woke) full.close();  // lets the producers that were never woken return, so join() does not hang
    for (auto& t : blocked) t.join();
    expect(all_blocked, "3 producers wait while the queue is full");
    expect(taken == 3 && all_woke, "pop_batch freed 3 slots, so it must wake all 3 waiting producers (notify_all)");
}

void pop_batch_drains_after_close() {
    BoundedQueue<int> q(8);
    for (int i = 0; i < 5; ++i) q.push(i);
    q.close();
    expect(q.pop_batch(3) == std::vector<int>({0, 1, 2}), "a closed queue still hands out what it holds: 0 1 2");
    expect(q.pop_batch(3) == std::vector<int>({3, 4}), "then 3 4");
    expect(q.pop_batch(3).empty(), "and only then an empty batch");
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("single thread FIFO", single_thread_fifo);
    check::run("many producers and consumers", many_producers_and_consumers);
    check::run("push waits while full", push_waits_while_full);
    check::run("pop waits while empty", pop_waits_while_empty);
    check::run("waiting does not burn CPU", waiting_does_not_burn_cpu);
    check::run("close wakes everyone", close_wakes_everyone);
    check::run("pop batch", pop_batch);
    check::run("batches free waiting producers", batches_free_waiting_producers);
    check::run("pop batch drains after close", pop_batch_drains_after_close);
}
