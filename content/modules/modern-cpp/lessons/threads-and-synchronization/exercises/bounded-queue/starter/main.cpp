// Run: three client threads submit requests; one batcher thread groups them into batches of up to 8.
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

#include "bounded_queue.hpp"

struct Request {
    int client;
    int id;
};

int main() {
    BoundedQueue<Request> queue(32);
    std::vector<std::thread> clients;
    for (int c = 0; c < 3; ++c) {
        clients.emplace_back([&queue, c] {
            for (int i = 0; i < 20; ++i) {
                queue.push(Request{c, i});
                std::this_thread::sleep_for(std::chrono::microseconds(300 * (c + 1)));
            }
        });
    }
    std::thread batcher([&queue] {
        int batches = 0, requests = 0;
        while (true) {
            const std::vector<Request> batch = queue.pop_batch(8);
            if (batch.empty()) break;
            ++batches;
            requests += static_cast<int>(batch.size());
            std::string ids;
            for (const Request& r : batch) ids += " " + std::to_string(r.client) + ":" + std::to_string(r.id);
            std::printf("batch %2d (%zu):%s\n", batches, batch.size(), ids.c_str());
            std::this_thread::sleep_for(std::chrono::milliseconds(2));  // the model step
        }
        std::printf("%d requests in %d batches\n", requests, batches);
    });
    for (auto& t : clients) t.join();
    queue.close();
    batcher.join();
}
