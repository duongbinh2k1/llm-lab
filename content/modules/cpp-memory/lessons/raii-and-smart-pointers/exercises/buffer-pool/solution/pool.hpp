// A pool of fixed-size device buffers, like the caching allocator a framework keeps in front of cudaMalloc.
#pragma once

#include <cstddef>
#include <memory>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

// A stand-in for a slow device allocator. It counts calls so tests can see what the pool does.
struct DeviceMemory {
    static inline long allocations = 0;
    static inline long releases = 0;
    static inline std::size_t live_bytes = 0;

    static std::byte* allocate(std::size_t bytes) {
        auto* p = static_cast<std::byte*>(::operator new(bytes));
        ++allocations;
        live_bytes += bytes;
        return p;
    }
    static void release(std::byte* p, std::size_t bytes) noexcept {
        ::operator delete(p);
        ++releases;
        live_bytes -= bytes;
    }
};

class BufferPool {
    // Shared by the pool and by every buffer it handed out, through weak_ptrs.
    struct State {
        std::size_t block_bytes;
        std::size_t max_blocks;
        std::size_t in_use = 0;
        std::vector<std::byte*> free;  // blocks the pool owns and may hand out again

        State(std::size_t bytes, std::size_t max) : block_bytes(bytes), max_blocks(max) {}
        State(const State&) = delete;
        State& operator=(const State&) = delete;
        ~State() {
            for (std::byte* block : free) DeviceMemory::release(block, block_bytes);
        }
    };

public:
    // The deleter of a Buffer: gives the block back to the pool, or frees it if the pool is gone.
    class Return {
    public:
        Return() = default;
        Return(std::weak_ptr<State> state, std::size_t bytes) : state_(std::move(state)), bytes_(bytes) {}

        void operator()(std::byte* block) const noexcept {
            if (const std::shared_ptr<State> state = state_.lock()) {
                --state->in_use;
                try {
                    state->free.push_back(block);
                    return;
                } catch (...) {
                    // no room to remember the block: free it instead of leaking it
                }
            }
            DeviceMemory::release(block, bytes_);
        }

    private:
        std::weak_ptr<State> state_;
        std::size_t bytes_ = 0;
    };

    using Buffer = std::unique_ptr<std::byte[], Return>;

    BufferPool(std::size_t block_bytes, std::size_t max_blocks)
        : state_(std::make_shared<State>(block_bytes, max_blocks)) {}

    BufferPool(const BufferPool&) = delete;
    BufferPool& operator=(const BufferPool&) = delete;

    // A free block if there is one, otherwise a new one. std::runtime_error if max_blocks are already in use.
    Buffer acquire() {
        State& state = *state_;
        if (state.in_use == state.max_blocks) throw std::runtime_error("buffer pool exhausted");
        std::byte* block = nullptr;
        if (!state.free.empty()) {
            block = state.free.back();
            state.free.pop_back();
        } else {
            block = DeviceMemory::allocate(state.block_bytes);
        }
        ++state.in_use;
        return Buffer(block, Return(state_, state.block_bytes));
    }

    std::size_t block_bytes() const { return state_->block_bytes; }
    std::size_t in_use() const { return state_->in_use; }
    std::size_t free_blocks() const { return state_->free.size(); }

private:
    std::shared_ptr<State> state_;
};
