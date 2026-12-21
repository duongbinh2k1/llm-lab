// Hidden tests for Tensor's special members. FloatBuffer counts every buffer; each case runs in its own process
// (with AddressSanitizer and UBSan), so the counters start at zero and a double free fails only that case.
#include <new>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.hpp"
#include "tensor.hpp"

using check::expect;

namespace {

std::string counts() {
    return "allocations " + std::to_string(FloatBuffer::allocations) + ", live " + std::to_string(FloatBuffer::live);
}

bool filled_with(const Tensor& t, std::size_t rows, std::size_t cols, float value) {
    if (t.rows() != rows || t.cols() != cols || (t.size() != 0 && t.data() == nullptr)) return false;
    for (std::size_t i = 0; i < t.size(); ++i) {
        if (t.data()[i] != value) return false;
    }
    return true;
}

bool moved_from(const Tensor& t) { return t.rows() == 0 && t.cols() == 0 && t.data() == nullptr; }

void copy_is_deep() {
    Tensor a(2, 3, 1.5f);
    const Tensor b(a);
    expect(filled_with(b, 2, 3, 1.5f), "the copy has the same shape and values");
    expect(b.data() != a.data(), "the copy has its own buffer");
    a(0, 0) = 9.0f;
    expect(b(0, 0) == 1.5f, "writing to the original does not change the copy");
    expect(FloatBuffer::allocations == 2, "one allocation for the copy: " + counts());
    const Tensor empty;
    const Tensor empty_copy(empty);
    expect(moved_from(empty_copy) && FloatBuffer::allocations == 2, "copying an empty tensor allocates nothing");
}

void move_steals() {
    Tensor a(4, 4, 2.0f);
    const float* buffer = a.data();
    const Tensor b(std::move(a));
    expect(b.data() == buffer && filled_with(b, 4, 4, 2.0f), "the moved-to tensor takes the buffer");
    expect(moved_from(a), "the moved-from tensor is 0 x 0 with no buffer");
    expect(FloatBuffer::allocations == 1, "moving allocates nothing: " + counts());
}

void copy_assignment() {
    Tensor a(2, 2, 3.0f);
    Tensor b(5, 1, 7.0f);
    b = a;
    expect(filled_with(b, 2, 2, 3.0f) && b.data() != a.data(), "b = a copies shape and values into a new buffer");
    expect(FloatBuffer::live == 2, "b's old buffer was released: " + counts());
    Tensor empty;
    b = empty;
    expect(moved_from(b) && FloatBuffer::live == 1, "assigning an empty tensor releases the buffer: " + counts());
}

void self_assignment() {
    Tensor a(3, 3, 4.0f);
    Tensor& alias = a;
    a = alias;
    expect(filled_with(a, 3, 3, 4.0f), "a = a keeps the values");
    a = std::move(alias);
    expect(filled_with(a, 3, 3, 4.0f), "a = std::move(a) keeps the values");
    expect(FloatBuffer::live == 1, "self-assignment leaks nothing: " + counts());
}

void move_assignment() {
    Tensor a(2, 8, 5.0f);
    Tensor b(1, 1, 6.0f);
    const float* buffer = a.data();
    b = std::move(a);
    expect(b.data() == buffer && filled_with(b, 2, 8, 5.0f), "b = std::move(a) takes a's buffer");
    expect(moved_from(a), "a is left 0 x 0 with no buffer");
    expect(FloatBuffer::allocations == 2 && FloatBuffer::live == 1, "b's old buffer was released: " + counts());
    a = Tensor(3, 1, 1.0f);
    expect(filled_with(a, 3, 1, 1.0f), "a moved-from tensor can be assigned again");
}

void strong_guarantee() {
    Tensor target(2, 2, 8.0f);
    const Tensor source(64, 64, 1.0f);
    const float* buffer = target.data();
    FloatBuffer::fail_at = FloatBuffer::allocations;  // the next allocation throws
    bool threw = false;
    try {
        target = source;
    } catch (const std::bad_alloc&) {
        threw = true;
    }
    FloatBuffer::fail_at = -1;
    expect(threw, "the copy assignment lets std::bad_alloc through");
    expect(target.data() == buffer && filled_with(target, 2, 2, 8.0f),
           "after the failed copy the target still has its old shape, buffer and values");
    expect(FloatBuffer::live == 2, "nothing leaked: " + counts());
}

void vector_growth_moves() {
    expect(std::is_nothrow_move_constructible_v<Tensor>, "the move constructor is noexcept");
    expect(std::is_nothrow_move_assignable_v<Tensor>, "the move assignment is noexcept");
    std::vector<Tensor> batch;
    for (int i = 0; i < 100; ++i) batch.emplace_back(16, 16, static_cast<float>(i));
    expect(FloatBuffer::allocations == 100,
           "100 tensors need 100 allocations: vector growth must move them, not copy them: " + counts());
    expect(filled_with(batch[37], 16, 16, 37.0f), "the elements kept their values through the moves");
}

void no_leaks() {
    {
        std::vector<Tensor> pool;
        for (int i = 0; i < 20; ++i) pool.push_back(Tensor(i % 4, 3, 1.0f));
        std::vector<Tensor> copy = pool;
        Tensor moved = std::move(pool[5]);
        pool.erase(pool.begin(), pool.begin() + 7);
        copy = std::move(pool);
    }
    expect(FloatBuffer::live == 0, "every buffer is released at the end: " + counts());
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    check::run("copy is deep", copy_is_deep);
    check::run("move steals the buffer", move_steals);
    check::run("copy assignment", copy_assignment);
    check::run("self assignment", self_assignment);
    check::run("move assignment", move_assignment);
    check::run("strong exception guarantee", strong_guarantee);
    check::run("vector growth moves", vector_growth_moves);
    check::run("no leaks", no_leaks);
}
