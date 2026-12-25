// Hidden tests for mmu.hpp: every expected number is a count, derived in the comment beside it. No time is measured.
#include <cstdint>
#include <map>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "mmu.hpp"

using check::expect;
using std::uint64_t;

namespace {

constexpr uint64_t k4K = 4096;
constexpr uint64_t k2M = uint64_t{2} << 20;
constexpr uint64_t k1G = uint64_t{1} << 30;
constexpr uint64_t kBase = uint64_t{0x7f12} << 32;  // a multiple of 1 GiB

template <class E, class F>
bool throws(F&& f) {
    try {
        f();
    } catch (const E&) {
        return true;
    }
    return false;
}

template <class A, class B>
void expect_equal(const A& got, const B& want, const std::string& what) {
    expect(got == static_cast<A>(want), what + ": expected " + std::to_string(want) + ", got " + std::to_string(got));
}

Mapping small(uint64_t page, uint64_t frame) { return {page * k4K, frame * k4K, PageSize::k4K}; }
Mapping huge(uint64_t page, uint64_t frame) { return {page * k2M, frame * k2M, PageSize::k2M}; }

// ---- split ----

void split_fields() {
    const uint64_t vaddr = (uint64_t{1} << 39) | (uint64_t{2} << 30) | (uint64_t{3} << 21) | (uint64_t{4} << 12) | 5;
    const AddressParts parts = split(vaddr);
    for (std::size_t level = 0; level < kLevels; ++level) {
        expect_equal(parts.index[level], level + 1, "index[" + std::to_string(level) + "] of 1|2|3|4|5");
    }
    expect_equal(parts.offset, 5, "offset of 1|2|3|4|5");
}

void split_limits() {
    const AddressParts zero = split(0);
    const AddressParts last = split(kUserEnd - 1);
    for (std::size_t level = 0; level < kLevels; ++level) {
        expect_equal(zero.index[level], 0, "index of address 0");
        expect_equal(last.index[level], level == 0 ? 255 : 511, "index of the last user address");  // bit 47 is 0
    }
    expect_equal(last.offset, 4095, "offset of the last user address");
    expect(throws<std::out_of_range>([] { split(kUserEnd); }), "split(kUserEnd) must throw std::out_of_range");
    expect(throws<std::out_of_range>([] { split(~uint64_t{0}); }), "split(2^64 - 1) must throw std::out_of_range");
}

// ---- PageTable ----

void walk_empty() {
    const PageTable table;
    const Walk walk = table.walk(kBase);
    expect(!walk.mapping, "an empty table maps nothing");
    expect_equal(walk.reads, 1, "reads in an empty table (the root entry)");
    expect_equal(table.table_pages(), 1, "tables of an empty page table");
}

void walk_small_page() {
    PageTable table;
    table.map(kBase + 7 * k4K, 3 * k4K, PageSize::k4K);
    const Walk walk = table.walk(kBase + 7 * k4K + 123);
    expect(walk.mapping.has_value(), "the mapped page must be found from an address inside it");
    expect(*walk.mapping == Mapping{kBase + 7 * k4K, 3 * k4K, PageSize::k4K},
           "walk must return the base addresses and the size of the page");
    expect_equal(walk.reads, 4, "reads for a 4 KiB page");
    expect_equal(table.table_pages(), 4, "tables for one 4 KiB page");
}

void walk_huge_page() {
    PageTable table;
    table.map(kBase + k2M, 5 * k2M, PageSize::k2M);
    const Walk walk = table.walk(kBase + 2 * k2M - 1);
    expect(walk.mapping.has_value(), "the last byte of a 2 MiB page belongs to it");
    expect(*walk.mapping == Mapping{kBase + k2M, 5 * k2M, PageSize::k2M},
           "walk must return the 2 MiB base of the page, not a 4 KiB base");
    expect_equal(walk.reads, 3, "reads for a 2 MiB page");
    expect_equal(table.table_pages(), 3, "tables for one 2 MiB page");
}

void walk_stops_at_the_missing_level() {
    PageTable table;
    table.map(kBase, 0, PageSize::k4K);
    const std::vector<std::pair<uint64_t, int>> cases{
        {kBase + k4K, 4}, {kBase + k2M, 3}, {kBase + k1G, 2}, {uint64_t{1} << 40, 1}};
    for (const auto& [vaddr, reads] : cases) {
        const Walk walk = table.walk(vaddr);
        expect(!walk.mapping, "a neighbour of the mapped page is not mapped");
        expect_equal(walk.reads, reads, "reads of a walk that fails at level " + std::to_string(reads - 1));
    }
}

void frame_zero_is_a_page() {
    PageTable table;
    table.map(0, 0, PageSize::k4K);
    const Walk walk = table.walk(1);
    expect(walk.mapping.has_value(), "physical address 0 is a valid frame, not a sign for 'empty'");
    expect_equal(walk.mapping->pbase, 0, "pbase");
}

void table_pages_dense_and_sparse() {
    PageTable dense;
    for (uint64_t i = 0; i < 1024; ++i) dense.map(kBase + i * k4K, i * k4K, PageSize::k4K);
    expect_equal(dense.table_pages(), 5, "tables for 1024 pages in a row (1 + 1 + 1 + 2)");
    PageTable sparse;
    for (uint64_t i = 0; i < 100; ++i) sparse.map(i << 39, i * k4K, PageSize::k4K);
    expect_equal(sparse.table_pages(), 301, "tables for 100 pages, each under its own root entry (1 + 3 * 100)");
}

void both_sizes_side_by_side() {
    PageTable table;
    table.map(kBase, 0, PageSize::k2M);
    table.map(kBase + k2M, k2M, PageSize::k4K);
    expect_equal(table.walk(kBase + 5).reads, 3, "reads for the 2 MiB page");
    expect_equal(table.walk(kBase + k2M + 5).reads, 4, "reads for the 4 KiB page beside it");
    expect_equal(table.table_pages(), 4, "tables: the 2 MiB page needs none of its own");
}

void map_rejects_bad_addresses() {
    PageTable table;
    expect(throws<std::invalid_argument>([&] { table.map(kBase + 1, 0, PageSize::k4K); }), "vaddr not on a page");
    expect(throws<std::invalid_argument>([&] { table.map(kBase, 8, PageSize::k4K); }), "paddr not on a page");
    expect(throws<std::invalid_argument>([&] { table.map(kBase + k4K, 0, PageSize::k2M); }),
           "a 2 MiB page needs a vaddr that is a multiple of 2 MiB");
    expect(throws<std::invalid_argument>([&] { table.map(kBase, k4K, PageSize::k2M); }),
           "a 2 MiB page needs a paddr that is a multiple of 2 MiB");
    expect(throws<std::out_of_range>([&] { table.map(kUserEnd, 0, PageSize::k4K); }), "vaddr outside the user half");
    expect(throws<std::out_of_range>([&] { (void)table.walk(kUserEnd); }), "walk outside the user half");
    expect_equal(table.table_pages(), 1, "tables after calls that failed");
}

void map_rejects_overlap() {
    PageTable table;
    table.map(kBase, 0, PageSize::k4K);
    table.map(kBase + k2M, k2M, PageSize::k2M);
    // out_of_range and invalid_argument derive from logic_error, but here they are the wrong answer
    const auto rejects = [&](uint64_t vaddr, PageSize size, uint64_t paddr = 8 * k2M) {
        try {
            table.map(vaddr, paddr, size);
        } catch (const std::out_of_range&) {
            return false;
        } catch (const std::invalid_argument&) {
            return false;
        } catch (const std::logic_error&) {
            return true;
        }
        return false;
    };
    expect(rejects(kBase, PageSize::k4K, 0), "mapping a page again to the same frame must throw std::logic_error too");
    expect(rejects(kBase, PageSize::k4K), "the same 4 KiB page twice must throw std::logic_error");
    expect(rejects(kBase + k2M, PageSize::k2M), "the same 2 MiB page twice must throw std::logic_error");
    expect(rejects(kBase + k2M + 9 * k4K, PageSize::k4K), "a 4 KiB page inside a 2 MiB page must throw");
    expect(rejects(kBase, PageSize::k2M), "a 2 MiB page over an existing 4 KiB page must throw");
    expect_equal(table.table_pages(), 4, "tables after calls that failed");
    expect(table.walk(kBase).mapping == Mapping{kBase, 0, PageSize::k4K}, "the old 4 KiB mapping must survive");
    expect(table.walk(kBase + k2M).mapping == Mapping{kBase + k2M, k2M, PageSize::k2M},
           "the old 2 MiB mapping must survive");
}

// ---- Tlb ----

void tlb_finds_what_was_inserted() {
    Tlb tlb(4, 2);
    expect(!tlb.lookup(5 * k4K), "an empty TLB has no entry");
    tlb.insert(small(5, 9));
    expect(tlb.lookup(5 * k4K + 77) == small(5, 9), "lookup must find the page from an address inside it");
    expect(!tlb.lookup(6 * k4K), "the next page was never inserted");
    expect(!tlb.lookup(9 * k4K), "page 9 shares set 1 with page 5, but is another page");
}

void tlb_evicts_the_least_recently_used() {
    Tlb tlb(1, 3);
    for (uint64_t page : {1, 2, 3}) tlb.insert(small(page, page));
    expect(tlb.lookup(1 * k4K).has_value(), "page 1 is cached");  // order is now 2, 3, 1
    tlb.insert(small(4, 4));
    expect(!tlb.lookup(2 * k4K), "page 2 was the least recently used: a hit must refresh page 1");
    for (uint64_t page : {1, 3, 4}) expect(tlb.lookup(page * k4K).has_value(), "pages 1, 3 and 4 must stay");
}

void tlb_miss_changes_nothing() {
    Tlb tlb(1, 2);
    tlb.insert(small(1, 1));
    tlb.insert(small(2, 2));
    expect(!tlb.lookup(7 * k4K), "page 7 is not cached");
    tlb.insert(small(3, 3));
    expect(!tlb.lookup(1 * k4K), "page 1 was the oldest");
    expect(tlb.lookup(2 * k4K).has_value(), "page 2 must stay");
}

void tlb_reinsert_replaces() {
    Tlb tlb(1, 2);
    tlb.insert(small(1, 1));
    tlb.insert(small(2, 2));
    tlb.insert(small(1, 50));  // replaces page 1 and makes it the newest; page 2 stays
    expect(tlb.lookup(2 * k4K) == small(2, 2), "inserting a cached page again must not evict another page");
    expect(tlb.lookup(1 * k4K) == small(1, 50), "the newer mapping of page 1 must win");
    tlb.insert(small(3, 3));  // 2 is now the oldest
    expect(!tlb.lookup(2 * k4K), "page 2 was the least recently used");
    expect(tlb.lookup(1 * k4K) == small(1, 50), "page 1 must be stored once, with its newer mapping");
}

void tlb_reinsert_evicts_nothing() {
    Tlb tlb(1, 3);
    for (uint64_t page : {1, 2, 3}) tlb.insert(small(page, page));
    tlb.insert(small(2, 50));  // neither the oldest nor the newest
    expect(tlb.lookup(1 * k4K) == small(1, 1), "inserting page 2 again must not evict page 1, the oldest");
    expect(tlb.lookup(3 * k4K) == small(3, 3), "inserting page 2 again must not evict page 3");
    expect(tlb.lookup(2 * k4K) == small(2, 50), "the newer mapping of page 2 must win");
}

void tlb_reinsert_refreshes() {
    Tlb tlb(1, 2);
    for (uint64_t page : {1, 2, 1, 3}) tlb.insert(small(page, page));
    expect(tlb.lookup(1 * k4K).has_value(), "inserting page 1 again makes it the most recently used");
    expect(!tlb.lookup(2 * k4K), "page 2 was the least recently used when page 3 came");
}

void tlb_same_base_two_sizes() {
    Tlb tlb(1, 2);
    tlb.insert(huge(0, 6));
    tlb.insert(small(0, 5));
    // both pages cover address 0, so only an address of the 2 MiB page alone has one right answer
    expect(tlb.lookup(k4K) == huge(0, 6), "a 4 KiB page at the same base is another page: it must not replace this one");
    expect(tlb.lookup(k4K) == huge(0, 6), "address 4096 belongs to the 2 MiB page only");  // now the newest entry
}

void tlb_sets_are_separate() {
    Tlb tlb(4, 1);
    for (uint64_t page : {0, 1, 2, 3}) tlb.insert(small(page, page));
    for (uint64_t page : {0, 1, 2, 3}) {
        expect(tlb.lookup(page * k4K).has_value(), "pages 0 to 3 go to four different sets");
    }
    tlb.insert(small(4, 4));  // set 0
    expect(!tlb.lookup(0), "page 4 goes to set 0 and evicts page 0");
    expect(tlb.lookup(1 * k4K).has_value(), "set 1 is not touched");
}

void tlb_huge_pages() {
    Tlb tlb(4, 1);
    tlb.insert(huge(1, 7));
    expect(tlb.lookup(k2M + 300 * k4K + 5) == huge(1, 7), "one entry covers all 2 MiB");
    expect(!tlb.lookup(2 * k2M), "the next 2 MiB page was never inserted");
    tlb.insert(huge(2, 8));  // set 2
    expect(tlb.lookup(k2M).has_value(), "the set of a 2 MiB page comes from its 2 MiB page number, not from bit 12");
    tlb.insert(huge(5, 9));  // set 1 again
    expect(!tlb.lookup(k2M), "2 MiB pages 1 and 5 share set 1");
}

void tlb_mixed_sizes_share_a_set() {
    Tlb tlb(1, 2);
    tlb.insert(huge(3, 1));
    tlb.insert(small(1, 1));
    expect(tlb.lookup(3 * k2M).has_value(), "the 2 MiB page is cached");
    tlb.insert(small(2, 2));
    expect(!tlb.lookup(1 * k4K), "4 KiB page 1 was the least recently used");
    expect(tlb.lookup(3 * k2M).has_value(), "the 2 MiB page was used later and must stay");
}

void tlb_rejects_empty_shapes() {
    expect(throws<std::invalid_argument>([] { Tlb(0, 4); }), "0 sets");
    expect(throws<std::invalid_argument>([] { Tlb(4, 0); }), "0 ways");
}

// An independent LRU: a time stamp per page, the smallest one leaves.
void tlb_matches_a_reference() {
    std::mt19937 rng(11);
    constexpr std::size_t sets = 8, ways = 3;
    Tlb tlb(sets, ways);
    std::vector<std::map<std::pair<bool, uint64_t>, long>> reference(sets);
    for (long now = 0; now < 20'000; ++now) {
        const bool is_huge = rng() % 2 == 0;
        const uint64_t number = rng() % 20 + (is_huge ? 1 : 0);  // 4 KiB pages stay below the first 2 MiB page
        const Mapping mapping = is_huge ? huge(number, number) : small(number, number);
        const std::pair page{is_huge, number};
        auto& set = reference[number % sets];
        const bool cached = set.contains(page);
        expect(tlb.lookup(mapping.vbase) == (cached ? std::optional(mapping) : std::nullopt),
               "access " + std::to_string(now) + " to " + (is_huge ? "2 MiB" : "4 KiB") + " page " +
                   std::to_string(number) + ": hit or miss is wrong");
        if (!cached) {
            if (set.size() == ways) {
                auto oldest = set.begin();
                for (auto it = set.begin(); it != set.end(); ++it) {
                    if (it->second < oldest->second) oldest = it;
                }
                set.erase(oldest);
            }
            tlb.insert(mapping);
        }
        set[page] = now;
    }
}

// ---- Mmu ----

void expect_counters(const Mmu& mmu, long accesses, long misses, long reads, long faults) {
    const Counters& c = mmu.counters();
    expect_equal(c.accesses, accesses, "accesses");
    expect_equal(c.tlb_misses, misses, "tlb_misses");
    expect_equal(c.tlb_hits, accesses - misses, "tlb_hits");
    expect_equal(c.walk_reads, reads, "walk_reads");
    expect_equal(c.page_faults, faults, "page_faults");
}

void access_first_touch() {
    Mmu mmu(PageSize::k4K, Tlb(1, 4));
    expect_equal(mmu.access(kBase + 100), 100, "the first page gets frame 0");
    expect_counters(mmu, 1, 1, 1 + 4, 1);  // the failed walk reads the root only, the second walk 4 entries
    expect_equal(mmu.access(kBase + 200), 200, "same page, now from the TLB");
    expect_counters(mmu, 2, 1, 5, 1);
    expect_equal(mmu.access(kBase + k4K + 1), k4K + 1, "the second page gets frame 1");
    expect_counters(mmu, 3, 2, 5 + 4 + 4, 2);  // the failed walk now reaches the last level
}

void access_after_eviction() {
    Mmu mmu(PageSize::k4K, Tlb(1, 1));
    mmu.access(kBase);
    mmu.access(kBase + k4K);
    expect_equal(mmu.access(kBase + 8), 8, "page 0 left the TLB but keeps its frame");
    expect_counters(mmu, 3, 3, 5 + 8 + 4, 2);  // a TLB miss is not a page fault: one walk, no new frame
}

void access_huge_pages() {
    Mmu mmu(PageSize::k2M, Tlb(1, 4));
    for (uint64_t at = 0; at < 2 * k2M; at += k4K) {
        expect_equal(mmu.access(kBase + at), at, "physical address at offset " + std::to_string(at));
    }
    expect_counters(mmu, 1024, 2, (1 + 3) + (3 + 3), 2);
    expect_equal(mmu.table().table_pages(), 3, "tables for two 2 MiB pages");
}

void access_beyond_4_gib() {
    Mmu mmu(PageSize::k2M, Tlb(1, 1));
    for (uint64_t page = 0; page <= 2048; ++page) {
        const uint64_t paddr = mmu.access(kBase + page * k2M);
        expect_equal(paddr, page * k2M, "physical address of 2 MiB page " + std::to_string(page));
    }
}

void access_frames_follow_first_touch() {
    Mmu mmu(PageSize::k4K, Tlb(2, 2));
    const std::vector<uint64_t> order{9, 2, 700, 5, 100'000};
    for (std::size_t i = 0; i < order.size(); ++i) {
        expect_equal(mmu.access(kBase + order[i] * k4K), i * k4K, "frame of touched page " + std::to_string(i));
    }
    for (std::size_t i = order.size(); i-- > 0;) {
        expect_equal(mmu.access(kBase + order[i] * k4K + 3), i * k4K + 3, "a page keeps its frame");
    }
    expect_equal(mmu.counters().page_faults, 5, "page_faults");
}

void access_out_of_range() {
    Mmu mmu(PageSize::k4K, Tlb(1, 1));
    expect(throws<std::out_of_range>([&] { mmu.access(kUserEnd); }), "access(kUserEnd) must throw std::out_of_range");
    expect_counters(mmu, 0, 0, 0, 0);
}

void cycle_that_fits_and_one_that_does_not() {
    constexpr long entries = 64, passes = 5;
    for (const long pages : {entries, entries + 1}) {
        Mmu mmu(PageSize::k4K, Tlb(1, entries));
        for (long pass = 0; pass < passes; ++pass) {
            for (long page = 0; page < pages; ++page) mmu.access(kBase + static_cast<uint64_t>(page) * k4K);
        }
        const long misses = pages == entries ? pages : passes * pages;  // LRU drops each page just before its reuse
        expect_equal(mmu.counters().tlb_misses, misses, "misses of a cycle over " + std::to_string(pages) + " pages");
        expect_equal(mmu.counters().page_faults, pages, "page_faults");
    }
}

void sequential_scan() {
    Mmu mmu(PageSize::k4K, Tlb(16, 4));
    for (uint64_t at = 0; at < 2 * k2M; at += 64) mmu.access(kBase + at);
    // 1024 pages; failed walks read 1 (first page), 3 (page 512, a new last table) and 4 (the other 1022)
    expect_counters(mmu, 65'536, 1024, 1 + 3 + 1022 * 4 + 1024 * 4, 1024);
    expect_equal(mmu.table().table_pages(), 5, "tables for 4 MiB");
}

}  // namespace

int main() {
    check::run("split: indices and offset", split_fields);
    check::run("split: first and last user address, out of range", split_limits);
    check::run("walk: empty table", walk_empty);
    check::run("walk: 4 KiB page in 4 reads", walk_small_page);
    check::run("walk: 2 MiB page in 3 reads", walk_huge_page);
    check::run("walk: stops at the missing level", walk_stops_at_the_missing_level);
    check::run("walk: frame 0 is a page", frame_zero_is_a_page);
    check::run("map: number of tables, dense and sparse", table_pages_dense_and_sparse);
    check::run("map: both page sizes side by side", both_sizes_side_by_side);
    check::run("map: misaligned and out of range", map_rejects_bad_addresses);
    check::run("map: overlap is rejected and changes nothing", map_rejects_overlap);
    check::run("tlb: finds a page from any address in it", tlb_finds_what_was_inserted);
    check::run("tlb: evicts the least recently used", tlb_evicts_the_least_recently_used);
    check::run("tlb: a miss changes nothing", tlb_miss_changes_nothing);
    check::run("tlb: inserting a cached page replaces it", tlb_reinsert_replaces);
    check::run("tlb: inserting a cached page again evicts nothing", tlb_reinsert_evicts_nothing);
    check::run("tlb: inserting a cached page again refreshes it", tlb_reinsert_refreshes);
    check::run("tlb: same base, two sizes", tlb_same_base_two_sizes);
    check::run("tlb: sets are separate", tlb_sets_are_separate);
    check::run("tlb: 2 MiB pages", tlb_huge_pages);
    check::run("tlb: both sizes share a set", tlb_mixed_sizes_share_a_set);
    check::run("tlb: rejects 0 sets or 0 ways", tlb_rejects_empty_shapes);
    check::run("tlb: 20 000 random accesses against a reference", tlb_matches_a_reference);
    check::run("access: first touch", access_first_touch);
    check::run("access: a TLB miss is not a page fault", access_after_eviction);
    check::run("access: 2 MiB pages", access_huge_pages);
    check::run("access: physical addresses beyond 4 GiB", access_beyond_4_gib);
    check::run("access: frames follow the order of first touch", access_frames_follow_first_touch);
    check::run("access: out of range counts nothing", access_out_of_range);
    check::run("access: a cycle of E and of E + 1 pages", cycle_that_fits_and_one_that_does_not);
    check::run("access: sequential scan", sequential_scan);
}
