// Address translation of an x86-64 process: a four-level page table, a TLB, and an MMU that maps on first touch.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

enum class PageSize : std::uint64_t { k4K = std::uint64_t{1} << 12, k2M = std::uint64_t{1} << 21 };

constexpr std::uint64_t bytes(PageSize size) { return static_cast<std::uint64_t>(size); }

inline constexpr std::size_t kLevels = 4;                            // level 0 is the root of the page table
inline constexpr std::size_t kTableEntries = 512;                    // 9 bits of index per level
inline constexpr std::uint64_t kUserEnd = std::uint64_t{1} << 47;    // first address above the user half

struct AddressParts {
    std::array<std::size_t, kLevels> index;  // index[0] selects the entry of the root table
    std::uint64_t offset;                    // position in the 4 KiB page
};

// One page: size bytes from vbase are found at pbase. Both are multiples of the page size.
struct Mapping {
    std::uint64_t vbase;
    std::uint64_t pbase;
    PageSize size;

    bool operator==(const Mapping&) const = default;
};

struct Walk {
    std::optional<Mapping> mapping;  // empty if no page covers the address
    int reads;                       // table entries read, including the one that ended the walk
};

struct Counters {
    long accesses = 0;
    long tlb_hits = 0;
    long tlb_misses = 0;
    long walk_reads = 0;
    long page_faults = 0;
};

// The four table indices and the offset of a 48-bit address. std::out_of_range from kUserEnd on.
inline AddressParts split(std::uint64_t vaddr) {
    if (vaddr >= kUserEnd) throw std::out_of_range("address is outside the user half");
    AddressParts parts{};
    parts.offset = vaddr % bytes(PageSize::k4K);
    std::uint64_t rest = vaddr / bytes(PageSize::k4K);
    for (std::size_t level = kLevels; level-- > 0;) {
        parts.index[level] = static_cast<std::size_t>(rest % kTableEntries);
        rest /= kTableEntries;
    }
    return parts;
}

class PageTable {
    struct Table;

    // An entry is empty, points to the next table, or holds the physical base of a page. Never two of these.
    struct Entry {
        std::unique_ptr<Table> next;
        std::optional<std::uint64_t> page;
    };

    struct Table {
        std::array<Entry, kTableEntries> entries;
    };

public:
    // Maps the page at vaddr to paddr, creating the missing tables on the way. A 4 KiB page is an entry of level 3,
    // a 2 MiB page an entry of level 2. A call that throws changes nothing:
    //   std::out_of_range      vaddr is outside the user half
    //   std::invalid_argument  vaddr or paddr is not a multiple of the page size
    //   std::logic_error       part of the page is already mapped, by a page of either size
    void map(std::uint64_t vaddr, std::uint64_t paddr, PageSize size) {
        const AddressParts parts = split(vaddr);
        if (vaddr % bytes(size) != 0 || paddr % bytes(size) != 0) {
            throw std::invalid_argument("addresses must be multiples of the page size");
        }
        const std::size_t last = leaf_level(size);
        Table* table = root_.get();
        for (std::size_t level = 0; level < last; ++level) {
            Entry& entry = table->entries[parts.index[level]];
            if (entry.page) throw std::logic_error("already mapped by a larger page");
            if (!entry.next) {  // everything below is new, so no conflict can follow
                entry.next = std::make_unique<Table>();
                ++tables_;
            }
            table = entry.next.get();
        }
        Entry& leaf = table->entries[parts.index[last]];
        if (leaf.page || leaf.next) throw std::logic_error("already mapped");
        leaf.page = paddr;
    }

    // Follows the tables for vaddr. A walk that finds an empty entry stops there: reads counts that entry too.
    // std::out_of_range if vaddr is outside the user half.
    Walk walk(std::uint64_t vaddr) const {
        const AddressParts parts = split(vaddr);
        const Table* table = root_.get();
        int reads = 0;
        while (table != nullptr) {
            const auto level = static_cast<std::size_t>(reads);
            const Entry& entry = table->entries[parts.index[level]];
            ++reads;
            if (entry.page) {
                const PageSize size = level == leaf_level(PageSize::k2M) ? PageSize::k2M : PageSize::k4K;
                return {Mapping{vaddr - vaddr % bytes(size), *entry.page, size}, reads};
            }
            table = entry.next.get();
        }
        return {std::nullopt, reads};
    }

    // Number of tables, the root included. Each takes 4 KiB on x86-64.
    std::size_t table_pages() const { return tables_; }

private:
    static constexpr std::size_t leaf_level(PageSize size) {
        return size == PageSize::k2M ? kLevels - 2 : kLevels - 1;
    }

    std::unique_ptr<Table> root_ = std::make_unique<Table>();
    std::size_t tables_ = 1;
};

// A set-associative cache of mappings. A page of either size lives in set (vbase / page size) % sets.
class Tlb {
public:
    // std::invalid_argument unless sets and ways are at least 1.
    Tlb(std::size_t sets, std::size_t ways) : ways_(ways), sets_(sets) {
        if (sets == 0 || ways == 0) throw std::invalid_argument("sets and ways must be at least 1");
    }

    // The cached mapping of the page that covers vaddr, now the most recently used of its set.
    std::optional<Mapping> lookup(std::uint64_t vaddr) {
        for (const PageSize size : {PageSize::k4K, PageSize::k2M}) {
            const std::uint64_t vbase = vaddr - vaddr % bytes(size);
            std::vector<Mapping>& set = set_of(vbase, size);
            for (std::size_t i = 0; i < set.size(); ++i) {
                if (set[i].vbase != vbase || set[i].size != size) continue;
                const Mapping found = set[i];
                set.erase(set.begin() + static_cast<std::ptrdiff_t>(i));
                set.push_back(found);
                return found;
            }
        }
        return std::nullopt;
    }

    // Caches a mapping as the most recently used of its set. A page that is already there is replaced, not stored
    // twice; otherwise a full set first drops its least recently used entry.
    void insert(const Mapping& mapping) {
        std::vector<Mapping>& set = set_of(mapping.vbase, mapping.size);
        const std::size_t erased = std::erase_if(
            set, [&](const Mapping& old) { return old.vbase == mapping.vbase && old.size == mapping.size; });
        if (erased == 0 && set.size() == ways_) set.erase(set.begin());
        set.push_back(mapping);
    }

private:
    std::vector<Mapping>& set_of(std::uint64_t vbase, PageSize size) {
        return sets_[static_cast<std::size_t>(vbase / bytes(size) % sets_.size())];
    }

    std::size_t ways_;
    std::vector<std::vector<Mapping>> sets_;  // each set from least to most recently used
};

// Translates addresses and hands out physical pages on first touch: page fault number k, from 0, gets frame k.
class Mmu {
public:
    Mmu(PageSize page_size, Tlb tlb) : page_size_(page_size), tlb_(std::move(tlb)) {}

    // The physical address of vaddr. Asks the TLB first. On a miss it walks the page table; if no page is there it
    // counts a page fault, maps the next free frame and walks again, as the restarted instruction does. The mapping
    // found goes into the TLB. An access counts as one hit or one miss, whatever the number of walks.
    // std::out_of_range if vaddr is outside the user half; nothing is counted then.
    std::uint64_t access(std::uint64_t vaddr) {
        if (vaddr >= kUserEnd) throw std::out_of_range("address is outside the user half");
        ++counters_.accesses;
        if (const std::optional<Mapping> cached = tlb_.lookup(vaddr)) {
            ++counters_.tlb_hits;
            return translate(*cached, vaddr);
        }
        ++counters_.tlb_misses;
        Walk walk = table_.walk(vaddr);
        counters_.walk_reads += walk.reads;
        if (!walk.mapping) {
            handle_fault(vaddr);
            walk = table_.walk(vaddr);
            counters_.walk_reads += walk.reads;
        }
        tlb_.insert(*walk.mapping);
        return translate(*walk.mapping, vaddr);
    }

    const Counters& counters() const { return counters_; }
    const PageTable& table() const { return table_; }

private:
    static std::uint64_t translate(const Mapping& mapping, std::uint64_t vaddr) {
        return mapping.pbase + (vaddr - mapping.vbase);
    }

    void handle_fault(std::uint64_t vaddr) {
        const std::uint64_t frame = static_cast<std::uint64_t>(counters_.page_faults) * bytes(page_size_);
        table_.map(vaddr - vaddr % bytes(page_size_), frame, page_size_);
        ++counters_.page_faults;
    }

    PageSize page_size_;
    Tlb tlb_;
    PageTable table_;
    Counters counters_;
};
