// Turning text into a padded batch of token ids: the small pieces of a tokenizer front end.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

// Splits on spaces; the views point into text, so text must outlive them.
inline std::vector<std::string_view> split_words(std::string_view text) {
    std::vector<std::string_view> words;
    std::size_t start = 0;
    while (start < text.size()) {
        const std::size_t end = std::min(text.find(' ', start), text.size());
        if (end > start) words.push_back(text.substr(start, end - start));
        start = end + 1;
    }
    return words;
}

// A new string: the lowercase copy must own its characters.
inline std::string lowercase(std::string_view word) {
    std::string out(word);
    for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return out;
}

class Vocab {
public:
    int id(const std::string& piece) {
        const auto [it, inserted] = ids_.try_emplace(piece, static_cast<int>(ids_.size()));
        return it->second;
    }
    std::size_t size() const { return ids_.size(); }

private:
    std::unordered_map<std::string, int> ids_;
};

inline std::vector<int> encode(std::string_view text, Vocab& vocab) {
    std::vector<int> ids;
    for (std::string_view word : split_words(text)) ids.push_back(vocab.id(lowercase(word)));
    return ids;
}

class Batch {
public:
    void add(std::vector<int> ids) {
        rows_.push_back(std::move(ids));
        // An index stays valid when rows_ grows; a pointer into rows_ would not.
        if (rows_.size() == 1 || rows_.back().size() > rows_[longest_].size()) longest_ = rows_.size() - 1;
    }

    std::size_t rows() const { return rows_.size(); }
    const std::vector<int>& longest() const { return rows_.at(longest_); }

    // Row-major rows() x longest().size() matrix; short rows are filled with pad_id.
    std::vector<int> padded(int pad_id) const {
        if (rows_.empty()) return {};
        const std::size_t width = longest().size();
        std::vector<int> out(rows_.size() * width, pad_id);
        for (std::size_t r = 0; r < rows_.size(); ++r) {
            for (std::size_t j = 0; j < rows_[r].size(); ++j) out[r * width + j] = rows_[r][j];
        }
        return out;
    }

private:
    std::vector<std::vector<int>> rows_;
    std::size_t longest_ = 0;
};

// Slots a padded batch of rows x max_len occupies; large serving batches exceed 2^31.
inline std::int64_t padded_slots(int rows, int max_len) { return static_cast<std::int64_t>(rows) * max_len; }
