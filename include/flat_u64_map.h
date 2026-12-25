// Compact open-addressing uint64_t -> int32_t hash table (linear probing).
// Reserves UINT64_MAX as the empty sentinel — callers must ensure no valid key
// equals UINT64_MAX (e.g. mask packed 3D coords to <= 21 bits per axis).
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace trellis::detail {

class FlatU64Map {
public:
    static constexpr uint64_t kEmpty = UINT64_MAX;

    struct Entry {
        uint64_t key = kEmpty;
        int32_t  val = -1;
    };

    explicit FlatU64Map(size_t expected = 0) {
        if (expected > 0) reserve(expected);
    }

    static inline size_t hash64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ull;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebull;
        x ^= x >> 31;
        return (size_t)x;
    }

    void reserve(size_t expected) {
        size_t need = 16;
        // Target <= 55% load factor for fast linear probing without wasting RAM.
        const size_t min_cap = expected + expected / 2 + expected / 3 + 16;
        while (need < min_cap) need <<= 1;
        if (need > table_.size()) rehash(need);
    }

    size_t size() const { return size_; }

    // Returns mapped value, or -1 if absent.
    inline int32_t find(uint64_t key) const {
        if (table_.empty()) return -1;
        const size_t mask = table_.size() - 1;
        size_t i = hash64(key) & mask;
        while (true) {
            const Entry& e = table_[i];
            if (e.key == key) return e.val;
            if (e.key == kEmpty) return -1;
            i = (i + 1) & mask;
        }
    }

    // Inserts (key, val) if absent. Returns {stored_val, inserted}.
    inline std::pair<int32_t, bool> emplace(uint64_t key, int32_t val) {
        if ((size_ + 1) * 10 >= table_.size() * 6 || table_.empty()) {
            rehash(table_.empty() ? 16 : table_.size() * 2);
        }
        const size_t mask = table_.size() - 1;
        size_t i = hash64(key) & mask;
        while (true) {
            Entry& e = table_[i];
            if (e.key == kEmpty) {
                e.key = key;
                e.val = val;
                ++size_;
                return {val, true};
            }
            if (e.key == key) return {e.val, false};
            i = (i + 1) & mask;
        }
    }

    // Stores val for key (inserting or overwriting) and returns previous val (-1 if absent).
    inline int32_t exchange(uint64_t key, int32_t val) {
        if ((size_ + 1) * 10 >= table_.size() * 6 || table_.empty()) {
            rehash(table_.empty() ? 16 : table_.size() * 2);
        }
        const size_t mask = table_.size() - 1;
        size_t i = hash64(key) & mask;
        while (true) {
            Entry& e = table_[i];
            if (e.key == kEmpty) {
                e.key = key;
                e.val = val;
                ++size_;
                return -1;
            }
            if (e.key == key) {
                const int32_t prev = e.val;
                e.val = val;
                return prev;
            }
            i = (i + 1) & mask;
        }
    }

private:
    void rehash(size_t new_cap) {
        std::vector<Entry> nt(new_cap);
        const size_t mask = new_cap - 1;
        for (const Entry& e : table_) {
            if (e.key == kEmpty) continue;
            size_t i = hash64(e.key) & mask;
            while (nt[i].key != kEmpty) i = (i + 1) & mask;
            nt[i] = e;
        }
        table_.swap(nt);
    }

    std::vector<Entry> table_;
    size_t size_ = 0;
};

} // namespace trellis::detail
