// src/spec/suffix_drafter.cpp - see include/basalt/spec/suffix_drafter.hpp.
#include "basalt/spec/suffix_drafter.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>

namespace basalt::spec {

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}
template <int N>
uint64_t hash_gram(const std::array<int32_t, N>& k) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ (uint64_t) N;
    for (int i = 0; i < N; ++i) {
        h = mix(h ^ (uint32_t) k[(size_t) i]) + (uint64_t) i * 0x517cc1b727220a95ull;
    }
    return mix(h);
}

bool shared_history_env_enabled() {
    const char* v = std::getenv("BASALT_SHARED_HISTORY");
    return !(v != nullptr && v[0] == '0');
}

uint64_t tri_key(int32_t ta, int32_t tb, int32_t tc) {
    const uint64_t a = (uint32_t) ta, b = (uint32_t) tb, c = (uint32_t) tc;
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
}

template <typename At>
uint64_t long_key_from(const At& at, size_t end) {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < SuffixDrafter::LONG_ORDER; ++i)
        h = mix(h ^ (uint32_t) at(end - (size_t) i)) + (uint64_t) i;
    return h | 1ull;
}

}  // namespace

std::shared_ptr<const CandidateBank> CandidateBank::build(
    const std::vector<std::pair<std::vector<int32_t>, bool>>& chunks, size_t max_tokens) {
    auto bank = std::make_shared<CandidateBank>();
    if (chunks.empty() || max_tokens == 0) return bank;

    // Keep the newest (highest-priority) tail chunks that fit within max_tokens.
    struct Kept { size_t idx; size_t len; };
    std::vector<Kept> kept;
    kept.reserve(chunks.size());
    size_t used = 0;
    for (size_t i = chunks.size(); i-- > 0;) {
        const size_t n = chunks[i].first.size();
        if (n == 0) continue;
        const size_t need = n + (kept.empty() ? 0 : 1);
        if (used + need <= max_tokens) {
            kept.push_back({i, n});
            used += need;
        } else if (kept.empty()) {
            kept.push_back({i, max_tokens});
            used = max_tokens;
            break;
        } else {
            break;
        }
    }
    if (kept.empty()) return bank;
    std::reverse(kept.begin(), kept.end());

    bank->tokens.reserve(used);
    struct Span { size_t start; size_t len; bool is_tool; };
    std::vector<Span> spans;
    spans.reserve(kept.size());
    for (const Kept& k : kept) {
        if (!bank->tokens.empty()) bank->tokens.push_back(kSep);
        const size_t start = bank->tokens.size();
        const auto& src = chunks[k.idx].first;
        for (size_t j = 0; j < k.len; ++j) bank->tokens.push_back(src[j] >= 0 ? src[j] : kSep);
        spans.push_back({start, k.len, chunks[k.idx].second});
    }

    size_t cap = 16;
    while (cap < bank->tokens.size() * 2) cap <<= 1;
    bank->table_.assign(cap, Slot{});
    bank->long_.assign(cap, Slot{});
    bank->mask_ = cap - 1;

    const auto find_ins = [&](std::vector<Slot>& table, uint64_t key) -> Slot* {
        for (size_t i = key & bank->mask_, probes = 0; probes <= bank->mask_; i = (i + 1) & bank->mask_, ++probes) {
            Slot& s = table[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                s.key = key;
                return &s;
            }
        }
        return nullptr;
    };
    const auto push_pos = [&](Slot* s, size_t end) {
        if (s == nullptr) return;
        if (s->latest) {
            if (!s->older) {
                bank->older_.emplace_back();
                s->older = (uint32_t) bank->older_.size();
            }
            auto& prev = bank->older_[s->older - 1].pos;
            for (int w = WAYS - 2; w > 0; --w) prev[w] = prev[w - 1];
            prev[0] = s->latest;
        }
        s->latest = (uint32_t) end;
    };
    const auto tok_at = [&](size_t idx) -> int32_t { return bank->tokens[idx]; };

    for (const Span& sp : spans) {
        const size_t end_lim = sp.start + sp.len;
        if (sp.is_tool && sp.len >= 4 &&
            bank->tokens[sp.start] != kSep && bank->tokens[sp.start + 1] != kSep && bank->tokens[sp.start + 2] != kSep) {
            bank->starts_.push_back(StartAnchor{bank->tokens[sp.start], bank->tokens[sp.start + 1],
                                                (uint32_t) (sp.start + 1)});
        }
        size_t run = 0;
        for (size_t p = sp.start; p < end_lim; ++p) {
            if (bank->tokens[p] == kSep) { run = 0; continue; }
            ++run;
            // Only index positions with at least one continuation token inside the chunk.
            if (p + 1 >= end_lim || bank->tokens[p + 1] == kSep) continue;
            if (run >= 3)
                push_pos(find_ins(bank->table_, tri_key(bank->tokens[p - 2], bank->tokens[p - 1], bank->tokens[p])), p);
            if (run >= (size_t) LONG_ORDER)
                push_pos(find_ins(bank->long_, long_key_from(tok_at, p)), p);
        }
    }
    return bank;
}

int CandidateBank::lookup(const std::function<int32_t(size_t)>& at, size_t tot, int min_match, int max_match,
                          int max_k, int32_t* out, int* match_out, size_t* end_out) const {
    if (match_out) *match_out = 0;
    if (end_out) *end_out = 0;
    if (tokens.empty() || max_k <= 0 || tot < 2) return 0;
    const size_t cur = tot - 1;
    const int eff_min = std::max(3, min_match);
    const int eff_max = std::max(eff_min, max_match);

    const auto find_ro = [&](const std::vector<Slot>& table, uint64_t key) -> const Slot* {
        if (table.empty()) return nullptr;
        for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            const Slot& s = table[i];
            if (s.key == key) return &s;
            if (s.key == 0) return nullptr;
        }
        return nullptr;
    };

    if (tot >= 3) {
        const uint64_t tkey = tri_key(at(cur - 2), at(cur - 1), at(cur));
        const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_ro(long_, long_key_from(at, cur)) : nullptr,
                                find_ro(table_, tkey)};
        size_t best_end = 0;
        int best_len = 0;
        for (const Slot* s : slots) {
            if (s == nullptr) continue;
            const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
            for (int w = 0; w < (prev ? WAYS : 1); ++w) {
                const size_t p = w ? prev[w - 1] : s->latest;
                if (!p) break;
                if (p + 1 >= tokens.size() || tokens[p + 1] == kSep) continue;
                int len = 0;
                while (len < eff_max && (size_t) len <= p && (size_t) len < tot) {
                    const int32_t bt = tokens[p - (size_t) len];
                    if (bt == kSep || bt != at(cur - (size_t) len)) break;
                    ++len;
                }
                if (len > best_len || (len == best_len && len > 0 && p > best_end)) {
                    best_len = len;
                    best_end = p;
                }
            }
        }
        if (best_len >= eff_min) {
            int k = 0;
            for (size_t q = best_end + 1; q < tokens.size() && tokens[q] != kSep && k < max_k; ++q)
                out[k++] = tokens[q];
            if (k > 0) {
                if (match_out) *match_out = best_len;
                if (end_out) *end_out = best_end;
                return k;
            }
        }
    }

    if (!starts_.empty()) {
        const int32_t t0 = at(cur - 1), t1 = at(cur);
        for (size_t i = starts_.size(); i-- > 0;) {
            const StartAnchor& a = starts_[i];
            if (a.t0 != t0 || a.t1 != t1) continue;
            int k = 0;
            for (size_t q = (size_t) a.end_pos + 1; q < tokens.size() && tokens[q] != kSep && k < max_k; ++q)
                out[k++] = tokens[q];
            if (k > 0) {
                if (match_out) *match_out = 2;
                if (end_out) *end_out = a.end_pos;
                return k;
            }
        }
    }
    return 0;
}


template <int N>
void SharedHistory::GramMap<N>::init(size_t table_cap) {
    buckets.assign(table_cap, Bucket{});
    mask = table_cap - 1;
    count = 0;
}

template <int N>
void SharedHistory::GramMap<N>::clear() {
    for (Bucket& b : buckets) b.pos = kEnd;
    count = 0;
}

template <int N>
uint64_t SharedHistory::GramMap<N>::find(const std::array<int32_t, N>& k) const {
    if (buckets.empty()) return kEnd;
    for (size_t i = hash_gram<N>(k) & mask, probes = 0; probes <= mask; i = (i + 1) & mask, ++probes) {
        const Bucket& b = buckets[i];
        if (b.pos == kEnd) return kEnd;
        if (b.key == k) return b.pos;
    }
    return kEnd;
}

template <int N>
void SharedHistory::GramMap<N>::upsert_max(const std::array<int32_t, N>& k, uint64_t pos) {
    for (size_t i = hash_gram<N>(k) & mask, probes = 0; probes <= mask; i = (i + 1) & mask, ++probes) {
        Bucket& b = buckets[i];
        if (b.pos == kEnd) {
            b.pos = pos;
            b.key = k;
            ++count;
            return;
        }
        if (b.key == k) {
            if (pos > b.pos) b.pos = pos;
            return;
        }
    }
}

template <int N>
void SharedHistory::GramMap<N>::erase_if_eq(const std::array<int32_t, N>& k, uint64_t pos) {
    for (size_t i = hash_gram<N>(k) & mask, probes = 0; probes <= mask; i = (i + 1) & mask, ++probes) {
        Bucket& b = buckets[i];
        if (b.pos == kEnd) return;
        if (b.key == k) {
            if (b.pos != pos) return;
            // Knuth backward-shift deletion keeps probe chains compact without tombstones.
            size_t hole = i;
            size_t j = (i + 1) & mask;
            while (buckets[j].pos != kEnd) {
                const size_t home = hash_gram<N>(buckets[j].key) & mask;
                if (((hole - home) & mask) < ((j - home) & mask)) {
                    buckets[hole] = buckets[j];
                    hole = j;
                }
                j = (j + 1) & mask;
            }
            buckets[hole].pos = kEnd;
            --count;
            return;
        }
    }
}

SharedHistory::SharedHistory(size_t capacity) : enabled_(shared_history_env_enabled()) {
    size_t cap = 16;
    while (cap < capacity) cap <<= 1;
    ring_.assign(cap, RingEntry{});
    eight_.init(cap * 2);
    four_.init(cap * 2);
}

void SharedHistory::clear() {
    for (RingEntry& e : ring_) e = RingEntry{};
    eight_.clear();
    four_.clear();
    end_ = 0;
}

void SharedHistory::expire() {
    const uint64_t expired = start();
    uint64_t p = expired;
    int32_t key[8] = {};
    int count = 0;
    while (count < 8 && live(p)) {
        const RingEntry& e = ring_[slot(p)];
        key[count++] = e.id;
        p = e.next;
    }
    if (count >= 4) {
        std::array<int32_t, 4> k4{key[0], key[1], key[2], key[3]};
        four_.erase_if_eq(k4, expired);
    }
    if (count == 8) {
        std::array<int32_t, 8> k8{key[0], key[1], key[2], key[3], key[4], key[5], key[6], key[7]};
        eight_.erase_if_eq(k8, expired);
    }
}

void SharedHistory::append(Cursor& seq, int32_t token) {
    if (end_ >= ring_.size()) expire();
    const uint64_t pos = end_;
    const uint64_t new_start = (pos + 1 > ring_.size()) ? (pos + 1 - ring_.size()) : 0;
    uint64_t prev_pos = kEnd;
    if (seq.len > 0) {
        const uint64_t prev = seq.pos[seq.len - 1];
        if (prev >= new_start && prev < pos) {
            prev_pos = prev;
            ring_[slot(prev)].next = pos;
        }
    }
    ring_[slot(pos)] = RingEntry{kEnd, prev_pos, token};
    // Index only contexts with an observed continuation; delayed sequences do not overwrite newer occurrences.
    if (seq.len >= 4) {
        const uint64_t p4 = seq.pos[seq.len - 4];
        if (p4 >= new_start) {
            std::array<int32_t, 4> k4{seq.tok[seq.len - 4], seq.tok[seq.len - 3], seq.tok[seq.len - 2], seq.tok[seq.len - 1]};
            four_.upsert_max(k4, p4);
        }
    }
    if (seq.len == 8) {
        const uint64_t p8 = seq.pos[0];
        if (p8 >= new_start) {
            std::array<int32_t, 8> k8{seq.tok[0], seq.tok[1], seq.tok[2], seq.tok[3],
                                      seq.tok[4], seq.tok[5], seq.tok[6], seq.tok[7]};
            eight_.upsert_max(k8, p8);
        }
    }
    seq.push(pos, token);
    ++end_;
}

int SharedHistory::continuation(uint64_t pos, int order, int max_k, int32_t* out) const {
    for (int i = 0; i < order; ++i) {
        if (!live(pos)) return 0;
        pos = ring_[slot(pos)].next;
    }
    int k = 0;
    while (k < max_k && live(pos)) {
        const RingEntry& e = ring_[slot(pos)];
        out[k++] = e.id;
        pos = e.next;
    }
    return k;
}

int SharedHistory::lookup(const int32_t* context, size_t n, int max_k, int32_t* out, int* match_out,
                          int max_match) const {
    if (match_out) *match_out = 0;
    if (!enabled_ || max_k <= 0 || end_ == 0) return 0;
    const int cap_m = std::max(8, max_match);
    if (n >= 8) {
        std::array<int32_t, 8> k8{context[n - 8], context[n - 7], context[n - 6], context[n - 5],
                                  context[n - 4], context[n - 3], context[n - 2], context[n - 1]};
        const uint64_t pos = eight_.find(k8);
        if (pos != kEnd) {
            const int k = continuation(pos, 8, max_k, out);
            if (k > 0) {
                int m = 8;
                uint64_t back = ring_[slot(pos)].prev;
                while (m < cap_m && (size_t) m < n && live(back)) {
                    const RingEntry& e = ring_[slot(back)];
                    if (e.id != context[n - 1 - (size_t) m]) break;
                    ++m;
                    back = e.prev;
                }
                if (match_out) *match_out = m;
                return k;
            }
        }
    }
    if (n >= 4) {
        std::array<int32_t, 4> k4{context[n - 4], context[n - 3], context[n - 2], context[n - 1]};
        const uint64_t pos = four_.find(k4);
        if (pos != kEnd) {
            const int k = continuation(pos, 4, max_k, out);
            if (k > 0) {
                int m = 4;
                uint64_t back = ring_[slot(pos)].prev;
                while (m < cap_m && (size_t) m < n && live(back)) {
                    const RingEntry& e = ring_[slot(back)];
                    if (e.id != context[n - 1 - (size_t) m]) break;
                    ++m;
                    back = e.prev;
                }
                if (match_out) *match_out = m;
                return k;
            }
        }
    }
    return 0;
}


SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens, int fill_cap)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)), fill_cap_(std::max(1, fill_cap)) {
    while (max_cap_ < capacity_tokens * 2) max_cap_ <<= 1;   // load factor <= 0.5 at the nominal capacity
    size_t cap = std::min(max_cap_, kFirstCap);
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
}

void SuffixDrafter::reset() {
    hist_.clear();
    older_.clear();
    for (const uint32_t d : dirty_) (d & kLongBit ? long_ : table_)[d & ~kLongBit] = Slot{};   // only what was filled
    dirty_.clear();
    used_[0] = used_[1] = 0;
    last_match_ = 0;
    cursor_next_ = 0;
    bank_cursor_next_ = 0;
    bank_cursor_anchored_ = false;
    seq_cursor_.reset();
}

void SuffixDrafter::grow() {
    const size_t cap = std::min(max_cap_, (mask_ + 1) * 2);
    if (cap == mask_ + 1) return;
    std::vector<Slot> old[2] = {std::move(table_), std::move(long_)};
    table_.assign(cap, Slot{});
    long_.assign(cap, Slot{});
    mask_ = cap - 1;
    std::vector<uint32_t> was = std::move(dirty_);
    dirty_.clear();
    used_[0] = used_[1] = 0;
    for (const uint32_t d : was) {   // in the order they were filled, so each key probes as it did
        const Slot& s = old[d & kLongBit ? 1 : 0][d & ~kLongBit];
        *find_slot(d & kLongBit ? long_ : table_, s.key, true) = s;
    }
}

bool SuffixDrafter::is_prefix_of(const int32_t* tokens, size_t n) const {
    const size_t h = hist_.size();
    return h <= n && (h == 0 || std::memcmp(hist_.data(), tokens, h * sizeof(int32_t)) == 0);
}

void SuffixDrafter::sync_prefix(const int32_t* tokens, size_t n, bool extend) {
    if (!extend) reset();
    last_match_ = 0;
    // A synchronized history is a fresh index: the cursor names a position in the history it was found in.
    cursor_next_ = 0;
    bank_cursor_next_ = 0;
    bank_cursor_anchored_ = false;
    const size_t h = hist_.size();
    if (n > h) append(tokens + h, n - h);
}

void SuffixDrafter::sync(const int32_t* tokens, size_t n) {
    seq_cursor_.reset();
    sync_prefix(tokens, n, is_prefix_of(tokens, n));
}

bool SuffixDrafter::sync_and_append(const int32_t* tokens, size_t n, int32_t pick, const SuffixDrafter* prepared) {
    const bool extend = is_prefix_of(tokens, n);
    // Keep an ordinary extension cheap. Below capacity, equal histories retain the same positions regardless of table size.
    if ((!extend || hist_.empty()) && prepared != nullptr && n < max_cap_ / 2 &&
        min_match_ == prepared->min_match_ && max_match_ == prepared->max_match_ && max_cap_ == prepared->max_cap_ &&
        fill_cap_ == prepared->fill_cap_ &&
        !prepared->hist_.empty() && prepared->hist_.size() - 1 == n && prepared->hist_.back() == pick &&
        (n == 0 || std::memcmp(prepared->hist_.data(), tokens, n * sizeof(int32_t)) == 0)) {
        SharedHistory* keep_shared = shared_;
        std::shared_ptr<const CandidateBank> keep_bank = bank_;
        *this = *prepared;
        shared_ = keep_shared;
        bank_ = std::move(keep_bank);
        last_match_ = 0;
        // The copy brings prepared's cursor along, and this drafter's own names the history it is leaving: admission
        // hands out a fresh index with no cursor, and the caller's next propose() searches one out - an append only
        // advances a cursor a search established, it never establishes one.
        cursor_next_ = 0;
        bank_cursor_next_ = 0;
        bank_cursor_anchored_ = false;
        seq_cursor_.reset();
        if (shared_ != nullptr) shared_->append(seq_cursor_, pick);
        return true;
    }
    sync_prefix(tokens, n, extend);
    seq_cursor_.reset();
    append_output(pick);
    return false;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    const uint64_t a = (uint32_t) hist_[end - 2], b = (uint32_t) hist_[end - 1], c = (uint32_t) hist_[end];
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;   // never 0
}

uint64_t SuffixDrafter::long_key_at(size_t end) const {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (int i = 0; i < LONG_ORDER; ++i) h = mix(h ^ (uint32_t) hist_[end - (size_t) i]) + (uint64_t) i;
    return h | 1ull;   // never 0
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(std::vector<Slot>& table, uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            dirty_.push_back((uint32_t) i | (&table == &long_ ? kLongBit : 0u));
            ++used_[&table == &long_ ? 1 : 0];
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        // The appended token is the source's next token while the generation follows it; one token off and the
        // cursor no longer names a source, so it goes. Compared before push_back: at a lag of one the cursor sits
        // on the token just pushed, not on the source position it left.
        if (cursor_next_ != 0) {
            if (cursor_next_ < hist_.size() && hist_[cursor_next_] == tokens[i]) ++cursor_next_;
            else cursor_next_ = 0;
        }
        if (bank_ && bank_cursor_next_ != 0) {
            if (bank_cursor_next_ < bank_->tokens.size() && bank_->tokens[bank_cursor_next_] == tokens[i] &&
                tokens[i] != CandidateBank::kSep) {
                ++bank_cursor_next_;
            } else {
                bank_cursor_next_ = 0;
                bank_cursor_anchored_ = false;
            }
        }
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        if (std::max(used_[0], used_[1]) * 2 >= mask_ + 1) grow();   // up to max_cap_, the load factor stays <= 0.5
        push(find_slot(table_, key_at(end), true), end);
        if (end >= (size_t) LONG_ORDER - 1) push(find_slot(long_, long_key_at(end), true), end);
    }
}

void SuffixDrafter::append_output(int32_t token) {
    append(&token, 1);
    if (shared_ != nullptr) shared_->append(seq_cursor_, token);
}

void SuffixDrafter::push(Slot* s, size_t end) {
    if (s == nullptr) return;
    if (s->latest) {
        if (!s->older) {
            older_.emplace_back();
            s->older = (uint32_t) older_.size();
        }
        auto& prev = older_[s->older - 1].pos;
        for (int w = WAYS - 2; w > 0; --w) prev[w] = prev[w - 1];
        prev[0] = s->latest;
    }
    s->latest = (uint32_t) end;
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    const bool has_bank = bank_ && !bank_->tokens.empty();
    if (max_k <= 0 || n < (has_bank ? 2u : 4u)) return 0;
    const size_t cur = n - 1;
    // Read on from the position the last proposal used while the history still reproduces it.
    if (n >= 4 && cursor_next_ != 0 && cursor_next_ <= cur) {
        int len = 0;
        while (len < max_match_ && cursor_next_ > (size_t) len &&
               hist_[cursor_next_ - 1 - (size_t) len] == hist_[cur - (size_t) len]) ++len;
        if (len >= min_match_) {
            last_match_ = len;
            int k = 0;
            for (size_t q = cursor_next_; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
            return k;
        }
        cursor_next_ = 0;
    }
    if (has_bank && bank_cursor_next_ != 0) {
        if (bank_cursor_next_ < bank_->tokens.size() && bank_->tokens[bank_cursor_next_] != CandidateBank::kSep) {
            int len = 0;
            while (len < max_match_ && bank_cursor_next_ > (size_t) len && (size_t) len < n) {
                const int32_t bt = bank_->tokens[bank_cursor_next_ - 1 - (size_t) len];
                if (bt == CandidateBank::kSep || bt != hist_[cur - (size_t) len]) break;
                ++len;
            }
            const int min_bar = bank_cursor_anchored_ ? 2 : min_match_;
            if (len >= min_bar) {
                int k = 0;
                for (size_t q = bank_cursor_next_;
                     q < bank_->tokens.size() && bank_->tokens[q] != CandidateBank::kSep && k < max_k; ++q)
                    out[k++] = bank_->tokens[q];
                if (k > 0) {
                    last_match_ = len;
                    return k;
                }
            }
        }
        bank_cursor_next_ = 0;
        bank_cursor_anchored_ = false;
    }
    size_t best_end = 0;
    int best_len = 0;
    if (n >= 4) {
        const Slot* slots[2] = {n >= (size_t) LONG_ORDER ? find_slot(long_, long_key_at(cur), false) : nullptr,
                                find_slot(table_, key_at(cur), false)};
        for (const Slot* s : slots) {
            if (s == nullptr) continue;
            const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
            for (int w = 0; w < (prev ? WAYS : 1); ++w) {
                const size_t p = w ? prev[w - 1] : s->latest;
                if (!p) break;
                if (p >= cur) continue;
                int len = 0;
                while (len < max_match_ && len <= (int) p && hist_[p - len] == hist_[cur - len]) ++len;
                if (len > best_len) { best_len = len; best_end = p; }
            }
        }
    }
    int k = 0;
    if (best_len >= min_match_) {
        last_match_ = best_len;
        cursor_next_ = best_end + 1;
        bank_cursor_next_ = 0;
        bank_cursor_anchored_ = false;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = hist_[q];
    } else {
        cursor_next_ = 0;
    }
    if (has_bank) {
        int32_t bank_stack[64];
        std::vector<int32_t> bank_heap;
        int32_t* bank_buf = max_k <= 64 ? bank_stack : (bank_heap.resize((size_t) max_k), bank_heap.data());
        int bank_len = 0;
        size_t bank_end = 0;
        const int bank_k = bank_->lookup([&](size_t idx) { return hist_[idx]; }, n, min_match_, max_match_, max_k,
                                         bank_buf, &bank_len, &bank_end);
        if (bank_k > 0 && (k == 0 || bank_len > last_match_ || (bank_len == last_match_ && bank_k > k))) {
            std::copy_n(bank_buf, bank_k, out);
            last_match_ = bank_len;
            bank_cursor_next_ = bank_end + 1;
            bank_cursor_anchored_ = (bank_len == 2);
            cursor_next_ = 0;
            k = bank_k;
        }
    }
    if (shared_ != nullptr && n >= 4) {
        int32_t sh_out[64];
        const int cap_k = std::min(max_k, 64);
        int sh_match = 0;
        const int sh_k = shared_->lookup(hist_.data(), hist_.size(), cap_k, sh_out, &sh_match, max_match_);
        if (sh_k > 0 && sh_match >= min_match_ && (k == 0 || sh_match > last_match_)) {
            last_match_ = sh_match;
            cursor_next_ = 0;
            bank_cursor_next_ = 0;
            bank_cursor_anchored_ = false;
            for (int i = 0; i < sh_k; ++i) out[i] = sh_out[i];
            return sh_k;
        }
    }
    return k;
}

const SuffixDrafter::Slot* SuffixDrafter::find_slot_ro(const std::vector<Slot>& table, uint64_t key) const {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        const Slot& s = table[i];
        if (s.key == key) return &s;
        if (s.key == 0) return nullptr;
    }
    return nullptr;
}

int SuffixDrafter::propose_after(const int32_t* extra, size_t extra_n, int max_k, int32_t* out, int* match_out) const {
    if (match_out) *match_out = 0;
    const size_t base_n = hist_.size(), tot = base_n + extra_n;
    const bool has_bank = bank_ && !bank_->tokens.empty();
    if (max_k <= 0 || tot < (has_bank ? 2u : 4u)) return 0;
    const size_t cur = tot - 1;
    const auto at = [&](size_t idx) -> int32_t {
        return idx < base_n ? hist_[idx] : extra[idx - base_n];
    };
    if (tot >= 4 && cursor_next_ != 0) {
        size_t pos = cursor_next_;
        bool live = true;
        for (size_t i = 0; i < extra_n; ++i) {
            if (pos < base_n + i && at(pos) == extra[i]) ++pos;
            else { live = false; break; }
        }
        if (live && pos <= cur) {
            int len = 0;
            while (len < max_match_ && pos > (size_t) len &&
                   at(pos - 1 - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len >= min_match_) {
                if (match_out) *match_out = len;
                int k = 0;
                for (size_t q = pos; q <= cur && k < max_k; ++q) out[k++] = at(q);
                return k;
            }
        }
    }
    if (has_bank && bank_cursor_next_ != 0) {
        size_t pos = bank_cursor_next_;
        bool live = true;
        for (size_t i = 0; i < extra_n; ++i) {
            if (pos < bank_->tokens.size() && bank_->tokens[pos] == extra[i] && extra[i] != CandidateBank::kSep)
                ++pos;
            else { live = false; break; }
        }
        if (live && pos < bank_->tokens.size() && bank_->tokens[pos] != CandidateBank::kSep) {
            int len = 0;
            while (len < max_match_ && pos > (size_t) len && (size_t) len < tot) {
                const int32_t bt = bank_->tokens[pos - 1 - (size_t) len];
                if (bt == CandidateBank::kSep || bt != at(cur - (size_t) len)) break;
                ++len;
            }
            const int min_bar = bank_cursor_anchored_ ? 2 : min_match_;
            if (len >= min_bar) {
                int k = 0;
                for (size_t q = pos; q < bank_->tokens.size() && bank_->tokens[q] != CandidateBank::kSep && k < max_k; ++q)
                    out[k++] = bank_->tokens[q];
                if (k > 0) {
                    if (match_out) *match_out = len;
                    return k;
                }
            }
        }
    }
    size_t best_end = 0;
    int best_len = 0;
    if (tot >= 4) {
        const uint64_t tkey = tri_key(at(cur - 2), at(cur - 1), at(cur));
        const uint64_t lkey = tot >= (size_t) LONG_ORDER ? long_key_from(at, cur) : 0;
        const Slot* slots[2] = {tot >= (size_t) LONG_ORDER ? find_slot_ro(long_, lkey) : nullptr,
                                find_slot_ro(table_, tkey)};
        for (size_t p = cur > 0 ? cur - 1 : 0; p >= base_n && p < cur; --p) {
            int len = 0;
            while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
            if (p == 0) break;
        }
        for (const Slot* s : slots) {
            if (s == nullptr) continue;
            const uint32_t* prev = s->older ? older_[s->older - 1].pos : nullptr;
            for (int w = 0; w < (prev ? WAYS : 1); ++w) {
                const size_t p = w ? prev[w - 1] : s->latest;
                if (!p) break;
                if (p >= cur) continue;
                int len = 0;
                while (len < max_match_ && len <= (int) p && at(p - (size_t) len) == at(cur - (size_t) len)) ++len;
                if (len > best_len) { best_len = len; best_end = p; }
            }
        }
    }
    int k = 0;
    int local_match = 0;
    if (best_len >= min_match_) {
        local_match = best_len;
        for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    }
    if (has_bank) {
        int32_t bank_stack[64];
        std::vector<int32_t> bank_heap;
        int32_t* bank_buf = max_k <= 64 ? bank_stack : (bank_heap.resize((size_t) max_k), bank_heap.data());
        int bank_len = 0;
        const int bank_k = bank_->lookup(at, tot, min_match_, max_match_, max_k, bank_buf, &bank_len);
        if (bank_k > 0 && (k == 0 || bank_len > local_match || (bank_len == local_match && bank_k > k))) {
            std::copy_n(bank_buf, bank_k, out);
            local_match = bank_len;
            k = bank_k;
        }
    }
    if (shared_ != nullptr && tot >= 4) {
        int32_t tail[64];
        const size_t tn = std::min<size_t>(tot, (size_t) std::min(max_match_, 64));
        for (size_t i = 0; i < tn; ++i) tail[i] = at(tot - tn + i);
        int32_t sh_out[64];
        const int cap_k = std::min(max_k, 64);
        int sh_match = 0;
        const int sh_k = shared_->lookup(tail, tn, cap_k, sh_out, &sh_match, max_match_);
        if (sh_k > 0 && sh_match >= min_match_ && (k == 0 || sh_match > local_match)) {
            if (match_out) *match_out = sh_match;
            for (int i = 0; i < sh_k; ++i) out[i] = sh_out[i];
            return sh_k;
        }
    }
    if (match_out) *match_out = local_match;
    return k;
}

// Look for a repeated layout in committed output. At least half the positions must be identical in
// three successive blocks. Others can repeat over a longer cycle, advance in equal
// steps or follow a list in the prompt. Stop at the first unknown piece.
int SuffixDrafter::propose_series(size_t generated, int cap, int32_t* out,
                                  const std::function<std::string_view(int32_t)>& bytes,
                                  const std::function<int32_t(std::string_view)>& piece, bool prompt_numbers) const {
    constexpr int max_stride = 256;   // bound the search independently of context length
    constexpr int max_cycle = 4;
    const int n = (int) std::min({generated, hist_.size(), (size_t) max_stride * 2 * max_cycle});
    if (n < 3 * LONG_ORDER || cap < LONG_ORDER) return 0;
    const int32_t* end = hist_.data() + hist_.size();
    if (bytes(end[-1]).empty()) return 0;
    auto number = [](std::string_view s, uint32_t& value) {
        if (s.empty() || s.front() < '0' || s.front() > '9' || (s.size() > 1 && s.front() == '0')) return false;
        const auto r = std::from_chars(s.data(), s.data() + s.size(), value);
        return r.ec == std::errc{} && r.ptr == s.data() + s.size();
    };
    // Scan the prompt tail at most once per window. Control tokens separate lists.
    auto following = [&](const int32_t* col, int stride) -> int32_t {
        const size_t stop = hist_.size() - generated;
        int32_t x = -1, y = -1, z = -1, next = -1;
        for (size_t i = stop - std::min<size_t>(stop, 2048); i < stop; ++i) {
            const int32_t id = hist_[i];
            const auto s = bytes(id);
            if (s.empty()) { x = y = z = -1; continue; }
            uint32_t value;
            if (!number(s, value)) continue;
            if (x == col[-2 * stride] && y == col[-stride] && z == col[0]) {
                if (next >= 0 && next != id) return -1;
                next = id;
            }
            x = y;
            y = z;
            z = id;
        }
        return next;
    };
    // Some tokenizers split every decimal digit. Advance a fixed-width counter
    // as one number so a carry can change a previously constant column.
    auto digit = [&](int32_t token) {
        const std::string_view s = bytes(token);
        return s.size() == 1 && s[0] >= '0' && s[0] <= '9' ? s[0] - '0' : -1;
    };
    auto digit_run = [&](const int32_t* col, int stride, int k) {
        if (digit(*col) < 0) return 0;
        const int32_t* first = col;
        const int32_t* last = col + 1;
        while (first - 2 * stride > end - n && digit(first[-1]) >= 0) --first;
        while (last < end && digit(*last) >= 0) ++last;
        const int width = (int) (last - first);
        if (width < 2 || width > 9 || last == end || first - 2 * stride == end - n) return 0;
        int value[3] = {};
        for (int row = 0; row < 3; ++row) {
            const int32_t* r = first - row * stride;
            if (digit(r[-1]) >= 0 || digit(r[width]) >= 0) return 0;
            for (int i = 0; i < width; ++i) {
                const int d = digit(r[i]);
                if (d < 0 || (i == 0 && d == 0)) return 0;
                value[row] = 10 * value[row] + d;
            }
        }
        const int64_t step = value[0] - value[1];
        if (step != value[1] - value[2]) return 0;
        const int64_t next = value[0] + step * (1 + k / stride);
        if (next < 0 || next > 999999999) return 0;
        char digits[9];
        const auto r = std::to_chars(digits, digits + sizeof digits, next);
        if (r.ptr - digits != width) return 0;
        const int count = std::min(cap - k, (int) (last - col));
        for (int i = 0; i < count; ++i) {
            const int32_t id = piece({digits + (col - first) + i, 1});
            if (id < 0) return 0;
            out[k + i] = id;
        }
        return count;
    };
    for (int stride = 2; stride <= std::min(n / 3, max_stride); ++stride) {
        int changes = 0;
        for (int i = 1; i <= stride; ++i) {
            if (end[-i] == end[-i - stride] && end[-i] == end[-i - 2 * stride]) continue;
            if (++changes > stride / 2) break;
        }
        if (changes > stride / 2) continue;
        // A new field can shift the entire layout by a token. A run of mismatches at
        // the tail invalidates that stride even while the older blocks still agree.
        if (end[-1] != end[-1 - stride] && end[-2] != end[-2 - stride]) continue;
        int k = 0;
        for (; k < cap; ++k) {
            const int32_t* col = end - stride + k % stride;
            int32_t id = -1;
            const int digits = digit_run(col, stride, k);
            if (digits > 0) {
                k += digits - 1;
                continue;
            }
            // Require two full repetitions of a cycle (three observations for a constant).
            for (int cycle = 1; cycle <= max_cycle; ++cycle) {
                const int count = std::max(3, 2 * cycle);
                if (count * stride > n) break;
                int j = cycle;
                while (j < count && col[-j * stride] == col[(cycle - j) * stride]) ++j;
                if (j == count) {
                    id = col[(k / stride % cycle + 1 - cycle) * stride];
                    break;
                }
            }
            if (id < 0) {
                uint32_t a, b, c;
                if (!number(bytes(col[0]), a) || !number(bytes(col[-stride]), b) || !number(bytes(col[-2 * stride]), c)) break;
                const int64_t step = (int64_t) a - b;
                if (step != (int64_t) b - c) {
                    if (!prompt_numbers || generated >= hist_.size() || k >= stride ||
                        stride < LONG_ORDER || stride - changes < 6) break;
                    prompt_numbers = false;
                    id = following(col, stride);
                } else {
                    const int64_t next = a + step * (1 + k / stride);
                    if (next < 0 || next > UINT32_MAX) break;
                    char digits[10];
                    const auto r = std::to_chars(digits, digits + sizeof digits, (uint32_t) next);
                    id = piece({digits, (size_t) (r.ptr - digits)});
                }
            }
            if (id < 0 || bytes(id).empty()) break;
            out[k] = id;
        }
        if (k >= LONG_ORDER) return k;
    }
    return 0;
}

}  // namespace basalt::spec
