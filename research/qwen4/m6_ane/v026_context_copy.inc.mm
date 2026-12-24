// Q4H_CONTEXT_COPY=1 (off by default): draft from repeated text.
//
// When the last tokens also appear earlier in the prompt or reply, propose the tokens that
// followed them there and skip the drafter for that cycle. The verifier checks every proposed
// token as usual, so this changes speed and verify width, not which tokens may be accepted.
//
//   Q4H_CONTEXT_COPY_SHORT_MATCH=0|3..11 shortest match that may propose (default 8; 0 disables <12-token matches, restricting copy to >=12-token matches only).
//   Q4H_CONTEXT_COPY_SHORT_REQUIRE_HEAD  1 (default): require known MTP head_tok agreement for short (<12) matches,
//                                        preventing unvetted short matches on unchained pos>=6144 contexts.
//   Q4H_CONTEXT_COPY_MAX_POS             optional position cap (0 = unlimited; e.g. 6144 restricts copy to chained fast path).
//
// Adapted, with changes, from Qwen4ExpMTPContextCopy.swift (Copyright (c) 2026 Eigen Labs / Darkbloom,
// MIT), which follows oMLX's context_copy.py (Copyright 2025 oMLX contributors, Apache-2.0), which
// follows TensorFold's SuffixLookupProposer (MIT). Notices: V026_THIRD_PARTY_NOTICES.md.
//
// Included by qwen4_m6_hybrid_engine.mm before q4_metal4_full.inc.mm.

static bool m4_context_copy_enabled() {
    static const bool on = [] { const char *e = getenv("Q4H_CONTEXT_COPY"); return e && atoi(e) > 0; }();
    return on;
}

class M4ContextCopyProposer {
public:
    static constexpr int      kMaxMatch               = 64;
    static constexpr int      kEnterMatch             = 12;
    static constexpr int      kMinCopy                = 2;
    static constexpr int      kMaxCandidates          = 32;
    static constexpr int      kMissesBeforeQuiet      = 4;
    static constexpr int      kQuietProposals         = 8;
    static constexpr int      kDefaultShortEnterMatch = 8;
    static constexpr int      kShortMissesBeforeQuiet = 2;
    static constexpr int      kShortQuietRounds       = 16;
    static constexpr uint32_t kTokenMask21            = 0x1FFFFFu; // Qwen4 vocab = 248,320 < 2^21
    static constexpr size_t   kMaxPostingsPerKey      = 1024;      // bounds degenerate repeats (e.g. image_pad)

    struct Stats {
        uint64_t long_rounds         = 0;
        uint64_t long_hits           = 0;
        uint64_t long_misses         = 0;
        uint64_t short_rounds        = 0;
        uint64_t short_hits          = 0;
        uint64_t short_misses        = 0;
        uint64_t copy_drafted        = 0;
        uint64_t copy_accepted       = 0;
        uint64_t mtp_rounds          = 0;
        uint64_t quiet_skips         = 0;
        uint64_t short_agree_rejects = 0;
    };

    M4ContextCopyProposer() {
        const char *e = getenv("Q4H_CONTEXT_COPY_SHORT_MATCH");
        const int v = e ? atoi(e) : kDefaultShortEnterMatch;
        short_enter_match_ = (v >= 3 && v < kEnterMatch) ? v : 0;
        const char *rh = getenv("Q4H_CONTEXT_COPY_SHORT_REQUIRE_HEAD");
        short_require_head_ = rh ? (atoi(rh) != 0) : true;
        const char *mp = getenv("Q4H_CONTEXT_COPY_MAX_POS");
        max_pos_ = mp ? atoi(mp) : 0;
    }

    void reset() {
        tokens_.clear();
        index_.clear();
        misses_       = 0;
        quiet_        = 0;
        short_misses_ = 0;
        short_quiet_  = 0;
        stats_        = {};
    }

    // Incremental O(delta) sync against `hist[0 .. hist_len - 1]` plus the pending
    // carry token `pending_tok` (which is at absolute position `hist_len`, i.e.,
    // `lastTok` in `HybridEngine.swift::decodeCycleMtp5`).
    // Automatically truncates and rebuilds if the sequence rewound (e.g., prompt
    // snapshot restore or reset), so the index can never desync from the engine.
    void sync_from_history(const int32_t *hist, int hist_len, int32_t pending_tok) {
        if (hist_len < 0) hist_len = 0;
        const bool has_pending = (pending_tok >= 0 && (uint32_t)pending_tok <= kTokenMask21);
        const size_t target_len = (size_t)hist_len + (has_pending ? 1u : 0u);

        // Find first divergence (check boundary around existing tail first for O(1) steady state).
        size_t common = std::min(tokens_.size(), target_len);
        if (common > 0) {
            auto expected_at = [&](size_t idx) -> int32_t {
                return (idx < (size_t)hist_len) ? hist[idx] : pending_tok;
            };
            // Fast path: if prefix grew monotonically and previous tail matches, no scan needed.
            bool prefix_ok = (tokens_.size() <= target_len) &&
                             (tokens_[0] == expected_at(0)) &&
                             (tokens_[common - 1] == expected_at(common - 1));
            if (prefix_ok && common >= 2) {
                prefix_ok = (tokens_[common - 2] == expected_at(common - 2));
            }
            if (!prefix_ok) {
                common = 0;
                const size_t lim = std::min(tokens_.size(), target_len);
                while (common < lim && tokens_[common] == expected_at(common)) ++common;
            }
        }

        if (common < tokens_.size()) {
            truncate_and_rebuild(common);
        }

        tokens_.reserve(target_len);
        for (size_t i = tokens_.size(); i < (size_t)hist_len; ++i) {
            const int32_t tok = hist[i];
            if (tok < 0 || (uint32_t)tok > kTokenMask21) return;
            push_token_indexed(tok);
        }
        if (has_pending && tokens_.size() == (size_t)hist_len) {
            push_token_indexed(pending_tok);
        }
    }

    // Pure proposal query (does NOT mutate cooldown counters):
    // Returns 0 (use MTP) or `2 .. max_drafts` copied draft tokens in `out_drafts`.
    // - `out_was_short`: optional; set to true if proposed via the short-enter ramp.
    // - `head_tok`: pass known MTP draft[0] if already computed (e.g. on MTP->CC
    //   transition), or -1 if unknown.
    // - `is_eog_fn`: optional predicate to stop copied span before an EOG token.
    int propose(int max_drafts,
                int32_t *out_drafts,
                bool *out_was_short = nullptr,
                int32_t head_tok = -1,
                bool (*is_eog_fn)(const void *, int32_t) = nullptr,
                const void *is_eog_ctx = nullptr,
                int pos0 = 0) const {
        if (out_was_short) *out_was_short = false;
        if (!out_drafts || max_drafts < kMinCopy) return 0;
        if (max_pos_ > 0 && pos0 >= max_pos_) return 0;
        if (quiet_ > 0) return 0;

        // 1. Primary source: 12-token longest backward match.
        int match_len = 0;
        int n = find_match(max_drafts, kEnterMatch, out_drafts, &match_len, is_eog_fn, is_eog_ctx);
        if (n >= kMinCopy) {
            if (out_was_short) *out_was_short = false;
            return n;
        }

        // 2. Secondary ramp source: shorter match (`short_enter_match_ .. 11`) with
        //    stricter cooldown (`short_quiet_`) and head-agreement gate.
        if (short_enter_match_ >= 3 && short_quiet_ == 0) {
            if (short_require_head_ && head_tok < 0) {
                ++stats_.short_agree_rejects;
                return 0;
            }
            n = find_match(max_drafts, short_enter_match_, out_drafts, &match_len, is_eog_fn, is_eog_ctx);
            if (n >= kMinCopy) {
                if (head_tok >= 0 && head_tok != out_drafts[0]) {
                    ++stats_.short_agree_rejects;
                    return 0;
                }
                if (out_was_short) *out_was_short = true;
                return n;
            }
        }
        return 0;
    }

    // Update miss-cooldown state machine once per decode cycle after verification.
    // - `used_copy`:      true if this cycle's drafts came from `propose()`
    // - `first_accepted`: true if `n_acc > 0` (at least the first copied draft held)
    // - `was_short`:      true if `propose()` used the short-enter ramp
    void record_outcome(bool used_copy,
                        bool first_accepted,
                        bool was_short,
                        int  n_drafted = 0,
                        int  n_accepted = 0) {
        if (!used_copy) {
            ++stats_.mtp_rounds;
            if (quiet_ > 0) {
                --quiet_;
                ++stats_.quiet_skips;
            }
            if (short_quiet_ > 0) {
                --short_quiet_;
            }
            return;
        }

        if (n_drafted > 0)  stats_.copy_drafted  += (uint64_t)n_drafted;
        if (n_accepted > 0) stats_.copy_accepted += (uint64_t)n_accepted;

        if (was_short) {
            ++stats_.short_rounds;
            if (first_accepted) {
                ++stats_.short_hits;
                short_misses_ = 0;
            } else {
                ++stats_.short_misses;
                ++short_misses_;
                if (short_misses_ >= kShortMissesBeforeQuiet) {
                    short_misses_ = 0;
                    short_quiet_  = kShortQuietRounds;
                }
            }
        } else {
            ++stats_.long_rounds;
            if (first_accepted) {
                ++stats_.long_hits;
                misses_ = 0;
            } else {
                ++stats_.long_misses;
                ++misses_;
                if (misses_ >= kMissesBeforeQuiet) {
                    misses_ = 0;
                    quiet_  = kQuietProposals;
                }
            }
        }
    }

    const Stats &stats() const           { return stats_; }

    void print_stats() const {
        const uint64_t rounds = stats_.long_rounds + stats_.short_rounds;
        printf("[q4h_m4] context copy: %llu of %llu cycles copied (long=%llu/%llu short=%llu/%llu head_rej=%llu), %llu/%llu copied tokens accepted\n",
               (unsigned long long)rounds, (unsigned long long)(rounds + stats_.mtp_rounds),
               (unsigned long long)stats_.long_hits, (unsigned long long)stats_.long_rounds,
               (unsigned long long)stats_.short_hits, (unsigned long long)stats_.short_rounds,
               (unsigned long long)stats_.short_agree_rejects,
               (unsigned long long)stats_.copy_accepted, (unsigned long long)stats_.copy_drafted);
    }

private:
    static inline uint64_t make_key(int32_t a, int32_t b, int32_t c) {
        return (((uint64_t)(uint32_t)a & kTokenMask21) << 42)
             | (((uint64_t)(uint32_t)b & kTokenMask21) << 21)
             |  ((uint64_t)(uint32_t)c & kTokenMask21);
    }

    inline void push_token_indexed(int32_t tok) {
        tokens_.push_back(tok);
        const int end = (int)tokens_.size() - 1;
        if (end >= 2) {
            auto &vec = index_[make_key(tokens_[end - 2], tokens_[end - 1], tok)];
            if (vec.size() >= kMaxPostingsPerKey) {
                // Keep the newest half (512 >> kMaxCandidates=32) to bound memory on
                // degenerate repeated spans such as long whitespace or <|image_pad|>.
                vec.erase(vec.begin(), vec.begin() + (std::ptrdiff_t)(kMaxPostingsPerKey / 2));
            }
            vec.push_back(end);
        }
    }

    void truncate_and_rebuild(size_t new_len) {
        tokens_.resize(new_len);
        index_.clear();
        if (tokens_.size() < 3) return;
        for (int end = 2; end < (int)tokens_.size(); ++end) {
            auto &vec = index_[make_key(tokens_[end - 2], tokens_[end - 1], tokens_[end])];
            if (vec.size() >= kMaxPostingsPerKey) {
                vec.erase(vec.begin(), vec.begin() + (std::ptrdiff_t)(kMaxPostingsPerKey / 2));
            }
            vec.push_back(end);
        }
    }

    int find_match(int max_drafts,
                   int enter_match,
                   int32_t *out_drafts,
                   int *out_match_len,
                   bool (*is_eog_fn)(const void *, int32_t),
                   const void *is_eog_ctx) const {
        if (max_drafts < kMinCopy || enter_match < 3) return 0;
        if ((int)tokens_.size() <= enter_match || tokens_.size() < 3) return 0;

        const int tail = (int)tokens_.size() - 1;
        const auto it = index_.find(make_key(tokens_[tail - 2], tokens_[tail - 1], tokens_[tail]));
        if (it == index_.end() || it->second.empty()) return 0;

        const auto &ends = it->second;
        int best_end = -1;
        int best_len = 0;
        int examined = 0;

        // Scan newest occurrences first; strict `>` keeps the newest among equal longest matches.
        for (size_t ri = ends.size(); ri > 0; --ri) {
            const int end = ends[ri - 1];
            if (end >= tail) continue;
            if (++examined > kMaxCandidates) break;

            int len = 3;
            const int cap = std::min(kMaxMatch, end + 1);
            while (len < cap && tokens_[end - len] == tokens_[tail - len]) {
                ++len;
            }
            if (len > best_len) {
                best_len = len;
                best_end = end;
                if (best_len == kMaxMatch) break;
            }
        }

        if (best_end < 0 || best_len < enter_match) return 0;

        const int first = best_end + 1;
        int avail = std::min((int)tokens_.size() - first, max_drafts);
        if (is_eog_fn) {
            for (int k = 0; k < avail; ++k) {
                if (is_eog_fn(is_eog_ctx, tokens_[first + k])) {
                    avail = k;
                    break;
                }
            }
        }
        if (avail < kMinCopy) return 0;

        std::memcpy(out_drafts, tokens_.data() + first, (size_t)avail * sizeof(int32_t));
        if (out_match_len) *out_match_len = best_len;
        return avail;
    }

    std::vector<int32_t> tokens_;
    std::unordered_map<uint64_t, std::vector<int32_t>> index_;
    int   short_enter_match_     = kDefaultShortEnterMatch;
    bool  short_require_head_    = true;
    int   max_pos_               = 0;
    int   misses_                = 0;
    int   quiet_                 = 0;
    int   short_misses_          = 0;
    int   short_quiet_           = 0;
    mutable Stats stats_;
};
