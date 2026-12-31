// Pure arithmetic for the compact QSA indexer raw buffer (MADV_FREE_REUSABLE
// page release). Kept free of Metal/Objective-C so the bookkeeping can be unit
// tested on its own; q4_metal4_full.inc.mm includes this header.
#pragma once

#include <cstddef>
#include <cstdint>

namespace q4_idx_raw {

// One raw indexer row: 128 f32 keys = 512 B.
inline constexpr size_t kRowBytes = 128u * sizeof(float);
// Whole pages returned to the OS (16 KiB on Apple silicon; 32 rows each).
inline constexpr size_t kPageBytes = 16384u;
// Last rows of the raw prefix kept resident as a rewind guard (2 MiB per layer):
// protects verify/MTP rewinds that replay a few positions without re-writing raw.
inline constexpr size_t kKeepTailRows = 4096u;
inline constexpr size_t kKeepTailBytes = kKeepTailRows * kRowBytes;

static_assert(kPageBytes % kRowBytes == 0u, "page size must cover whole rows");

// Bytes of raw rows strictly below the 4-token block that starts at pos_start:
// those rows are already pooled and no kernel reads them again.
inline size_t dead_bytes(uint32_t pos_start) {
    return (size_t)(pos_start / 4u) * 4u * kRowBytes;
}

// Page-aligned end offset (from the start of the raw buffer) that can be
// returned to the OS for the given dead prefix; never past the buffer end.
inline size_t release_end(size_t dead, size_t buf_length) {
    size_t end = dead > kKeepTailBytes ? (dead - kKeepTailBytes) & ~(kPageBytes - 1u) : 0u;
    if (end > buf_length) end = buf_length & ~(kPageBytes - 1u);
    return end;
}

// A write starting at write_off touches a page that was returned to the OS
// whenever it starts below the released boundary. That page must get
// MADV_FREE_REUSE before it is written again (Darwin requirement), e.g. after a
// rewind that skipped reset / restore_prompt_state and landed more than the
// resident tail back.
inline bool write_needs_reuse(size_t write_off, size_t freed) {
    return freed > 0u && write_off < freed;
}

} // namespace q4_idx_raw
