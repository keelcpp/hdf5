#pragma once

#include "internal/file_state.h"
#include "internal/object_header.h"
#include "keel/array.h"
#include "keel/result.h"
#include "keel/static_array.h"

namespace keel::hdf5::detail {

// ============================================================================
// Incremental O(1) Disk-Resident Extensible Array Writer (`EAHD`/`EAIB`/`EASB`/`EADB`)
// Matches HDF5 File Format Specification v3.0 III.H & libhdf5 `H5EAcache.c` byte-for-byte.
// ============================================================================

class ExtArrayIncrementalWriter {
public:
    struct TierDesc {
        u64 start_idx = 0u;
        u64 span = 0u;
        u64 ndblks = 0u;
        u64 nelmts_per_dblk = 0u;
        usize ptr_index = 0u;      // Index into inline dblk ptrs (`is_inline_dblk`) or sblk ptrs (`!is_inline_dblk`)
        usize pages_per_dblk = 0u; // `0` when unpaged (`nelmts_per_dblk <= page_nelmts`)
        bool is_inline_dblk = false;
    };

    explicit ExtArrayIncrementalWriter(Allocator* alloc = nullptr) noexcept;

    ExtArrayIncrementalWriter(const ExtArrayIncrementalWriter&) = delete;
    ExtArrayIncrementalWriter& operator=(const ExtArrayIncrementalWriter&) = delete;
    ExtArrayIncrementalWriter(ExtArrayIncrementalWriter&&) noexcept = default;
    ExtArrayIncrementalWriter& operator=(ExtArrayIncrementalWriter&&) noexcept = default;
    ~ExtArrayIncrementalWriter() noexcept = default;

    // Initializes a new or existing Extensible Array for `lm` (`lm.chunk_index_addr == kUndefAddr` allocates `EAHD`).
    // Updates `lm.chunk_index_addr` and `lm.ea_*` parameters on initial creation.
    [[nodiscard]] Error open_or_create(FileState& st, LayoutMessage& lm, u64 uncomp_chunk_bytes, bool is_filtered);

    [[nodiscard]] Addr header_addr() const noexcept { return m_eahd_addr; }
    [[nodiscard]] u64 max_idx_set() const noexcept { return m_max_idx_set; }
    [[nodiscard]] bool is_dirty() const noexcept {
        return m_hdr_dirty || m_ib_dirty || m_cur_sb_dirty || m_cur_unpaged_db_dirty || m_cur_page_dirty;
    }

    // Sets or overwrites element `linear_idx` in O(1) amortized/worst-case time and O(1) RAM.
    // Evicted `EADB` pages / `EASB` blocks are flushed automatically when crossing page/block boundaries.
    [[nodiscard]] Error set_chunk(FileState& st, u64 linear_idx, Addr chunk_addr, u64 nbytes, u32 filter_mask);

    // Looks up element `linear_idx` (consulting dirty in-memory buffers first, then on-disk blocks).
    [[nodiscard]] Result<bool> get_chunk(FileState& st, u64 linear_idx, Addr& out_addr, u64& out_nbytes,
                                         u32& out_filter_mask);

    // Flushes all dirty blocks in crash-atomic SWMR bottom-up order:
    // `EADB` / `EADB page` -> `EASB` -> `EAIB` -> `EAHD`.
    [[nodiscard]] Error flush(FileState& st);

private:
    void build_tier_table() noexcept;
    [[nodiscard]] usize find_tier(u64 linear_idx) const noexcept;
    void encode_entry(u8* dst, Addr chunk_addr, u64 nbytes, u32 filter_mask) const noexcept;
    void write_empty_entries(u8* dst, usize count) const noexcept;

    [[nodiscard]] Error ensure_iblock(FileState& st);
    [[nodiscard]] Error load_active_sblock(FileState& st, usize tier_idx);
    [[nodiscard]] Error flush_active_sblock(FileState& st);
    [[nodiscard]] Error flush_active_unpaged_dblock(FileState& st);
    [[nodiscard]] Error flush_active_page(FileState& st);

    [[nodiscard]] Error ensure_unpaged_dblock(FileState& st, usize tier_idx, usize dblk_in_tier, u64 blk_start_idx);
    [[nodiscard]] Error ensure_paged_dblock_page(FileState& st, usize tier_idx, usize dblk_in_tier, u64 blk_start_idx,
                                                 usize page_idx);

    Allocator* m_alloc = nullptr;

    // Header configuration (`EAHD`)
    u8 m_sizeof_addr = 8u;
    u8 m_sizeof_size = 8u;
    u8 m_client_id = 0u;
    u8 m_nbytes_w = 0u;
    u8 m_entry_sz = 8u;
    u8 m_max_nelmts_bits = 48u;
    u8 m_arr_off_w = 6u;
    u8 m_idx_blk_elmts = 4u;
    u8 m_min_dblk_elmts = 16u;
    u8 m_sup_blk_min_ptrs = 4u;
    u8 m_max_dblk_page_bits = 10u;
    u64 m_uncomp_chunk_bytes = 0u;

    // Stored header statistics
    u64 m_nsuper_blks = 0u;
    u64 m_super_blk_size = 0u;
    u64 m_ndata_blks = 0u;
    u64 m_data_blk_size = 0u;
    u64 m_max_idx_set = 0u;
    u64 m_nelmts_realized = 0u;

    Addr m_eahd_addr = kUndefAddr;
    Addr m_iblock_addr = kUndefAddr;
    bool m_hdr_dirty = false;

    // Precomputed geometry (~96 tiers cover up to 2^64 elements)
    StaticArray<TierDesc, 128> m_tiers{};
    usize m_num_tiers = 0u;
    usize m_num_inline_dblk_ptrs = 0u;
    usize m_num_sblk_ptrs = 0u;

    // Pinned Index Block (`EAIB`, ~560 bytes)
    Array<u8> m_ib_buf;
    bool m_ib_dirty = false;

    // Single active Super Block (`EASB`)
    usize m_cur_sb_tier = Limits<usize>::kMax;
    Addr m_cur_sb_addr = kUndefAddr;
    Array<u8> m_cur_sb;
    bool m_cur_sb_dirty = false;

    // Single active unpaged Data Block (`EADB`, <= 1024 entries)
    Addr m_cur_unpaged_db_addr = kUndefAddr;
    usize m_cur_unpaged_db_nelmts = 0u;
    Array<u8> m_cur_unpaged_db;
    bool m_cur_unpaged_db_dirty = false;

    // Single active Data Block Page (`1024` entries = ~8-20 KiB)
    Addr m_cur_paged_db_addr = kUndefAddr;
    usize m_cur_page_idx = Limits<usize>::kMax;
    u64 m_cur_page_file_off = kUndefAddr;
    Array<u8> m_cur_page;
    bool m_cur_page_dirty = false;
};

} // namespace keel::hdf5::detail
