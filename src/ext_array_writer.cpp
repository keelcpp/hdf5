#include "internal/ext_array_writer.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/writer_core.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

namespace {

void write_addr_raw(u8* dst, Addr addr, u8 sizeof_addr) noexcept {
    if (addr == kUndefAddr) {
        mem_set(dst, 0xFF, sizeof_addr);
        return;
    }
    if (sizeof_addr == 8u) {
        write_le64(dst, addr);
    } else {
        write_le32(dst, as<u32>(addr & 0xFFFFFFFFULL));
    }
}

[[nodiscard]] Addr read_addr_raw(const u8* src, u8 sizeof_addr) noexcept {
    if (sizeof_addr == 8u) {
        return read_le64(src);
    }
    const u32 v = read_le32(src);
    return (v == 0xFFFFFFFFu) ? kUndefAddr : as<u64>(v);
}

void write_uint_le_raw(u8* dst, u64 val, u8 width) noexcept {
    for (u8 b = 0u; b < width; ++b) {
        dst[b] = as<u8>((val >> (as<u32>(b) * 8u)) & 0xFFu);
    }
}

[[nodiscard]] u64 read_uint_le_raw(const u8* src, u8 width) noexcept {
    u64 v = 0u;
    for (u8 b = 0u; b < width; ++b) {
        v |= as<u64>(src[b]) << (as<u32>(b) * 8u);
    }
    return v;
}

[[nodiscard]] bool bitmap_test_msb(const u8* bitmap, usize bit_idx) noexcept {
    return (bitmap[bit_idx >> 3u] & as<u8>(0x80u >> (bit_idx & 7u))) != 0u;
}

void bitmap_set_msb(u8* bitmap, usize bit_idx) noexcept {
    bitmap[bit_idx >> 3u] |= as<u8>(0x80u >> (bit_idx & 7u));
}

} // namespace

ExtArrayIncrementalWriter::ExtArrayIncrementalWriter(Allocator* alloc) noexcept
    : m_alloc(resolve_alloc(alloc)),
      m_ib_buf(resolve_alloc(alloc)),
      m_cur_sb(resolve_alloc(alloc)),
      m_cur_unpaged_db(resolve_alloc(alloc)),
      m_cur_page(resolve_alloc(alloc)) {}

void ExtArrayIncrementalWriter::build_tier_table() noexcept {
    const u64 max_cap = (m_max_nelmts_bits >= 64u) ? Limits<u64>::kMax : (u64{1u} << m_max_nelmts_bits);
    const u64 page_nelmts = (m_max_dblk_page_bits > 0u) ? (u64{1u} << m_max_dblk_page_bits) : Limits<u64>::kMax;

    u64 covered = m_idx_blk_elmts;
    usize inline_ptrs = 0u;
    usize sblk_ptrs = 0u;
    usize s = 0u;

    while (covered < max_cap && s < m_tiers.size()) {
        const u64 ndblks = u64{1u} << (s / 2u);
        const u64 nelmts = as<u64>(m_min_dblk_elmts) << ((s + 1u) / 2u);

        TierDesc td{};
        td.start_idx = covered;
        u64 span = 0u;
        if (!mul_u64(ndblks, nelmts, span)) {
            span = max_cap - covered;
        }
        td.span = span;
        td.ndblks = ndblks;
        td.nelmts_per_dblk = nelmts;
        td.pages_per_dblk = (nelmts > page_nelmts) ? as<usize>(nelmts / page_nelmts) : 0u;
        if (ndblks < m_sup_blk_min_ptrs) {
            td.is_inline_dblk = true;
            td.ptr_index = inline_ptrs;
            inline_ptrs += as<usize>(ndblks);
        } else {
            td.is_inline_dblk = false;
            td.ptr_index = sblk_ptrs;
            ++sblk_ptrs;
        }
        m_tiers[s] = td;

        if (!add_u64(covered, span, covered)) {
            covered = max_cap;
        }
        ++s;
    }

    m_num_tiers = s;
    m_num_inline_dblk_ptrs = inline_ptrs;
    m_num_sblk_ptrs = sblk_ptrs;
}

usize ExtArrayIncrementalWriter::find_tier(u64 linear_idx) const noexcept {
    usize lo = 0u;
    usize hi = m_num_tiers;
    while (lo < hi) {
        const usize mid = lo + (hi - lo) / 2u;
        const TierDesc& td = m_tiers[mid];
        u64 end_excl = 0u;
        if (!add_u64(td.start_idx, td.span, end_excl)) end_excl = Limits<u64>::kMax;
        if (linear_idx < td.start_idx) {
            hi = mid;
        } else if (linear_idx >= end_excl) {
            lo = mid + 1u;
        } else {
            return mid;
        }
    }
    return m_num_tiers;
}

void ExtArrayIncrementalWriter::encode_entry(u8* dst, Addr chunk_addr, u64 nbytes, u32 filter_mask) const noexcept {
    write_addr_raw(dst, chunk_addr, m_sizeof_addr);
    if (m_client_id == 1u) {
        if (chunk_addr == kUndefAddr) {
            mem_set(dst + m_sizeof_addr, 0, as<usize>(m_nbytes_w) + 4u);
        } else {
            write_uint_le_raw(dst + m_sizeof_addr, nbytes, m_nbytes_w);
            write_le32(dst + m_sizeof_addr + m_nbytes_w, filter_mask);
        }
    }
}

void ExtArrayIncrementalWriter::write_empty_entries(u8* dst, usize count) const noexcept {
    for (usize i = 0u; i < count; ++i) {
        encode_entry(dst + i * m_entry_sz, kUndefAddr, 0u, 0u);
    }
}

Error ExtArrayIncrementalWriter::open_or_create(FileState& st, LayoutMessage& lm, u64 uncomp_chunk_bytes,
                                                bool is_filtered) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};

    m_sizeof_addr = st.sb.sizeof_addr;
    m_sizeof_size = st.sb.sizeof_size;
    m_uncomp_chunk_bytes = uncomp_chunk_bytes;
    m_client_id = is_filtered ? 1u : 0u;
    m_nbytes_w = is_filtered ? min(u8{8u}, as<u8>(1u + min_uint_bytes_exact(uncomp_chunk_bytes))) : 0u;
    m_entry_sz = as<u8>(m_sizeof_addr + (is_filtered ? (m_nbytes_w + 4u) : 0u));

    const usize eahd_len = 12u + 6u * as<usize>(m_sizeof_size) + as<usize>(m_sizeof_addr) + 4u;

    if (lm.chunk_index_addr == kUndefAddr) {
        m_max_nelmts_bits = (lm.ea_max_nelmts_bits != 0u) ? lm.ea_max_nelmts_bits
                                                          : ((m_sizeof_size >= 8u) ? u8{48u} : u8{32u});
        m_idx_blk_elmts = (lm.ea_idx_blk_elmts != 0u) ? lm.ea_idx_blk_elmts : 4u;
        m_min_dblk_elmts = (lm.ea_data_blk_min_elmts != 0u) ? lm.ea_data_blk_min_elmts : 16u;
        m_sup_blk_min_ptrs = (lm.ea_sup_blk_min_data_ptrs != 0u) ? lm.ea_sup_blk_min_data_ptrs : 4u;
        m_max_dblk_page_bits = (lm.ea_max_data_blk_page_bits != 0u) ? lm.ea_max_data_blk_page_bits : 10u;
        m_arr_off_w = as<u8>((m_max_nelmts_bits + 7u) / 8u);

        lm.version = 4u;
        lm.chunk_index_type = ChunkIndexType::ExtensibleArray;
        lm.ea_max_nelmts_bits = m_max_nelmts_bits;
        lm.ea_idx_blk_elmts = m_idx_blk_elmts;
        lm.ea_data_blk_min_elmts = m_min_dblk_elmts;
        lm.ea_sup_blk_min_data_ptrs = m_sup_blk_min_ptrs;
        lm.ea_max_data_blk_page_bits = m_max_dblk_page_bits;

        m_nsuper_blks = 0u;
        m_super_blk_size = 0u;
        m_ndata_blks = 0u;
        m_data_blk_size = 0u;
        m_max_idx_set = 0u;
        m_nelmts_realized = 0u;
        m_iblock_addr = kUndefAddr;

        build_tier_table();

        KEEL_TRY_ASSIGN(m_eahd_addr, st.alloc_space(as<u64>(eahd_len)));
        lm.chunk_index_addr = m_eahd_addr;
        m_hdr_dirty = true;
        KEEL_TRY(flush(st));
    } else {
        m_eahd_addr = lm.chunk_index_addr;
        KEEL_TRY_ASSIGN(const u64 eahd_off, st.sb.to_file_offset(m_eahd_addr));
        u8 eahd_buf[96] = {};
        KEEL_TRY(st.reader().read_exact(eahd_off, MutByteRef(eahd_buf, eahd_len)));
        if (!mem_eq(eahd_buf, "EAHD", 4u) || eahd_buf[4] != 0u) return Error{ErrorCode::InvalidData, 0};
        if (lookup3_checksum(ByteRef(eahd_buf, eahd_len - 4u)) != read_le32(eahd_buf + eahd_len - 4u)) {
            return Error{ErrorCode::VerificationFailed, 0};
        }

        BinaryCursor hcur(ByteRef(eahd_buf, eahd_len - 4u), 5u);
        KEEL_TRY_ASSIGN(m_client_id, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_entry_sz, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_max_nelmts_bits, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_idx_blk_elmts, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_min_dblk_elmts, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_sup_blk_min_ptrs, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_max_dblk_page_bits, hcur.read_u8());
        KEEL_TRY_ASSIGN(m_nsuper_blks, hcur.read_len(m_sizeof_size));
        KEEL_TRY_ASSIGN(m_super_blk_size, hcur.read_len(m_sizeof_size));
        KEEL_TRY_ASSIGN(m_ndata_blks, hcur.read_len(m_sizeof_size));
        KEEL_TRY_ASSIGN(m_data_blk_size, hcur.read_len(m_sizeof_size));
        KEEL_TRY_ASSIGN(m_max_idx_set, hcur.read_len(m_sizeof_size));
        KEEL_TRY_ASSIGN(m_nelmts_realized, hcur.read_len(m_sizeof_size));
        KEEL_TRY_ASSIGN(m_iblock_addr, hcur.read_addr(m_sizeof_addr));

        if (m_entry_sz < m_sizeof_addr) return Error{ErrorCode::InvalidData, 0};
        m_nbytes_w = (m_client_id == 1u) ? as<u8>(m_entry_sz - m_sizeof_addr - 4u) : 0u;
        m_arr_off_w = as<u8>((m_max_nelmts_bits + 7u) / 8u);
        m_hdr_dirty = false;

        build_tier_table();
        if (m_iblock_addr != kUndefAddr) {
            KEEL_TRY(ensure_iblock(st));
        }
    }

    // Pre-reserve steady-state working buffers from exact index parameters
    const usize ib_len = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_idx_blk_elmts) * as<usize>(m_entry_sz) +
                         (m_num_inline_dblk_ptrs + m_num_sblk_ptrs) * as<usize>(m_sizeof_addr) + 4u;
    m_ib_buf.reserve(ib_len);
    const usize page_nelmts = usize{1u} << m_max_dblk_page_bits;
    m_cur_unpaged_db.reserve(6u + m_sizeof_addr + m_arr_off_w + page_nelmts * m_entry_sz + 4u);
    m_cur_page.reserve(page_nelmts * m_entry_sz + 4u);
    usize init_sb_cap = 0u;
    for (usize t = 0u; t < m_num_tiers && t < 16u; ++t) {
        if (!m_tiers[t].is_inline_dblk) {
            const usize bm = (m_tiers[t].pages_per_dblk > 0u) ? ((m_tiers[t].pages_per_dblk + 7u) / 8u) : 0u;
            init_sb_cap = max(init_sb_cap, 6u + m_sizeof_addr + m_arr_off_w +
                                               as<usize>(m_tiers[t].ndblks) * (bm + m_sizeof_addr) + 4u);
        }
    }
    if (init_sb_cap > 0u) m_cur_sb.reserve(init_sb_cap);
    return Error::ok();
}

Error ExtArrayIncrementalWriter::ensure_iblock(FileState& st) {
    if (!m_ib_buf.empty()) return Error::ok();

    const usize ib_prefix = 6u + as<usize>(m_sizeof_addr);
    const usize ptr_cnt = m_num_inline_dblk_ptrs + m_num_sblk_ptrs;
    const usize ib_len =
        ib_prefix + as<usize>(m_idx_blk_elmts) * as<usize>(m_entry_sz) + ptr_cnt * as<usize>(m_sizeof_addr) + 4u;

    if (m_iblock_addr == kUndefAddr) {
        KEEL_TRY_ASSIGN(m_iblock_addr, st.alloc_space(as<u64>(ib_len)));
        m_ib_buf.resize(ib_len, 0u);
        mem_copy(m_ib_buf.data(), "EAIB", 4u);
        m_ib_buf[4] = 0u;
        m_ib_buf[5] = m_client_id;
        write_addr_raw(m_ib_buf.data() + 6u, m_eahd_addr, m_sizeof_addr);
        write_empty_entries(m_ib_buf.data() + ib_prefix, m_idx_blk_elmts);
        u8* ptrs = m_ib_buf.data() + ib_prefix + as<usize>(m_idx_blk_elmts) * as<usize>(m_entry_sz);
        for (usize i = 0u; i < ptr_cnt; ++i) {
            write_addr_raw(ptrs + i * m_sizeof_addr, kUndefAddr, m_sizeof_addr);
        }
        m_nelmts_realized += m_idx_blk_elmts;
        m_ib_dirty = true;
        m_hdr_dirty = true;
        return Error::ok();
    }

    KEEL_TRY_ASSIGN(const u64 ib_off, st.sb.to_file_offset(m_iblock_addr));
    m_ib_buf.resize(ib_len);
    KEEL_TRY(st.reader().read_exact(ib_off, m_ib_buf.as_mut_ref()));
    if (!mem_eq(m_ib_buf.data(), "EAIB", 4u) || m_ib_buf[4] != 0u || m_ib_buf[5] != m_client_id) {
        return Error{ErrorCode::InvalidData, 0};
    }
    if (lookup3_checksum(ByteRef(m_ib_buf.data(), ib_len - 4u)) != read_le32(m_ib_buf.data() + ib_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }
    m_ib_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::flush_active_unpaged_dblock(FileState& st) {
    if (!m_cur_unpaged_db_dirty || m_cur_unpaged_db_addr == kUndefAddr || m_cur_unpaged_db.empty()) {
        return Error::ok();
    }
    const usize n = m_cur_unpaged_db.size();
    write_le32(m_cur_unpaged_db.data() + n - 4u, lookup3_checksum(ByteRef(m_cur_unpaged_db.data(), n - 4u)));
    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(m_cur_unpaged_db_addr));
    KEEL_TRY(st.store->write_at(foff, m_cur_unpaged_db.as_ref()));
    m_cur_unpaged_db_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::flush_active_page(FileState& st) {
    if (!m_cur_page_dirty || m_cur_page_file_off == kUndefAddr || m_cur_page.empty()) {
        return Error::ok();
    }
    const usize n = m_cur_page.size();
    write_le32(m_cur_page.data() + n - 4u, lookup3_checksum(ByteRef(m_cur_page.data(), n - 4u)));
    KEEL_TRY(st.store->write_at(m_cur_page_file_off, m_cur_page.as_ref()));
    m_cur_page_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::flush_active_sblock(FileState& st) {
    if (!m_cur_sb_dirty || m_cur_sb_addr == kUndefAddr || m_cur_sb.empty()) {
        return Error::ok();
    }
    const usize n = m_cur_sb.size();
    write_le32(m_cur_sb.data() + n - 4u, lookup3_checksum(ByteRef(m_cur_sb.data(), n - 4u)));
    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(m_cur_sb_addr));
    KEEL_TRY(st.store->write_at(foff, m_cur_sb.as_ref()));
    m_cur_sb_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::load_active_sblock(FileState& st, usize tier_idx) {
    if (m_cur_sb_tier == tier_idx && m_cur_sb_addr != kUndefAddr && !m_cur_sb.empty()) {
        return Error::ok();
    }
    KEEL_TRY(flush_active_page(st));
    KEEL_TRY(flush_active_unpaged_dblock(st));
    KEEL_TRY(flush_active_sblock(st));

    const TierDesc& td = m_tiers[tier_idx];
    const usize ib_prefix = 6u + as<usize>(m_sizeof_addr);
    const usize ptrs_off = ib_prefix + as<usize>(m_idx_blk_elmts) * as<usize>(m_entry_sz);
    const usize sp_pos = ptrs_off + (m_num_inline_dblk_ptrs + td.ptr_index) * as<usize>(m_sizeof_addr);

    Addr sb_addr = read_addr_raw(m_ib_buf.data() + sp_pos, m_sizeof_addr);
    const usize sb_bitmap_per_dblk = (td.pages_per_dblk > 0u) ? ((td.pages_per_dblk + 7u) / 8u) : 0u;
    const usize easb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
    const usize easb_len = easb_prefix + as<usize>(td.ndblks) * sb_bitmap_per_dblk +
                           as<usize>(td.ndblks) * as<usize>(m_sizeof_addr) + 4u;

    if (sb_addr == kUndefAddr) {
        KEEL_TRY_ASSIGN(sb_addr, st.alloc_space(as<u64>(easb_len)));
        write_addr_raw(m_ib_buf.data() + sp_pos, sb_addr, m_sizeof_addr);
        m_ib_dirty = true;

        ++m_nsuper_blks;
        m_super_blk_size += as<u64>(easb_len);
        m_hdr_dirty = true;

        m_cur_sb.resize(easb_len);
        mem_set(m_cur_sb.data(), 0, easb_len);
        mem_copy(m_cur_sb.data(), "EASB", 4u);
        m_cur_sb[4] = 0u;
        m_cur_sb[5] = m_client_id;
        write_addr_raw(m_cur_sb.data() + 6u, m_eahd_addr, m_sizeof_addr);
        write_uint_le_raw(m_cur_sb.data() + 6u + m_sizeof_addr, td.start_idx, m_arr_off_w);

        u8* dblk_ptrs = m_cur_sb.data() + easb_prefix + as<usize>(td.ndblks) * sb_bitmap_per_dblk;
        for (u64 i = 0u; i < td.ndblks; ++i) {
            write_addr_raw(dblk_ptrs + as<usize>(i) * m_sizeof_addr, kUndefAddr, m_sizeof_addr);
        }

        m_cur_sb_tier = tier_idx;
        m_cur_sb_addr = sb_addr;
        m_cur_sb_dirty = true;
        return Error::ok();
    }

    KEEL_TRY_ASSIGN(const u64 sb_off, st.sb.to_file_offset(sb_addr));
    m_cur_sb.resize(easb_len);
    KEEL_TRY(st.reader().read_exact(sb_off, m_cur_sb.as_mut_ref()));
    if (!mem_eq(m_cur_sb.data(), "EASB", 4u) || m_cur_sb[4] != 0u || m_cur_sb[5] != m_client_id) {
        return Error{ErrorCode::InvalidData, 0};
    }
    if (lookup3_checksum(ByteRef(m_cur_sb.data(), easb_len - 4u)) != read_le32(m_cur_sb.data() + easb_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }
    m_cur_sb_tier = tier_idx;
    m_cur_sb_addr = sb_addr;
    m_cur_sb_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::ensure_unpaged_dblock(FileState& st, usize tier_idx, usize dblk_in_tier,
                                                       u64 blk_start_idx) {
    const TierDesc& td = m_tiers[tier_idx];
    const usize ib_prefix = 6u + as<usize>(m_sizeof_addr);
    const usize ptrs_off = ib_prefix + as<usize>(m_idx_blk_elmts) * as<usize>(m_entry_sz);

    u8* ptr_slot = nullptr;
    if (td.is_inline_dblk) {
        ptr_slot = m_ib_buf.data() + ptrs_off + (td.ptr_index + dblk_in_tier) * as<usize>(m_sizeof_addr);
    } else {
        KEEL_TRY(load_active_sblock(st, tier_idx));
        const usize easb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
        ptr_slot = m_cur_sb.data() + easb_prefix + dblk_in_tier * as<usize>(m_sizeof_addr);
    }

    Addr dblk_addr = read_addr_raw(ptr_slot, m_sizeof_addr);
    if (dblk_addr != kUndefAddr && m_cur_unpaged_db_addr == dblk_addr && !m_cur_unpaged_db.empty()) {
        return Error::ok();
    }

    KEEL_TRY(flush_active_unpaged_dblock(st));

    const usize nelmts = as<usize>(td.nelmts_per_dblk);
    const usize eadb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
    const usize eadb_len = eadb_prefix + nelmts * as<usize>(m_entry_sz) + 4u;

    if (dblk_addr == kUndefAddr) {
        KEEL_TRY_ASSIGN(dblk_addr, st.alloc_space(as<u64>(eadb_len)));
        // Note: `load_active_sblock` did not run after `ptr_slot` was computed, and `m_ib_buf`/`m_cur_sb` did not resize.
        write_addr_raw(ptr_slot, dblk_addr, m_sizeof_addr);
        if (td.is_inline_dblk) {
            m_ib_dirty = true;
        } else {
            m_cur_sb_dirty = true;
        }

        ++m_ndata_blks;
        m_data_blk_size += as<u64>(eadb_len);
        m_nelmts_realized += td.nelmts_per_dblk;
        m_hdr_dirty = true;

        m_cur_unpaged_db.resize(eadb_len);
        mem_copy(m_cur_unpaged_db.data(), "EADB", 4u);
        m_cur_unpaged_db[4] = 0u;
        m_cur_unpaged_db[5] = m_client_id;
        write_addr_raw(m_cur_unpaged_db.data() + 6u, m_eahd_addr, m_sizeof_addr);
        write_uint_le_raw(m_cur_unpaged_db.data() + 6u + m_sizeof_addr, blk_start_idx, m_arr_off_w);
        write_empty_entries(m_cur_unpaged_db.data() + eadb_prefix, nelmts);
        write_le32(m_cur_unpaged_db.data() + eadb_len - 4u, 0u);

        m_cur_unpaged_db_addr = dblk_addr;
        m_cur_unpaged_db_nelmts = nelmts;
        m_cur_unpaged_db_dirty = true;
        return Error::ok();
    }

    KEEL_TRY_ASSIGN(const u64 db_off, st.sb.to_file_offset(dblk_addr));
    m_cur_unpaged_db.resize(eadb_len);
    KEEL_TRY(st.reader().read_exact(db_off, m_cur_unpaged_db.as_mut_ref()));
    if (!mem_eq(m_cur_unpaged_db.data(), "EADB", 4u) || m_cur_unpaged_db[4] != 0u ||
        m_cur_unpaged_db[5] != m_client_id) {
        return Error{ErrorCode::InvalidData, 0};
    }
    if (lookup3_checksum(ByteRef(m_cur_unpaged_db.data(), eadb_len - 4u)) !=
        read_le32(m_cur_unpaged_db.data() + eadb_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }
    m_cur_unpaged_db_addr = dblk_addr;
    m_cur_unpaged_db_nelmts = nelmts;
    m_cur_unpaged_db_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::ensure_paged_dblock_page(FileState& st, usize tier_idx, usize dblk_in_tier,
                                                          u64 blk_start_idx, usize page_idx) {
    KEEL_TRY(load_active_sblock(st, tier_idx));
    const TierDesc& td = m_tiers[tier_idx];

    const usize sb_bitmap_per_dblk = (td.pages_per_dblk + 7u) / 8u;
    const usize easb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
    const usize dblk_addrs_off = easb_prefix + as<usize>(td.ndblks) * sb_bitmap_per_dblk;

    u8* bitmap_ptr = m_cur_sb.data() + easb_prefix + dblk_in_tier * sb_bitmap_per_dblk;
    u8* addr_slot = m_cur_sb.data() + dblk_addrs_off + dblk_in_tier * as<usize>(m_sizeof_addr);
    Addr dblk_addr = read_addr_raw(addr_slot, m_sizeof_addr);

    const usize page_nelmts = usize{1u} << m_max_dblk_page_bits;
    const usize page_disk_len = page_nelmts * as<usize>(m_entry_sz) + 4u;
    const usize eadb_hdr_len = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w) + 4u;

    if (dblk_addr == kUndefAddr) {
        const u64 total_dblk_bytes =
            as<u64>(eadb_hdr_len) + as<u64>(td.pages_per_dblk) * as<u64>(page_disk_len);
        KEEL_TRY_ASSIGN(dblk_addr, st.alloc_space(total_dblk_bytes));

        // Write the fixed 20-24B paged `EADB` header once upon block creation
        u8 eadb_hdr[32] = {};
        mem_copy(eadb_hdr, "EADB", 4u);
        eadb_hdr[4] = 0u;
        eadb_hdr[5] = m_client_id;
        write_addr_raw(eadb_hdr + 6u, m_eahd_addr, m_sizeof_addr);
        write_uint_le_raw(eadb_hdr + 6u + m_sizeof_addr, blk_start_idx, m_arr_off_w);
        write_le32(eadb_hdr + eadb_hdr_len - 4u, lookup3_checksum(ByteRef(eadb_hdr, eadb_hdr_len - 4u)));
        KEEL_TRY_ASSIGN(const u64 hdr_foff, st.sb.to_file_offset(dblk_addr));
        KEEL_TRY(st.store->write_at(hdr_foff, ByteRef(eadb_hdr, eadb_hdr_len)));

        write_addr_raw(addr_slot, dblk_addr, m_sizeof_addr);
        m_cur_sb_dirty = true;

        ++m_ndata_blks;
        m_data_blk_size += total_dblk_bytes;
        m_nelmts_realized += td.nelmts_per_dblk;
        m_hdr_dirty = true;
    }

    if (m_cur_paged_db_addr == dblk_addr && m_cur_page_idx == page_idx && !m_cur_page.empty()) {
        return Error::ok();
    }

    KEEL_TRY(flush_active_page(st));

    KEEL_TRY_ASSIGN(const u64 dblk_foff, st.sb.to_file_offset(dblk_addr));
    const u64 page_foff = dblk_foff + as<u64>(eadb_hdr_len) + as<u64>(page_idx) * as<u64>(page_disk_len);

    if (!bitmap_test_msb(bitmap_ptr, page_idx)) {
        bitmap_set_msb(bitmap_ptr, page_idx);
        m_cur_sb_dirty = true;

        m_cur_page.resize(page_disk_len);
        write_empty_entries(m_cur_page.data(), page_nelmts);
        write_le32(m_cur_page.data() + page_disk_len - 4u, 0u);

        m_cur_paged_db_addr = dblk_addr;
        m_cur_page_idx = page_idx;
        m_cur_page_file_off = page_foff;
        m_cur_page_dirty = true;
        return Error::ok();
    }

    m_cur_page.resize(page_disk_len);
    KEEL_TRY(st.reader().read_exact(page_foff, m_cur_page.as_mut_ref()));
    if (lookup3_checksum(ByteRef(m_cur_page.data(), page_disk_len - 4u)) !=
        read_le32(m_cur_page.data() + page_disk_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }
    m_cur_paged_db_addr = dblk_addr;
    m_cur_page_idx = page_idx;
    m_cur_page_file_off = page_foff;
    m_cur_page_dirty = false;
    return Error::ok();
}

Error ExtArrayIncrementalWriter::set_chunk(FileState& st, u64 linear_idx, Addr chunk_addr, u64 nbytes,
                                           u32 filter_mask) {
    const u64 max_cap = (m_max_nelmts_bits >= 64u) ? Limits<u64>::kMax : (u64{1u} << m_max_nelmts_bits);
    if (linear_idx >= max_cap) return Error{ErrorCode::OutOfRange, 0};

    KEEL_TRY(ensure_iblock(st));

    if (linear_idx < m_idx_blk_elmts) {
        const usize ib_prefix = 6u + as<usize>(m_sizeof_addr);
        encode_entry(m_ib_buf.data() + ib_prefix + as<usize>(linear_idx) * as<usize>(m_entry_sz), chunk_addr, nbytes,
                     filter_mask);
        m_ib_dirty = true;
    } else {
        const usize tier_idx = find_tier(linear_idx);
        if (tier_idx >= m_num_tiers) return Error{ErrorCode::OutOfRange, 0};
        const TierDesc& td = m_tiers[tier_idx];
        const u64 rem = linear_idx - td.start_idx;
        const usize dblk_in_tier = as<usize>(rem / td.nelmts_per_dblk);
        const usize idx_in_dblk = as<usize>(rem % td.nelmts_per_dblk);
        const u64 blk_start_idx = td.start_idx + as<u64>(dblk_in_tier) * td.nelmts_per_dblk;

        if (td.pages_per_dblk == 0u) {
            KEEL_TRY(ensure_unpaged_dblock(st, tier_idx, dblk_in_tier, blk_start_idx));
            const usize eadb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
            encode_entry(m_cur_unpaged_db.data() + eadb_prefix + idx_in_dblk * as<usize>(m_entry_sz), chunk_addr,
                         nbytes, filter_mask);
            m_cur_unpaged_db_dirty = true;
        } else {
            const usize page_nelmts = usize{1u} << m_max_dblk_page_bits;
            const usize page_idx = idx_in_dblk / page_nelmts;
            const usize in_page = idx_in_dblk % page_nelmts;
            KEEL_TRY(ensure_paged_dblock_page(st, tier_idx, dblk_in_tier, blk_start_idx, page_idx));
            encode_entry(m_cur_page.data() + in_page * as<usize>(m_entry_sz), chunk_addr, nbytes, filter_mask);
            m_cur_page_dirty = true;
        }
    }

    if (linear_idx + 1u > m_max_idx_set) {
        m_max_idx_set = linear_idx + 1u;
        m_hdr_dirty = true;
    }
    return Error::ok();
}

Result<bool> ExtArrayIncrementalWriter::get_chunk(FileState& st, u64 linear_idx, Addr& out_addr, u64& out_nbytes,
                                                  u32& out_filter_mask) {
    if (linear_idx >= m_max_idx_set || m_iblock_addr == kUndefAddr) return false;
    KEEL_TRY(ensure_iblock(st));

    auto decode_at = [&](const u8* p) noexcept -> bool {
        out_addr = read_addr_raw(p, m_sizeof_addr);
        if (out_addr == kUndefAddr) return false;
        if (m_client_id == 1u) {
            out_nbytes = read_uint_le_raw(p + m_sizeof_addr, m_nbytes_w);
            out_filter_mask = read_le32(p + m_sizeof_addr + m_nbytes_w);
        } else {
            out_nbytes = m_uncomp_chunk_bytes;
            out_filter_mask = 0u;
        }
        return true;
    };

    if (linear_idx < m_idx_blk_elmts) {
        const usize ib_prefix = 6u + as<usize>(m_sizeof_addr);
        return decode_at(m_ib_buf.data() + ib_prefix + as<usize>(linear_idx) * as<usize>(m_entry_sz));
    }

    const usize tier_idx = find_tier(linear_idx);
    if (tier_idx >= m_num_tiers) return false;
    const TierDesc& td = m_tiers[tier_idx];
    const u64 rem = linear_idx - td.start_idx;
    const usize dblk_in_tier = as<usize>(rem / td.nelmts_per_dblk);
    const usize idx_in_dblk = as<usize>(rem % td.nelmts_per_dblk);
    const u64 blk_start_idx = td.start_idx + as<u64>(dblk_in_tier) * td.nelmts_per_dblk;

    const usize ib_prefix = 6u + as<usize>(m_sizeof_addr);
    const usize ptrs_off = ib_prefix + as<usize>(m_idx_blk_elmts) * as<usize>(m_entry_sz);

    if (td.pages_per_dblk == 0u) {
        Addr dblk_addr = kUndefAddr;
        if (td.is_inline_dblk) {
            dblk_addr = read_addr_raw(m_ib_buf.data() + ptrs_off + (td.ptr_index + dblk_in_tier) * m_sizeof_addr,
                                      m_sizeof_addr);
        } else {
            const Addr sb_addr = read_addr_raw(
                m_ib_buf.data() + ptrs_off + (m_num_inline_dblk_ptrs + td.ptr_index) * m_sizeof_addr, m_sizeof_addr);
            if (sb_addr == kUndefAddr) return false;
            KEEL_TRY(load_active_sblock(st, tier_idx));
            const usize easb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
            dblk_addr = read_addr_raw(m_cur_sb.data() + easb_prefix + dblk_in_tier * m_sizeof_addr, m_sizeof_addr);
        }
        if (dblk_addr == kUndefAddr) return false;
        KEEL_TRY(ensure_unpaged_dblock(st, tier_idx, dblk_in_tier, blk_start_idx));
        const usize eadb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
        return decode_at(m_cur_unpaged_db.data() + eadb_prefix + idx_in_dblk * as<usize>(m_entry_sz));
    }

    const Addr sb_addr = read_addr_raw(
        m_ib_buf.data() + ptrs_off + (m_num_inline_dblk_ptrs + td.ptr_index) * m_sizeof_addr, m_sizeof_addr);
    if (sb_addr == kUndefAddr) return false;
    KEEL_TRY(load_active_sblock(st, tier_idx));

    const usize sb_bitmap_per_dblk = (td.pages_per_dblk + 7u) / 8u;
    const usize easb_prefix = 6u + as<usize>(m_sizeof_addr) + as<usize>(m_arr_off_w);
    const usize dblk_addrs_off = easb_prefix + as<usize>(td.ndblks) * sb_bitmap_per_dblk;
    const u8* bitmap_ptr = m_cur_sb.data() + easb_prefix + dblk_in_tier * sb_bitmap_per_dblk;
    const Addr dblk_addr =
        read_addr_raw(m_cur_sb.data() + dblk_addrs_off + dblk_in_tier * m_sizeof_addr, m_sizeof_addr);
    if (dblk_addr == kUndefAddr) return false;

    const usize page_nelmts = usize{1u} << m_max_dblk_page_bits;
    const usize page_idx = idx_in_dblk / page_nelmts;
    const usize in_page = idx_in_dblk % page_nelmts;
    if (!bitmap_test_msb(bitmap_ptr, page_idx)) return false;

    KEEL_TRY(ensure_paged_dblock_page(st, tier_idx, dblk_in_tier, blk_start_idx, page_idx));
    return decode_at(m_cur_page.data() + in_page * as<usize>(m_entry_sz));
}

Error ExtArrayIncrementalWriter::flush(FileState& st) {
    // Crash-safe SWMR bottom-up flush ordering:
    // 1. Data Block Page / Unpaged Data Block
    // 2. Super Block (`EASB`)
    // 3. Index Block (`EAIB`)
    // 4. Extensible Array Header (`EAHD`)
    KEEL_TRY(flush_active_page(st));
    KEEL_TRY(flush_active_unpaged_dblock(st));
    KEEL_TRY(flush_active_sblock(st));

    if (m_ib_dirty && m_iblock_addr != kUndefAddr && !m_ib_buf.empty()) {
        const usize n = m_ib_buf.size();
        write_le32(m_ib_buf.data() + n - 4u, lookup3_checksum(ByteRef(m_ib_buf.data(), n - 4u)));
        KEEL_TRY_ASSIGN(const u64 ib_off, st.sb.to_file_offset(m_iblock_addr));
        KEEL_TRY(st.store->write_at(ib_off, m_ib_buf.as_ref()));
        m_ib_dirty = false;
    }

    if (m_hdr_dirty && m_eahd_addr != kUndefAddr) {
        u8 hdr_raw[96] = {};
        usize p = 0u;
        mem_copy(hdr_raw + p, "EAHD", 4u);
        p += 4u;
        hdr_raw[p++] = 0u;
        hdr_raw[p++] = m_client_id;
        hdr_raw[p++] = m_entry_sz;
        hdr_raw[p++] = m_max_nelmts_bits;
        hdr_raw[p++] = m_idx_blk_elmts;
        hdr_raw[p++] = m_min_dblk_elmts;
        hdr_raw[p++] = m_sup_blk_min_ptrs;
        hdr_raw[p++] = m_max_dblk_page_bits;

        write_uint_le_raw(hdr_raw + p, m_nsuper_blks, m_sizeof_size);
        p += m_sizeof_size;
        write_uint_le_raw(hdr_raw + p, m_super_blk_size, m_sizeof_size);
        p += m_sizeof_size;
        write_uint_le_raw(hdr_raw + p, m_ndata_blks, m_sizeof_size);
        p += m_sizeof_size;
        write_uint_le_raw(hdr_raw + p, m_data_blk_size, m_sizeof_size);
        p += m_sizeof_size;
        write_uint_le_raw(hdr_raw + p, m_max_idx_set, m_sizeof_size);
        p += m_sizeof_size;
        write_uint_le_raw(hdr_raw + p, m_nelmts_realized, m_sizeof_size);
        p += m_sizeof_size;

        write_addr_raw(hdr_raw + p, m_iblock_addr, m_sizeof_addr);
        p += m_sizeof_addr;

        write_le32(hdr_raw + p, lookup3_checksum(ByteRef(hdr_raw, p)));
        p += 4u;

        KEEL_TRY_ASSIGN(const u64 eahd_off, st.sb.to_file_offset(m_eahd_addr));
        KEEL_TRY(st.store->write_at(eahd_off, ByteRef(hdr_raw, p)));
        m_hdr_dirty = false;
    }

    return Error::ok();
}

Result<Addr> write_extensible_array_chunk_index(FileState& st, ArrayRef<u64> fixed_max_dims, ArrayRef<u64> chunk_dims,
                                                u64 uncomp_chunk_bytes, bool is_filtered,
                                                ArrayRef<ChunkRecord> chunks) {
    const usize rank = chunk_dims.size();
    if (rank == 0u || fixed_max_dims.size() != rank) return Error{ErrorCode::InvalidArgument, 0};

    // Compute fixed inner grid multipliers (`d = 1 .. rank - 1`) for row-major chunk linearization
    ArenaTemp scratch = get_scratch(st.alloc);
    SmallArray<u64, 4> inner_grid(scratch.allocator());
    inner_grid.resize(rank, 1u);
    for (usize d = 1u; d < rank; ++d) {
        if (chunk_dims[d] == 0u || fixed_max_dims[d] == kUnlimitedDim) return Error{ErrorCode::InvalidArgument, 0};
        inner_grid[d] = (fixed_max_dims[d] == 0u) ? 1u : ((fixed_max_dims[d] - 1u) / chunk_dims[d] + 1u);
    }

    LayoutMessage lm(scratch.allocator());
    lm.version = 4u;
    lm.layout_class = LayoutClass::Chunked;
    lm.chunk_index_type = ChunkIndexType::ExtensibleArray;

    ExtArrayIncrementalWriter writer(scratch.allocator());
    KEEL_TRY(writer.open_or_create(st, lm, uncomp_chunk_bytes, is_filtered));

    for (usize i = 0u; i < chunks.size(); ++i) {
        const ChunkRecord& cr = chunks[i];
        u64 lin = cr.elem_offset[0] / chunk_dims[0];
        for (usize d = 1u; d < rank; ++d) {
            lin = lin * inner_grid[d] + (cr.elem_offset[d] / chunk_dims[d]);
        }
        KEEL_TRY(writer.set_chunk(st, lin, cr.chunk_addr, cr.nbytes, cr.filter_mask));
    }
    KEEL_TRY(writer.flush(st));
    return writer.header_addr();
}

} // namespace keel::hdf5::detail
