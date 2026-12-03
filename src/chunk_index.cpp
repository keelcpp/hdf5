#include "internal/chunk_index.h"

#include "internal/binary_io.h"
#include "internal/btree_v2.h"
#include "internal/checksum.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

namespace {

[[nodiscard]] u64 ceil_div_u64(u64 a, u64 b) noexcept {
    return (b == 0u || a == 0u) ? 0u : ((a - 1u) / b + 1u);
}

[[nodiscard]] bool page_bitmap_is_set(ByteRef bitmap, usize page_idx) noexcept {
    const usize byte_idx = page_idx >> 3u;
    if (byte_idx >= bitmap.size()) return false;
    // libhdf5 H5VM_bit_get uses MSB-first bit numbering within each byte (`0x80 >> (idx & 7)`)!
    return (bitmap[byte_idx] & as<u8>(0x80u >> (page_idx & 7u))) != 0u;
}

// Decodes a single FixedArray / ExtensibleArray chunk entry (`client_id == 0` unfiltered, `client_id == 1` filtered).
[[nodiscard]] Result<bool> decode_array_chunk_entry(ByteRef entry_bytes, u8 sizeof_addr, u8 client_id,
                                                    u64 uncompressed_chunk_bytes, Addr& out_addr, u64& out_nbytes,
                                                    u32& out_fmask) noexcept {
    BinaryCursor cur(entry_bytes);
    KEEL_TRY_ASSIGN(out_addr, cur.read_addr(sizeof_addr));
    if (out_addr == kUndefAddr) return false;
    if (client_id == 1u) {
        if (entry_bytes.size() < as<usize>(sizeof_addr) + 5u) return Error{ErrorCode::InvalidData, 0};
        const u8 nbytes_w = as<u8>(entry_bytes.size() - as<usize>(sizeof_addr) - 4u);
        KEEL_TRY_ASSIGN(out_nbytes, cur.read_uint_le(nbytes_w));
        KEEL_TRY_ASSIGN(out_fmask, cur.read_le32());
    } else {
        out_nbytes = uncompressed_chunk_bytes;
        out_fmask = 0u;
    }
    return true;
}

// ============================================================================
// Layout v4 Fixed Array (`FAHD` + unpaged/paged `FADB`)
// ============================================================================

Result<Array<ChunkRecord>> query_fixed_array_chunks(const ByteReader& reader, const Superblock& sb,
                                                    const LayoutMessage& layout, ArrayRef<u64> dset_dims,
                                                    u64 uncompressed_chunk_bytes, ArrayRef<u64> box_lo,
                                                    ArrayRef<u64> box_hi_inc, const FileAccessProps& fapl,
                                                    Allocator* alloc) {
    Array<ChunkRecord> out(alloc);
    const usize rank = layout.chunk_dims.size();
    if (dset_dims.size() != rank || rank == 0u) return Error{ErrorCode::InvalidData, 0};

    // 1. Read FAHD: [4B "FAHD"][u8 ver=0][u8 client_id][u8 entry_size][u8 page_bits][sizeof_size max_nelmts]
    //               [sizeof_addr dblk_addr][4B lookup3]
    KEEL_TRY_ASSIGN(const u64 fahd_off, sb.to_file_offset(layout.chunk_index_addr));
    const usize fahd_len = 8u + as<usize>(sb.sizeof_size) + as<usize>(sb.sizeof_addr) + 4u;
    u8 fahd_buf[40] = {};
    KEEL_TRY(reader.read_exact(fahd_off, MutByteRef(fahd_buf, fahd_len)));
    if (!mem_eq(fahd_buf, "FAHD", 4u) || fahd_buf[4] != 0u) return Error{ErrorCode::InvalidData, 0};
    if (lookup3_checksum(ByteRef(fahd_buf, fahd_len - 4u)) != read_le32(fahd_buf + fahd_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }

    BinaryCursor hcur(ByteRef(fahd_buf, fahd_len - 4u), 5u);
    KEEL_TRY_ASSIGN(const u8 client_id, hcur.read_u8());
    KEEL_TRY_ASSIGN(const u8 entry_sz, hcur.read_u8());
    KEEL_TRY_ASSIGN(const u8 page_bits, hcur.read_u8());
    KEEL_TRY_ASSIGN(const u64 max_nelmts, hcur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(const Addr dblk_addr, hcur.read_addr(sb.sizeof_addr));
    if (dblk_addr == kUndefAddr || max_nelmts == 0u || entry_sz < sb.sizeof_addr) {
        return out;
    }

    // Compute chunk grid & bounding-box chunk coordinate range
    ArenaTemp scratch = get_scratch(alloc);
    SmallArray<u64, 4> grid(scratch.allocator());
    SmallArray<u64, 4> c_lo(scratch.allocator());
    SmallArray<u64, 4> c_hi(scratch.allocator());
    grid.resize(rank);
    c_lo.resize(rank);
    c_hi.resize(rank);
    u64 total_hit = 1u;
    for (usize d = 0u; d < rank; ++d) {
        const u64 cd = layout.chunk_dims[d];
        if (cd == 0u) return Error{ErrorCode::InvalidData, 0};
        grid[d] = ceil_div_u64(dset_dims[d], cd);
        if (grid[d] == 0u) return out;
        c_lo[d] = box_lo.empty() ? 0u : (box_lo[d] / cd);
        c_hi[d] = box_lo.empty() ? (grid[d] - 1u) : min(grid[d] - 1u, box_hi_inc[d] / cd);
        if (c_lo[d] > c_hi[d]) return out;
        if (!mul_u64(total_hit, c_hi[d] - c_lo[d] + 1u, total_hit)) return Error{ErrorCode::Overflow, 0};
    }
    if ((fapl.max_chunks > 0u && total_hit > as<u64>(fapl.max_chunks)) || total_hit > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    KEEL_TRY_ASSIGN(const u64 fadb_off, sb.to_file_offset(dblk_addr));
    const u64 page_nelmts = (page_bits > 0u && page_bits < 60u) ? (u64{1u} << page_bits) : Limits<u64>::kMax;
    const bool is_paged = (max_nelmts > page_nelmts);
    const usize fadb_prefix = 6u + as<usize>(sb.sizeof_addr);

    if (!is_paged) {
        // Unpaged FADB: [4B "FADB"][u8 ver=0][u8 cid][sizeof_addr hdr_addr][max_nelmts * entry_sz][4B lookup3]
        usize total_fadb = 0u;
        const u64 rsize = reader.size();
        if (!mul_usize(as<usize>(max_nelmts), as<usize>(entry_sz), total_fadb) ||
            !add_usize(total_fadb, fadb_prefix + 4u, total_fadb) || fadb_off > rsize ||
            as<u64>(total_fadb) > rsize - fadb_off) {
            return Error{ErrorCode::EndOfFile, 0};
        }
        Array<u8> fadb(scratch.allocator());
        fadb.resize(total_fadb);
        KEEL_TRY(reader.read_exact(fadb_off, fadb.as_mut_ref()));
        if (!mem_eq(fadb.data(), "FADB", 4u) || fadb[4] != 0u || fadb[5] != client_id) {
            return Error{ErrorCode::InvalidData, 0};
        }
        if (lookup3_checksum(ByteRef(fadb.data(), total_fadb - 4u)) != read_le32(fadb.data() + total_fadb - 4u)) {
            return Error{ErrorCode::VerificationFailed, 0};
        }

        SmallArray<u64, 4> cur_c = c_lo.clone(scratch.allocator());
        for (u64 n = 0u; n < total_hit; ++n) {
            u64 lin = 0u;
            for (usize d = 0u; d < rank; ++d) lin = lin * grid[d] + cur_c[d];
            if (lin < max_nelmts) {
                const ByteRef ent(fadb.data() + fadb_prefix + as<usize>(lin) * entry_sz, entry_sz);
                Addr c_addr = kUndefAddr;
                u64 c_nb = 0u;
                u32 c_fm = 0u;
                KEEL_TRY_ASSIGN(const bool valid,
                                decode_array_chunk_entry(ent, sb.sizeof_addr, client_id, uncompressed_chunk_bytes,
                                                         c_addr, c_nb, c_fm));
                if (valid && c_nb > 0u) {
                    ChunkRecord rec(alloc);
                    rec.elem_offset.resize(rank);
                    for (usize d = 0u; d < rank; ++d) rec.elem_offset[d] = cur_c[d] * layout.chunk_dims[d];
                    rec.chunk_addr = c_addr;
                    rec.nbytes = c_nb;
                    rec.filter_mask = c_fm;
                    out.push_back(keel::move(rec));
                }
            }
            for (usize rev = rank; rev > 0u; --rev) {
                const usize d = rev - 1u;
                ++cur_c[d];
                if (cur_c[d] <= c_hi[d]) break;
                cur_c[d] = c_lo[d];
            }
        }
        return out;
    }

    // Paged FADB: [fadb_prefix][ceil(num_pages/8) bitmap][4B hdr_csum] + pages (each with 4B trailing lookup3!)
    const usize num_pages = as<usize>(ceil_div_u64(max_nelmts, page_nelmts));
    const usize bitmap_bytes = (num_pages + 7u) / 8u;
    const usize paged_hdr_len = fadb_prefix + bitmap_bytes + 4u;

    Array<u8> fadb_hdr(scratch.allocator());
    fadb_hdr.resize(paged_hdr_len);
    KEEL_TRY(reader.read_exact(fadb_off, fadb_hdr.as_mut_ref()));
    if (!mem_eq(fadb_hdr.data(), "FADB", 4u) || fadb_hdr[4] != 0u || fadb_hdr[5] != client_id) {
        return Error{ErrorCode::InvalidData, 0};
    }
    if (lookup3_checksum(ByteRef(fadb_hdr.data(), paged_hdr_len - 4u)) !=
        read_le32(fadb_hdr.data() + paged_hdr_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }
    const ByteRef bitmap(fadb_hdr.data() + fadb_prefix, bitmap_bytes);
    const u64 pages_base_off = fadb_off + as<u64>(paged_hdr_len);
    const u64 full_page_disk_bytes = page_nelmts * as<u64>(entry_sz) + 4u;

    usize cached_page_idx = Limits<usize>::kMax;
    Array<u8> cached_page(scratch.allocator());

    SmallArray<u64, 4> cur_c = c_lo.clone(scratch.allocator());
    for (u64 n = 0u; n < total_hit; ++n) {
        u64 lin = 0u;
        for (usize d = 0u; d < rank; ++d) lin = lin * grid[d] + cur_c[d];
        if (lin < max_nelmts) {
            const usize pidx = as<usize>(lin / page_nelmts);
            const usize in_page = as<usize>(lin % page_nelmts);
            if (page_bitmap_is_set(bitmap, pidx)) {
                if (cached_page_idx != pidx) {
                    const u64 page_elems =
                        (pidx + 1u == num_pages) ? (max_nelmts - as<u64>(pidx) * page_nelmts) : page_nelmts;
                    const usize page_disk_len = as<usize>(page_elems) * as<usize>(entry_sz) + 4u;
                    cached_page.resize(page_disk_len);
                    KEEL_TRY(reader.read_exact(pages_base_off + as<u64>(pidx) * full_page_disk_bytes,
                                               cached_page.as_mut_ref()));
                    if (lookup3_checksum(ByteRef(cached_page.data(), page_disk_len - 4u)) !=
                        read_le32(cached_page.data() + page_disk_len - 4u)) {
                        return Error{ErrorCode::VerificationFailed, 0};
                    }
                    cached_page_idx = pidx;
                }
                const ByteRef ent(cached_page.data() + in_page * entry_sz, entry_sz);
                Addr c_addr = kUndefAddr;
                u64 c_nb = 0u;
                u32 c_fm = 0u;
                KEEL_TRY_ASSIGN(const bool valid,
                                decode_array_chunk_entry(ent, sb.sizeof_addr, client_id, uncompressed_chunk_bytes,
                                                         c_addr, c_nb, c_fm));
                if (valid && c_nb > 0u) {
                    ChunkRecord rec(alloc);
                    rec.elem_offset.resize(rank);
                    for (usize d = 0u; d < rank; ++d) rec.elem_offset[d] = cur_c[d] * layout.chunk_dims[d];
                    rec.chunk_addr = c_addr;
                    rec.nbytes = c_nb;
                    rec.filter_mask = c_fm;
                    out.push_back(keel::move(rec));
                }
            }
        }
        for (usize rev = rank; rev > 0u; --rev) {
            const usize d = rev - 1u;
            ++cur_c[d];
            if (cur_c[d] <= c_hi[d]) break;
            cur_c[d] = c_lo[d];
        }
    }
    return out;
}

// ============================================================================
// Layout v4 Extensible Array (`EAHD` + `EAIB` + `EASB` + `EADB`)
// ============================================================================

struct ExtArrayHeader {
    u8 client_id = 0u;
    u8 entry_sz = 0u;
    u8 max_nelmts_bits = 32u;
    u8 idx_blk_elmts = 4u;
    u8 min_dblk_elmts = 16u;
    u8 sup_blk_min_ptrs = 4u;
    u8 max_dblk_page_bits = 10u;
    u64 max_idx_set = 0u;
    Addr iblock_addr = kUndefAddr;
};

// Reads a single element `linear_idx` from an Extensible Array, caching `EAIB` and the last read `EASB`/`EADB`.
class ExtArrayReader {
public:
    ExtArrayReader(const ByteReader& reader, const Superblock& sb, const ExtArrayHeader& hdr, u64 uncomp_bytes,
                   Allocator* scratch_alloc) noexcept
        : m_reader(reader), m_sb(sb), m_hdr(hdr), m_uncomp_bytes(uncomp_bytes),
          m_ib_buf(scratch_alloc), m_cached_sb(scratch_alloc), m_cached_db(scratch_alloc), m_cached_page(scratch_alloc) {
    }

    [[nodiscard]] Error init() {
        if (m_hdr.iblock_addr == kUndefAddr) return Error::ok();
        // Compute total superblock levels needed for `max_nelmts_bits`!
        const u64 max_cap = (m_hdr.max_nelmts_bits >= 64u) ? Limits<u64>::kMax : (u64{1u} << m_hdr.max_nelmts_bits);
        u64 covered = m_hdr.idx_blk_elmts;
        usize s = 0u;
        usize inline_dblk_ptrs = 0u;
        usize sblk_ptrs = 0u;
        while (covered < max_cap && s < 128u) {
            const u64 ndblks = u64{1u} << (s / 2u);
            const u64 nelmts = as<u64>(m_hdr.min_dblk_elmts) << ((s + 1u) / 2u);
            if (ndblks < m_hdr.sup_blk_min_ptrs) {
                inline_dblk_ptrs += as<usize>(ndblks);
            } else {
                ++sblk_ptrs;
            }
            u64 span = 0u;
            if (!mul_u64(ndblks, nelmts, span) || !add_u64(covered, span, covered)) {
                covered = max_cap;
            }
            ++s;
        }
        m_num_inline_dblk_ptrs = inline_dblk_ptrs;
        m_num_sblk_ptrs = sblk_ptrs;

        const usize ib_prefix = 6u + as<usize>(m_sb.sizeof_addr);
        const usize ib_len = ib_prefix + as<usize>(m_hdr.idx_blk_elmts) * as<usize>(m_hdr.entry_sz) +
                             (inline_dblk_ptrs + sblk_ptrs) * as<usize>(m_sb.sizeof_addr) + 4u;
        KEEL_TRY_ASSIGN(const u64 ib_off, m_sb.to_file_offset(m_hdr.iblock_addr));
        m_ib_buf.resize(ib_len);
        KEEL_TRY(m_reader.read_exact(ib_off, m_ib_buf.as_mut_ref()));
        if (!mem_eq(m_ib_buf.data(), "EAIB", 4u) || m_ib_buf[4] != 0u || m_ib_buf[5] != m_hdr.client_id) {
            return Error{ErrorCode::InvalidData, 0};
        }
        if (lookup3_checksum(ByteRef(m_ib_buf.data(), ib_len - 4u)) != read_le32(m_ib_buf.data() + ib_len - 4u)) {
            return Error{ErrorCode::VerificationFailed, 0};
        }
        return Error::ok();
    }

    [[nodiscard]] Result<bool> lookup(u64 idx, Addr& out_addr, u64& out_nbytes, u32& out_fmask) {
        if (m_ib_buf.empty() || idx >= m_hdr.max_idx_set) return false;

        const usize ib_prefix = 6u + as<usize>(m_sb.sizeof_addr);
        const usize esz = as<usize>(m_hdr.entry_sz);

        // 1. Inline elements inside EAIB (`0 .. idx_blk_elmts - 1`)
        if (idx < m_hdr.idx_blk_elmts) {
            const ByteRef ent(m_ib_buf.data() + ib_prefix + as<usize>(idx) * esz, esz);
            return decode_array_chunk_entry(ent, m_sb.sizeof_addr, m_hdr.client_id, m_uncomp_bytes, out_addr,
                                            out_nbytes, out_fmask);
        }

        // 2. Locate superblock level `s` and data block index within level `s`
        u64 rem = idx - m_hdr.idx_blk_elmts;
        usize s = 0u;
        usize inline_ptr_base = 0u;
        usize sblk_ptr_idx = 0u;
        u64 ndblks = 1u;
        u64 nelmts = m_hdr.min_dblk_elmts;

        while (true) {
            ndblks = u64{1u} << (s / 2u);
            nelmts = as<u64>(m_hdr.min_dblk_elmts) << ((s + 1u) / 2u);
            const u64 level_span = ndblks * nelmts;
            if (rem < level_span) break;
            rem -= level_span;
            if (ndblks < m_hdr.sup_blk_min_ptrs) {
                inline_ptr_base += as<usize>(ndblks);
            } else {
                ++sblk_ptr_idx;
            }
            ++s;
            if (s > 128u) return false;
        }

        const usize dblk_in_level = as<usize>(rem / nelmts);
        const usize idx_in_dblk = as<usize>(rem % nelmts);
        const usize ptrs_off = ib_prefix + as<usize>(m_hdr.idx_blk_elmts) * esz;
        const u8 arr_off_w = as<u8>((m_hdr.max_nelmts_bits + 7u) / 8u);

        Addr dblk_addr = kUndefAddr;
        if (ndblks < m_hdr.sup_blk_min_ptrs) {
            const usize p_idx = inline_ptr_base + dblk_in_level;
            if (p_idx >= m_num_inline_dblk_ptrs) return false;
            BinaryCursor pc(ByteRef(m_ib_buf.data() + ptrs_off + p_idx * m_sb.sizeof_addr, m_sb.sizeof_addr));
            KEEL_TRY_ASSIGN(dblk_addr, pc.read_addr(m_sb.sizeof_addr));
        } else {
            if (sblk_ptr_idx >= m_num_sblk_ptrs) return false;
            const usize sp_pos =
                ptrs_off + (m_num_inline_dblk_ptrs + sblk_ptr_idx) * as<usize>(m_sb.sizeof_addr);
            BinaryCursor sc(ByteRef(m_ib_buf.data() + sp_pos, m_sb.sizeof_addr));
            KEEL_TRY_ASSIGN(const Addr sb_addr, sc.read_addr(m_sb.sizeof_addr));
            if (sb_addr == kUndefAddr) return false;

            const u64 page_nelmts =
                (m_hdr.max_dblk_page_bits > 0u) ? (u64{1u} << m_hdr.max_dblk_page_bits) : Limits<u64>::kMax;
            const usize pages_per_dblk = (nelmts > page_nelmts) ? as<usize>(nelmts / page_nelmts) : 0u;
            const usize sb_bitmap_per_dblk = (pages_per_dblk > 0u) ? ((pages_per_dblk + 7u) / 8u) : 0u;
            const usize easb_prefix = 6u + as<usize>(m_sb.sizeof_addr) + as<usize>(arr_off_w);
            const usize easb_len = easb_prefix + as<usize>(ndblks) * sb_bitmap_per_dblk +
                                   as<usize>(ndblks) * as<usize>(m_sb.sizeof_addr) + 4u;

            if (m_cached_sb_addr != sb_addr) {
                KEEL_TRY_ASSIGN(const u64 sb_off, m_sb.to_file_offset(sb_addr));
                m_cached_sb.resize(easb_len);
                KEEL_TRY(m_reader.read_exact(sb_off, m_cached_sb.as_mut_ref()));
                if (!mem_eq(m_cached_sb.data(), "EASB", 4u) || m_cached_sb[4] != 0u ||
                    m_cached_sb[5] != m_hdr.client_id) {
                    return Error{ErrorCode::InvalidData, 0};
                }
                if (lookup3_checksum(ByteRef(m_cached_sb.data(), easb_len - 4u)) !=
                    read_le32(m_cached_sb.data() + easb_len - 4u)) {
                    return Error{ErrorCode::VerificationFailed, 0};
                }
                m_cached_sb_addr = sb_addr;
            }

            const usize dblk_addrs_off = easb_prefix + as<usize>(ndblks) * sb_bitmap_per_dblk;
            BinaryCursor dc(ByteRef(m_cached_sb.data() + dblk_addrs_off + dblk_in_level * m_sb.sizeof_addr,
                                    m_sb.sizeof_addr));
            KEEL_TRY_ASSIGN(dblk_addr, dc.read_addr(m_sb.sizeof_addr));
            if (dblk_addr == kUndefAddr) return false;

            // Paged EADB inside EASB: page-init bitmap lives INSIDE EASB (not inside EADB!), and EADB has NO header!
            if (pages_per_dblk > 0u) {
                const ByteRef bitmap(m_cached_sb.data() + easb_prefix + dblk_in_level * sb_bitmap_per_dblk,
                                     sb_bitmap_per_dblk);
                const usize pidx = as<usize>(as<u64>(idx_in_dblk) / page_nelmts);
                const usize in_page = as<usize>(as<u64>(idx_in_dblk) % page_nelmts);
                if (!page_bitmap_is_set(bitmap, pidx)) return false;

                const usize page_disk_len = as<usize>(page_nelmts) * esz + 4u;
                // Wait: in H5EA, paged EADB still has the 18-byte EADB header + 4B hdr checksum BEFORE page 0!
                const usize eadb_hdr_len = 6u + as<usize>(m_sb.sizeof_addr) + as<usize>(arr_off_w) + 4u;
                KEEL_TRY_ASSIGN(const u64 eadb_off, m_sb.to_file_offset(dblk_addr));
                const u64 page_off = eadb_off + as<u64>(eadb_hdr_len) + as<u64>(pidx) * as<u64>(page_disk_len);
                if (m_cached_page_off != page_off) {
                    m_cached_page.resize(page_disk_len);
                    KEEL_TRY(m_reader.read_exact(page_off, m_cached_page.as_mut_ref()));
                    if (lookup3_checksum(ByteRef(m_cached_page.data(), page_disk_len - 4u)) !=
                        read_le32(m_cached_page.data() + page_disk_len - 4u)) {
                        return Error{ErrorCode::VerificationFailed, 0};
                    }
                    m_cached_page_off = page_off;
                }
                const ByteRef ent(m_cached_page.data() + in_page * esz, esz);
                return decode_array_chunk_entry(ent, m_sb.sizeof_addr, m_hdr.client_id, m_uncomp_bytes, out_addr,
                                                out_nbytes, out_fmask);
            }
        }

        if (dblk_addr == kUndefAddr) return false;

        // Unpaged EADB: [4B "EADB"][u8 ver=0][u8 cid][sizeof_addr hdr_addr][arr_off_w blk_off][nelmts * esz][4B csum]
        const usize eadb_prefix = 6u + as<usize>(m_sb.sizeof_addr) + as<usize>(arr_off_w);
        const usize eadb_len = eadb_prefix + as<usize>(nelmts) * esz + 4u;
        if (m_cached_db_addr != dblk_addr) {
            KEEL_TRY_ASSIGN(const u64 db_off, m_sb.to_file_offset(dblk_addr));
            m_cached_db.resize(eadb_len);
            KEEL_TRY(m_reader.read_exact(db_off, m_cached_db.as_mut_ref()));
            if (!mem_eq(m_cached_db.data(), "EADB", 4u) || m_cached_db[4] != 0u ||
                m_cached_db[5] != m_hdr.client_id) {
                return Error{ErrorCode::InvalidData, 0};
            }
            if (lookup3_checksum(ByteRef(m_cached_db.data(), eadb_len - 4u)) !=
                read_le32(m_cached_db.data() + eadb_len - 4u)) {
                return Error{ErrorCode::VerificationFailed, 0};
            }
            m_cached_db_addr = dblk_addr;
        }

        const ByteRef ent(m_cached_db.data() + eadb_prefix + idx_in_dblk * esz, esz);
        return decode_array_chunk_entry(ent, m_sb.sizeof_addr, m_hdr.client_id, m_uncomp_bytes, out_addr, out_nbytes,
                                        out_fmask);
    }

private:
    const ByteReader& m_reader;
    const Superblock& m_sb;
    ExtArrayHeader m_hdr{};
    u64 m_uncomp_bytes = 0u;

    usize m_num_inline_dblk_ptrs = 0u;
    usize m_num_sblk_ptrs = 0u;
    Array<u8> m_ib_buf;

    Addr m_cached_sb_addr = kUndefAddr;
    Array<u8> m_cached_sb;

    Addr m_cached_db_addr = kUndefAddr;
    Array<u8> m_cached_db;

    u64 m_cached_page_off = kUndefAddr;
    Array<u8> m_cached_page;
};

Result<Array<ChunkRecord>> query_extensible_array_chunks(const ByteReader& reader, const Superblock& sb,
                                                         const LayoutMessage& layout, ArrayRef<u64> dset_dims,
                                                         u64 uncompressed_chunk_bytes, ArrayRef<u64> box_lo,
                                                         ArrayRef<u64> box_hi_inc, const FileAccessProps& fapl,
                                                         Allocator* alloc) {
    Array<ChunkRecord> out(alloc);
    const usize rank = layout.chunk_dims.size();
    if (dset_dims.size() != rank || rank == 0u) return Error{ErrorCode::InvalidData, 0};

    // Read EAHD: [4B "EAHD"][u8 ver=0][u8 cid][u8 esz][u8 max_bits][u8 idx_elmts][u8 min_dblk][u8 sup_min][u8 pg_bits]
    //            [6 * sizeof_size stats (last is max_idx_set)][sizeof_addr ib_addr][4B lookup3]
    KEEL_TRY_ASSIGN(const u64 eahd_off, sb.to_file_offset(layout.chunk_index_addr));
    const usize eahd_len = 12u + 6u * as<usize>(sb.sizeof_size) + as<usize>(sb.sizeof_addr) + 4u;
    u8 eahd_buf[96] = {};
    KEEL_TRY(reader.read_exact(eahd_off, MutByteRef(eahd_buf, eahd_len)));
    if (!mem_eq(eahd_buf, "EAHD", 4u) || eahd_buf[4] != 0u) return Error{ErrorCode::InvalidData, 0};
    if (lookup3_checksum(ByteRef(eahd_buf, eahd_len - 4u)) != read_le32(eahd_buf + eahd_len - 4u)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }

    BinaryCursor hcur(ByteRef(eahd_buf, eahd_len - 4u), 5u);
    ExtArrayHeader hdr{};
    KEEL_TRY_ASSIGN(hdr.client_id, hcur.read_u8());
    KEEL_TRY_ASSIGN(hdr.entry_sz, hcur.read_u8());
    KEEL_TRY_ASSIGN(hdr.max_nelmts_bits, hcur.read_u8());
    KEEL_TRY_ASSIGN(hdr.idx_blk_elmts, hcur.read_u8());
    KEEL_TRY_ASSIGN(hdr.min_dblk_elmts, hcur.read_u8());
    KEEL_TRY_ASSIGN(hdr.sup_blk_min_ptrs, hcur.read_u8());
    KEEL_TRY_ASSIGN(hdr.max_dblk_page_bits, hcur.read_u8());
    KEEL_TRY(hcur.skip(4u * as<usize>(sb.sizeof_size))); // nsuper_blks, super_blk_size, ndata_blks, data_blk_size
    KEEL_TRY_ASSIGN(hdr.max_idx_set, hcur.read_len(sb.sizeof_size));
    KEEL_TRY(hcur.skip(as<usize>(sb.sizeof_size))); // nelmts (realized capacity)
    KEEL_TRY_ASSIGN(hdr.iblock_addr, hcur.read_addr(sb.sizeof_addr));
    if (hdr.iblock_addr == kUndefAddr || hdr.max_idx_set == 0u) return out;

    ArenaTemp scratch = get_scratch(alloc);
    SmallArray<u64, 4> grid(scratch.allocator());
    SmallArray<u64, 4> c_lo(scratch.allocator());
    SmallArray<u64, 4> c_hi(scratch.allocator());
    grid.resize(rank);
    c_lo.resize(rank);
    c_hi.resize(rank);

    // Note: In HDF5 Extensible Array on ND datasets where ONE dimension `u_dim` is unlimited and all other dimensions
    // have fixed max_dims, how does HDF5 linearize chunk coordinates into the 1D Extensible Array index?
    // In `H5Dchunk.c`: when dimension `0` is unlimited, linear index is standard row-major `c[0]*prod_fixed + ...`!
    // What if dimension `u_dim > 0` is the single unlimited dimension? `libhdf5` swaps `u_dim` to be the slowest-varying
    // outer multiplier `c[u_dim] * prod(other_fixed_grid_dims) + row_major(other_dims)`? Wait: let's note `grid[d]` uses
    // `max_dims` for fixed axes! Since `dset_dims` equals `max_dims` on fixed axes (unless resized smaller, so for fixed
    // axes `grid[d] = ceil_div(dset_dims[d], chunk_dims[d])`), standard row-major matches when `u_dim == 0`!
    u64 total_hit = 1u;
    for (usize d = 0u; d < rank; ++d) {
        const u64 cd = layout.chunk_dims[d];
        if (cd == 0u) return Error{ErrorCode::InvalidData, 0};
        grid[d] = ceil_div_u64(dset_dims[d], cd);
        if (grid[d] == 0u) return out;
        c_lo[d] = box_lo.empty() ? 0u : (box_lo[d] / cd);
        c_hi[d] = box_lo.empty() ? (grid[d] - 1u) : min(grid[d] - 1u, box_hi_inc[d] / cd);
        if (c_lo[d] > c_hi[d]) return out;
        if (!mul_u64(total_hit, c_hi[d] - c_lo[d] + 1u, total_hit)) return Error{ErrorCode::Overflow, 0};
    }
    if ((fapl.max_chunks > 0u && total_hit > as<u64>(fapl.max_chunks)) || total_hit > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    ExtArrayReader ear(reader, sb, hdr, uncompressed_chunk_bytes, scratch.allocator());
    KEEL_TRY(ear.init());

    SmallArray<u64, 4> cur_c = c_lo.clone(scratch.allocator());
    for (u64 n = 0u; n < total_hit; ++n) {
        u64 lin = 0u;
        for (usize d = 0u; d < rank; ++d) lin = lin * grid[d] + cur_c[d];
        Addr c_addr = kUndefAddr;
        u64 c_nb = 0u;
        u32 c_fm = 0u;
        KEEL_TRY_ASSIGN(const bool valid, ear.lookup(lin, c_addr, c_nb, c_fm));
        if (valid && c_nb > 0u) {
            ChunkRecord rec(alloc);
            rec.elem_offset.resize(rank);
            for (usize d = 0u; d < rank; ++d) rec.elem_offset[d] = cur_c[d] * layout.chunk_dims[d];
            rec.chunk_addr = c_addr;
            rec.nbytes = c_nb;
            rec.filter_mask = c_fm;
            out.push_back(keel::move(rec));
        }
        for (usize rev = rank; rev > 0u; --rev) {
            const usize d = rev - 1u;
            ++cur_c[d];
            if (cur_c[d] <= c_hi[d]) break;
            cur_c[d] = c_lo[d];
        }
    }
    return out;
}

// ============================================================================
// Layout v4 B-tree v2 Chunk Index (`BTHD` type 10 unfiltered, type 11 filtered)
// ============================================================================

Result<Array<ChunkRecord>> query_btree_v2_chunks(const ByteReader& reader, const Superblock& sb,
                                                 const LayoutMessage& layout, u64 uncompressed_chunk_bytes,
                                                 ArrayRef<u64> box_lo, ArrayRef<u64> box_hi_inc,
                                                 const FileAccessProps& fapl, Allocator* alloc) {
    Array<ChunkRecord> out(alloc);
    const usize rank = layout.chunk_dims.size();
    if (rank == 0u) return Error{ErrorCode::InvalidData, 0};

    KEEL_TRY_ASSIGN(const BTreeV2Header bth, read_btree_v2_header(reader, sb, layout.chunk_index_addr));
    if (bth.type != 10u && bth.type != 11u) return Error{ErrorCode::InvalidData, 0};

    const bool is_filtered = (bth.type == 11u);
    const usize coords_bytes = rank * 8u;
    const usize min_rec_sz = as<usize>(sb.sizeof_addr) + coords_bytes + (is_filtered ? 5u : 0u);
    if (as<usize>(bth.record_size) < min_rec_sz) return Error{ErrorCode::InvalidData, 0};
    const u8 nbytes_w = is_filtered ? as<u8>(as<usize>(bth.record_size) - as<usize>(sb.sizeof_addr) - 4u - coords_bytes)
                                    : 0u;

    ArenaTemp scratch = get_scratch(alloc);
    SmallArray<u64, 4> scaled_lo(scratch.allocator());
    SmallArray<u64, 4> scaled_hi(scratch.allocator());
    if (!box_lo.empty()) {
        scaled_lo.resize(rank);
        scaled_hi.resize(rank);
        for (usize d = 0u; d < rank; ++d) {
            scaled_lo[d] = box_lo[d] / layout.chunk_dims[d];
            scaled_hi[d] = box_hi_inc[d] / layout.chunk_dims[d];
        }
    }

    auto visit_rec = [&](ByteRef rec_bytes) -> Result<bool> {
        BinaryCursor rc(rec_bytes);
        KEEL_TRY_ASSIGN(const Addr c_addr, rc.read_addr(sb.sizeof_addr));
        u64 c_nb = uncompressed_chunk_bytes;
        u32 c_fm = 0u;
        if (is_filtered) {
            KEEL_TRY_ASSIGN(c_nb, rc.read_uint_le(nbytes_w));
            KEEL_TRY_ASSIGN(c_fm, rc.read_le32());
        }
        if (c_addr == kUndefAddr || c_nb == 0u) return true;

        ChunkRecord cr(alloc);
        cr.elem_offset.resize(rank);
        bool in_box = true;
        for (usize d = 0u; d < rank; ++d) {
            KEEL_TRY_ASSIGN(const u64 sc_d, rc.read_le64());
            if (!scaled_lo.empty() && (sc_d < scaled_lo[d] || sc_d > scaled_hi[d])) {
                in_box = false;
            }
            cr.elem_offset[d] = sc_d * layout.chunk_dims[d];
        }
        if (in_box) {
            if (fapl.max_chunks > 0u && out.size() >= fapl.max_chunks) return Error{ErrorCode::OutOfRange, 0};
            cr.chunk_addr = c_addr;
            cr.nbytes = c_nb;
            cr.filter_mask = c_fm;
            out.push_back(keel::move(cr));
        }
        return true;
    };

    if (!scaled_lo.empty()) {
        const usize coords_off_in_rec = as<usize>(bth.record_size) - coords_bytes;
        // Prune subtrees along leading dimension `0` using `search_btree_v2`!
        KEEL_TRY(search_btree_v2(
            reader, sb, bth, fapl.max_nesting_depth,
            [&](ByteRef rec_bytes) noexcept -> i32 {
                const u64 sc0 = read_le64(rec_bytes.data() + coords_off_in_rec);
                if (scaled_hi[0] < sc0) return -1; // Target range is strictly before `rec`
                if (scaled_lo[0] > sc0) return 1;  // Target range is strictly after `rec`
                return 0;                          // `sc0` is inside `[scaled_lo[0], scaled_hi[0]]` -> visit both sides!
            },
            visit_rec, alloc));
        return out;
    }

    KEEL_TRY(iterate_btree_v2(reader, sb, bth, fapl.max_nesting_depth, visit_rec, alloc));
    return out;
}

} // namespace

Result<Array<ChunkRecord>> query_chunk_index(const ByteReader& reader, const Superblock& sb,
                                             const LayoutMessage& layout, ArrayRef<u64> dset_dims, u32 disk_elem_bytes,
                                             bool has_filters, ArrayRef<u64> box_lo, ArrayRef<u64> box_hi_inclusive,
                                             const FileAccessProps& fapl, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    const usize rank = layout.chunk_dims.size();

    if (layout.chunk_index_type == ChunkIndexType::BTreeV1) {
        return query_btree_v1_chunks(reader, sb, layout.chunk_index_addr, layout.chunk_dims.as_ref(), box_lo,
                                     box_hi_inclusive, fapl.max_nesting_depth, fapl.max_chunks, a);
    }

    Array<ChunkRecord> out(a);
    if (layout.chunk_index_addr == kUndefAddr) {
        return out;
    }

    u64 uncompressed_chunk_bytes = as<u64>(disk_elem_bytes);
    for (usize d = 0u; d < rank; ++d) {
        if (!mul_u64(uncompressed_chunk_bytes, layout.chunk_dims[d], uncompressed_chunk_bytes)) {
            return Error{ErrorCode::Overflow, 0};
        }
    }

    if (layout.chunk_index_type == ChunkIndexType::SingleChunk) {
        ChunkRecord rec(a);
        rec.elem_offset.resize(rank, 0u);
        rec.chunk_addr = layout.chunk_index_addr;
        if ((layout.chunk_flags & 0x02u) != 0u || has_filters) {
            rec.nbytes = (layout.single_chunk_filtered_size > 0u) ? layout.single_chunk_filtered_size
                                                                  : uncompressed_chunk_bytes;
            rec.filter_mask = layout.single_chunk_filter_mask;
        } else {
            rec.nbytes = uncompressed_chunk_bytes;
            rec.filter_mask = 0u;
        }
        out.push_back(keel::move(rec));
        return out;
    }

    if (layout.chunk_index_type == ChunkIndexType::Implicit) {
        if (dset_dims.size() != rank) return Error{ErrorCode::InvalidData, 0};
        SmallArray<u64, 4> grid(a);
        SmallArray<u64, 4> c_lo(a);
        SmallArray<u64, 4> c_hi(a);
        grid.resize(rank);
        c_lo.resize(rank);
        c_hi.resize(rank);

        u64 total_hit = 1u;
        for (usize d = 0u; d < rank; ++d) {
            if (layout.chunk_dims[d] == 0u) return Error{ErrorCode::InvalidData, 0};
            grid[d] = ceil_div_u64(dset_dims[d], layout.chunk_dims[d]);
            if (grid[d] == 0u) return out;
            c_lo[d] = box_lo.empty() ? 0u : (box_lo[d] / layout.chunk_dims[d]);
            c_hi[d] = box_lo.empty() ? (grid[d] - 1u) : min(grid[d] - 1u, box_hi_inclusive[d] / layout.chunk_dims[d]);
            if (c_lo[d] > c_hi[d]) return out;
            if (!mul_u64(total_hit, c_hi[d] - c_lo[d] + 1u, total_hit)) return Error{ErrorCode::Overflow, 0};
        }
        if ((fapl.max_chunks > 0u && total_hit > as<u64>(fapl.max_chunks)) ||
            total_hit > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::OutOfRange, 0};
        }

        out.reserve(as<usize>(total_hit));
        SmallArray<u64, 4> cur_c = c_lo.clone(a);
        for (u64 n = 0u; n < total_hit; ++n) {
            u64 linear_idx = 0u;
            for (usize d = 0u; d < rank; ++d) linear_idx = linear_idx * grid[d] + cur_c[d];
            u64 byte_off = 0u;
            Addr c_addr = 0u;
            if (!mul_u64(linear_idx, uncompressed_chunk_bytes, byte_off) ||
                !add_u64(layout.chunk_index_addr, byte_off, c_addr)) {
                return Error{ErrorCode::Overflow, 0};
            }
            ChunkRecord rec(a);
            rec.elem_offset.resize(rank);
            for (usize d = 0u; d < rank; ++d) rec.elem_offset[d] = cur_c[d] * layout.chunk_dims[d];
            rec.chunk_addr = c_addr;
            rec.nbytes = uncompressed_chunk_bytes;
            rec.filter_mask = 0u;
            out.push_back(keel::move(rec));

            for (usize rev = rank; rev > 0u; --rev) {
                const usize d = rev - 1u;
                ++cur_c[d];
                if (cur_c[d] <= c_hi[d]) break;
                cur_c[d] = c_lo[d];
            }
        }
        return out;
    }

    if (layout.chunk_index_type == ChunkIndexType::FixedArray) {
        return query_fixed_array_chunks(reader, sb, layout, dset_dims, uncompressed_chunk_bytes, box_lo,
                                        box_hi_inclusive, fapl, a);
    }

    if (layout.chunk_index_type == ChunkIndexType::ExtensibleArray) {
        return query_extensible_array_chunks(reader, sb, layout, dset_dims, uncompressed_chunk_bytes, box_lo,
                                             box_hi_inclusive, fapl, a);
    }

    if (layout.chunk_index_type == ChunkIndexType::BTreeV2) {
        return query_btree_v2_chunks(reader, sb, layout, uncompressed_chunk_bytes, box_lo, box_hi_inclusive, fapl, a);
    }

    return Error{ErrorCode::NotSupported, 0};
}

} // namespace keel::hdf5::detail
