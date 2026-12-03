#include "internal/heaps.h"

#include "internal/binary_io.h"
#include "internal/btree_v2.h"
#include "internal/checksum.h"
#include "internal/filter_pipeline.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

// ============================================================================
// Local Heap (`HEAP`)
// ============================================================================

Result<StringRef> LocalHeap::get_string(u64 offset) const noexcept {
    if (offset >= as<u64>(data.size())) return Error{ErrorCode::OutOfRange, 0};
    const usize start = as<usize>(offset);
    usize end = start;
    while (end < data.size() && data[end] != 0u) {
        ++end;
    }
    if (end >= data.size()) return Error{ErrorCode::InvalidData, 0};
    return StringRef(reinterpret_cast<const char*>(data.data() + start), end - start);
}

Result<LocalHeap> read_local_heap(const ByteReader& reader, const Superblock& sb, Addr heap_addr, usize max_bytes,
                                  Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(heap_addr));

    const usize hdr_len = 8u + as<usize>(sb.sizeof_size) * 2u + as<usize>(sb.sizeof_addr);
    u8 hdr_buf[40] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(hdr_buf, hdr_len)));

    BinaryCursor cur(ByteRef(hdr_buf, hdr_len));
    KEEL_TRY_ASSIGN(const ByteRef sig, cur.read_bytes(4u));
    if (!mem_eq(sig.data(), "HEAP", 4u)) return Error{ErrorCode::InvalidData, 0};
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    if (ver != 0u) return Error{ErrorCode::NotSupported, 0};
    KEEL_TRY(cur.skip(3u)); // reserved

    LocalHeap lh(a);
    lh.header_addr = heap_addr;
    KEEL_TRY_ASSIGN(lh.data_segment_size, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(lh.free_list_head_offset, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(lh.data_segment_addr, cur.read_addr(sb.sizeof_addr));

    if (max_bytes > 0u && lh.data_segment_size > as<u64>(max_bytes)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    if (lh.data_segment_size > 0u) {
        KEEL_TRY_ASSIGN(const u64 seg_file_off, sb.to_file_offset(lh.data_segment_addr));
        const u64 rsize = reader.size();
        if (seg_file_off > rsize || lh.data_segment_size > rsize - seg_file_off ||
            lh.data_segment_size > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::EndOfFile, 0};
        }
        lh.data.resize(as<usize>(lh.data_segment_size));
        KEEL_TRY(reader.read_exact(seg_file_off, lh.data.as_mut_ref()));
    }
    return lh;
}

// ============================================================================
// Global Heap (`GCOL`)
// ============================================================================

Optional<ByteRef> GlobalHeapCollection::find_object(u16 obj_index) const noexcept {
    for (usize i = 0u; i < objects.size(); ++i) {
        if (objects[i].index == obj_index) {
            return objects[i].data.as_ref();
        }
    }
    return kNullOpt;
}

Result<GlobalHeapCollection> read_global_heap_collection(const ByteReader& reader, const Superblock& sb, Addr col_addr,
                                                         usize max_bytes, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(col_addr));

    const usize hdr_len = 8u + as<usize>(sb.sizeof_size);
    u8 hdr_buf[24] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(hdr_buf, hdr_len)));

    BinaryCursor hcur(ByteRef(hdr_buf, hdr_len));
    KEEL_TRY_ASSIGN(const ByteRef sig, hcur.read_bytes(4u));
    if (!mem_eq(sig.data(), "GCOL", 4u)) return Error{ErrorCode::InvalidData, 0};
    KEEL_TRY_ASSIGN(const u8 ver, hcur.read_u8());
    if (ver != 1u) return Error{ErrorCode::NotSupported, 0};
    KEEL_TRY(hcur.skip(3u)); // reserved

    GlobalHeapCollection col(a);
    col.collection_addr = col_addr;
    KEEL_TRY_ASSIGN(col.collection_size, hcur.read_len(sb.sizeof_size));

    if (col.collection_size < as<u64>(hdr_len) ||
        (max_bytes > 0u && col.collection_size > as<u64>(max_bytes))) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    const u64 rsize = reader.size();
    if (file_off > rsize || col.collection_size > rsize - file_off ||
        col.collection_size > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::EndOfFile, 0};
    }

    const usize body_len = as<usize>(col.collection_size) - hdr_len;
    Array<u8> body(a);
    body.resize(body_len);
    KEEL_TRY(reader.read_exact(file_off + as<u64>(hdr_len), body.as_mut_ref()));

    const usize obj_hdr_len = 8u + as<usize>(sb.sizeof_size);
    BinaryCursor cur(body.as_ref());
    while (cur.remaining() >= obj_hdr_len) {
        KEEL_TRY_ASSIGN(const u16 obj_idx, cur.read_le16());
        if (obj_idx == 0u) {
            // Object index 0 marks the free space at the tail of the GCOL collection.
            break;
        }
        KEEL_TRY_ASSIGN(const u16 ref_cnt, cur.read_le16());
        KEEL_TRY(cur.skip(4u)); // reserved
        KEEL_TRY_ASSIGN(const u64 obj_sz, cur.read_len(sb.sizeof_size));
        if (obj_sz > as<u64>(cur.remaining())) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const usize raw_n = as<usize>(obj_sz);
        const usize padded_n = (raw_n + 7u) & ~usize{7u};
        if (padded_n > cur.remaining()) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const ByteRef all = cur.full_bytes();
        const usize p_off = cur.pos();
        GlobalHeapObject obj(a);
        obj.index = obj_idx;
        obj.ref_count = ref_cnt;
        obj.data.resize(raw_n);
        if (raw_n > 0u) mem_copy(obj.data.data(), all.data() + p_off, raw_n);
        col.objects.push_back(keel::move(obj));
        KEEL_TRY(cur.skip(padded_n));
    }
    return col;
}

// ============================================================================
// Fractal Heap (`FRHP` / `FHDB` / `FHIB`)
// ============================================================================

namespace {

[[nodiscard]] u64 fheap_row_block_size(const FractalHeap& fh, usize row) noexcept {
    if (row <= 1u) return fh.starting_block_size;
    return fh.starting_block_size << (row - 1u);
}

[[nodiscard]] usize fheap_max_direct_rows(const FractalHeap& fh) noexcept {
    if (fh.max_direct_block_size <= fh.starting_block_size) return 1u;
    const u64 ratio = fh.max_direct_block_size / fh.starting_block_size;
    return as<usize>(bit_width(ratio)) + 1u;
}

[[nodiscard]] usize fheap_iblock_nrows_for_size(const FractalHeap& fh, u64 iblock_span) noexcept {
    if (iblock_span <= fh.starting_block_size * fh.table_width) return 1u;
    const u64 ratio = iblock_span / (fh.starting_block_size * fh.table_width);
    return as<usize>(bit_width(ratio));
}

Error parse_fheap_filter_pipeline(ByteRef payload, FilterPipeline& out) {
    BinaryCursor cur(payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 nfilters, cur.read_u8());
    if (ver != 1u && ver != 2u) return Error{ErrorCode::NotSupported, 0};
    if (ver == 1u) KEEL_TRY(cur.skip(6u));

    Allocator* a = out.filters.allocator();
    out.filters.reserve(nfilters);
    for (u8 i = 0u; i < nfilters; ++i) {
        FilterSpec fs(a);
        KEEL_TRY_ASSIGN(fs.id, cur.read_le16());
        u16 name_len = 0u;
        if (ver == 1u || fs.id >= 256u) {
            KEEL_TRY_ASSIGN(name_len, cur.read_le16());
        }
        KEEL_TRY_ASSIGN(fs.flags, cur.read_le16());
        KEEL_TRY_ASSIGN(const u16 ncd, cur.read_le16());
        if (name_len > 0u) {
            const usize rn = (ver == 1u) ? ((as<usize>(name_len) + 7u) & ~usize{7u}) : as<usize>(name_len);
            KEEL_TRY(cur.skip(rn));
        }
        fs.cd_values.resize(ncd);
        for (u16 k = 0u; k < ncd; ++k) {
            KEEL_TRY_ASSIGN(fs.cd_values[k], cur.read_le32());
        }
        if (ver == 1u && (ncd & 1u) != 0u) KEEL_TRY(cur.skip(4u));
        out.filters.push_back(keel::move(fs));
    }
    return Error::ok();
}

struct DirectBlockLoc {
    Addr addr = kUndefAddr;
    u64 block_size = 0u;
    u64 block_heap_offset = 0u;
    u64 filtered_size = 0u;
    u32 filter_mask = 0u;
};

Result<DirectBlockLoc> locate_direct_block(const ByteReader& reader, const Superblock& sb, const FractalHeap& fh,
                                           Addr iblock_addr, usize nrows, u64 iblock_base_off, u64 target_heap_off,
                                           usize depth, usize max_depth, Allocator* scratch_alloc) {
    if (depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    if (iblock_addr == kUndefAddr || nrows == 0u) return Error{ErrorCode::NotFound, 0};

    const usize max_drows = fheap_max_direct_rows(fh);
    const usize num_drows = min(nrows, max_drows);
    const usize num_irows = (nrows > max_drows) ? (nrows - max_drows) : 0u;
    const usize w = as<usize>(fh.table_width);
    const usize dentry_sz =
        as<usize>(sb.sizeof_addr) + ((fh.io_filter_len > 0u) ? (as<usize>(sb.sizeof_size) + 4u) : 0u);
    const usize ientry_sz = as<usize>(sb.sizeof_addr);
    const usize hdr_prefix = 5u + as<usize>(sb.sizeof_addr) + as<usize>(fh.heap_offset_bytes());
    const usize total_ib_bytes = hdr_prefix + num_drows * w * dentry_sz + num_irows * w * ientry_sz + 4u;

    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(iblock_addr));
    Array<u8> buf(scratch_alloc);
    buf.resize(total_ib_bytes);
    KEEL_TRY(reader.read_exact(file_off, buf.as_mut_ref()));
    if (!mem_eq(buf.data(), "FHIB", 4u) || buf[4] != 0u) return Error{ErrorCode::InvalidData, 0};

    const usize csum_off = total_ib_bytes - 4u;
    if (lookup3_checksum(ByteRef(buf.data(), csum_off)) != read_le32(buf.data() + csum_off)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }

    u64 cur_off = iblock_base_off;
    for (usize r = 0u; r < nrows; ++r) {
        const u64 bsz = fheap_row_block_size(fh, r);
        const u64 row_span = bsz * as<u64>(w);
        if (target_heap_off < cur_off + row_span) {
            const usize col = as<usize>((target_heap_off - cur_off) / bsz);
            const u64 entry_heap_off = cur_off + as<u64>(col) * bsz;
            if (r < max_drows) {
                const usize pos = hdr_prefix + (r * w + col) * dentry_sz;
                BinaryCursor c(ByteRef(buf.data() + pos, dentry_sz));
                DirectBlockLoc loc{};
                KEEL_TRY_ASSIGN(loc.addr, c.read_addr(sb.sizeof_addr));
                loc.block_size = bsz;
                loc.block_heap_offset = entry_heap_off;
                if (fh.io_filter_len > 0u) {
                    KEEL_TRY_ASSIGN(loc.filtered_size, c.read_len(sb.sizeof_size));
                    KEEL_TRY_ASSIGN(loc.filter_mask, c.read_le32());
                }
                return loc;
            }
            const usize ir = r - max_drows;
            const usize pos = hdr_prefix + num_drows * w * dentry_sz + (ir * w + col) * ientry_sz;
            BinaryCursor c(ByteRef(buf.data() + pos, ientry_sz));
            KEEL_TRY_ASSIGN(const Addr child_ib, c.read_addr(sb.sizeof_addr));
            const usize child_nrows = fheap_iblock_nrows_for_size(fh, bsz);
            return locate_direct_block(reader, sb, fh, child_ib, child_nrows, entry_heap_off, target_heap_off,
                                       depth + 1u, max_depth, scratch_alloc);
        }
        cur_off += row_span;
    }
    return Error{ErrorCode::NotFound, 0};
}

} // namespace

Result<FractalHeap> read_fractal_heap(const ByteReader& reader, const Superblock& sb, Addr frhp_addr,
                                      Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(frhp_addr));

    // Fixed FRHP header without optional filter info:
    // 4("FRHP") + 1(ver) + 2(id_len) + 2(filt_len) + 1(flags) + 4(max_mgd) + sizeof_size(next_huge)
    // + sizeof_addr(huge_bt2) + sizeof_size(free_mgd) + sizeof_addr(fsm_addr) + 8*sizeof_size(stats)
    // + 2(width) + 2*sizeof_size(start_bsz, max_dbsz) + 2(max_hsz) + 2(start_rows) + sizeof_addr(root_addr) + 2(curr_rows)
    const usize base_len =
        22u + as<usize>(sb.sizeof_addr) * 3u + as<usize>(sb.sizeof_size) * 12u;

    // Peek base header first to learn `io_filter_len`
    u8 base_buf[256] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(base_buf, base_len)));
    if (!mem_eq(base_buf, "FRHP", 4u) || base_buf[4] != 0u) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const u16 filt_len = read_le16(base_buf + 7u);
    const usize ext_len = (filt_len > 0u) ? (as<usize>(sb.sizeof_size) + 4u + as<usize>(filt_len)) : 0u;
    const usize total_len = base_len + ext_len + 4u;

    ArenaTemp scratch = get_scratch(a);
    Array<u8> full(scratch.allocator());
    full.resize(total_len);
    KEEL_TRY(reader.read_exact(file_off, full.as_mut_ref()));

    const usize csum_off = total_len - 4u;
    if (lookup3_checksum(ByteRef(full.data(), csum_off)) != read_le32(full.data() + csum_off)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }

    BinaryCursor cur(ByteRef(full.data(), csum_off), 5u);
    FractalHeap fh(a);
    fh.header_addr = frhp_addr;
    KEEL_TRY_ASSIGN(fh.heap_id_len, cur.read_le16());
    KEEL_TRY_ASSIGN(fh.io_filter_len, cur.read_le16());
    KEEL_TRY_ASSIGN(fh.flags, cur.read_u8());
    KEEL_TRY_ASSIGN(fh.max_managed_obj_size, cur.read_le32());
    KEEL_TRY_ASSIGN(fh.next_huge_id, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.huge_btree_v2_addr, cur.read_addr(sb.sizeof_addr));
    KEEL_TRY(cur.skip(sb.sizeof_size + sb.sizeof_addr)); // free_space_managed + freespace_mgr_addr
    KEEL_TRY_ASSIGN(fh.managed_space_total, cur.read_len(sb.sizeof_size));
    KEEL_TRY(cur.skip(sb.sizeof_size * 2u)); // managed_alloc_size + managed_iter_offset
    KEEL_TRY_ASSIGN(fh.managed_objs_count, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.huge_objs_size, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.huge_objs_count, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.tiny_objs_size, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.tiny_objs_count, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.table_width, cur.read_le16());
    KEEL_TRY_ASSIGN(fh.starting_block_size, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.max_direct_block_size, cur.read_len(sb.sizeof_size));
    KEEL_TRY_ASSIGN(fh.max_heap_size_bits, cur.read_le16());
    KEEL_TRY_ASSIGN(fh.starting_root_iblock_rows, cur.read_le16());
    KEEL_TRY_ASSIGN(fh.root_block_addr, cur.read_addr(sb.sizeof_addr));
    KEEL_TRY_ASSIGN(fh.curr_root_iblock_rows, cur.read_le16());

    if (fh.io_filter_len > 0u) {
        KEEL_TRY_ASSIGN(fh.root_filtered_size, cur.read_len(sb.sizeof_size));
        KEEL_TRY_ASSIGN(fh.root_filter_mask, cur.read_le32());
        KEEL_TRY_ASSIGN(const ByteRef fp_bytes, cur.read_bytes(fh.io_filter_len));
        KEEL_TRY(parse_fheap_filter_pipeline(fp_bytes, fh.io_filters));
    }
    return fh;
}

Result<Array<u8>> FractalHeap::read_object(const ByteReader& reader, const Superblock& sb, ByteRef heap_id,
                                           const FileAccessProps& fapl, Allocator* alloc) const {
    Allocator* a = resolve_alloc(alloc);
    if (heap_id.empty() || heap_id.size() < as<usize>(heap_id_len)) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const u8 id_flags = heap_id[0];
    const u8 id_ver = as<u8>((id_flags >> 6u) & 0x03u);
    const u8 id_type = as<u8>((id_flags >> 4u) & 0x03u);
    if (id_ver != 0u) return Error{ErrorCode::NotSupported, 0};

    // 1. Tiny Object (`id_type == 2`): inline payload inside the Heap ID!
    if (id_type == 2u) {
        usize tiny_len = 0u;
        usize payload_start = 1u;
        if ((heap_id_len <= 18u)) {
            // Normal tiny mode: length-1 encoded in low 4 bits of byte 0 (`0..15` -> `1..16` bytes)
            tiny_len = as<usize>(id_flags & 0x0Fu) + 1u;
            payload_start = 1u;
        } else {
            // Extended tiny mode: 12-bit length-1 across low 4 bits of byte 0 + byte 1
            tiny_len = (as<usize>(id_flags & 0x0Fu) << 8u) | (as<usize>(heap_id[1]) + 1u);
            payload_start = 2u;
        }
        if (payload_start + tiny_len > heap_id.size()) return Error{ErrorCode::InvalidData, 0};
        Array<u8> out(a);
        out.resize(tiny_len);
        mem_copy(out.data(), heap_id.data() + payload_start, tiny_len);
        return out;
    }

    // 2. Managed Object (`id_type == 0`): located in an `FHDB` Direct Block
    if (id_type == 0u) {
        const u8 off_w = heap_offset_bytes();
        const u8 max_len_w = min_uint_bytes_exact(max_managed_obj_size);
        if (1u + as<usize>(off_w) >= heap_id.size()) return Error{ErrorCode::InvalidData, 0};
        const u8 len_w = min(max_len_w, as<u8>(heap_id.size() - 1u - as<usize>(off_w)));

        BinaryCursor id_cur(heap_id, 1u);
        KEEL_TRY_ASSIGN(const u64 obj_heap_off, id_cur.read_uint_le(off_w));
        KEEL_TRY_ASSIGN(const u64 obj_len64, id_cur.read_uint_le(len_w));
        if ((fapl.max_decompress_bytes > 0u && obj_len64 > as<u64>(fapl.max_decompress_bytes)) ||
            obj_len64 > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::OutOfRange, 0};
        }

        ArenaTemp scratch = get_scratch(a);
        DirectBlockLoc loc{};
        if (curr_root_iblock_rows == 0u) {
            loc.addr = root_block_addr;
            loc.block_size = starting_block_size;
            loc.block_heap_offset = 0u;
            loc.filtered_size = root_filtered_size;
            loc.filter_mask = root_filter_mask;
        } else {
            KEEL_TRY_ASSIGN(loc, locate_direct_block(reader, sb, *this, root_block_addr, curr_root_iblock_rows, 0u,
                                                     obj_heap_off, 0u, fapl.max_nesting_depth, scratch.allocator()));
        }
        if (loc.addr == kUndefAddr || obj_heap_off < loc.block_heap_offset) {
            return Error{ErrorCode::InvalidData, 0};
        }

        const Array<u8>* dblk = dblock_cache.get(loc.block_heap_offset);
        if (!dblk) {
            KEEL_TRY_ASSIGN(const u64 db_file_off, sb.to_file_offset(loc.addr));
            const u64 rsize = reader.size();
            Array<u8> decoded_blk(dblock_cache.allocator());
            if (io_filter_len > 0u) {
                if (db_file_off > rsize || loc.filtered_size > rsize - db_file_off ||
                    loc.filtered_size > as<u64>(Limits<usize>::kMax)) {
                    return Error{ErrorCode::EndOfFile, 0};
                }
                if ((fapl.max_decompress_bytes > 0u && loc.block_size > as<u64>(fapl.max_decompress_bytes)) ||
                    loc.block_size > as<u64>(Limits<usize>::kMax)) {
                    return Error{ErrorCode::OutOfRange, 0};
                }
                Array<u8> raw_comp(scratch.allocator());
                raw_comp.resize(as<usize>(loc.filtered_size));
                KEEL_TRY(reader.read_exact(db_file_off, raw_comp.as_mut_ref()));
                KEEL_TRY_ASSIGN(decoded_blk,
                                apply_filters_decode(io_filters, loc.filter_mask, raw_comp.as_ref(),
                                                     as<usize>(loc.block_size), fapl, dblock_cache.allocator()));
            } else {
                if (db_file_off > rsize || loc.block_size > rsize - db_file_off ||
                    loc.block_size > as<u64>(Limits<usize>::kMax)) {
                    return Error{ErrorCode::EndOfFile, 0};
                }
                if (fapl.max_decompress_bytes > 0u && loc.block_size > as<u64>(fapl.max_decompress_bytes)) {
                    return Error{ErrorCode::OutOfRange, 0};
                }
                decoded_blk.resize(as<usize>(loc.block_size));
                KEEL_TRY(reader.read_exact(db_file_off, decoded_blk.as_mut_ref()));
            }

            const usize hdr_base = 5u + as<usize>(sb.sizeof_addr) + as<usize>(off_w);
            const bool has_csum = ((flags & 0x02u) != 0u);
            if (decoded_blk.size() < hdr_base + (has_csum ? 4u : 0u) ||
                !mem_eq(decoded_blk.data(), "FHDB", 4u) || decoded_blk[4] != 0u) {
                return Error{ErrorCode::InvalidData, 0};
            }
            if (has_csum) {
                const u32 stored_csum = read_le32(decoded_blk.data() + hdr_base);
                // libhdf5 computes FHDB lookup3 over the entire direct block with the 4 checksum bytes set to zero!
                mem_set(decoded_blk.data() + hdr_base, 0, 4u);
                const u32 computed_csum = lookup3_checksum(decoded_blk.as_ref());
                write_le32(decoded_blk.data() + hdr_base, stored_csum);
                if (computed_csum != stored_csum) {
                    return Error{ErrorCode::VerificationFailed, 0};
                }
            }
            dblock_cache.put(loc.block_heap_offset, keel::move(decoded_blk));
            dblk = dblock_cache.get(loc.block_heap_offset);
        }

        const u64 in_blk_off = obj_heap_off - loc.block_heap_offset;
        u64 end_in_blk = 0u;
        if (!add_u64(in_blk_off, obj_len64, end_in_blk) || end_in_blk > as<u64>(dblk->size())) {
            return Error{ErrorCode::InvalidData, 0};
        }

        Array<u8> out(a);
        out.resize(as<usize>(obj_len64));
        if (obj_len64 > 0u) mem_copy(out.data(), dblk->data() + as<usize>(in_blk_off), as<usize>(obj_len64));
        return out;
    }

    // 3. Huge Object (`id_type == 1`): direct address in Heap ID or indirect lookup in `huge_btree_v2_addr`!
    if (id_type == 1u) {
        BinaryCursor id_cur(heap_id, 1u);
        if (huge_btree_v2_addr == kUndefAddr) {
            // Directly accessed huge object: [sizeof_addr addr][sizeof_size length]...
            KEEL_TRY_ASSIGN(const Addr h_addr, id_cur.read_addr(sb.sizeof_addr));
            KEEL_TRY_ASSIGN(const u64 h_len, id_cur.read_len(sb.sizeof_size));
            KEEL_TRY_ASSIGN(const u64 h_off, sb.to_file_offset(h_addr));
            const u64 rsize = reader.size();
            if (h_off > rsize || h_len > rsize - h_off || h_len > as<u64>(Limits<usize>::kMax)) {
                return Error{ErrorCode::EndOfFile, 0};
            }
            if (io_filter_len == 0u && fapl.max_decompress_bytes > 0u &&
                h_len > as<u64>(fapl.max_decompress_bytes)) {
                return Error{ErrorCode::OutOfRange, 0};
            }
            Array<u8> raw(a);
            raw.resize(as<usize>(h_len));
            KEEL_TRY(reader.read_exact(h_off, raw.as_mut_ref()));
            if (io_filter_len > 0u) {
                KEEL_TRY_ASSIGN(const u32 fmask, id_cur.read_le32());
                KEEL_TRY_ASSIGN(const u64 uncomp_sz, id_cur.read_len(sb.sizeof_size));
                if ((fapl.max_decompress_bytes > 0u && uncomp_sz > as<u64>(fapl.max_decompress_bytes)) ||
                    uncomp_sz > as<u64>(Limits<usize>::kMax)) {
                    return Error{ErrorCode::OutOfRange, 0};
                }
                return apply_filters_decode(io_filters, fmask, raw.as_ref(), as<usize>(uncomp_sz), fapl, a);
            }
            return raw;
        }

        // Indirectly accessed huge object via v2 B-tree (types 1 or 2)
        const u8 hid_w = min_uint_bytes_exact(next_huge_id);
        KEEL_TRY_ASSIGN(const u64 target_hid, id_cur.read_uint_le((hid_w == 0u) ? 1u : hid_w));
        KEEL_TRY_ASSIGN(const BTreeV2Header bth, read_btree_v2_header(reader, sb, huge_btree_v2_addr));

        Addr found_addr = kUndefAddr;
        u64 found_len = 0u;
        u32 found_mask = 0u;
        u64 found_mem_sz = 0u;
        bool matched = false;

        const usize id_pos_in_rec =
            as<usize>(sb.sizeof_addr) + as<usize>(sb.sizeof_size) +
            ((bth.type == 2u) ? (4u + as<usize>(sb.sizeof_size)) : 0u);

        KEEL_TRY(search_btree_v2(
            reader, sb, bth, fapl.max_nesting_depth,
            [&](ByteRef rec) noexcept -> i32 {
                BinaryCursor rc(rec, id_pos_in_rec);
                const auto rid = rc.read_len(sb.sizeof_size);
                if (!rid.is_ok()) return 0;
                return (target_hid < *rid) ? -1 : ((target_hid > *rid) ? 1 : 0);
            },
            [&](ByteRef rec) -> Result<bool> {
                BinaryCursor rc(rec);
                KEEL_TRY_ASSIGN(found_addr, rc.read_addr(sb.sizeof_addr));
                KEEL_TRY_ASSIGN(found_len, rc.read_len(sb.sizeof_size));
                if (bth.type == 2u) {
                    KEEL_TRY_ASSIGN(found_mask, rc.read_le32());
                    KEEL_TRY_ASSIGN(found_mem_sz, rc.read_len(sb.sizeof_size));
                }
                matched = true;
                return false;
            },
            a));

        if (!matched || found_addr == kUndefAddr) return Error{ErrorCode::NotFound, 0};
        KEEL_TRY_ASSIGN(const u64 f_off, sb.to_file_offset(found_addr));
        const u64 rsize = reader.size();
        if (f_off > rsize || found_len > rsize - f_off || found_len > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::EndOfFile, 0};
        }
        if (bth.type != 2u && fapl.max_decompress_bytes > 0u && found_len > as<u64>(fapl.max_decompress_bytes)) {
            return Error{ErrorCode::OutOfRange, 0};
        }
        Array<u8> raw(a);
        raw.resize(as<usize>(found_len));
        KEEL_TRY(reader.read_exact(f_off, raw.as_mut_ref()));
        if (bth.type == 2u) {
            if ((fapl.max_decompress_bytes > 0u && found_mem_sz > as<u64>(fapl.max_decompress_bytes)) ||
                found_mem_sz > as<u64>(Limits<usize>::kMax)) {
                return Error{ErrorCode::OutOfRange, 0};
            }
            return apply_filters_decode(io_filters, found_mask, raw.as_ref(), as<usize>(found_mem_sz), fapl, a);
        }
        return raw;
    }

    return Error{ErrorCode::NotSupported, 0};
}

} // namespace keel::hdf5::detail
