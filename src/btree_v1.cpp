#include "internal/btree_v1.h"

#include "internal/binary_io.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

namespace {

[[nodiscard]] i32 cmp_str(StringRef a, StringRef b) noexcept {
    const usize n = min(a.size(), b.size());
    for (usize i = 0u; i < n; ++i) {
        const u8 ca = as<u8>(a[i]);
        const u8 cb = as<u8>(b[i]);
        if (ca < cb) return -1;
        if (ca > cb) return 1;
    }
    if (a.size() < b.size()) return -1;
    if (a.size() > b.size()) return 1;
    return 0;
}

[[nodiscard]] LinkInfo decode_snod_entry(StringRef name, Addr ohdr_addr, u32 cache_type, ByteRef scratchpad,
                                         const LocalHeap& lheap, Allocator* alloc) {
    LinkInfo li(alloc);
    li.name = String::from(name, alloc);
    li.name_encoding = CharEncoding::Ascii;
    if (cache_type == 2u && scratchpad.size() >= 4u) {
        li.type = LinkType::Soft;
        const u32 target_off = read_le32(scratchpad.data());
        if (auto tgt = lheap.get_string(target_off); tgt.is_ok()) {
            li.soft_target = String::from(*tgt, alloc);
        }
    } else {
        li.type = LinkType::Hard;
        li.target_addr = ohdr_addr;
    }
    return li;
}

Error parse_snod_node(const ByteReader& reader, const Superblock& sb, Addr snod_addr, const LocalHeap& lheap,
                      StringRef filter_name, bool filter_only, Array<LinkInfo>& out, Allocator* alloc) {
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(snod_addr));
    u8 hdr[8] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(hdr, 8u)));
    if (!mem_eq(hdr, "SNOD", 4u)) return Error{ErrorCode::InvalidData, 0};
    const u8 ver = hdr[4];
    if (ver != 1u) return Error{ErrorCode::NotSupported, 0};
    const usize num_syms = as<usize>(read_le16(hdr + 6u));

    const usize entry_sz = as<usize>(sb.sizeof_size) + as<usize>(sb.sizeof_addr) + 4u + 4u + 16u;
    usize body_bytes = 0u;
    if (!mul_usize(num_syms, entry_sz, body_bytes)) return Error{ErrorCode::Overflow, 0};

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> body(scratch.allocator());
    body.resize(body_bytes);
    KEEL_TRY(reader.read_exact(file_off + 8u, body.as_mut_ref()));

    BinaryCursor cur(body.as_ref());
    for (usize i = 0u; i < num_syms; ++i) {
        KEEL_TRY_ASSIGN(const u64 name_off, cur.read_len(sb.sizeof_size));
        KEEL_TRY_ASSIGN(const Addr ohdr_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(const u32 cache_type, cur.read_le32());
        KEEL_TRY(cur.skip(4u));
        KEEL_TRY_ASSIGN(const ByteRef sp, cur.read_bytes(16u));
        KEEL_TRY_ASSIGN(const StringRef nm, lheap.get_string(name_off));
        if (filter_only) {
            if (nm == filter_name) {
                out.push_back(decode_snod_entry(nm, ohdr_addr, cache_type, sp, lheap, alloc));
                return Error::ok();
            }
        } else {
            out.push_back(decode_snod_entry(nm, ohdr_addr, cache_type, sp, lheap, alloc));
        }
    }
    return Error::ok();
}

Error traverse_sym_btree(const ByteReader& reader, const Superblock& sb, Addr node_addr, const LocalHeap& lheap,
                         StringRef filter_name, bool filter_only, usize depth, usize max_depth, Array<LinkInfo>& out,
                         Allocator* alloc) {
    if (depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(node_addr));

    const usize hdr_len = 8u + as<usize>(sb.sizeof_addr) * 2u;
    u8 hdr[24] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(hdr, hdr_len)));
    if (!mem_eq(hdr, "TREE", 4u)) return Error{ErrorCode::InvalidData, 0};
    const u8 node_type = hdr[4];
    const u8 node_level = hdr[5];
    const usize entries_used = as<usize>(read_le16(hdr + 6u));
    if (node_type != 0u) return Error{ErrorCode::InvalidData, 0};
    if (entries_used == 0u) return Error::ok();

    // Node body contains: K[0], C[0], K[1], C[1], ..., K[entries_used - 1], C[entries_used - 1], K[entries_used]
    const usize stride = as<usize>(sb.sizeof_size) + as<usize>(sb.sizeof_addr);
    usize body_len = 0u;
    if (!mul_usize(entries_used, stride, body_len) || !add_usize(body_len, as<usize>(sb.sizeof_size), body_len)) {
        return Error{ErrorCode::Overflow, 0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> body(scratch.allocator());
    body.resize(body_len);
    KEEL_TRY(reader.read_exact(file_off + as<u64>(hdr_len), body.as_mut_ref()));

    BinaryCursor cur(body.as_ref());
    SmallArray<u64, 32> keys(scratch.allocator());
    SmallArray<Addr, 32> children(scratch.allocator());
    keys.reserve(entries_used + 1u);
    children.reserve(entries_used);

    for (usize i = 0u; i < entries_used; ++i) {
        KEEL_TRY_ASSIGN(const u64 k, cur.read_len(sb.sizeof_size));
        KEEL_TRY_ASSIGN(const Addr c, cur.read_addr(sb.sizeof_addr));
        keys.push_back(k);
        children.push_back(c);
    }
    KEEL_TRY_ASSIGN(const u64 last_k, cur.read_len(sb.sizeof_size));
    keys.push_back(last_k);

    for (usize i = 0u; i < entries_used; ++i) {
        if (filter_only) {
            // Child `i` covers keys in `(key[i], key[i+1]]` (with child 0 also covering `<= key[0]`).
            if (i + 1u < entries_used) {
                KEEL_TRY_ASSIGN(const StringRef hi_key, lheap.get_string(keys[i + 1u]));
                if (cmp_str(filter_name, hi_key) > 0) {
                    continue;
                }
            }
            if (i > 0u) {
                KEEL_TRY_ASSIGN(const StringRef lo_key, lheap.get_string(keys[i]));
                if (cmp_str(filter_name, lo_key) <= 0) {
                    continue;
                }
            }
        }
        if (node_level == 0u) {
            KEEL_TRY(parse_snod_node(reader, sb, children[i], lheap, filter_name, filter_only, out, alloc));
        } else {
            KEEL_TRY(traverse_sym_btree(reader, sb, children[i], lheap, filter_name, filter_only, depth + 1u,
                                        max_depth, out, alloc));
        }
        if (filter_only && !out.empty()) return Error::ok();
    }
    return Error::ok();
}

[[nodiscard]] bool chunk_intersects_box(ArrayRef<u64> chunk_off, ArrayRef<u64> chunk_dims, ArrayRef<u64> box_lo,
                                        ArrayRef<u64> box_hi_inc) noexcept {
    if (box_lo.empty()) return true;
    for (usize d = 0u; d < chunk_dims.size(); ++d) {
        const u64 c_lo = chunk_off[d];
        u64 c_hi_excl = 0u;
        if (!add_u64(c_lo, chunk_dims[d], c_hi_excl)) c_hi_excl = Limits<u64>::kMax;
        if (c_hi_excl <= box_lo[d] || c_lo > box_hi_inc[d]) return false;
    }
    return true;
}

Error traverse_chunk_btree_v1(const ByteReader& reader, const Superblock& sb, Addr node_addr, ArrayRef<u64> chunk_dims,
                              ArrayRef<u64> box_lo, ArrayRef<u64> box_hi_inc, usize depth, usize max_depth,
                              usize max_chunks, Array<ChunkRecord>& out, Allocator* alloc) {
    if (max_depth > 0u && depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(node_addr));

    const usize hdr_len = 8u + as<usize>(sb.sizeof_addr) * 2u;
    u8 hdr[24] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(hdr, hdr_len)));
    if (!mem_eq(hdr, "TREE", 4u)) return Error{ErrorCode::InvalidData, 0};
    const u8 node_type = hdr[4];
    const u8 node_level = hdr[5];
    const usize entries_used = as<usize>(read_le16(hdr + 6u));
    if (node_type != 1u) return Error{ErrorCode::InvalidData, 0};
    if (entries_used == 0u) return Error::ok();

    const usize rank = chunk_dims.size();
    // Key layout in TREE type 1: [u32 nbytes][u32 filter_mask][(rank + 1) * u64 chunk_offsets]
    const usize key_len = 8u + (rank + 1u) * 8u;
    const usize stride = key_len + as<usize>(sb.sizeof_addr);
    usize body_len = 0u;
    if (!mul_usize(entries_used, stride, body_len) || !add_usize(body_len, key_len, body_len)) {
        return Error{ErrorCode::Overflow, 0};
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<u8> body(scratch.allocator());
    body.resize(body_len);
    KEEL_TRY(reader.read_exact(file_off + as<u64>(hdr_len), body.as_mut_ref()));

    BinaryCursor cur(body.as_ref());
    SmallArray<u64, 4> lo_key_coords(scratch.allocator());
    SmallArray<u64, 4> hi_key_coords(scratch.allocator());
    lo_key_coords.resize(rank);
    hi_key_coords.resize(rank);

    for (usize i = 0u; i < entries_used; ++i) {
        const usize entry_pos = i * stride;
        KEEL_TRY(cur.seek(entry_pos));
        KEEL_TRY_ASSIGN(const u32 nbytes, cur.read_le32());
        KEEL_TRY_ASSIGN(const u32 fmask, cur.read_le32());
        for (usize d = 0u; d < rank; ++d) {
            KEEL_TRY_ASSIGN(lo_key_coords[d], cur.read_le64());
        }
        KEEL_TRY(cur.skip(8u)); // trailing (rank)-th dimension offset
        KEEL_TRY_ASSIGN(const Addr child_addr, cur.read_addr(sb.sizeof_addr));

        if (node_level == 0u) {
            if (child_addr != kUndefAddr && nbytes > 0u &&
                chunk_intersects_box(lo_key_coords.as_ref(), chunk_dims, box_lo, box_hi_inc)) {
                if (max_chunks > 0u && out.size() >= max_chunks) return Error{ErrorCode::OutOfRange, 0};
                ChunkRecord rec(alloc);
                rec.elem_offset.resize(rank);
                for (usize d = 0u; d < rank; ++d) rec.elem_offset[d] = lo_key_coords[d];
                rec.chunk_addr = child_addr;
                rec.nbytes = nbytes;
                rec.filter_mask = fmask;
                out.push_back(keel::move(rec));
            }
        } else {
            // Read K[i+1] to bound the leading dimension in lexicographical chunk order!
            KEEL_TRY(cur.seek(entry_pos + stride + 8u));
            for (usize d = 0u; d < rank; ++d) {
                KEEL_TRY_ASSIGN(hi_key_coords[d], cur.read_le64());
            }
            if (!box_lo.empty() && rank > 0u) {
                // In lexicographical order on dimension 0: all chunks in child[i] have coord[0] >= lo_key_coords[0]
                // and coord[0] <= hi_key_coords[0]. Prune subtrees strictly outside box[0]!
                u64 subtree_max_end0 = 0u;
                if (!add_u64(hi_key_coords[0], chunk_dims[0], subtree_max_end0)) {
                    subtree_max_end0 = Limits<u64>::kMax;
                }
                if (lo_key_coords[0] > box_hi_inc[0] || subtree_max_end0 <= box_lo[0]) {
                    continue;
                }
            }
            KEEL_TRY(traverse_chunk_btree_v1(reader, sb, child_addr, chunk_dims, box_lo, box_hi_inc, depth + 1u,
                                             max_depth, max_chunks, out, alloc));
        }
    }
    return Error::ok();
}

} // namespace

Result<Array<LinkInfo>> read_symbol_table_links(const ByteReader& reader, const Superblock& sb, Addr btree_addr,
                                                const LocalHeap& lheap, usize max_depth, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    Array<LinkInfo> out(a);
    KEEL_TRY(traverse_sym_btree(reader, sb, btree_addr, lheap, {}, false, 0u, max_depth, out, a));
    return out;
}

Result<Optional<LinkInfo>> find_symbol_table_link(const ByteReader& reader, const Superblock& sb, Addr btree_addr,
                                                  const LocalHeap& lheap, StringRef target_name, usize max_depth,
                                                  Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    Array<LinkInfo> out(a);
    KEEL_TRY(traverse_sym_btree(reader, sb, btree_addr, lheap, target_name, true, 0u, max_depth, out, a));
    if (out.empty()) return Optional<LinkInfo>{};
    return Optional<LinkInfo>(keel::move(out[0]));
}

Result<Array<ChunkRecord>> query_btree_v1_chunks(const ByteReader& reader, const Superblock& sb, Addr btree_addr,
                                                 ArrayRef<u64> chunk_dims, ArrayRef<u64> box_lo,
                                                 ArrayRef<u64> box_hi_inclusive, usize max_depth, usize max_chunks,
                                                 Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    Array<ChunkRecord> out(a);
    if (btree_addr == kUndefAddr) return out;
    KEEL_TRY(traverse_chunk_btree_v1(reader, sb, btree_addr, chunk_dims, box_lo, box_hi_inclusive, 0u, max_depth,
                                     max_chunks, out, a));
    return out;
}

} // namespace keel::hdf5::detail
