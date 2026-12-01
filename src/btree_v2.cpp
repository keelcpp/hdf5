#include "internal/btree_v2.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "keel/arena.h"
#include "keel/small_array.h"

namespace keel::hdf5::detail {

namespace {

struct LevelGeometry {
    u64 max_nrec = 0u;
    u64 total_max_rec = 0u;
    u8 child_nrec_width = 0u;
    u8 child_tot_width = 0u;
};

[[nodiscard]] Result<SmallArray<LevelGeometry, 16>> compute_level_geometries(const BTreeV2Header& hdr, u8 sizeof_addr,
                                                                             Allocator* alloc) {
    if (hdr.node_size <= 10u || hdr.record_size == 0u || hdr.depth > 64u) {
        return Error{ErrorCode::InvalidData, 0};
    }
    SmallArray<LevelGeometry, 16> levels(alloc);
    levels.resize(as<usize>(hdr.depth) + 1u);

    const u64 leaf_max = as<u64>(hdr.node_size - 10u) / as<u64>(hdr.record_size);
    if (leaf_max == 0u) return Error{ErrorCode::InvalidData, 0};
    levels[0].max_nrec = leaf_max;
    levels[0].total_max_rec = leaf_max;

    for (usize d = 1u; d <= as<usize>(hdr.depth); ++d) {
        const u8 nrec_w = min_uint_bytes_exact(levels[d - 1u].max_nrec);
        const u8 tot_w = (d == 1u) ? 0u : min_uint_bytes_exact(levels[d - 1u].total_max_rec);
        const u64 ptr_stride = as<u64>(sizeof_addr) + as<u64>(nrec_w) + as<u64>(tot_w);
        if (as<u64>(hdr.node_size) <= 10u + ptr_stride) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const u64 max_r = (as<u64>(hdr.node_size) - 10u - ptr_stride) / (as<u64>(hdr.record_size) + ptr_stride);
        if (max_r == 0u) return Error{ErrorCode::InvalidData, 0};
        levels[d].max_nrec = max_r;
        levels[d].child_nrec_width = nrec_w;
        levels[d].child_tot_width = tot_w;

        u64 sub_prod = 0u;
        u64 tot_max = 0u;
        if (!mul_u64(max_r + 1u, levels[d - 1u].total_max_rec, sub_prod) || !add_u64(sub_prod, max_r, tot_max)) {
            tot_max = Limits<u64>::kMax;
        }
        levels[d].total_max_rec = tot_max;
    }
    return levels;
}

Result<bool> traverse_bt2_node(const ByteReader& reader, const Superblock& sb, const BTreeV2Header& hdr,
                               ArrayRef<LevelGeometry> geoms, Addr node_addr, u16 nrec, u16 level, usize rem_depth,
                               bool use_cmp, FunctionRef<i32(ByteRef)> cmp_fn,
                               FunctionRef<Result<bool>(ByteRef)> visit_fn, Allocator* alloc) {
    if (rem_depth == 0u) return Error{ErrorCode::OutOfRange, 0};
    if (node_addr == kUndefAddr || nrec == 0u) return true;

    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(node_addr));
    const usize rec_sz = as<usize>(hdr.record_size);

    ArenaTemp scratch = get_scratch(alloc);

    if (level == 0u) {
        // Leaf Node (`BTLF`): [4B "BTLF"][u8 ver=0][u8 type][nrec * rec_sz][4B lookup3]
        const usize leaf_bytes = 6u + as<usize>(nrec) * rec_sz + 4u;
        if (leaf_bytes > as<usize>(hdr.node_size)) return Error{ErrorCode::InvalidData, 0};
        Array<u8> buf(scratch.allocator());
        buf.resize(leaf_bytes);
        KEEL_TRY(reader.read_exact(file_off, buf.as_mut_ref()));
        if (!mem_eq(buf.data(), "BTLF", 4u) || buf[4] != 0u || buf[5] != hdr.type) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const usize csum_off = leaf_bytes - 4u;
        if (lookup3_checksum(ByteRef(buf.data(), csum_off)) != read_le32(buf.data() + csum_off)) {
            return Error{ErrorCode::VerificationFailed, 0};
        }

        for (usize i = 0u; i < as<usize>(nrec); ++i) {
            const ByteRef rec(buf.data() + 6u + i * rec_sz, rec_sz);
            if (use_cmp) {
                const i32 c = cmp_fn(rec);
                if (c < 0) break; // Target < rec in sorted leaf -> no later records can match
                if (c == 0) {
                    KEEL_TRY_ASSIGN(const bool keep_going, visit_fn(rec));
                    if (!keep_going) return false;
                }
            } else {
                KEEL_TRY_ASSIGN(const bool keep_going, visit_fn(rec));
                if (!keep_going) return false;
            }
        }
        return true;
    }

    // Internal Node (`BTIN`):
    // [4B "BTIN"][u8 ver=0][u8 type][nrec * rec_sz][(nrec + 1) * child_ptr][4B lookup3]
    const LevelGeometry& lg = geoms[level];
    const usize ptr_stride = as<usize>(sb.sizeof_addr) + as<usize>(lg.child_nrec_width) + as<usize>(lg.child_tot_width);
    const usize int_bytes = 6u + as<usize>(nrec) * rec_sz + (as<usize>(nrec) + 1u) * ptr_stride + 4u;
    if (int_bytes > as<usize>(hdr.node_size)) return Error{ErrorCode::InvalidData, 0};

    Array<u8> buf(scratch.allocator());
    buf.resize(int_bytes);
    KEEL_TRY(reader.read_exact(file_off, buf.as_mut_ref()));
    if (!mem_eq(buf.data(), "BTIN", 4u) || buf[4] != 0u || buf[5] != hdr.type) {
        return Error{ErrorCode::InvalidData, 0};
    }
    const usize csum_off = int_bytes - 4u;
    if (lookup3_checksum(ByteRef(buf.data(), csum_off)) != read_le32(buf.data() + csum_off)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }

    const usize ptrs_base = 6u + as<usize>(nrec) * rec_sz;
    auto read_child_ptr = [&](usize child_idx, Addr& c_addr, u16& c_nrec) -> Error {
        BinaryCursor pcur(ByteRef(buf.data() + ptrs_base + child_idx * ptr_stride, ptr_stride));
        KEEL_TRY_ASSIGN(c_addr, pcur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(const u64 nr64, pcur.read_uint_le(lg.child_nrec_width));
        c_nrec = saturate<u16>(nr64);
        return Error::ok();
    };

    for (usize i = 0u; i < as<usize>(nrec); ++i) {
        const ByteRef rec(buf.data() + 6u + i * rec_sz, rec_sz);
        const i32 c = use_cmp ? cmp_fn(rec) : 0;

        if (!use_cmp || c <= 0) {
            Addr c_addr = kUndefAddr;
            u16 c_nrec = 0u;
            KEEL_TRY(read_child_ptr(i, c_addr, c_nrec));
            KEEL_TRY_ASSIGN(const bool keep_going,
                            traverse_bt2_node(reader, sb, hdr, geoms, c_addr, c_nrec, as<u16>(level - 1u),
                                              rem_depth - 1u, use_cmp, cmp_fn, visit_fn, alloc));
            if (!keep_going) return false;
        }

        if (use_cmp) {
            if (c < 0) return true; // Strictly less than divider record[i] -> no need to inspect right subtrees!
            if (c == 0) {
                KEEL_TRY_ASSIGN(const bool keep_going, visit_fn(rec));
                if (!keep_going) return false;
            }
        } else {
            KEEL_TRY_ASSIGN(const bool keep_going, visit_fn(rec));
            if (!keep_going) return false;
        }
    }

    // Visit rightmost child `nrec`
    Addr right_addr = kUndefAddr;
    u16 right_nrec = 0u;
    KEEL_TRY(read_child_ptr(as<usize>(nrec), right_addr, right_nrec));
    return traverse_bt2_node(reader, sb, hdr, geoms, right_addr, right_nrec, as<u16>(level - 1u), rem_depth - 1u,
                             use_cmp, cmp_fn, visit_fn, alloc);
}

} // namespace

Result<BTreeV2Header> read_btree_v2_header(const ByteReader& reader, const Superblock& sb, Addr bthd_addr) {
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(bthd_addr));
    const usize hdr_len = 16u + as<usize>(sb.sizeof_addr) + 2u + as<usize>(sb.sizeof_size) + 4u;
    u8 buf[48] = {};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(buf, hdr_len)));
    if (!mem_eq(buf, "BTHD", 4u)) return Error{ErrorCode::InvalidData, 0};

    const usize csum_off = hdr_len - 4u;
    if (lookup3_checksum(ByteRef(buf, csum_off)) != read_le32(buf + csum_off)) {
        return Error{ErrorCode::VerificationFailed, 0};
    }

    BinaryCursor cur(ByteRef(buf, csum_off), 4u);
    BTreeV2Header out{};
    out.header_addr = bthd_addr;
    KEEL_TRY_ASSIGN(out.version, cur.read_u8());
    if (out.version != 0u) return Error{ErrorCode::NotSupported, 0};
    KEEL_TRY_ASSIGN(out.type, cur.read_u8());
    KEEL_TRY_ASSIGN(out.node_size, cur.read_le32());
    KEEL_TRY_ASSIGN(out.record_size, cur.read_le16());
    KEEL_TRY_ASSIGN(out.depth, cur.read_le16());
    KEEL_TRY_ASSIGN(out.split_percent, cur.read_u8());
    KEEL_TRY_ASSIGN(out.merge_percent, cur.read_u8());
    KEEL_TRY_ASSIGN(out.root_node_addr, cur.read_addr(sb.sizeof_addr));
    KEEL_TRY_ASSIGN(out.num_records_in_root, cur.read_le16());
    KEEL_TRY_ASSIGN(out.total_records, cur.read_len(sb.sizeof_size));
    return out;
}

Error iterate_btree_v2(const ByteReader& reader, const Superblock& sb, const BTreeV2Header& hdr, usize max_depth,
                       FunctionRef<Result<bool>(ByteRef record)> on_record, Allocator* alloc) {
    if (hdr.root_node_addr == kUndefAddr || hdr.total_records == 0u || hdr.num_records_in_root == 0u) {
        return Error::ok();
    }
    if (as<usize>(hdr.depth) > max_depth) return Error{ErrorCode::OutOfRange, 0};
    Allocator* a = resolve_alloc(alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(auto geoms, compute_level_geometries(hdr, sb.sizeof_addr, scratch.allocator()));
    auto dummy_cmp = [](ByteRef) noexcept -> i32 { return 0; };
    KEEL_TRY_ASSIGN(const bool done,
                    traverse_bt2_node(reader, sb, hdr, geoms.as_ref(), hdr.root_node_addr, hdr.num_records_in_root,
                                      hdr.depth, max_depth + 2u, false, dummy_cmp, on_record, a));
    (void)done;
    return Error::ok();
}

Error search_btree_v2(const ByteReader& reader, const Superblock& sb, const BTreeV2Header& hdr, usize max_depth,
                      FunctionRef<i32(ByteRef record)> cmp_record,
                      FunctionRef<Result<bool>(ByteRef record)> on_candidate, Allocator* alloc) {
    if (hdr.root_node_addr == kUndefAddr || hdr.total_records == 0u || hdr.num_records_in_root == 0u) {
        return Error::ok();
    }
    if (as<usize>(hdr.depth) > max_depth) return Error{ErrorCode::OutOfRange, 0};
    Allocator* a = resolve_alloc(alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(auto geoms, compute_level_geometries(hdr, sb.sizeof_addr, scratch.allocator()));
    KEEL_TRY_ASSIGN(const bool done,
                    traverse_bt2_node(reader, sb, hdr, geoms.as_ref(), hdr.root_node_addr, hdr.num_records_in_root,
                                      hdr.depth, max_depth + 2u, true, cmp_record, on_candidate, a));
    (void)done;
    return Error::ok();
}

} // namespace keel::hdf5::detail
