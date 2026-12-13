#include "internal/selection_iter.h"

#include "internal/binary_io.h"
#include "internal/chunk_index.h"
#include "internal/filter_pipeline.h"
#include "internal/type_codec.h"
#include "keel/algo.h"
#include "keel/arena.h"
#include "keel/fs.h"

namespace keel::hdf5::detail {

namespace {

void append_or_merge_run(Array<LinearRun>& runs, u64 idx, u64 cnt) {
    if (cnt == 0u) return;
    if (!runs.empty() && runs.back().linear_index + runs.back().count == idx) {
        runs.back().count += cnt;
    } else {
        runs.push_back(LinearRun{idx, cnt});
    }
}

[[nodiscard]] SmallArray<u64, 4> compute_row_major_strides(ArrayRef<u64> dims, Allocator* alloc) {
    SmallArray<u64, 4> st(alloc);
    st.resize(dims.size());
    u64 acc = 1u;
    for (usize rev = dims.size(); rev > 0u; --rev) {
        const usize d = rev - 1u;
        st[d] = acc;
        acc *= dims[d];
    }
    return st;
}

[[nodiscard]] bool apply_sel_offset(u64 coord, ArrayRef<i64> off, usize d, u64& out) noexcept {
    if (off.empty() || off[d] == 0) {
        out = coord;
        return true;
    }
    if (off[d] > 0) return add_u64(coord, as<u64>(off[d]), out);
    const u64 mag = as<u64>(0ULL - as<u64>(off[d]));
    if (coord < mag) return false;
    out = coord - mag;
    return true;
}

void emit_box_runs(const HyperBox& box, ArrayRef<i64> off, ArrayRef<u64> dim_strides, Array<LinearRun>& out,
                   Allocator* scratch_alloc) {
    const usize r = box.lo.size();
    if (r == 0u) {
        append_or_merge_run(out, 0u, 1u);
        return;
    }
    const u64 inner_len = box.hi[r - 1u] - box.lo[r - 1u];
    if (inner_len == 0u) return;

    u64 outer_iters = 1u;
    for (usize d = 0u; d + 1u < r; ++d) {
        outer_iters *= (box.hi[d] - box.lo[d]);
    }
    if (outer_iters == 0u) return;

    SmallArray<u64, 4> cur(scratch_alloc);
    cur.resize(r);
    for (usize d = 0u; d < r; ++d) {
        keel::discard(apply_sel_offset(box.lo[d], off, d, cur[d]));
    }

    for (u64 it = 0u; it < outer_iters; ++it) {
        u64 lin = 0u;
        for (usize d = 0u; d < r; ++d) {
            lin += cur[d] * dim_strides[d];
        }
        append_or_merge_run(out, lin, inner_len);

        if (r > 1u) {
            for (usize rev = r - 1u; rev > 0u; --rev) {
                const usize d = rev - 1u;
                ++cur[d];
                u64 hi_shifted = 0u;
                keel::discard(apply_sel_offset(box.hi[d], off, d, hi_shifted));
                if (cur[d] < hi_shifted) break;
                keel::discard(apply_sel_offset(box.lo[d], off, d, cur[d]));
            }
        }
    }
}

// Scatters `count` converted elements starting at ordinal selection position `ord_start` into `mem_runs` inside `out_buf`.
void scatter_into_mem_runs(ArrayRef<LinearRun> mem_runs, usize& run_hint, u64 ord_start, ByteRef converted_elems,
                           usize elem_bytes, MutByteRef out_buf) noexcept {
    const u64 count = (elem_bytes == 0u) ? 0u : as<u64>(converted_elems.size() / elem_bytes);
    if (count == 0u) return;

    // Fast path: single contiguous memory run (`H5S_ALL` or contiguous slice)
    if (mem_runs.size() == 1u) {
        const usize dst_off = as<usize>(mem_runs[0].linear_index + ord_start) * elem_bytes;
        mem_copy(out_buf.data() + dst_off, converted_elems.data(), converted_elems.size());
        return;
    }

    // General multi-run scatter
    u64 rem = count;
    u64 cur_ord = ord_start;
    usize src_byte_off = 0u;

    // Locate starting run using prefix cursor or linear walk if rewound
    u64 run_ord_prefix = 0u;
    usize r_idx = 0u;
    keel::unused(run_hint);
    while (r_idx < mem_runs.size() && run_ord_prefix + mem_runs[r_idx].count <= cur_ord) {
        run_ord_prefix += mem_runs[r_idx].count;
        ++r_idx;
    }

    while (rem > 0u && r_idx < mem_runs.size()) {
        const u64 in_run_off = cur_ord - run_ord_prefix;
        const u64 avail_in_run = mem_runs[r_idx].count - in_run_off;
        const u64 take = min(rem, avail_in_run);
        const usize nbytes = as<usize>(take) * elem_bytes;
        const usize dst_off = as<usize>(mem_runs[r_idx].linear_index + in_run_off) * elem_bytes;
        mem_copy(out_buf.data() + dst_off, converted_elems.data() + src_byte_off, nbytes);
        src_byte_off += nbytes;
        cur_ord += take;
        rem -= take;
        if (in_run_off + take == mem_runs[r_idx].count) {
            run_ord_prefix += mem_runs[r_idx].count;
            ++r_idx;
        }
    }
}

// Fills all selected elements in `mem_runs` inside `out_buf` with `converted_fill_elem` (of size `elem_bytes`).
void fill_mem_runs(ArrayRef<LinearRun> mem_runs, ByteRef converted_fill_elem, MutByteRef out_buf) noexcept {
    const usize elem_bytes = converted_fill_elem.size();
    if (elem_bytes == 0u) return;
    bool all_zero = true;
    for (usize b = 0u; b < elem_bytes; ++b) {
        if (converted_fill_elem[b] != 0u) {
            all_zero = false;
            break;
        }
    }
    for (usize r = 0u; r < mem_runs.size(); ++r) {
        u8* dst = out_buf.data() + as<usize>(mem_runs[r].linear_index) * elem_bytes;
        const usize cnt = as<usize>(mem_runs[r].count);
        if (all_zero) {
            mem_set(dst, 0, cnt * elem_bytes);
        } else {
            for (usize i = 0u; i < cnt; ++i) {
                mem_copy(dst + i * elem_bytes, converted_fill_elem.data(), elem_bytes);
            }
        }
    }
}

// Converts a single element (handling Reference width normalization when `sizeof_addr != 8`, plus `convert_elements`).
[[nodiscard]] Error convert_disk_to_mem(const Datatype& file_dt, u8 sizeof_addr, ByteRef src_disk,
                                        const Datatype& mem_dt, MutByteRef dst_mem, usize numel) noexcept {
    if (numel == 0u) return Error::ok();
    if (file_dt.kind == TypeClass::Reference && mem_dt.kind == TypeClass::Reference &&
        file_dt.ref_kind == mem_dt.ref_kind) {
        if (file_dt.ref_kind == RefType::Object1) {
            for (usize i = 0u; i < numel; ++i) {
                u64 addr = 0u;
                for (u8 b = 0u; b < sizeof_addr; ++b) {
                    addr |= as<u64>(src_disk[i * sizeof_addr + b]) << (as<u32>(b) * 8u);
                }
                if (addr == low_bits_mask<u64>(as<u32>(sizeof_addr) * 8u)) addr = kUndefAddr;
                write_le64(dst_mem.data() + i * 8u, addr);
            }
            return Error::ok();
        }
        if (file_dt.ref_kind == RefType::DatasetRegion1) {
            const usize disk_stride = as<usize>(sizeof_addr) + 4u;
            for (usize i = 0u; i < numel; ++i) {
                u64 haddr = 0u;
                for (u8 b = 0u; b < sizeof_addr; ++b) {
                    haddr |= as<u64>(src_disk[i * disk_stride + b]) << (as<u32>(b) * 8u);
                }
                const u32 hidx = read_le32(src_disk.data() + i * disk_stride + sizeof_addr);
                write_le64(dst_mem.data() + i * 12u, haddr);
                write_le32(dst_mem.data() + i * 12u + 8u, hidx);
            }
            return Error::ok();
        }
    }
    return convert_elements(file_dt, src_disk, mem_dt, dst_mem, numel);
}

// Reads bytes from External Data File segments (`0x0007` EFL) at logical dataset byte offset `logical_byte_off`.
Error read_from_external_segments(ArrayRef<ExternalSegment> segs, StringRef ext_prefix, u64 logical_byte_off,
                                  MutByteRef dst, Allocator* alloc) {
    usize written = 0u;
    u64 cur_logical = logical_byte_off;
    u64 seg_base = 0u;

    for (usize s = 0u; s < segs.size() && written < dst.size(); ++s) {
        const u64 seg_len = segs[s].byte_size;
        const bool unlim = (seg_len == kUnlimitedDim);
        if (!unlim && cur_logical >= seg_base + seg_len) {
            seg_base += seg_len;
            continue;
        }
        const u64 in_seg_off = cur_logical - seg_base;
        const usize want = dst.size() - written;
        const usize can_take = unlim ? want : as<usize>(min(as<u64>(want), seg_len - in_seg_off));

        PathBuf full_path(alloc);
        if (!ext_prefix.empty()) {
            path_join_into(ext_prefix, segs[s].file_name.as_ref(), full_path);
        } else {
            full_path.assign(segs[s].file_name.as_ref());
        }

        usize got = 0u;
        if (fs_is_file(full_path.as_ref())) {
            KEEL_TRY_ASSIGN(FileReader fr, FileReader::open(full_path.as_ref()));
            KEEL_TRY_ASSIGN(got, fr.read_at(segs[s].offset + in_seg_off, MutByteRef(dst.data() + written, can_take)));
        }
        if (got < can_take) {
            mem_set(dst.data() + written + got, 0, can_take - got);
        }
        written += can_take;
        cur_logical += can_take;
        if (!unlim) seg_base += seg_len;
    }
    if (written < dst.size()) {
        mem_set(dst.data() + written, 0, dst.size() - written);
    }
    return Error::ok();
}

} // namespace

Result<Array<LinearRun>> build_selection_runs(const Dataspace& space, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    Array<LinearRun> runs(a);

    if (space.space_class() == SpaceClass::Null || space.selection().kind() == SelectionKind::None) {
        return runs;
    }
    if (space.space_class() == SpaceClass::Scalar) {
        runs.push_back(LinearRun{0u, 1u});
        return runs;
    }
    if (!space.selection_valid()) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    const auto dims = space.dims();
    const usize rank = dims.size();
    const Selection& sel = space.selection();

    if (sel.kind() == SelectionKind::All && sel.offset().empty()) {
        const auto tot = space.extent_numel();
        if (!tot.has_value()) return Error{ErrorCode::Overflow, 0};
        if (*tot > 0u) runs.push_back(LinearRun{0u, *tot});
        return runs;
    }

    ArenaTemp scratch = get_scratch(a);
    const SmallArray<u64, 4> strides = compute_row_major_strides(dims, scratch.allocator());

    if (sel.kind() == SelectionKind::All) {
        HyperBox full_box(scratch.allocator());
        full_box.lo.resize(rank, 0u);
        full_box.hi.resize(rank);
        for (usize d = 0u; d < rank; ++d) full_box.hi[d] = dims[d];
        emit_box_runs(full_box, sel.offset(), strides.as_ref(), runs, scratch.allocator());
        return runs;
    }

    if (sel.kind() == SelectionKind::RegularHyperslab) {
        const Hyperslab& hs = sel.regular_hyperslab();
        // Coalesce dimensions where stride[d] == block[d]
        SmallArray<u64, 4> eff_cnt(scratch.allocator());
        SmallArray<u64, 4> eff_blk(scratch.allocator());
        eff_cnt.resize(rank);
        eff_blk.resize(rank);
        u64 total_blocks = 1u;
        for (usize d = 0u; d < rank; ++d) {
            if (hs.count[d] > 1u && hs.stride[d] == hs.block[d]) {
                eff_cnt[d] = 1u;
                eff_blk[d] = hs.count[d] * hs.block[d];
            } else {
                eff_cnt[d] = hs.count[d];
                eff_blk[d] = hs.block[d];
            }
            if (!mul_u64(total_blocks, eff_cnt[d], total_blocks)) return Error{ErrorCode::Overflow, 0};
        }

        SmallArray<u64, 4> bidx(scratch.allocator());
        bidx.resize(rank, 0u);
        HyperBox box(scratch.allocator());
        box.lo.resize(rank);
        box.hi.resize(rank);

        for (u64 b = 0u; b < total_blocks; ++b) {
            for (usize d = 0u; d < rank; ++d) {
                box.lo[d] = hs.start[d] + bidx[d] * hs.stride[d];
                box.hi[d] = box.lo[d] + eff_blk[d];
            }
            emit_box_runs(box, sel.offset(), strides.as_ref(), runs, scratch.allocator());

            for (usize rev = rank; rev > 0u; --rev) {
                const usize d = rev - 1u;
                ++bidx[d];
                if (bidx[d] < eff_cnt[d]) break;
                bidx[d] = 0u;
            }
        }
        return runs;
    }

    if (sel.kind() == SelectionKind::IrregularHyperslab) {
        const auto boxes = sel.irregular_boxes();
        for (usize i = 0u; i < boxes.size(); ++i) {
            emit_box_runs(boxes[i], sel.offset(), strides.as_ref(), runs, scratch.allocator());
        }
        // HDF5 irregular hyperslab iteration order is strictly increasing row-major coordinate order!
        sort(runs.as_mut_ref(), [](const LinearRun& x, const LinearRun& y) noexcept {
            return x.linear_index < y.linear_index;
        });
        return runs;
    }

    if (sel.kind() == SelectionKind::Points) {
        const auto pts = sel.point_coords_flat();
        const usize npts = pts.size() / rank;
        runs.reserve(npts);
        for (usize p = 0u; p < npts; ++p) {
            u64 lin = 0u;
            for (usize d = 0u; d < rank; ++d) {
                u64 c = 0u;
                if (!apply_sel_offset(pts[p * rank + d], sel.offset(), d, c)) {
                    return Error{ErrorCode::OutOfRange, 0};
                }
                lin += c * strides[d];
            }
            // Note: HDF5 point selection preserves exact caller point order (do NOT sort)!
            append_or_merge_run(runs, lin, 1u);
        }
        return runs;
    }

    return Error{ErrorCode::InvalidArgument, 0};
}

Error decode_serialized_selection(BinaryCursor& cur, Dataspace& space, Allocator* scratch_alloc) {
    KEEL_TRY_ASSIGN(const u32 sel_type, cur.read_le32());
    if (sel_type == 0u) {
        // H5S_SEL_NONE: in VDS/H5S encode, v1/v2 still writes `[u32 ver][8B pad+len]` if versioned, or nothing in H5R?
        // Check if `[ver == 1, pad == 0, len == 0]` follows (when remaining >= 12 and next u32 is 1..3 and len==0):
        if (cur.remaining() >= 12u) {
            const ByteRef all = cur.full_bytes();
            const usize p = cur.pos();
            const u32 maybe_ver = read_le32(all.data() + p);
            const u32 maybe_len = read_le32(all.data() + p + 8u);
            if ((maybe_ver == 1u || maybe_ver == 2u) && maybe_len == 0u) {
                KEEL_TRY(cur.skip(12u));
            }
        }
        space.select_none();
        return Error::ok();
    }
    if (sel_type == 3u) {
        // H5S_SEL_ALL: in H5Sencode (used by VDS), followed by `[u32 ver=1][u32 pad=0][u32 len=0]` (12 bytes)!
        // In H5R_DATASET_REGION1, H5S_SEL_ALL may have 12 bytes or 0 remaining bytes.
        if (cur.remaining() >= 12u) {
            const ByteRef all = cur.full_bytes();
            const usize p = cur.pos();
            const u32 maybe_ver = read_le32(all.data() + p);
            const u32 maybe_len = read_le32(all.data() + p + 8u);
            if ((maybe_ver == 1u || maybe_ver == 2u) && maybe_len == 0u) {
                KEEL_TRY(cur.skip(12u));
            }
        }
        space.select_all();
        return Error::ok();
    }

    if (sel_type == 1u) {
        KEEL_TRY_ASSIGN(const u32 ver, cur.read_le32());
        u8 enc_w = 4u;
        u32 rank = 0u;
        u64 npts = 0u;
        if (ver == 1u) {
            KEEL_TRY(cur.skip(8u));
            KEEL_TRY_ASSIGN(rank, cur.read_le32());
            KEEL_TRY_ASSIGN(const u32 np32, cur.read_le32());
            npts = np32;
            enc_w = 4u;
        } else if (ver == 2u) {
            KEEL_TRY_ASSIGN(enc_w, cur.read_u8());
            KEEL_TRY_ASSIGN(rank, cur.read_le32());
            KEEL_TRY_ASSIGN(npts, cur.read_uint_le(enc_w));
        } else {
            return Error{ErrorCode::NotSupported, 0};
        }
        if (space.rank() == 0u && rank > 0u) {
            SmallArray<u64, 4> dummy_dims(scratch_alloc);
            dummy_dims.resize(rank, kUnlimitedDim - 1u);
            KEEL_TRY(space.set_extent_simple(dummy_dims.as_ref()));
        }
        if (as<usize>(rank) != space.rank()) return Error{ErrorCode::InvalidData, 0};
        usize flat_cnt = 0u;
        usize need_bytes = 0u;
        if (!mul_usize(as<usize>(npts), as<usize>(rank), flat_cnt) ||
            !mul_usize(flat_cnt, as<usize>(enc_w), need_bytes) || need_bytes > cur.remaining()) {
            return Error{ErrorCode::EndOfFile, 0};
        }
        Array<u64> coords(scratch_alloc);
        coords.resize(flat_cnt);
        for (usize i = 0u; i < flat_cnt; ++i) {
            KEEL_TRY_ASSIGN(coords[i], cur.read_uint_le(enc_w));
        }
        return space.select_elements(SelectOp::Set, coords.as_ref());
    }

    if (sel_type == 2u) {
        KEEL_TRY_ASSIGN(const u32 ver, cur.read_le32());
        if (ver == 1u) {
            KEEL_TRY(cur.skip(8u));
            KEEL_TRY_ASSIGN(const u32 rank, cur.read_le32());
            KEEL_TRY_ASSIGN(const u32 nblocks, cur.read_le32());
            if (space.rank() == 0u && rank > 0u) {
                SmallArray<u64, 4> dummy_dims(scratch_alloc);
                dummy_dims.resize(rank, kUnlimitedDim - 1u);
                KEEL_TRY(space.set_extent_simple(dummy_dims.as_ref()));
            }
            if (as<usize>(rank) != space.rank()) return Error{ErrorCode::InvalidData, 0};
            space.select_none();
            SmallArray<u64, 4> st(scratch_alloc);
            SmallArray<u64, 4> cnt(scratch_alloc);
            st.resize(rank);
            cnt.resize(rank);
            for (u32 b = 0u; b < nblocks; ++b) {
                for (u32 d = 0u; d < rank; ++d) {
                    KEEL_TRY_ASSIGN(const u32 lo, cur.read_le32());
                    st[d] = lo;
                }
                for (u32 d = 0u; d < rank; ++d) {
                    KEEL_TRY_ASSIGN(const u32 hi_inc, cur.read_le32());
                    if (hi_inc < st[d]) return Error{ErrorCode::InvalidData, 0};
                    cnt[d] = hi_inc - st[d] + 1u;
                }
                KEEL_TRY(space.select_hyperslab((b == 0u) ? SelectOp::Set : SelectOp::Or, st.as_ref(), {},
                                                cnt.as_ref()));
            }
            return Error::ok();
        }
        if (ver == 2u || ver == 3u) {
            KEEL_TRY_ASSIGN(const u8 flags, cur.read_u8());
            if (ver == 2u) KEEL_TRY(cur.skip(4u));
            KEEL_TRY_ASSIGN(const u8 enc_w, cur.read_u8());
            KEEL_TRY_ASSIGN(const u32 rank, cur.read_le32());
            if (space.rank() == 0u && rank > 0u) {
                SmallArray<u64, 4> dummy_dims(scratch_alloc);
                dummy_dims.resize(rank, kUnlimitedDim - 1u);
                KEEL_TRY(space.set_extent_simple(dummy_dims.as_ref()));
            }
            if (as<usize>(rank) != space.rank()) return Error{ErrorCode::InvalidData, 0};
            space.select_none();
            if ((flags & 0x01u) != 0u) {
                SmallArray<u64, 4> st(scratch_alloc);
                SmallArray<u64, 4> sr(scratch_alloc);
                SmallArray<u64, 4> cn(scratch_alloc);
                SmallArray<u64, 4> bl(scratch_alloc);
                st.resize(rank);
                sr.resize(rank);
                cn.resize(rank);
                bl.resize(rank);
                for (u32 d = 0u; d < rank; ++d) {
                    KEEL_TRY_ASSIGN(st[d], cur.read_uint_le(enc_w));
                    KEEL_TRY_ASSIGN(sr[d], cur.read_uint_le(enc_w));
                    KEEL_TRY_ASSIGN(cn[d], cur.read_uint_le(enc_w));
                    KEEL_TRY_ASSIGN(bl[d], cur.read_uint_le(enc_w));
                }
                return space.select_hyperslab(SelectOp::Set, st.as_ref(), sr.as_ref(), cn.as_ref(), bl.as_ref());
            }
            KEEL_TRY_ASSIGN(const u64 nblocks, cur.read_uint_le(enc_w));
            SmallArray<u64, 4> st(scratch_alloc);
            SmallArray<u64, 4> cnt(scratch_alloc);
            st.resize(rank);
            cnt.resize(rank);
            for (u64 b = 0u; b < nblocks; ++b) {
                for (u32 d = 0u; d < rank; ++d) {
                    KEEL_TRY_ASSIGN(st[d], cur.read_uint_le(enc_w));
                }
                for (u32 d = 0u; d < rank; ++d) {
                    KEEL_TRY_ASSIGN(const u64 hi_inc, cur.read_uint_le(enc_w));
                    if (hi_inc < st[d]) return Error{ErrorCode::InvalidData, 0};
                    cnt[d] = hi_inc - st[d] + 1u;
                }
                KEEL_TRY(space.select_hyperslab((b == 0u) ? SelectOp::Set : SelectOp::Or, st.as_ref(), {},
                                                cnt.as_ref()));
            }
            return Error::ok();
        }
    }
    return Error{ErrorCode::NotSupported, 0};
}

Error read_dataset_selection(const ByteReader& reader, const Superblock& sb, const ParsedObjectHeader& oh,
                             const Datatype& mem_type, const Dataspace& mem_space, const Dataspace& file_space,
                             MutByteRef out_buf, const FileAccessProps& fapl, const DatasetAccessProps& dapl,
                             Allocator* alloc) {
    if (!oh.has_datatype || !oh.has_dataspace || !oh.has_layout) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const auto n_file = file_space.selected_numel();
    const auto n_mem = mem_space.selected_numel();
    if (!n_file.has_value() || !n_mem.has_value()) return Error{ErrorCode::Overflow, 0};
    if (*n_file != *n_mem) return Error{ErrorCode::InvalidArgument, 0};
    if (*n_file == 0u) return Error::ok();
    if (!file_space.selection_valid() || !mem_space.selection_valid()) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    const usize mem_elem_sz = as<usize>(mem_type.byte_size);
    const usize disk_elem_sz = as<usize>(on_disk_type_size(oh.datatype, sb.sizeof_addr));

    // Check output buffer capacity against mem_space extent (or selected bounds)
    const auto mem_ext = mem_space.extent_numel();
    usize min_buf_bytes = 0u;
    if (!mem_ext.has_value() || !mul_usize(as<usize>(*mem_ext), mem_elem_sz, min_buf_bytes)) {
        return Error{ErrorCode::Overflow, 0};
    }
    if (out_buf.size() < min_buf_bytes) return Error{ErrorCode::InvalidArgument, 0};

    Allocator* a = resolve_alloc(alloc);
    ArenaTemp scratch = get_scratch(a);

    KEEL_TRY_ASSIGN(Array<LinearRun> mem_runs, build_selection_runs(mem_space, scratch.allocator()));

    // Prepare converted single-element FillValue (in `mem_type`) for unallocated storage / missing chunks
    Array<u8> disk_fill(scratch.allocator());
    disk_fill.resize(disk_elem_sz, 0u);
    if (oh.has_fill_value && oh.fill_value.size() == disk_elem_sz) {
        mem_copy(disk_fill.data(), oh.fill_value.data(), disk_elem_sz);
    }
    Array<u8> mem_fill(scratch.allocator());
    mem_fill.resize(mem_elem_sz, 0u);
    if (oh.datatype.kind != TypeClass::VarLen) {
        KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr, disk_fill.as_ref(), mem_type, mem_fill.as_mut_ref(),
                                     1u));
    }

    // ========================================================================
    // 1. Compact, Contiguous, and External Contiguous Layouts
    // ========================================================================
    if (oh.layout.layout_class == LayoutClass::Compact || oh.layout.layout_class == LayoutClass::Contiguous) {
        const bool is_compact = (oh.layout.layout_class == LayoutClass::Compact);
        const bool has_ext = !oh.external_segments.empty();
        const bool is_unallocated = !is_compact && !has_ext && (oh.layout.data_addr == kUndefAddr);

        if (is_unallocated) {
            fill_mem_runs(mem_runs.as_ref(), mem_fill.as_ref(), out_buf);
            return Error::ok();
        }

        u64 base_file_off = 0u;
        if (!is_compact && !has_ext) {
            KEEL_TRY_ASSIGN(base_file_off, sb.to_file_offset(oh.layout.data_addr));
        }

        KEEL_TRY_ASSIGN(Array<LinearRun> file_runs, build_selection_runs(file_space, scratch.allocator()));

        Array<u8> raw_tmp(scratch.allocator());
        Array<u8> conv_tmp(scratch.allocator());
        usize mem_run_hint = 0u;
        u64 ord_pos = 0u;

        for (usize r = 0u; r < file_runs.size(); ++r) {
            const u64 elem_idx = file_runs[r].linear_index;
            const usize cnt = as<usize>(file_runs[r].count);
            const usize raw_bytes = cnt * disk_elem_sz;
            const usize conv_bytes = cnt * mem_elem_sz;

            raw_tmp.resize(raw_bytes);
            if (is_compact) {
                const usize byte_off = as<usize>(elem_idx) * disk_elem_sz;
                if (byte_off + raw_bytes > oh.layout.compact_data.size()) {
                    return Error{ErrorCode::EndOfFile, 0};
                }
                mem_copy(raw_tmp.data(), oh.layout.compact_data.data() + byte_off, raw_bytes);
            } else if (has_ext) {
                KEEL_TRY(read_from_external_segments(oh.external_segments.as_ref(), dapl.external_prefix.as_ref(),
                                                     elem_idx * as<u64>(disk_elem_sz), raw_tmp.as_mut_ref(),
                                                     scratch.allocator()));
            } else {
                const u64 read_off = base_file_off + elem_idx * as<u64>(disk_elem_sz);
                KEEL_TRY(reader.read_exact(read_off, raw_tmp.as_mut_ref()));
            }

            // Fast zero-copy-extra scatter when `mem_runs` is a single contiguous buffer & types match
            if (mem_runs.size() == 1u && oh.datatype.equals(mem_type) && oh.datatype.kind != TypeClass::Reference) {
                const usize dst_off = as<usize>(mem_runs[0].linear_index + ord_pos) * mem_elem_sz;
                mem_copy(out_buf.data() + dst_off, raw_tmp.data(), raw_bytes);
            } else {
                conv_tmp.resize(conv_bytes);
                KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr, raw_tmp.as_ref(), mem_type,
                                             conv_tmp.as_mut_ref(), cnt));
                scatter_into_mem_runs(mem_runs.as_ref(), mem_run_hint, ord_pos, conv_tmp.as_ref(), mem_elem_sz,
                                      out_buf);
            }
            ord_pos += file_runs[r].count;
        }
        return Error::ok();
    }

    // ========================================================================
    // 2. Chunked Layout (v3 & v4 — zero redundant chunk decodes!)
    // ========================================================================
    if (oh.layout.layout_class == LayoutClass::Chunked) {
        // Pre-fill selected destination elements with FillValue so unallocated chunks need zero work.
        fill_mem_runs(mem_runs.as_ref(), mem_fill.as_ref(), out_buf);

        const usize rank = oh.dataspace.rank();
        if (rank == 0u) {
            // Scalar chunked dataset (rare, allowed in Layout v4 SingleChunk)
            const SmallArray<u64, 4> empty_box;
            KEEL_TRY_ASSIGN(Array<ChunkRecord> chunks,
                            query_chunk_index(reader, sb, oh.layout, {}, as<u32>(disk_elem_sz), oh.has_filters,
                                              empty_box.as_ref(), empty_box.as_ref(), fapl, scratch.allocator()));
            if (chunks.empty()) return Error::ok();
            KEEL_TRY_ASSIGN(const u64 c_off, sb.to_file_offset(chunks[0].chunk_addr));
            Array<u8> raw_c(scratch.allocator());
            raw_c.resize(as<usize>(chunks[0].nbytes));
            KEEL_TRY(reader.read_exact(c_off, raw_c.as_mut_ref()));
            KEEL_TRY_ASSIGN(Array<u8> dec_c, apply_filters_decode(oh.filters, chunks[0].filter_mask, raw_c.as_ref(),
                                                                  disk_elem_sz, fapl, scratch.allocator()));
            Array<u8> conv_one(scratch.allocator());
            conv_one.resize(mem_elem_sz);
            KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr, ByteRef(dec_c.data(), disk_elem_sz), mem_type,
                                         conv_one.as_mut_ref(), 1u));
            usize hint = 0u;
            scatter_into_mem_runs(mem_runs.as_ref(), hint, 0u, conv_one.as_ref(), mem_elem_sz, out_buf);
            return Error::ok();
        }

        if (oh.layout.chunk_dims.size() != rank) return Error{ErrorCode::InvalidData, 0};

        KEEL_TRY_ASSIGN(auto bbox, file_space.selection_bounds());
        KEEL_TRY_ASSIGN(Array<ChunkRecord> chunks,
                        query_chunk_index(reader, sb, oh.layout, oh.dataspace.dims(), as<u32>(disk_elem_sz),
                                          oh.has_filters, bbox.first.as_ref(), bbox.second.as_ref(), fapl,
                                          scratch.allocator()));
        if (chunks.empty()) return Error::ok();

        const auto cdims = oh.layout.chunk_dims.as_ref();
        const SmallArray<u64, 4> chunk_strides = compute_row_major_strides(cdims, scratch.allocator());
        usize uncompressed_chunk_bytes = disk_elem_sz;
        for (usize d = 0u; d < rank; ++d) {
            if (!mul_usize(uncompressed_chunk_bytes, as<usize>(cdims[d]), uncompressed_chunk_bytes)) {
                return Error{ErrorCode::Overflow, 0};
            }
        }

        const Selection& fsel = file_space.selection();
        const auto fdims = file_space.dims();

        // RegularHyperslab or All fast path: closed-form O(R) ordinal mapping per chunk!
        if (fsel.kind() == SelectionKind::All || fsel.kind() == SelectionKind::RegularHyperslab) {
            SmallArray<u64, 4> hs_start(scratch.allocator());
            SmallArray<u64, 4> hs_stride(scratch.allocator());
            SmallArray<u64, 4> hs_count(scratch.allocator());
            SmallArray<u64, 4> hs_block(scratch.allocator());
            SmallArray<u64, 4> sel_axis_len(scratch.allocator());
            hs_start.resize(rank);
            hs_stride.resize(rank);
            hs_count.resize(rank);
            hs_block.resize(rank);
            sel_axis_len.resize(rank);

            for (usize d = 0u; d < rank; ++d) {
                if (fsel.kind() == SelectionKind::All) {
                    u64 st0 = 0u;
                    keel::discard(apply_sel_offset(0u, fsel.offset(), d, st0));
                    hs_start[d] = st0;
                    hs_stride[d] = 1u;
                    hs_count[d] = fdims[d];
                    hs_block[d] = 1u;
                } else {
                    const Hyperslab& r = fsel.regular_hyperslab();
                    u64 st0 = 0u;
                    keel::discard(apply_sel_offset(r.start[d], fsel.offset(), d, st0));
                    hs_start[d] = st0;
                    hs_stride[d] = r.stride[d];
                    hs_count[d] = r.count[d];
                    hs_block[d] = r.block[d];
                }
                // Coalesce unit-strided dimensions so inner row spans copy as a single block!
                if (hs_count[d] > 1u && hs_stride[d] == hs_block[d]) {
                    hs_block[d] = hs_count[d] * hs_block[d];
                    hs_stride[d] = hs_block[d];
                    hs_count[d] = 1u;
                }
                sel_axis_len[d] = hs_count[d] * hs_block[d];
            }
            const SmallArray<u64, 4> sel_strides = compute_row_major_strides(sel_axis_len.as_ref(), scratch.allocator());

            // Contiguous axis-0 slice fast path: when `mem_runs.size() == 1` and all inner axes `d >= 1` span `[0..fdims[d])`
            // with `cdims[d] == fdims[d]`, each chunk's intersection is a single contiguous span in both chunk & `out_buf`!
            bool full_axis0_contig = (mem_runs.size() == 1u && hs_count[0] == 1u);
            u64 inner_elems = 1u;
            for (usize d = 1u; d < rank; ++d) {
                if (hs_count[d] != 1u || hs_start[d] != 0u || hs_block[d] != fdims[d] || cdims[d] != fdims[d]) {
                    full_axis0_contig = false;
                    break;
                }
                inner_elems *= fdims[d];
            }

            const bool is_filt = oh.has_filters && !oh.filters.empty();
            const bool direct_mem = (mem_type.equals(oh.datatype) && oh.datatype.kind != TypeClass::Reference &&
                                     oh.datatype.kind != TypeClass::VarLen);
            const u64 rsize = reader.size();

            if (full_axis0_contig) {
                Array<u8> raw_chunk(scratch.allocator());
                for (usize ci = 0u; ci < chunks.size(); ++ci) {
                    const ChunkRecord& cr = chunks[ci];
                    KEEL_TRY_ASSIGN(const u64 c_file_off, sb.to_file_offset(cr.chunk_addr));
                    if (c_file_off > rsize || cr.nbytes > rsize - c_file_off ||
                        cr.nbytes > as<u64>(Limits<usize>::kMax)) {
                        return Error{ErrorCode::EndOfFile, 0};
                    }

                    const u64 c0_lo = cr.elem_offset[0];
                    const u64 c0_hi = min(fdims[0], c0_lo + cdims[0]);
                    const u64 s0_lo = hs_start[0];
                    const u64 s0_hi = hs_start[0] + hs_block[0];
                    const u64 i0_lo = max(c0_lo, s0_lo);
                    const u64 i0_hi = min(c0_hi, s0_hi);
                    if (i0_lo >= i0_hi) continue;

                    const usize in_chunk_elem_off = as<usize>((i0_lo - c0_lo) * inner_elems);
                    const usize span_elems = as<usize>((i0_hi - i0_lo) * inner_elems);
                    const usize dst_elem_off =
                        as<usize>(mem_runs[0].linear_index + (i0_lo - s0_lo) * inner_elems);
                    u8* dst_ptr = out_buf.data() + dst_elem_off * mem_elem_sz;

                    if (!is_filt && direct_mem) {
                        const u64 read_off = c_file_off + as<u64>(in_chunk_elem_off) * as<u64>(disk_elem_sz);
                        KEEL_TRY(reader.read_exact(read_off, MutByteRef(dst_ptr, span_elems * mem_elem_sz)));
                    } else if (!is_filt) {
                        const u64 read_off = c_file_off + as<u64>(in_chunk_elem_off) * as<u64>(disk_elem_sz);
                        raw_chunk.resize(span_elems * disk_elem_sz);
                        KEEL_TRY(reader.read_exact(read_off, raw_chunk.as_mut_ref()));
                        KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr, raw_chunk.as_ref(), mem_type,
                                                     MutByteRef(dst_ptr, span_elems * mem_elem_sz), span_elems));
                    } else {
                        raw_chunk.resize(as<usize>(cr.nbytes));
                        KEEL_TRY(reader.read_exact(c_file_off, raw_chunk.as_mut_ref()));
                        KEEL_TRY_ASSIGN(Array<u8> chunk_data,
                                        apply_filters_decode(oh.filters, cr.filter_mask, raw_chunk.as_ref(),
                                                             uncompressed_chunk_bytes, fapl, scratch.allocator()));
                        const ByteRef src_span(chunk_data.data() + in_chunk_elem_off * disk_elem_sz,
                                               span_elems * disk_elem_sz);
                        if (direct_mem) {
                            mem_copy(dst_ptr, src_span.data(), span_elems * mem_elem_sz);
                        } else {
                            KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr, src_span, mem_type,
                                                         MutByteRef(dst_ptr, span_elems * mem_elem_sz), span_elems));
                        }
                    }
                }
                return Error::ok();
            }

            Array<u8> raw_chunk(scratch.allocator());
            Array<u8> conv_row(scratch.allocator());

            for (usize ci = 0u; ci < chunks.size(); ++ci) {
                const ChunkRecord& cr = chunks[ci];
                KEEL_TRY_ASSIGN(const u64 c_file_off, sb.to_file_offset(cr.chunk_addr));
                if (c_file_off > rsize || cr.nbytes > rsize - c_file_off || cr.nbytes > as<u64>(Limits<usize>::kMax)) {
                    return Error{ErrorCode::EndOfFile, 0};
                }
                raw_chunk.resize(as<usize>(cr.nbytes));
                KEEL_TRY(reader.read_exact(c_file_off, raw_chunk.as_mut_ref()));

                KEEL_TRY_ASSIGN(Array<u8> chunk_data,
                                apply_filters_decode(oh.filters, cr.filter_mask, raw_chunk.as_ref(),
                                                     uncompressed_chunk_bytes, fapl, scratch.allocator()));

                // Compute per-dimension selected coordinate segments inside `[cr.elem_offset[d], cr.elem_offset[d] + cdims[d])`
                struct AxisSeg {
                    u64 file_coord = 0u;
                    u64 sel_pos = 0u;
                    u64 len = 0u;
                };
                Array<Array<AxisSeg>> axis_segs(scratch.allocator());
                axis_segs.resize(rank);
                bool any_empty = false;
                for (usize d = 0u; d < rank; ++d) {
                    Array<AxisSeg> segs_d(scratch.allocator());
                    const u64 c_lo = cr.elem_offset[d];
                    const u64 c_hi = min(fdims[d], c_lo + cdims[d]);
                    if (c_hi <= hs_start[d]) {
                        any_empty = true;
                        break;
                    }
                    const u64 first_blk = (c_lo > hs_start[d] + hs_block[d] - 1u)
                                              ? ((c_lo - hs_start[d]) / hs_stride[d])
                                              : 0u;
                    for (u64 b = first_blk; b < hs_count[d]; ++b) {
                        const u64 b_lo = hs_start[d] + b * hs_stride[d];
                        if (b_lo >= c_hi) break;
                        const u64 b_hi = b_lo + hs_block[d];
                        const u64 i_lo = max(c_lo, b_lo);
                        const u64 i_hi = min(c_hi, b_hi);
                        if (i_lo < i_hi) {
                            segs_d.push_back(AxisSeg{i_lo, b * hs_block[d] + (i_lo - b_lo), i_hi - i_lo});
                        }
                    }
                    if (segs_d.empty()) {
                        any_empty = true;
                        break;
                    }
                    axis_segs[d] = keel::move(segs_d);
                }
                if (any_empty) continue;

                // Iterate outer dimensions `0 .. rank-2` and copy whole contiguous inner segments along `rank-1`!
                u64 outer_combos = 1u;
                for (usize d = 0u; d + 1u < rank; ++d) {
                    outer_combos *= as<u64>(axis_segs[d].size()) * axis_segs[d][0].len;
                    // Count exact outer coordinate tuples:
                }
                // Flatten outer dimensions into exact `(in_chunk_coord, sel_pos)` pairs per axis `0 .. rank-2`
                struct OuterCoord {
                    u64 in_chunk = 0u;
                    u64 sel_pos = 0u;
                };
                Array<Array<OuterCoord>> outer_axes(scratch.allocator());
                if (rank > 1u) {
                    outer_axes.resize(rank - 1u);
                    outer_combos = 1u;
                    for (usize d = 0u; d + 1u < rank; ++d) {
                        Array<OuterCoord> oc(scratch.allocator());
                        for (usize s = 0u; s < axis_segs[d].size(); ++s) {
                            for (u64 k = 0u; k < axis_segs[d][s].len; ++k) {
                                oc.push_back(OuterCoord{axis_segs[d][s].file_coord + k - cr.elem_offset[d],
                                                        axis_segs[d][s].sel_pos + k});
                            }
                        }
                        outer_combos *= as<u64>(oc.size());
                        outer_axes[d] = keel::move(oc);
                    }
                } else {
                    outer_combos = 1u;
                }

                SmallArray<usize, 4> o_idx(scratch.allocator());
                if (rank > 1u) o_idx.resize(rank - 1u, 0u);
                usize mem_hint = 0u;

                for (u64 oc_it = 0u; oc_it < outer_combos; ++oc_it) {
                    u64 chunk_base_lin = 0u;
                    u64 sel_base_ord = 0u;
                    for (usize d = 0u; d + 1u < rank; ++d) {
                        const OuterCoord& c = outer_axes[d][o_idx[d]];
                        chunk_base_lin += c.in_chunk * chunk_strides[d];
                        sel_base_ord += c.sel_pos * sel_strides[d];
                    }

                    const auto& inner_segs = axis_segs[rank - 1u];
                    for (usize s = 0u; s < inner_segs.size(); ++s) {
                        const u64 in_c_last = inner_segs[s].file_coord - cr.elem_offset[rank - 1u];
                        const usize span_len = as<usize>(inner_segs[s].len);
                        const usize src_byte_off = as<usize>(chunk_base_lin + in_c_last) * disk_elem_sz;
                        const u64 ord_start = sel_base_ord + inner_segs[s].sel_pos;

                        conv_row.resize(span_len * mem_elem_sz);
                        KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr,
                                                     ByteRef(chunk_data.data() + src_byte_off, span_len * disk_elem_sz),
                                                     mem_type, conv_row.as_mut_ref(), span_len));
                        scatter_into_mem_runs(mem_runs.as_ref(), mem_hint, ord_start, conv_row.as_ref(), mem_elem_sz,
                                              out_buf);
                    }

                    if (rank > 1u) {
                        for (usize rev = rank - 1u; rev > 0u; --rev) {
                            const usize d = rev - 1u;
                            ++o_idx[d];
                            if (o_idx[d] < outer_axes[d].size()) break;
                            o_idx[d] = 0u;
                        }
                    }
                }
            }
            return Error::ok();
        }

        // General IrregularHyperslab / Points on chunked datasets:
        // Build `file_runs`, map each selected element `(linear_file_idx, ord)` to its intersecting chunk,
        // and decode each intersecting chunk ONCE!
        KEEL_TRY_ASSIGN(Array<LinearRun> file_runs, build_selection_runs(file_space, scratch.allocator()));
        const SmallArray<u64, 4> file_strides = compute_row_major_strides(fdims, scratch.allocator());

        Array<u8> raw_chunk(scratch.allocator());
        Array<u8> conv_elem(scratch.allocator());
        conv_elem.resize(mem_elem_sz);

        for (usize ci = 0u; ci < chunks.size(); ++ci) {
            const ChunkRecord& cr = chunks[ci];
            KEEL_TRY_ASSIGN(const u64 c_file_off, sb.to_file_offset(cr.chunk_addr));
            raw_chunk.resize(as<usize>(cr.nbytes));
            KEEL_TRY(reader.read_exact(c_file_off, raw_chunk.as_mut_ref()));
            KEEL_TRY_ASSIGN(Array<u8> chunk_data,
                            apply_filters_decode(oh.filters, cr.filter_mask, raw_chunk.as_ref(),
                                                 uncompressed_chunk_bytes, fapl, scratch.allocator()));

            u64 ord = 0u;
            usize mem_hint = 0u;
            for (usize r = 0u; r < file_runs.size(); ++r) {
                for (u64 k = 0u; k < file_runs[r].count; ++k, ++ord) {
                    u64 rem_lin = file_runs[r].linear_index + k;
                    bool in_this_chunk = true;
                    u64 in_chunk_lin = 0u;
                    for (usize d = 0u; d < rank; ++d) {
                        const u64 coord_d = rem_lin / file_strides[d];
                        rem_lin %= file_strides[d];
                        if (coord_d < cr.elem_offset[d] || coord_d >= cr.elem_offset[d] + cdims[d]) {
                            in_this_chunk = false;
                            break;
                        }
                        in_chunk_lin += (coord_d - cr.elem_offset[d]) * chunk_strides[d];
                    }
                    if (!in_this_chunk) continue;
                    const usize src_off = as<usize>(in_chunk_lin) * disk_elem_sz;
                    KEEL_TRY(convert_disk_to_mem(oh.datatype, sb.sizeof_addr,
                                                 ByteRef(chunk_data.data() + src_off, disk_elem_sz), mem_type,
                                                 conv_elem.as_mut_ref(), 1u));
                    scatter_into_mem_runs(mem_runs.as_ref(), mem_hint, ord, conv_elem.as_ref(), mem_elem_sz, out_buf);
                }
            }
        }
        return Error::ok();
    }

    return Error{ErrorCode::NotSupported, 0};
}

} // namespace keel::hdf5::detail
