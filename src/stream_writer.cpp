#include "keel/hdf5/file.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/ext_array_writer.h"
#include "internal/file_state.h"
#include "internal/filter_pipeline.h"
#include "internal/object_header.h"
#include "internal/type_codec.h"
#include "internal/writer_core.h"
#include "keel/algo.h"
#include "keel/arena.h"

namespace keel::hdf5 {

namespace detail {

namespace {

[[nodiscard]] bool stream_dtype_has_vlen_or_ref(const Datatype& dt) noexcept {
    if (dt.is_vlen_string() || dt.kind == TypeClass::VarLen || dt.kind == TypeClass::Reference) return true;
    if (dt.kind == TypeClass::Array && dt.base_type) return stream_dtype_has_vlen_or_ref(*dt.base_type);
    if (dt.kind == TypeClass::Compound) {
        for (usize i = 0u; i < dt.members.size(); ++i) {
            if (dt.members[i].type && stream_dtype_has_vlen_or_ref(*dt.members[i].type)) return true;
        }
    }
    return false;
}

} // namespace

struct DatasetStreamState {
    Arc<FileState> state;
    Addr dset_addr = kUndefAddr;
    Datatype file_type;
    SmallArray<u64, 4> slice_dims;
    SmallArray<u64, 4> chunk_dims;
    SmallArray<u64, 4> max_dims;
    SmallArray<u64, 4> inner_grid;
    SmallArray<usize, 4> slab_byte_strides;
    SmallArray<usize, 4> tile_byte_strides;

    FilterPipeline filters;
    bool is_filtered = false;
    bool is_untiled_exact = true;

    Array<u8> disk_fill;
    bool fill_is_zero = true;

    u32 disk_elem_sz = 0u;
    u64 elems_per_record = 1u;
    usize record_bytes = 0u;
    u64 records_per_chunk = 1u;
    usize slab_bytes = 0u;
    u64 elems_per_chunk = 1u;
    usize uncomp_chunk_bytes = 0u;
    u64 inner_tiles_total = 1u;

    u64 checkpoint_every_chunks = 0u;
    u64 slabs_since_checkpoint = 0u;
    u64 full_slabs_written = 0u;
    u64 published_records = 0u;

    ExtArrayIncrementalWriter ea_writer;
    FilterEncodeScratch filter_ws;

    // Chunk-row (`slab`) accumulator (`records_per_chunk * record_bytes`; omitted when `is_untiled_exact && records_per_chunk == 1`)
    Array<u8> slab_buf;
    u64 accum_records = 0u;

    // Single tile scratch buffer (`uncomp_chunk_bytes`; allocated only when `!is_untiled_exact`)
    Array<u8> tile_buf;
    Array<Addr> tail_tile_addrs;
    Array<u64> tail_tile_alloc_bytes;

    // Single-record conversion scratch (allocated lazily only when `mem_type != file_type`)
    Array<u8> conv_buf;

    // Fast in-place `OHDR` v2 chunk-0 `Dataspace` `dims[0]` patch state
    u64 ohdr_file_off = 0u;
    Array<u8> ohdr_c0;
    usize ohdr_dim0_off = 0u;
    u64 cached_ohdr_epoch = 0u;
    bool fast_ohdr_patch = false;
    bool closed = false;

    explicit DatasetStreamState(Arc<FileState> st) noexcept
        : state(keel::move(st)), file_type(state->alloc), slice_dims(state->alloc), chunk_dims(state->alloc),
          max_dims(state->alloc), inner_grid(state->alloc), slab_byte_strides(state->alloc),
          tile_byte_strides(state->alloc), filters(state->alloc), disk_fill(state->alloc), ea_writer(state->alloc),
          filter_ws(state->alloc), slab_buf(state->alloc), tile_buf(state->alloc), tail_tile_addrs(state->alloc),
          tail_tile_alloc_bytes(state->alloc), conv_buf(state->alloc), ohdr_c0(state->alloc) {}

    ~DatasetStreamState() noexcept { keel::discard(close()); }

    [[nodiscard]] u64 total_records() const noexcept {
        return full_slabs_written * records_per_chunk + accum_records;
    }

    void fill_buffer_with_default(MutByteRef dst) const noexcept {
        if (dst.empty()) return;
        if (fill_is_zero) {
            mem_set(dst.data(), 0, dst.size());
        } else {
            const usize esz = as<usize>(disk_elem_sz);
            const usize cnt = dst.size() / esz;
            for (usize i = 0u; i < cnt; ++i) {
                mem_copy(dst.data() + i * esz, disk_fill.data(), esz);
            }
        }
    }

    void pad_slab_tail() noexcept {
        if (accum_records >= records_per_chunk) return;
        const usize used_bytes = as<usize>(accum_records) * record_bytes;
        fill_buffer_with_default(MutByteRef(slab_buf.data() + used_bytes, slab_bytes - used_bytes));
    }

    // Packs tile `tile_idx` (`0 .. inner_tiles_total - 1`) from `slab_src` (`valid_records` active records) into `tile_buf`.
    void pack_tile_from_slab(ByteRef slab_src, u64 valid_records, u64 tile_idx) noexcept {
        const usize rank = chunk_dims.size();
        StaticArray<u64, kMaxRank> tile_off{};
        StaticArray<u64, kMaxRank> valid_len{};

        u64 rem_t = tile_idx;
        for (usize rev = rank; rev > 1u; --rev) {
            const usize d = rev - 1u;
            const u64 tc = rem_t % inner_grid[d];
            rem_t /= inner_grid[d];
            tile_off[d] = tc * chunk_dims[d];
        }

        valid_len[0] = valid_records;
        bool any_pad = (valid_records < chunk_dims[0]);
        for (usize d = 1u; d < rank; ++d) {
            const u64 rem_dim = slice_dims[d - 1u] - tile_off[d];
            valid_len[d] = min(chunk_dims[d], rem_dim);
            if (valid_len[d] < chunk_dims[d]) any_pad = true;
        }

        if (any_pad) {
            fill_buffer_with_default(tile_buf.as_mut_ref());
        }
        if (valid_records == 0u) return;

        if (rank == 1u) {
            mem_copy(tile_buf.data(), slab_src.data(), as<usize>(valid_records) * as<usize>(disk_elem_sz));
            return;
        }

        u64 outer_count = 1u;
        for (usize d = 0u; d + 1u < rank; ++d) {
            outer_count *= valid_len[d];
        }
        const usize row_bytes = as<usize>(valid_len[rank - 1u]) * as<usize>(disk_elem_sz);
        const usize inner_src_base = as<usize>(tile_off[rank - 1u]) * as<usize>(disk_elem_sz);

        StaticArray<u64, kMaxRank> cur{};
        for (u64 it = 0u; it < outer_count; ++it) {
            usize s_off = as<usize>(cur[0]) * slab_byte_strides[0] + inner_src_base;
            usize t_off = as<usize>(cur[0]) * tile_byte_strides[0];
            for (usize d = 1u; d + 1u < rank; ++d) {
                s_off += as<usize>(tile_off[d] + cur[d]) * slab_byte_strides[d];
                t_off += as<usize>(cur[d]) * tile_byte_strides[d];
            }
            mem_copy(tile_buf.data() + t_off, slab_src.data() + s_off, row_bytes);

            for (usize rev = rank - 1u; rev > 0u; --rev) {
                const usize d = rev - 1u;
                ++cur[d];
                if (cur[d] < valid_len[d]) break;
                cur[d] = 0u;
            }
        }
    }

    // Unpacks tile `tile_idx` (`0 .. inner_tiles_total - 1`) into `slab_buf` (`valid_records` active records) on reopen.
    void unpack_tile_into_slab(ByteRef tile_src, u64 valid_records, u64 tile_idx) noexcept {
        if (valid_records == 0u) return;
        const usize rank = chunk_dims.size();
        if (rank == 1u) {
            mem_copy(slab_buf.data(), tile_src.data(), as<usize>(valid_records) * as<usize>(disk_elem_sz));
            return;
        }

        StaticArray<u64, kMaxRank> tile_off{};
        StaticArray<u64, kMaxRank> valid_len{};
        u64 rem_t = tile_idx;
        for (usize rev = rank; rev > 1u; --rev) {
            const usize d = rev - 1u;
            const u64 tc = rem_t % inner_grid[d];
            rem_t /= inner_grid[d];
            tile_off[d] = tc * chunk_dims[d];
        }
        valid_len[0] = valid_records;
        u64 outer_count = valid_records;
        for (usize d = 1u; d < rank; ++d) {
            valid_len[d] = min(chunk_dims[d], slice_dims[d - 1u] - tile_off[d]);
            if (d + 1u < rank) outer_count *= valid_len[d];
        }

        const usize row_bytes = as<usize>(valid_len[rank - 1u]) * as<usize>(disk_elem_sz);
        const usize inner_dst_base = as<usize>(tile_off[rank - 1u]) * as<usize>(disk_elem_sz);

        StaticArray<u64, kMaxRank> cur{};
        for (u64 it = 0u; it < outer_count; ++it) {
            usize s_off = as<usize>(cur[0]) * slab_byte_strides[0] + inner_dst_base;
            usize t_off = as<usize>(cur[0]) * tile_byte_strides[0];
            for (usize d = 1u; d + 1u < rank; ++d) {
                s_off += as<usize>(tile_off[d] + cur[d]) * slab_byte_strides[d];
                t_off += as<usize>(cur[d]) * tile_byte_strides[d];
            }
            mem_copy(slab_buf.data() + s_off, tile_src.data() + t_off, row_bytes);

            for (usize rev = rank - 1u; rev > 0u; --rev) {
                const usize d = rev - 1u;
                ++cur[d];
                if (cur[d] < valid_len[d]) break;
                cur[d] = 0u;
            }
        }
    }

    [[nodiscard]] Error sync_ohdr_fast_patch() {
        fast_ohdr_patch = false;
        KEEL_TRY_ASSIGN(ohdr_file_off, state->sb.to_file_offset(dset_addr));

        u8 peek[32] = {};
        const u64 fsz = state->reader().size();
        if (ohdr_file_off + 16u > fsz) return Error{ErrorCode::EndOfFile, 0};
        const usize peek_n = as<usize>(min(fsz - ohdr_file_off, u64{32u}));
        KEEL_TRY(state->reader().read_exact(ohdr_file_off, MutByteRef(peek, peek_n)));
        if (!mem_eq(peek, "OHDR", 4u) || peek[4] != 2u) {
            return Error::ok();
        }

        BinaryCursor hcur(ByteRef(peek, peek_n), 5u);
        KEEL_TRY_ASSIGN(const u8 oh_flags, hcur.read_u8());
        if ((oh_flags & 0x20u) != 0u) KEEL_TRY(hcur.skip(16u));
        if ((oh_flags & 0x10u) != 0u) KEEL_TRY(hcur.skip(4u));
        const u8 sz_w = as<u8>(1u << (oh_flags & 0x03u));
        KEEL_TRY_ASSIGN(const u64 chunk0_sz64, hcur.read_uint_le(sz_w));
        const usize prefix_len = hcur.pos();
        const usize chunk0_sz = as<usize>(chunk0_sz64);
        const usize total_chunk0 = prefix_len + chunk0_sz + 4u;

        ohdr_c0.resize(total_chunk0);
        KEEL_TRY(state->reader().read_exact(ohdr_file_off, ohdr_c0.as_mut_ref()));
        if (lookup3_checksum(ByteRef(ohdr_c0.data(), total_chunk0 - 4u)) !=
            read_le32(ohdr_c0.data() + total_chunk0 - 4u)) {
            return Error{ErrorCode::VerificationFailed, 0};
        }

        const bool track_corder = ((oh_flags & 0x04u) != 0u);
        const usize mhdr_len = track_corder ? 6u : 4u;
        const usize rank = chunk_dims.size();
        const usize ss = as<usize>(state->sb.sizeof_size);

        usize pos = prefix_len;
        const usize end_pos = prefix_len + chunk0_sz;
        while (pos + mhdr_len <= end_pos) {
            const u8 mt = ohdr_c0[pos];
            const u16 msz = read_le16(ohdr_c0.data() + pos + 1u);
            const usize payload_off = pos + mhdr_len;
            if (payload_off + as<usize>(msz) > end_pos) break;

            if (mt == MsgType::kDataspace) {
                const u8 ds_ver = (msz >= 4u) ? ohdr_c0[payload_off] : 0u;
                const u8 ds_rank = (msz >= 4u) ? ohdr_c0[payload_off + 1u] : 0u;
                const u8 ds_flags = (msz >= 4u) ? ohdr_c0[payload_off + 2u] : 0u;
                if (ds_ver == 2u && as<usize>(ds_rank) == rank && (ds_flags & 0x01u) != 0u &&
                    as<usize>(msz) >= 4u + 2u * rank * ss) {
                    ohdr_dim0_off = payload_off + 4u;
                    cached_ohdr_epoch = state->ohdr_mutation_epoch;
                    fast_ohdr_patch = true;
                } else if (ds_ver == 1u && as<usize>(ds_rank) == rank && (ds_flags & 0x01u) != 0u &&
                           as<usize>(msz) >= 8u + 2u * rank * ss) {
                    ohdr_dim0_off = payload_off + 8u;
                    cached_ohdr_epoch = state->ohdr_mutation_epoch;
                    fast_ohdr_patch = true;
                }
                break;
            }
            pos = payload_off + as<usize>(msz);
        }
        return Error::ok();
    }

    [[nodiscard]] Error patch_dataspace_dim0(u64 new_dim0) {
        if (new_dim0 == published_records) return Error::ok();

        if (fast_ohdr_patch && cached_ohdr_epoch != state->ohdr_mutation_epoch) {
            KEEL_TRY(sync_ohdr_fast_patch());
        }

        if (fast_ohdr_patch) {
            for (u8 b = 0u; b < state->sb.sizeof_size; ++b) {
                ohdr_c0[ohdr_dim0_off + b] = as<u8>((new_dim0 >> (as<u32>(b) * 8u)) & 0xFFu);
            }
            const u32 csum = lookup3_checksum(ByteRef(ohdr_c0.data(), ohdr_c0.size() - 4u));
            write_le32(ohdr_c0.data() + ohdr_c0.size() - 4u, csum);
            KEEL_TRY(state->store->write_at(ohdr_file_off, ohdr_c0.as_ref()));
            published_records = new_dim0;
            return Error::ok();
        }

        ArenaTemp scratch = get_scratch(state->alloc);
        const usize rank = chunk_dims.size();
        SmallArray<u64, 4> cur_dims(scratch.allocator());
        cur_dims.resize(rank);
        cur_dims[0] = new_dim0;
        for (usize d = 0u; d < slice_dims.size(); ++d) {
            cur_dims[d + 1u] = slice_dims[d];
        }
        KEEL_TRY_ASSIGN(Dataspace new_ds,
                        Dataspace::simple(cur_dims.as_ref(), max_dims.as_ref(), scratch.allocator()));
        KEEL_TRY_ASSIGN(Array<u8> ds_bytes,
                        encode_dataspace_message(new_ds, state->sb, state->sb.version >= 2u, scratch.allocator()));
        const RawOhMessage msg(MsgType::kDataspace, 0u, keel::move(ds_bytes));
        KEEL_TRY(modify_object_header(
            *state, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataspace; },
            ArrayRef<RawOhMessage>(&msg, 1u)));
        published_records = new_dim0;
        KEEL_TRY(sync_ohdr_fast_patch());
        return Error::ok();
    }

    [[nodiscard]] Error write_tile_chunk(u64 slab_idx, usize tile_slot, ByteRef chunk_uncomp_bytes, bool is_partial_tail) {
        u32 fmask = 0u;
        ByteRef payload = chunk_uncomp_bytes;
        if (is_filtered) {
            KEEL_TRY_ASSIGN(payload, apply_filters_encode_reusable(filters, chunk_uncomp_bytes, fmask, state->fapl,
                                                                   filter_ws));
        }

        const u64 enc_sz = as<u64>(payload.size());
        const Addr prev_addr = tail_tile_addrs[tile_slot];
        const u64 prev_alloc = tail_tile_alloc_bytes[tile_slot];

        Addr target_addr = kUndefAddr;
        if (prev_addr != kUndefAddr && enc_sz <= prev_alloc) {
            target_addr = prev_addr;
            KEEL_TRY_ASSIGN(const u64 foff, state->sb.to_file_offset(target_addr));
            KEEL_TRY(state->store->write_at(foff, payload));
        } else {
            KEEL_TRY_ASSIGN(target_addr, state->alloc_space(enc_sz));
            KEEL_TRY_ASSIGN(const u64 foff, state->sb.to_file_offset(target_addr));
            KEEL_TRY(state->store->write_at(foff, payload));
            if (is_partial_tail) {
                tail_tile_alloc_bytes[tile_slot] = enc_sz;
            }
        }

        const u64 ea_lin = slab_idx * inner_tiles_total + as<u64>(tile_slot);
        KEEL_TRY(ea_writer.set_chunk(*state, ea_lin, target_addr, enc_sz, fmask));
        if (is_partial_tail) {
            tail_tile_addrs[tile_slot] = target_addr;
        } else {
            tail_tile_addrs[tile_slot] = kUndefAddr;
            tail_tile_alloc_bytes[tile_slot] = 0u;
        }
        return Error::ok();
    }

    [[nodiscard]] Error emit_slab(u64 slab_idx, ByteRef slab_uncomp_bytes, u64 valid_records, bool is_partial_tail) {
        if (is_untiled_exact) {
            return write_tile_chunk(slab_idx, 0u, slab_uncomp_bytes, is_partial_tail);
        }
        for (u64 t = 0u; t < inner_tiles_total; ++t) {
            pack_tile_from_slab(slab_uncomp_bytes, valid_records, t);
            KEEL_TRY(write_tile_chunk(slab_idx, as<usize>(t), tile_buf.as_ref(), is_partial_tail));
        }
        return Error::ok();
    }

    [[nodiscard]] Error complete_one_slab(ByteRef slab_uncomp_bytes) {
        KEEL_TRY(emit_slab(full_slabs_written, slab_uncomp_bytes, records_per_chunk, false));
        ++full_slabs_written;
        ++slabs_since_checkpoint;
        if (checkpoint_every_chunks > 0u && slabs_since_checkpoint >= checkpoint_every_chunks) {
            KEEL_TRY(checkpoint_full());
        }
        return Error::ok();
    }

    [[nodiscard]] Error checkpoint_without_superblock() {
        if (closed) return Error::ok();
        if (accum_records > 0u) {
            if (is_untiled_exact) {
                pad_slab_tail();
            }
            KEEL_TRY(emit_slab(full_slabs_written, slab_buf.as_ref(), accum_records, true));
        }
        KEEL_TRY(ea_writer.flush(*state));
        KEEL_TRY(patch_dataspace_dim0(total_records()));
        slabs_since_checkpoint = 0u;
        return Error::ok();
    }

    [[nodiscard]] Error checkpoint_full() {
        if (closed) return Error{ErrorCode::InvalidArgument, 0};
        KEEL_TRY(checkpoint_without_superblock());
        return state->flush_superblock();
    }

    [[nodiscard]] Error append_raw(ByteRef raw_records, u64 record_count) {
        if (closed) return Error{ErrorCode::InvalidArgument, 0};
        if (record_count == 0u) {
            return raw_records.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument, 0};
        }
        u64 expected_bytes = 0u;
        if (!mul_u64(record_count, as<u64>(record_bytes), expected_bytes) ||
            as<u64>(raw_records.size()) != expected_bytes) {
            return Error{ErrorCode::InvalidArgument, 0};
        }

        // Fast path 1: 1 record per chunk-row (zero slab accumulator copies!)
        if (records_per_chunk == 1u) {
            for (u64 r = 0u; r < record_count; ++r) {
                const ByteRef one_rec(raw_records.data() + as<usize>(r) * record_bytes, record_bytes);
                KEEL_TRY(complete_one_slab(one_rec));
            }
            return Error::ok();
        }

        // Fast path 2: multi-record chunk-rows with zero-copy whole-slab middle loop
        u64 rem = record_count;
        usize src_off = 0u;
        while (rem > 0u) {
            if (accum_records == 0u && rem >= records_per_chunk) {
                const ByteRef full_slab(raw_records.data() + src_off, slab_bytes);
                KEEL_TRY(complete_one_slab(full_slab));
                src_off += slab_bytes;
                rem -= records_per_chunk;
                continue;
            }

            const u64 space_in_slab = records_per_chunk - accum_records;
            const u64 take = min(rem, space_in_slab);
            const usize copy_b = as<usize>(take) * record_bytes;
            mem_copy(slab_buf.data() + as<usize>(accum_records) * record_bytes, raw_records.data() + src_off, copy_b);
            accum_records += take;
            src_off += copy_b;
            rem -= take;

            if (accum_records == records_per_chunk) {
                accum_records = 0u;
                KEEL_TRY(complete_one_slab(slab_buf.as_ref()));
            }
        }
        return Error::ok();
    }

    [[nodiscard]] Error append_typed(const Datatype& mem_type, ByteRef records, u64 record_count) {
        if (closed) return Error{ErrorCode::InvalidArgument, 0};
        if (mem_type.equals(file_type)) {
            return append_raw(records, record_count);
        }
        if (record_count == 0u) {
            return records.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument, 0};
        }
        if (stream_dtype_has_vlen_or_ref(mem_type) || mem_type.byte_size == 0u) {
            return Error{ErrorCode::NotSupported, 0};
        }

        u64 mem_rec_bytes64 = 0u;
        if (!mul_u64(elems_per_record, as<u64>(mem_type.byte_size), mem_rec_bytes64) ||
            mem_rec_bytes64 > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::Overflow, 0};
        }
        const usize mem_rec_bytes = as<usize>(mem_rec_bytes64);
        u64 expected_mem_bytes = 0u;
        if (!mul_u64(record_count, mem_rec_bytes64, expected_mem_bytes) ||
            as<u64>(records.size()) != expected_mem_bytes) {
            return Error{ErrorCode::InvalidArgument, 0};
        }

        if (conv_buf.size() != record_bytes) {
            conv_buf.resize(record_bytes);
        }
        const usize numel = as<usize>(elems_per_record);
        for (u64 r = 0u; r < record_count; ++r) {
            const ByteRef src_r(records.data() + as<usize>(r) * mem_rec_bytes, mem_rec_bytes);
            KEEL_TRY(convert_elements(mem_type, src_r, file_type, conv_buf.as_mut_ref(), numel));
            KEEL_TRY(append_raw(conv_buf.as_ref(), 1u));
        }
        return Error::ok();
    }

    [[nodiscard]] Error close() {
        if (closed) return Error::ok();
        Error err = checkpoint_without_superblock();
        closed = true;
        state->unregister_stream(this);
        if (err.is_ok()) {
            err = state->flush_superblock();
        }
        return err;
    }
};

bool FileState::has_active_stream(Addr dset_addr) const noexcept {
    for (usize i = 0u; i < active_streams.size(); ++i) {
        if (active_streams[i]->dset_addr == dset_addr) return true;
    }
    return false;
}

void FileState::register_stream(DatasetStreamState* s) { active_streams.push_back(s); }

void FileState::unregister_stream(DatasetStreamState* s) noexcept {
    for (usize i = 0u; i < active_streams.size(); ++i) {
        if (active_streams[i] == s) {
            active_streams.remove_at(i);
            return;
        }
    }
}

Error FileState::checkpoint_active_streams() {
    for (usize i = 0u; i < active_streams.size(); ++i) {
        KEEL_TRY(active_streams[i]->checkpoint_without_superblock());
    }
    return Error::ok();
}

} // namespace detail

// ============================================================================
// Dataset::open_stream_writer
// ============================================================================

Result<DatasetStreamWriter> Dataset::open_stream_writer(u64 checkpoint_every_chunks, u64 prealloc_window_bytes) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (m_state->has_active_stream(m_addr)) return Error{ErrorCode::InvalidArgument, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || !oh.has_dataspace || !oh.has_layout) {
        return Error{ErrorCode::InvalidData, 0};
    }
    if (oh.dataspace.space_class() != SpaceClass::Simple || oh.dataspace.rank() == 0u ||
        oh.dataspace.rank() > kMaxRank) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (detail::stream_dtype_has_vlen_or_ref(oh.datatype) || oh.datatype.byte_size == 0u) {
        return Error{ErrorCode::NotSupported, 0};
    }
    if (oh.layout.layout_class != LayoutClass::Chunked || oh.layout.version != 4u ||
        oh.layout.chunk_index_type != ChunkIndexType::ExtensibleArray) {
        return Error{ErrorCode::NotSupported, 0};
    }

    const usize rank = oh.dataspace.rank();
    const auto cur_dims = oh.dataspace.dims();
    const auto max_dims = oh.dataspace.max_dims();
    const auto cdims = oh.layout.chunk_dims.as_ref();
    if (cdims.size() != rank || cdims[0] == 0u || max_dims[0] != kUnlimitedDim) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    u64 elems_per_record = 1u;
    u64 elems_per_chunk = cdims[0];
    u64 inner_tiles_total = 1u;
    bool untiled_exact = true;

    for (usize d = 1u; d < rank; ++d) {
        if (cur_dims[d] == 0u || max_dims[d] != cur_dims[d] || cdims[d] == 0u) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        if (cdims[d] != cur_dims[d]) untiled_exact = false;
        const u64 gd = (cur_dims[d] - 1u) / cdims[d] + 1u;
        if (!detail::mul_u64(elems_per_record, cur_dims[d], elems_per_record) ||
            !detail::mul_u64(elems_per_chunk, cdims[d], elems_per_chunk) ||
            !detail::mul_u64(inner_tiles_total, gd, inner_tiles_total) ||
            inner_tiles_total > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::Overflow, 0};
        }
    }

    const u32 disk_elem_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
    u64 record_bytes64 = 0u;
    u64 slab_bytes64 = 0u;
    u64 uncomp_chunk_bytes64 = 0u;
    if (!detail::mul_u64(elems_per_record, as<u64>(disk_elem_sz), record_bytes64) ||
        !detail::mul_u64(record_bytes64, cdims[0], slab_bytes64) ||
        !detail::mul_u64(elems_per_chunk, as<u64>(disk_elem_sz), uncomp_chunk_bytes64) ||
        slab_bytes64 > as<u64>(Limits<usize>::kMax) || uncomp_chunk_bytes64 > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::Overflow, 0};
    }

    UniquePtr<detail::DatasetStreamState> impl =
        make_unique_in<detail::DatasetStreamState>(m_state->alloc, m_state.clone());
    impl->dset_addr = m_addr;
    impl->file_type = oh.datatype.clone(m_state->alloc);
    impl->slice_dims.resize(rank - 1u);
    impl->chunk_dims.resize(rank);
    impl->max_dims.resize(rank);
    impl->inner_grid.resize(rank, 1u);
    impl->slab_byte_strides.resize(rank);
    impl->tile_byte_strides.resize(rank);

    impl->chunk_dims[0] = cdims[0];
    impl->max_dims[0] = max_dims[0];
    for (usize d = 1u; d < rank; ++d) {
        impl->slice_dims[d - 1u] = cur_dims[d];
        impl->chunk_dims[d] = cdims[d];
        impl->max_dims[d] = max_dims[d];
        impl->inner_grid[d] = (cur_dims[d] - 1u) / cdims[d] + 1u;
    }

    impl->slab_byte_strides[rank - 1u] = as<usize>(disk_elem_sz);
    impl->tile_byte_strides[rank - 1u] = as<usize>(disk_elem_sz);
    for (usize rev = rank - 1u; rev > 0u; --rev) {
        const usize d = rev - 1u;
        impl->slab_byte_strides[d] = impl->slab_byte_strides[d + 1u] * as<usize>(cur_dims[d + 1u]);
        impl->tile_byte_strides[d] = impl->tile_byte_strides[d + 1u] * as<usize>(cdims[d + 1u]);
    }

    impl->filters = oh.filters.clone(m_state->alloc);
    impl->is_filtered = oh.has_filters && !oh.filters.empty();
    impl->is_untiled_exact = untiled_exact;
    impl->disk_elem_sz = disk_elem_sz;
    impl->elems_per_record = elems_per_record;
    impl->record_bytes = as<usize>(record_bytes64);
    impl->records_per_chunk = cdims[0];
    impl->slab_bytes = as<usize>(slab_bytes64);
    impl->elems_per_chunk = elems_per_chunk;
    impl->uncomp_chunk_bytes = as<usize>(uncomp_chunk_bytes64);
    impl->inner_tiles_total = inner_tiles_total;
    impl->checkpoint_every_chunks = checkpoint_every_chunks;

    impl->disk_fill.resize(disk_elem_sz, 0u);
    if (oh.has_fill_value && oh.fill_value.size() == disk_elem_sz) {
        mem_copy(impl->disk_fill.data(), oh.fill_value.data(), disk_elem_sz);
        for (usize b = 0u; b < disk_elem_sz; ++b) {
            if (impl->disk_fill[b] != 0u) {
                impl->fill_is_zero = false;
                break;
            }
        }
    }

    const Addr prev_ea_addr = oh.layout.chunk_index_addr;
    KEEL_TRY(impl->ea_writer.open_or_create(*m_state, oh.layout, uncomp_chunk_bytes64, impl->is_filtered));
    if (prev_ea_addr == kUndefAddr) {
        KEEL_TRY(impl->ea_writer.flush(*m_state));
        KEEL_TRY_ASSIGN(Array<u8> lm_bytes,
                        detail::encode_layout_message(oh.layout, m_state->sb, disk_elem_sz, scratch.allocator()));
        const detail::RawOhMessage lmsg(detail::MsgType::kDataLayout, 0u, keel::move(lm_bytes));
        KEEL_TRY(detail::modify_object_header(
            *m_state, m_addr, [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kDataLayout; },
            ArrayRef<detail::RawOhMessage>(&lmsg, 1u)));
    }

    impl->filter_ws.preallocate_for_chunk(impl->uncomp_chunk_bytes, impl->filters);
    impl->tail_tile_addrs.resize(as<usize>(inner_tiles_total), kUndefAddr);
    impl->tail_tile_alloc_bytes.resize(as<usize>(inner_tiles_total), 0u);

    if (impl->records_per_chunk > 1u) {
        impl->slab_buf.resize(impl->slab_bytes, 0u);
    }
    if (!impl->is_untiled_exact) {
        impl->tile_buf.resize(impl->uncomp_chunk_bytes, 0u);
    }

    const u64 existing_records = cur_dims[0];
    impl->published_records = existing_records;
    impl->full_slabs_written = existing_records / impl->records_per_chunk;
    const u64 rem_records = existing_records % impl->records_per_chunk;
    if (rem_records > 0u) {
        impl->fill_buffer_with_default(impl->slab_buf.as_mut_ref());
        impl->accum_records = rem_records;

        for (u64 t = 0u; t < inner_tiles_total; ++t) {
            Addr tail_addr = kUndefAddr;
            u64 tail_nb = 0u;
            u32 tail_fm = 0u;
            const u64 ea_lin = impl->full_slabs_written * inner_tiles_total + t;
            KEEL_TRY_ASSIGN(const bool has_tile,
                            impl->ea_writer.get_chunk(*m_state, ea_lin, tail_addr, tail_nb, tail_fm));
            if (!has_tile || tail_nb == 0u) continue;

            KEEL_TRY_ASSIGN(const u64 tail_foff, m_state->sb.to_file_offset(tail_addr));
            if (impl->is_untiled_exact) {
                if (impl->is_filtered) {
                    Array<u8> raw_tail(scratch.allocator());
                    raw_tail.resize(as<usize>(tail_nb));
                    KEEL_TRY(m_state->reader().read_exact(tail_foff, raw_tail.as_mut_ref()));
                    KEEL_TRY_ASSIGN(Array<u8> dec_tail,
                                    detail::apply_filters_decode(impl->filters, tail_fm, raw_tail.as_ref(),
                                                                 impl->uncomp_chunk_bytes, m_state->fapl,
                                                                 scratch.allocator()));
                    mem_copy(impl->slab_buf.data(), dec_tail.data(), impl->uncomp_chunk_bytes);
                } else {
                    KEEL_TRY(m_state->reader().read_exact(tail_foff, impl->slab_buf.as_mut_ref()));
                }
            } else {
                if (impl->is_filtered) {
                    Array<u8> raw_tail(scratch.allocator());
                    raw_tail.resize(as<usize>(tail_nb));
                    KEEL_TRY(m_state->reader().read_exact(tail_foff, raw_tail.as_mut_ref()));
                    KEEL_TRY_ASSIGN(Array<u8> dec_tail,
                                    detail::apply_filters_decode(impl->filters, tail_fm, raw_tail.as_ref(),
                                                                 impl->uncomp_chunk_bytes, m_state->fapl,
                                                                 scratch.allocator()));
                    impl->unpack_tile_into_slab(dec_tail.as_ref(), rem_records, t);
                } else {
                    KEEL_TRY(m_state->reader().read_exact(tail_foff, impl->tile_buf.as_mut_ref()));
                    impl->unpack_tile_into_slab(impl->tile_buf.as_ref(), rem_records, t);
                }
            }
            impl->tail_tile_addrs[as<usize>(t)] = tail_addr;
            impl->tail_tile_alloc_bytes[as<usize>(t)] = tail_nb;
        }
    }

    if (prealloc_window_bytes > 0u) {
        m_state->request_prealloc_window(prealloc_window_bytes);
    }
    KEEL_TRY(impl->sync_ohdr_fast_patch());
    m_state->register_stream(impl.get());
    return DatasetStreamWriter(keel::move(impl));
}

// ============================================================================
// DatasetStreamWriter Public Methods
// ============================================================================

DatasetStreamWriter::DatasetStreamWriter(UniquePtr<detail::DatasetStreamState> impl) noexcept
    : m_impl(keel::move(impl)) {}

DatasetStreamWriter::DatasetStreamWriter(DatasetStreamWriter&& other) noexcept = default;
DatasetStreamWriter& DatasetStreamWriter::operator=(DatasetStreamWriter&& other) noexcept = default;
DatasetStreamWriter::~DatasetStreamWriter() noexcept = default;

bool DatasetStreamWriter::is_open() const noexcept { return m_impl && !m_impl->closed; }

Addr DatasetStreamWriter::dataset_addr() const noexcept {
    return is_open() ? m_impl->dset_addr : kUndefAddr;
}

const Datatype& DatasetStreamWriter::datatype() const noexcept {
    KEEL_ASSERT(m_impl != nullptr);
    return m_impl->file_type;
}

ArrayRef<u64> DatasetStreamWriter::slice_dims() const noexcept {
    return m_impl ? m_impl->slice_dims.as_ref() : ArrayRef<u64>{};
}

ArrayRef<u64> DatasetStreamWriter::chunk_dims() const noexcept {
    return m_impl ? m_impl->chunk_dims.as_ref() : ArrayRef<u64>{};
}

u64 DatasetStreamWriter::records_per_chunk() const noexcept { return m_impl ? m_impl->records_per_chunk : 0u; }

usize DatasetStreamWriter::record_byte_size() const noexcept { return m_impl ? m_impl->record_bytes : 0u; }

u64 DatasetStreamWriter::records_written() const noexcept { return m_impl ? m_impl->total_records() : 0u; }

u64 DatasetStreamWriter::published_records() const noexcept { return m_impl ? m_impl->published_records : 0u; }

u64 DatasetStreamWriter::chunks_written() const noexcept {
    if (!m_impl) return 0u;
    const u64 slab_cnt = m_impl->full_slabs_written + (m_impl->accum_records > 0u ? 1u : 0u);
    return slab_cnt * m_impl->inner_tiles_total;
}

Result<Dataset> DatasetStreamWriter::dataset() const {
    if (!m_impl) return Error{ErrorCode::InvalidArgument, 0};
    return Dataset(m_impl->state.clone(), m_impl->dset_addr, DatasetAccessProps(m_impl->state->alloc));
}

Error DatasetStreamWriter::append_raw(ByteRef raw_records, u64 record_count) {
    if (!is_open()) return Error{ErrorCode::InvalidArgument, 0};
    return m_impl->append_raw(raw_records, record_count);
}

Error DatasetStreamWriter::append(const Datatype& mem_type, ByteRef records, u64 record_count) {
    if (!is_open()) return Error{ErrorCode::InvalidArgument, 0};
    return m_impl->append_typed(mem_type, records, record_count);
}

Error DatasetStreamWriter::checkpoint() {
    if (!is_open()) return Error{ErrorCode::InvalidArgument, 0};
    return m_impl->checkpoint_full();
}

Error DatasetStreamWriter::flush() {
    if (!is_open()) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY(m_impl->checkpoint_full());
    return m_impl->state->store->flush();
}

Error DatasetStreamWriter::close() {
    if (!m_impl) return Error::ok();
    const Error err = m_impl->close();
    m_impl.reset();
    return err;
}

} // namespace keel::hdf5
