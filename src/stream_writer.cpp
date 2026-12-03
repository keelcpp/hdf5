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
    SmallArray<u64, 4> frame_dims;
    SmallArray<u64, 4> max_dims;
    FilterPipeline filters;
    bool is_filtered = false;

    Array<u8> disk_fill;
    bool fill_is_zero = true;

    u32 disk_elem_sz = 0u;
    u64 elems_per_frame = 1u;
    usize frame_bytes = 0u;
    u64 frames_per_chunk = 1u;
    u64 elems_per_chunk = 1u;
    usize uncomp_chunk_bytes = 0u;

    u64 checkpoint_every_chunks = 0u;
    u64 chunks_since_checkpoint = 0u;
    u64 full_chunks_written = 0u;
    u64 published_frames = 0u;

    ExtArrayIncrementalWriter ea_writer;
    FilterEncodeScratch filter_ws;

    // Multi-frame chunk accumulator (allocated only when `frames_per_chunk > 1`)
    Array<u8> accum_buf;
    u64 accum_frames = 0u;
    Addr tail_chunk_addr = kUndefAddr;
    u64 tail_chunk_alloc_bytes = 0u;

    // Single-frame conversion scratch (allocated lazily only when `mem_type != file_type`)
    Array<u8> conv_buf;

    // Fast in-place `OHDR` v2 chunk-0 `Dataspace` `dims[0]` patch state
    u64 ohdr_file_off = 0u;
    Array<u8> ohdr_c0;
    usize ohdr_dim0_off = 0u;
    u64 cached_ohdr_epoch = 0u;
    bool fast_ohdr_patch = false;
    bool closed = false;

    explicit DatasetStreamState(Arc<FileState> st) noexcept
        : state(keel::move(st)), file_type(state->alloc), frame_dims(state->alloc), max_dims(state->alloc),
          filters(state->alloc), disk_fill(state->alloc), ea_writer(state->alloc), filter_ws(state->alloc),
          accum_buf(state->alloc), conv_buf(state->alloc), ohdr_c0(state->alloc) {}

    ~DatasetStreamState() noexcept { (void)close(); }

    [[nodiscard]] u64 total_frames() const noexcept {
        return full_chunks_written * frames_per_chunk + accum_frames;
    }

    void pad_accum_tail() noexcept {
        if (accum_frames >= frames_per_chunk) return;
        const usize used_bytes = as<usize>(accum_frames) * frame_bytes;
        const usize rem_bytes = uncomp_chunk_bytes - used_bytes;
        if (fill_is_zero) {
            mem_set(accum_buf.data() + used_bytes, 0, rem_bytes);
        } else {
            const usize start_elem = as<usize>(accum_frames * elems_per_frame);
            const usize total_elems = as<usize>(elems_per_chunk);
            const usize esz = as<usize>(disk_elem_sz);
            for (usize e = start_elem; e < total_elems; ++e) {
                mem_copy(accum_buf.data() + e * esz, disk_fill.data(), esz);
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
            return Error::ok(); // Non-v2 OHDR falls back cleanly to `modify_object_header`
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
        const usize rank = 1u + frame_dims.size();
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
        if (new_dim0 == published_frames) return Error::ok();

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
            published_frames = new_dim0;
            return Error::ok();
        }

        ArenaTemp scratch = get_scratch(state->alloc);
        const usize rank = 1u + frame_dims.size();
        SmallArray<u64, 4> cur_dims(scratch.allocator());
        cur_dims.resize(rank);
        cur_dims[0] = new_dim0;
        for (usize d = 0u; d < frame_dims.size(); ++d) {
            cur_dims[d + 1u] = frame_dims[d];
        }
        KEEL_TRY_ASSIGN(Dataspace new_ds,
                        Dataspace::simple(cur_dims.as_ref(), max_dims.as_ref(), scratch.allocator()));
        KEEL_TRY_ASSIGN(Array<u8> ds_bytes,
                        encode_dataspace_message(new_ds, state->sb, state->sb.version >= 2u, scratch.allocator()));
        const RawOhMessage msg(MsgType::kDataspace, 0u, keel::move(ds_bytes));
        KEEL_TRY(modify_object_header(
            *state, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataspace; },
            ArrayRef<RawOhMessage>(&msg, 1u)));
        published_frames = new_dim0;
        KEEL_TRY(sync_ohdr_fast_patch());
        return Error::ok();
    }

    [[nodiscard]] Error write_chunk_at_index(u64 chunk_idx, ByteRef chunk_uncomp_bytes, bool is_partial_tail) {
        u32 fmask = 0u;
        ByteRef payload = chunk_uncomp_bytes;
        if (is_filtered) {
            KEEL_TRY_ASSIGN(payload, apply_filters_encode_reusable(filters, chunk_uncomp_bytes, fmask, state->fapl,
                                                                   filter_ws));
        }

        const u64 enc_sz = as<u64>(payload.size());
        Addr target_addr = kUndefAddr;
        if (tail_chunk_addr != kUndefAddr && enc_sz <= tail_chunk_alloc_bytes) {
            target_addr = tail_chunk_addr;
            KEEL_TRY_ASSIGN(const u64 foff, state->sb.to_file_offset(target_addr));
            KEEL_TRY(state->store->write_at(foff, payload));
        } else {
            KEEL_TRY_ASSIGN(target_addr, state->alloc_space(enc_sz));
            KEEL_TRY_ASSIGN(const u64 foff, state->sb.to_file_offset(target_addr));
            KEEL_TRY(state->store->write_at(foff, payload));
            if (is_partial_tail) {
                tail_chunk_alloc_bytes = enc_sz;
            }
        }

        KEEL_TRY(ea_writer.set_chunk(*state, chunk_idx, target_addr, enc_sz, fmask));
        if (is_partial_tail) {
            tail_chunk_addr = target_addr;
        } else {
            tail_chunk_addr = kUndefAddr;
            tail_chunk_alloc_bytes = 0u;
        }
        return Error::ok();
    }

    [[nodiscard]] Error complete_one_chunk(ByteRef chunk_uncomp_bytes) {
        KEEL_TRY(write_chunk_at_index(full_chunks_written, chunk_uncomp_bytes, false));
        ++full_chunks_written;
        ++chunks_since_checkpoint;
        if (checkpoint_every_chunks > 0u && chunks_since_checkpoint >= checkpoint_every_chunks) {
            KEEL_TRY(checkpoint_full());
        }
        return Error::ok();
    }

    // Publishes pending partial chunk (if any), `ExtensibleArray` blocks, and `OHDR` `dims[0]` (caller flushes Superblock).
    [[nodiscard]] Error checkpoint_without_superblock() {
        if (closed) return Error::ok();
        if (accum_frames > 0u) {
            pad_accum_tail();
            KEEL_TRY(write_chunk_at_index(full_chunks_written, accum_buf.as_ref(), true));
        }
        KEEL_TRY(ea_writer.flush(*state));
        KEEL_TRY(patch_dataspace_dim0(total_frames()));
        chunks_since_checkpoint = 0u;
        return Error::ok();
    }

    [[nodiscard]] Error checkpoint_full() {
        if (closed) return Error{ErrorCode::InvalidArgument, 0};
        KEEL_TRY(checkpoint_without_superblock());
        return state->flush_superblock();
    }

    [[nodiscard]] Error append_raw(ByteRef frames_bytes, u64 frame_count) {
        if (closed) return Error{ErrorCode::InvalidArgument, 0};
        if (frame_count == 0u) {
            return frames_bytes.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument, 0};
        }
        u64 expected_bytes = 0u;
        if (!mul_u64(frame_count, as<u64>(frame_bytes), expected_bytes) ||
            as<u64>(frames_bytes.size()) != expected_bytes) {
            return Error{ErrorCode::InvalidArgument, 0};
        }

        // Fast path 1: 1 frame per chunk (zero accumulator copies!)
        if (frames_per_chunk == 1u) {
            for (u64 f = 0u; f < frame_count; ++f) {
                const ByteRef one_frame(frames_bytes.data() + as<usize>(f) * frame_bytes, frame_bytes);
                KEEL_TRY(complete_one_chunk(one_frame));
            }
            return Error::ok();
        }

        // Fast path 2: multi-frame chunks with zero-copy whole-chunk middle loop
        u64 rem = frame_count;
        usize src_off = 0u;
        while (rem > 0u) {
            if (accum_frames == 0u && rem >= frames_per_chunk) {
                const ByteRef full_chunk(frames_bytes.data() + src_off, uncomp_chunk_bytes);
                KEEL_TRY(complete_one_chunk(full_chunk));
                src_off += uncomp_chunk_bytes;
                rem -= frames_per_chunk;
                continue;
            }

            const u64 space_in_accum = frames_per_chunk - accum_frames;
            const u64 take = min(rem, space_in_accum);
            const usize copy_b = as<usize>(take) * frame_bytes;
            mem_copy(accum_buf.data() + as<usize>(accum_frames) * frame_bytes, frames_bytes.data() + src_off, copy_b);
            accum_frames += take;
            src_off += copy_b;
            rem -= take;

            if (accum_frames == frames_per_chunk) {
                accum_frames = 0u;
                KEEL_TRY(complete_one_chunk(accum_buf.as_ref()));
            }
        }
        return Error::ok();
    }

    [[nodiscard]] Error append_typed(const Datatype& mem_type, ByteRef frames_bytes, u64 frame_count) {
        if (closed) return Error{ErrorCode::InvalidArgument, 0};
        if (mem_type.equals(file_type)) {
            return append_raw(frames_bytes, frame_count);
        }
        if (frame_count == 0u) {
            return frames_bytes.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument, 0};
        }
        if (stream_dtype_has_vlen_or_ref(mem_type) || mem_type.byte_size == 0u) {
            return Error{ErrorCode::NotSupported, 0};
        }

        u64 mem_frame_bytes64 = 0u;
        if (!mul_u64(elems_per_frame, as<u64>(mem_type.byte_size), mem_frame_bytes64) ||
            mem_frame_bytes64 > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::Overflow, 0};
        }
        const usize mem_frame_bytes = as<usize>(mem_frame_bytes64);
        u64 expected_mem_bytes = 0u;
        if (!mul_u64(frame_count, mem_frame_bytes64, expected_mem_bytes) ||
            as<u64>(frames_bytes.size()) != expected_mem_bytes) {
            return Error{ErrorCode::InvalidArgument, 0};
        }

        if (conv_buf.size() != frame_bytes) {
            conv_buf.resize(frame_bytes);
        }
        const usize numel = as<usize>(elems_per_frame);
        for (u64 f = 0u; f < frame_count; ++f) {
            const ByteRef src_f(frames_bytes.data() + as<usize>(f) * mem_frame_bytes, mem_frame_bytes);
            KEEL_TRY(convert_elements(mem_type, src_f, file_type, conv_buf.as_mut_ref(), numel));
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
    if (oh.dataspace.space_class() != SpaceClass::Simple || oh.dataspace.rank() == 0u) {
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

    u64 elems_per_frame = 1u;
    for (usize d = 1u; d < rank; ++d) {
        if (cur_dims[d] == 0u || max_dims[d] != cur_dims[d] || cdims[d] != cur_dims[d]) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        if (!detail::mul_u64(elems_per_frame, cur_dims[d], elems_per_frame)) {
            return Error{ErrorCode::Overflow, 0};
        }
    }

    const u32 disk_elem_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
    u64 frame_bytes64 = 0u;
    u64 elems_per_chunk = 0u;
    u64 uncomp_chunk_bytes64 = 0u;
    if (!detail::mul_u64(elems_per_frame, as<u64>(disk_elem_sz), frame_bytes64) ||
        !detail::mul_u64(elems_per_frame, cdims[0], elems_per_chunk) ||
        !detail::mul_u64(elems_per_chunk, as<u64>(disk_elem_sz), uncomp_chunk_bytes64) ||
        uncomp_chunk_bytes64 > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::Overflow, 0};
    }

    UniquePtr<detail::DatasetStreamState> impl =
        make_unique_in<detail::DatasetStreamState>(m_state->alloc, m_state.clone());
    impl->dset_addr = m_addr;
    impl->file_type = oh.datatype.clone(m_state->alloc);
    impl->frame_dims.resize(rank - 1u);
    for (usize d = 1u; d < rank; ++d) {
        impl->frame_dims[d - 1u] = cur_dims[d];
    }
    impl->max_dims = oh.dataspace.max_dims().size() == rank
                         ? SmallArray<u64, 4>(m_state->alloc)
                         : SmallArray<u64, 4>(m_state->alloc);
    impl->max_dims.resize(rank);
    for (usize d = 0u; d < rank; ++d) impl->max_dims[d] = max_dims[d];

    impl->filters = oh.filters.clone(m_state->alloc);
    impl->is_filtered = oh.has_filters && !oh.filters.empty();
    impl->disk_elem_sz = disk_elem_sz;
    impl->elems_per_frame = elems_per_frame;
    impl->frame_bytes = as<usize>(frame_bytes64);
    impl->frames_per_chunk = cdims[0];
    impl->elems_per_chunk = elems_per_chunk;
    impl->uncomp_chunk_bytes = as<usize>(uncomp_chunk_bytes64);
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
    if (impl->frames_per_chunk > 1u) {
        impl->accum_buf.resize(impl->uncomp_chunk_bytes, 0u);
    }

    const u64 existing_frames = cur_dims[0];
    impl->published_frames = existing_frames;
    impl->full_chunks_written = existing_frames / impl->frames_per_chunk;
    const u64 rem_frames = existing_frames % impl->frames_per_chunk;
    if (rem_frames > 0u) {
        impl->accum_frames = rem_frames;
        Addr tail_addr = kUndefAddr;
        u64 tail_nb = 0u;
        u32 tail_fm = 0u;
        KEEL_TRY_ASSIGN(const bool has_tail,
                        impl->ea_writer.get_chunk(*m_state, impl->full_chunks_written, tail_addr, tail_nb, tail_fm));
        if (has_tail && tail_nb > 0u) {
            KEEL_TRY_ASSIGN(const u64 tail_foff, m_state->sb.to_file_offset(tail_addr));
            if (impl->is_filtered) {
                Array<u8> raw_tail(scratch.allocator());
                raw_tail.resize(as<usize>(tail_nb));
                KEEL_TRY(m_state->reader().read_exact(tail_foff, raw_tail.as_mut_ref()));
                KEEL_TRY_ASSIGN(Array<u8> dec_tail,
                                detail::apply_filters_decode(impl->filters, tail_fm, raw_tail.as_ref(),
                                                             impl->uncomp_chunk_bytes, m_state->fapl,
                                                             scratch.allocator()));
                mem_copy(impl->accum_buf.data(), dec_tail.data(), impl->uncomp_chunk_bytes);
            } else {
                KEEL_TRY(m_state->reader().read_exact(tail_foff, impl->accum_buf.as_mut_ref()));
            }
            impl->tail_chunk_addr = tail_addr;
            impl->tail_chunk_alloc_bytes = tail_nb;
        } else {
            impl->accum_frames = 0u;
            impl->pad_accum_tail();
            impl->accum_frames = rem_frames;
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
    static const Datatype kFallback{};
    return m_impl ? m_impl->file_type : kFallback;
}

ArrayRef<u64> DatasetStreamWriter::frame_dims() const noexcept {
    return m_impl ? m_impl->frame_dims.as_ref() : ArrayRef<u64>{};
}

u64 DatasetStreamWriter::frames_per_chunk() const noexcept { return m_impl ? m_impl->frames_per_chunk : 0u; }

usize DatasetStreamWriter::frame_byte_size() const noexcept { return m_impl ? m_impl->frame_bytes : 0u; }

u64 DatasetStreamWriter::frames_written() const noexcept { return m_impl ? m_impl->total_frames() : 0u; }

u64 DatasetStreamWriter::published_frames() const noexcept { return m_impl ? m_impl->published_frames : 0u; }

u64 DatasetStreamWriter::chunks_written() const noexcept {
    if (!m_impl) return 0u;
    return m_impl->full_chunks_written + (m_impl->accum_frames > 0u ? 1u : 0u);
}

Result<Dataset> DatasetStreamWriter::dataset() const {
    if (!m_impl) return Error{ErrorCode::InvalidArgument, 0};
    return Dataset(m_impl->state.clone(), m_impl->dset_addr, DatasetAccessProps(m_impl->state->alloc));
}

Error DatasetStreamWriter::append_raw(ByteRef frames_bytes, u64 frame_count) {
    if (!is_open()) return Error{ErrorCode::InvalidArgument, 0};
    return m_impl->append_raw(frames_bytes, frame_count);
}

Error DatasetStreamWriter::append(const Datatype& mem_type, ByteRef frames_bytes, u64 frame_count) {
    if (!is_open()) return Error{ErrorCode::InvalidArgument, 0};
    return m_impl->append_typed(mem_type, frames_bytes, frame_count);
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
