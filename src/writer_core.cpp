#include "internal/writer_core.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/chunk_index.h"
#include "internal/ext_array_writer.h"
#include "internal/filter_pipeline.h"
#include "internal/selection_iter.h"
#include "internal/type_codec.h"
#include "keel/algo.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

// ============================================================================
// FileState Address Space & Global Heap (`GCOL`) Allocators
// ============================================================================

Result<Addr> FileState::alloc_space(u64 byte_size, bool align_block) {
    if (!can_write()) return Error{ErrorCode::PermissionDenied, 0};
    const u64 logical_eoa = (sb.eoa > sb.base_addr) ? (sb.eoa - sb.base_addr) : 0u;
    if (byte_size == 0u) return logical_eoa;

    u64 start = logical_eoa;
    if (align_block && fapl.alignment_value > 1u && byte_size >= fapl.alignment_threshold) {
        start = align_up_u64(start, fapl.alignment_value);
    }

    u64 new_logical_eoa = 0u;
    if (!add_u64(start, byte_size, new_logical_eoa)) return Error{ErrorCode::Overflow, 0};
    KEEL_TRY_ASSIGN(const u64 file_end, sb.to_file_offset(new_logical_eoa));

    if (active_prealloc_window > 0u && file_end > preallocated_until) {
        const u64 base_pre = (preallocated_until > sb.eoa) ? preallocated_until : sb.eoa;
        const u64 deficit = (file_end > base_pre) ? (file_end - base_pre) : active_prealloc_window;
        const u64 steps = (deficit + active_prealloc_window - 1u) / active_prealloc_window;
        u64 add_bytes = 0u;
        u64 next_pre = 0u;
        if (mul_u64(steps, active_prealloc_window, add_bytes) && add_u64(base_pre, add_bytes, next_pre)) {
            if (store->preallocate(next_pre).is_ok()) {
                preallocated_until = next_pre;
            }
        }
    }

    sb.eoa = file_end;
    superblock_dirty = true;
    return start;
}

Error FileState::flush_superblock() {
    if (!can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (!superblock_dirty) return Error::ok();
    if (store->size() < sb.eoa) {
        KEEL_TRY(store->truncate(sb.eoa));
    }
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<u8> sb_bytes, encode_superblock(sb, scratch.allocator()));
    KEEL_TRY(store->write_at(sb.signature_offset, sb_bytes.as_ref()));
    superblock_dirty = false;
    return Error::ok();
}

Result<Pair<Addr, u16>> FileState::alloc_gcol_object(ByteRef payload) {
    if (!can_write()) return Error{ErrorCode::PermissionDenied, 0};
    ArenaTemp scratch = get_scratch(alloc);

    const usize col_hdr_len = 8u + as<usize>(sb.sizeof_size);
    const usize obj_hdr_len = 8u + as<usize>(sb.sizeof_size);
    const usize padded_payload = (payload.size() + 7u) & ~usize{7u};
    const usize need_bytes = obj_hdr_len + padded_payload;

    if (active_gcol_addr != kUndefAddr) {
        KEEL_TRY_ASSIGN(const u64 gcol_file_off, sb.to_file_offset(active_gcol_addr));
        u8 hdr_buf[24] = {};
        KEEL_TRY(reader().read_exact(gcol_file_off, MutByteRef(hdr_buf, col_hdr_len)));
        BinaryCursor hcur(ByteRef(hdr_buf, col_hdr_len), 8u);
        KEEL_TRY_ASSIGN(const u64 col_sz, hcur.read_len(sb.sizeof_size));
        const u64 rsize = reader().size();
        if (col_sz >= col_hdr_len && gcol_file_off <= rsize && col_sz <= rsize - gcol_file_off &&
            col_sz <= as<u64>(Limits<usize>::kMax)) {
            Array<u8> col_bytes(scratch.allocator());
            col_bytes.resize(as<usize>(col_sz));
            KEEL_TRY(reader().read_exact(gcol_file_off, col_bytes.as_mut_ref()));

            usize pos = col_hdr_len;
            u16 max_idx = 0u;
            while (pos + obj_hdr_len <= col_bytes.size()) {
                const u16 idx = read_le16(col_bytes.data() + pos);
                if (idx == 0u) break;
                if (idx > max_idx) max_idx = idx;
                BinaryCursor ocur(ByteRef(col_bytes.data() + pos + 8u, sb.sizeof_size));
                KEEL_TRY_ASSIGN(const u64 osz, ocur.read_len(sb.sizeof_size));
                const usize opad = (as<usize>(osz) + 7u) & ~usize{7u};
                if (pos + obj_hdr_len + opad > col_bytes.size()) {
                    pos = col_bytes.size();
                    break;
                }
                pos += obj_hdr_len + opad;
            }

            const usize rem = col_bytes.size() - pos;
            if (max_idx < 0xFFFEu && rem >= need_bytes &&
                (rem - need_bytes == 0u || rem - need_bytes >= obj_hdr_len)) {
                const u16 new_idx = as<u16>(max_idx + 1u);
                BinaryBuilder patch(scratch.allocator());
                patch.reserve(rem);
                patch.write_le16(new_idx);
                patch.write_le16(0u);
                patch.write_le32(0u);
                patch.write_len(as<u64>(payload.size()), sb.sizeof_size);
                patch.write_bytes(payload);
                patch.write_zeros(padded_payload - payload.size());

                const usize free_after = rem - need_bytes;
                if (free_after >= obj_hdr_len) {
                    patch.write_le16(0u);
                    patch.write_le16(0u);
                    patch.write_le32(0u);
                    patch.write_len(as<u64>(free_after), sb.sizeof_size);
                    patch.write_zeros(free_after - obj_hdr_len);
                }

                KEEL_TRY(store->write_at(gcol_file_off + as<u64>(pos), patch.bytes()));
                gcol_cache.remove(active_gcol_addr);
                return make_pair(active_gcol_addr, new_idx);
            }
        }
    }

    const usize min_col = col_hdr_len + need_bytes + obj_hdr_len + 64u;
    const usize col_sz = max(usize{4096u}, (min_col + 7u) & ~usize{7u});
    KEEL_TRY_ASSIGN(const Addr new_col_addr, alloc_space(as<u64>(col_sz)));
    KEEL_TRY_ASSIGN(const u64 new_file_off, sb.to_file_offset(new_col_addr));

    BinaryBuilder bb(scratch.allocator());
    bb.reserve(col_sz);
    bb.write_str("GCOL");
    bb.write_u8(1u);
    bb.write_zeros(3u);
    bb.write_len(as<u64>(col_sz), sb.sizeof_size);

    bb.write_le16(1u);
    bb.write_le16(0u);
    bb.write_le32(0u);
    bb.write_len(as<u64>(payload.size()), sb.sizeof_size);
    bb.write_bytes(payload);
    bb.write_zeros(padded_payload - payload.size());

    const usize free_rem = col_sz - bb.size();
    if (free_rem >= obj_hdr_len) {
        bb.write_le16(0u);
        bb.write_le16(0u);
        bb.write_le32(0u);
        bb.write_len(as<u64>(free_rem), sb.sizeof_size);
        bb.write_zeros(free_rem - obj_hdr_len);
    } else if (free_rem > 0u) {
        bb.write_zeros(free_rem);
    }

    KEEL_TRY(store->write_at(new_file_off, bb.bytes()));
    active_gcol_addr = new_col_addr;
    gcol_cache.remove(new_col_addr);
    return make_pair(new_col_addr, u16{1u});
}

// ============================================================================
// Object Header Creation & Universal In-Place Modifier (v1 & v2)
// ============================================================================

namespace {

void append_v2_nil_or_gap(BinaryBuilder& bb, usize slack, bool track_corder) {
    const usize hdr_len = track_corder ? 6u : 4u;
    if (slack >= hdr_len) {
        bb.write_u8(as<u8>(MsgType::kNil));
        bb.write_le16(as<u16>(slack - hdr_len));
        bb.write_u8(0u);
        if (track_corder) bb.write_le16(0u);
        bb.write_zeros(slack - hdr_len);
    } else if (slack > 0u) {
        bb.write_zeros(slack);
    }
}

void append_v1_nil(BinaryBuilder& bb, usize slack) {
    const usize aligned_slack = slack & ~usize{7u};
    if (aligned_slack >= 8u) {
        bb.write_le16(MsgType::kNil);
        bb.write_le16(as<u16>(aligned_slack - 8u));
        bb.write_zeros(4u);
        bb.write_zeros(aligned_slack - 8u);
    }
}

} // namespace

Result<Addr> create_object_header(FileState& st, ArrayRef<RawOhMessage> messages, bool use_v2, usize slack_bytes) {
    ArenaTemp scratch = get_scratch(st.alloc);
    BinaryBuilder bb(scratch.allocator());

    if (use_v2) {
        usize msg_bytes = 0u;
        for (usize i = 0u; i < messages.size(); ++i) {
            if (messages[i].payload.size() > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
            msg_bytes += 4u + messages[i].payload.size();
        }
        const usize chunk0_sz = msg_bytes + slack_bytes;
        u8 sz_code = 0u;
        u8 sz_width = 1u;
        if (chunk0_sz <= 0xFFu) {
            sz_code = 0u;
            sz_width = 1u;
        } else if (chunk0_sz <= 0xFFFFu) {
            sz_code = 1u;
            sz_width = 2u;
        } else if (chunk0_sz <= 0xFFFFFFFFu) {
            sz_code = 2u;
            sz_width = 4u;
        } else {
            sz_code = 3u;
            sz_width = 8u;
        }

        bb.reserve(6u + sz_width + chunk0_sz + 4u);
        bb.write_str("OHDR");
        bb.write_u8(2u);
        bb.write_u8(sz_code);
        bb.write_uint_le(as<u64>(chunk0_sz), sz_width);

        for (usize i = 0u; i < messages.size(); ++i) {
            bb.write_u8(as<u8>(messages[i].type & 0xFFu));
            bb.write_le16(as<u16>(messages[i].payload.size()));
            bb.write_u8(messages[i].flags);
            bb.write_bytes(messages[i].payload.as_ref());
        }
        append_v2_nil_or_gap(bb, slack_bytes, false);
        const u32 csum = lookup3_checksum(bb.bytes());
        bb.write_le32(csum);

        KEEL_TRY_ASSIGN(const Addr addr, st.alloc_space(as<u64>(bb.size())));
        KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(addr));
        KEEL_TRY(st.store->write_at(foff, bb.bytes()));
        return addr;
    }

    usize msg_bytes = 0u;
    u16 nmsgs = as<u16>(messages.size());
    for (usize i = 0u; i < messages.size(); ++i) {
        const usize pad_sz = (messages[i].payload.size() + 7u) & ~usize{7u};
        if (pad_sz > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
        msg_bytes += 8u + pad_sz;
    }
    const usize aligned_slack = slack_bytes & ~usize{7u};
    if (aligned_slack >= 8u) ++nmsgs;
    const usize chunk0_sz = msg_bytes + aligned_slack;

    bb.reserve(16u + chunk0_sz);
    bb.write_u8(1u);
    bb.write_u8(0u);
    bb.write_le16(nmsgs);
    bb.write_le32(1u);
    bb.write_le32(as<u32>(chunk0_sz));
    bb.write_le32(0u);

    for (usize i = 0u; i < messages.size(); ++i) {
        const usize raw_sz = messages[i].payload.size();
        const usize pad_sz = (raw_sz + 7u) & ~usize{7u};
        bb.write_le16(messages[i].type);
        bb.write_le16(as<u16>(pad_sz));
        bb.write_u8(messages[i].flags);
        bb.write_zeros(3u);
        bb.write_bytes(messages[i].payload.as_ref());
        bb.write_zeros(pad_sz - raw_sz);
    }
    append_v1_nil(bb, aligned_slack);

    KEEL_TRY_ASSIGN(const Addr addr, st.alloc_space(as<u64>(bb.size())));
    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(addr));
    KEEL_TRY(st.store->write_at(foff, bb.bytes()));
    return addr;
}

Error modify_object_header(FileState& st, Addr ohdr_addr,
                           FunctionRef<bool(u16 msg_type, ByteRef payload)> should_remove,
                           ArrayRef<RawOhMessage> messages_to_add) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};
    ++st.ohdr_mutation_epoch;
    ArenaTemp scratch = get_scratch(st.alloc);
    KEEL_TRY_ASSIGN(const u64 foff0, st.sb.to_file_offset(ohdr_addr));

    u8 peek[32] = {};
    KEEL_TRY(st.reader().read_exact(foff0, MutByteRef(peek, 16u)));
    const bool is_v2 = mem_eq(peek, "OHDR", 4u);

    if (is_v2) {
        KEEL_TRY(st.reader().read_exact(foff0, MutByteRef(peek, as<usize>(min(st.reader().size() - foff0, u64{32u})))));
        BinaryCursor hcur(ByteRef(peek, 32u), 5u);
        KEEL_TRY_ASSIGN(const u8 oh_flags, hcur.read_u8());
        if ((oh_flags & 0x20u) != 0u) KEEL_TRY(hcur.skip(16u));
        if ((oh_flags & 0x10u) != 0u) KEEL_TRY(hcur.skip(4u));
        const u8 sz_w = as<u8>(1u << (oh_flags & 0x03u));
        KEEL_TRY_ASSIGN(const u64 chunk0_sz64, hcur.read_uint_le(sz_w));
        const usize prefix_len = hcur.pos();
        const usize chunk0_sz = as<usize>(chunk0_sz64);
        const usize total_chunk0 = prefix_len + chunk0_sz + 4u;

        Array<u8> c0_raw(scratch.allocator());
        c0_raw.resize(total_chunk0);
        KEEL_TRY(st.reader().read_exact(foff0, c0_raw.as_mut_ref()));

        const bool track_corder = ((oh_flags & 0x04u) != 0u);
        const usize mhdr_len = track_corder ? 6u : 4u;

        struct SavedMsg {
            u16 type = 0u;
            u8 flags = 0u;
            u16 corder = 0u;
            Array<u8> payload;
            explicit SavedMsg(Allocator* a) noexcept : payload(a) {}
        };
        Array<SavedMsg> kept(scratch.allocator());
        SmallArray<Pair<Addr, u64>, 8> cont_blocks(scratch.allocator());
        u16 max_corder = 0u;

        auto collect_v2 = [&](ByteRef region) -> Error {
            BinaryCursor mcur(region);
            while (mcur.remaining() >= mhdr_len) {
                KEEL_TRY_ASSIGN(const u8 mt, mcur.read_u8());
                KEEL_TRY_ASSIGN(const u16 msz, mcur.read_le16());
                KEEL_TRY_ASSIGN(const u8 mf, mcur.read_u8());
                u16 mco = 0u;
                if (track_corder) {
                    KEEL_TRY_ASSIGN(mco, mcur.read_le16());
                }
                KEEL_TRY_ASSIGN(const ByteRef mp, mcur.read_bytes(msz));
                if (mco > max_corder) max_corder = mco;
                if (mt == MsgType::kNil) continue;
                if (mt == MsgType::kContinuation) {
                    BinaryCursor cc(mp);
                    KEEL_TRY_ASSIGN(const Addr ca, cc.read_addr(st.sb.sizeof_addr));
                    KEEL_TRY_ASSIGN(const u64 cl, cc.read_len(st.sb.sizeof_size));
                    cont_blocks.push_back(make_pair(ca, cl));
                    continue;
                }
                if (!should_remove(mt, mp)) {
                    SavedMsg sm(scratch.allocator());
                    sm.type = mt;
                    sm.flags = mf;
                    sm.corder = mco;
                    sm.payload.resize(mp.size());
                    if (!mp.empty()) mem_copy(sm.payload.data(), mp.data(), mp.size());
                    kept.push_back(keel::move(sm));
                }
            }
            return Error::ok();
        };

        KEEL_TRY(collect_v2(ByteRef(c0_raw.data() + prefix_len, chunk0_sz)));
        for (usize q = 0u; q < cont_blocks.size(); ++q) {
            KEEL_TRY_ASSIGN(const u64 coff, st.sb.to_file_offset(cont_blocks[q].first));
            Array<u8> ochk(scratch.allocator());
            ochk.resize(as<usize>(cont_blocks[q].second));
            KEEL_TRY(st.reader().read_exact(coff, ochk.as_mut_ref()));
            if (!mem_eq(ochk.data(), "OCHK", 4u) || ochk.size() < 8u) return Error{ErrorCode::InvalidData, 0};
            KEEL_TRY(collect_v2(ByteRef(ochk.data() + 4u, ochk.size() - 8u)));
        }

        for (usize i = 0u; i < messages_to_add.size(); ++i) {
            SavedMsg sm(scratch.allocator());
            sm.type = messages_to_add[i].type;
            sm.flags = messages_to_add[i].flags;
            sm.corder = ++max_corder;
            sm.payload = messages_to_add[i].payload.clone(scratch.allocator());
            kept.push_back(keel::move(sm));
        }

        usize total_needed = 0u;
        for (usize i = 0u; i < kept.size(); ++i) total_needed += mhdr_len + kept[i].payload.size();

        BinaryBuilder new_c0(scratch.allocator());
        new_c0.reserve(total_chunk0);
        new_c0.write_bytes(ByteRef(c0_raw.data(), prefix_len));

        if (total_needed <= chunk0_sz) {
            for (usize i = 0u; i < kept.size(); ++i) {
                new_c0.write_u8(as<u8>(kept[i].type));
                new_c0.write_le16(as<u16>(kept[i].payload.size()));
                new_c0.write_u8(kept[i].flags);
                if (track_corder) new_c0.write_le16(kept[i].corder);
                new_c0.write_bytes(kept[i].payload.as_ref());
            }
            append_v2_nil_or_gap(new_c0, chunk0_sz - total_needed, track_corder);
            new_c0.write_le32(lookup3_checksum(new_c0.bytes()));
            return st.store->write_at(foff0, new_c0.bytes());
        }

        const usize cont_msg_total = mhdr_len + as<usize>(st.sb.sizeof_addr) + as<usize>(st.sb.sizeof_size);
        if (chunk0_sz < cont_msg_total) return Error{ErrorCode::InvalidData, 0};
        const usize c0_budget = chunk0_sz - cont_msg_total;

        usize split_idx = 0u;
        usize c0_used = 0u;
        while (split_idx < kept.size()) {
            const usize m_len = mhdr_len + kept[split_idx].payload.size();
            if (c0_used + m_len > c0_budget) break;
            c0_used += m_len;
            ++split_idx;
        }

        BinaryBuilder ochk(scratch.allocator());
        ochk.write_str("OCHK");
        for (usize i = split_idx; i < kept.size(); ++i) {
            ochk.write_u8(as<u8>(kept[i].type));
            ochk.write_le16(as<u16>(kept[i].payload.size()));
            ochk.write_u8(kept[i].flags);
            if (track_corder) ochk.write_le16(kept[i].corder);
            ochk.write_bytes(kept[i].payload.as_ref());
        }
        append_v2_nil_or_gap(ochk, 64u, track_corder);
        ochk.write_le32(lookup3_checksum(ochk.bytes()));

        KEEL_TRY_ASSIGN(const Addr ochk_addr, st.alloc_space(as<u64>(ochk.size())));
        KEEL_TRY_ASSIGN(const u64 ochk_foff, st.sb.to_file_offset(ochk_addr));
        KEEL_TRY(st.store->write_at(ochk_foff, ochk.bytes()));

        for (usize i = 0u; i < split_idx; ++i) {
            new_c0.write_u8(as<u8>(kept[i].type));
            new_c0.write_le16(as<u16>(kept[i].payload.size()));
            new_c0.write_u8(kept[i].flags);
            if (track_corder) new_c0.write_le16(kept[i].corder);
            new_c0.write_bytes(kept[i].payload.as_ref());
        }
        new_c0.write_u8(as<u8>(MsgType::kContinuation));
        new_c0.write_le16(as<u16>(st.sb.sizeof_addr + st.sb.sizeof_size));
        new_c0.write_u8(0u);
        if (track_corder) new_c0.write_le16(++max_corder);
        new_c0.write_addr(ochk_addr, st.sb.sizeof_addr);
        new_c0.write_len(as<u64>(ochk.size()), st.sb.sizeof_size);

        append_v2_nil_or_gap(new_c0, c0_budget - c0_used, track_corder);
        new_c0.write_le32(lookup3_checksum(new_c0.bytes()));
        return st.store->write_at(foff0, new_c0.bytes());
    }

    // Object Header Version 1 In-Place Repack + Continuation Spill
    if (peek[0] != 1u) return Error{ErrorCode::InvalidData, 0};
    const u32 ref_cnt = read_le32(peek + 4u);
    const usize chunk0_sz = as<usize>(read_le32(peek + 8u));

    Array<u8> c0_body(scratch.allocator());
    c0_body.resize(chunk0_sz);
    KEEL_TRY(st.reader().read_exact(foff0 + 16u, c0_body.as_mut_ref()));

    Array<RawOhMessage> kept(scratch.allocator());
    SmallArray<Pair<Addr, u64>, 8> cont_blocks(scratch.allocator());

    auto collect_v1 = [&](ByteRef region) -> Error {
        BinaryCursor mcur(region);
        while (mcur.remaining() >= 8u) {
            KEEL_TRY_ASSIGN(const u16 mt, mcur.read_le16());
            KEEL_TRY_ASSIGN(const u16 msz, mcur.read_le16());
            KEEL_TRY_ASSIGN(const u8 mf, mcur.read_u8());
            KEEL_TRY(mcur.skip(3u));
            KEEL_TRY_ASSIGN(const ByteRef mp, mcur.read_bytes(msz));
            if (mt == MsgType::kNil) continue;
            if (mt == MsgType::kContinuation) {
                BinaryCursor cc(mp);
                KEEL_TRY_ASSIGN(const Addr ca, cc.read_addr(st.sb.sizeof_addr));
                KEEL_TRY_ASSIGN(const u64 cl, cc.read_len(st.sb.sizeof_size));
                cont_blocks.push_back(make_pair(ca, cl));
                continue;
            }
            if (!should_remove(mt, mp)) {
                Array<u8> copy(scratch.allocator());
                copy.resize(mp.size());
                if (!mp.empty()) mem_copy(copy.data(), mp.data(), mp.size());
                kept.push_back(RawOhMessage(mt, mf, keel::move(copy)));
            }
        }
        return Error::ok();
    };

    KEEL_TRY(collect_v1(c0_body.as_ref()));
    for (usize q = 0u; q < cont_blocks.size(); ++q) {
        KEEL_TRY_ASSIGN(const u64 coff, st.sb.to_file_offset(cont_blocks[q].first));
        Array<u8> cblk(scratch.allocator());
        cblk.resize(as<usize>(cont_blocks[q].second));
        KEEL_TRY(st.reader().read_exact(coff, cblk.as_mut_ref()));
        KEEL_TRY(collect_v1(cblk.as_ref()));
    }

    for (usize i = 0u; i < messages_to_add.size(); ++i) {
        kept.push_back(RawOhMessage(messages_to_add[i].type, messages_to_add[i].flags,
                                    messages_to_add[i].payload.clone(scratch.allocator())));
    }

    usize total_needed = 0u;
    for (usize i = 0u; i < kept.size(); ++i) {
        total_needed += 8u + ((kept[i].payload.size() + 7u) & ~usize{7u});
    }

    if (total_needed <= chunk0_sz) {
        const usize slack = (chunk0_sz - total_needed) & ~usize{7u};
        const u16 nmsgs = as<u16>(kept.size() + ((slack >= 8u) ? 1u : 0u));
        BinaryBuilder bb(scratch.allocator());
        bb.reserve(16u + chunk0_sz);
        bb.write_u8(1u);
        bb.write_u8(0u);
        bb.write_le16(nmsgs);
        bb.write_le32(ref_cnt);
        bb.write_le32(as<u32>(chunk0_sz));
        bb.write_le32(0u);
        for (usize i = 0u; i < kept.size(); ++i) {
            const usize raw_n = kept[i].payload.size();
            const usize pad_n = (raw_n + 7u) & ~usize{7u};
            bb.write_le16(kept[i].type);
            bb.write_le16(as<u16>(pad_n));
            bb.write_u8(kept[i].flags);
            bb.write_zeros(3u);
            bb.write_bytes(kept[i].payload.as_ref());
            bb.write_zeros(pad_n - raw_n);
        }
        append_v1_nil(bb, slack);
        if (bb.size() < 16u + chunk0_sz) bb.write_zeros(16u + chunk0_sz - bb.size());
        return st.store->write_at(foff0, bb.bytes());
    }

    const usize cont_pay_pad = ((as<usize>(st.sb.sizeof_addr) + as<usize>(st.sb.sizeof_size)) + 7u) & ~usize{7u};
    const usize cont_msg_total = 8u + cont_pay_pad;
    if (chunk0_sz < cont_msg_total) return Error{ErrorCode::InvalidData, 0};
    const usize c0_budget = chunk0_sz - cont_msg_total;

    usize split_idx = 0u;
    usize c0_used = 0u;
    while (split_idx < kept.size()) {
        const usize m_len = 8u + ((kept[split_idx].payload.size() + 7u) & ~usize{7u});
        if (c0_used + m_len > c0_budget) break;
        c0_used += m_len;
        ++split_idx;
    }

    BinaryBuilder cblk(scratch.allocator());
    u16 cont_nmsgs = 0u;
    for (usize i = split_idx; i < kept.size(); ++i) {
        const usize raw_n = kept[i].payload.size();
        const usize pad_n = (raw_n + 7u) & ~usize{7u};
        cblk.write_le16(kept[i].type);
        cblk.write_le16(as<u16>(pad_n));
        cblk.write_u8(kept[i].flags);
        cblk.write_zeros(3u);
        cblk.write_bytes(kept[i].payload.as_ref());
        cblk.write_zeros(pad_n - raw_n);
        ++cont_nmsgs;
    }
    append_v1_nil(cblk, 64u);
    ++cont_nmsgs;

    KEEL_TRY_ASSIGN(const Addr cblk_addr, st.alloc_space(as<u64>(cblk.size())));
    KEEL_TRY_ASSIGN(const u64 cblk_foff, st.sb.to_file_offset(cblk_addr));
    KEEL_TRY(st.store->write_at(cblk_foff, cblk.bytes()));

    const usize c0_slack = (c0_budget - c0_used) & ~usize{7u};
    const u16 total_nmsgs = as<u16>(split_idx + 1u + ((c0_slack >= 8u) ? 1u : 0u) + cont_nmsgs);

    BinaryBuilder bb(scratch.allocator());
    bb.reserve(16u + chunk0_sz);
    bb.write_u8(1u);
    bb.write_u8(0u);
    bb.write_le16(total_nmsgs);
    bb.write_le32(ref_cnt);
    bb.write_le32(as<u32>(chunk0_sz));
    bb.write_le32(0u);
    for (usize i = 0u; i < split_idx; ++i) {
        const usize raw_n = kept[i].payload.size();
        const usize pad_n = (raw_n + 7u) & ~usize{7u};
        bb.write_le16(kept[i].type);
        bb.write_le16(as<u16>(pad_n));
        bb.write_u8(kept[i].flags);
        bb.write_zeros(3u);
        bb.write_bytes(kept[i].payload.as_ref());
        bb.write_zeros(pad_n - raw_n);
    }
    bb.write_le16(MsgType::kContinuation);
    bb.write_le16(as<u16>(cont_pay_pad));
    bb.write_u8(0u);
    bb.write_zeros(3u);
    bb.write_addr(cblk_addr, st.sb.sizeof_addr);
    bb.write_len(as<u64>(cblk.size()), st.sb.sizeof_size);
    bb.write_zeros(cont_pay_pad - as<usize>(st.sb.sizeof_addr) - as<usize>(st.sb.sizeof_size));
    append_v1_nil(bb, c0_slack);
    if (bb.size() < 16u + chunk0_sz) bb.write_zeros(16u + chunk0_sz - bb.size());
    return st.store->write_at(foff0, bb.bytes());
}

// ============================================================================
// Dataset Selection & Chunked Read-Modify-Write Engine
// ============================================================================

namespace {

[[nodiscard]] SmallArray<u64, 4> row_major_strides_w(ArrayRef<u64> dims, Allocator* alloc) {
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

void gather_from_mem_runs(ArrayRef<LinearRun> mem_runs, u64 ord_start, u64 count, usize elem_bytes, ByteRef in_buf,
                          MutByteRef dst_mem_elems) noexcept {
    if (count == 0u || elem_bytes == 0u) return;
    if (mem_runs.size() == 1u) {
        const usize src_off = as<usize>(mem_runs[0].linear_index + ord_start) * elem_bytes;
        mem_copy(dst_mem_elems.data(), in_buf.data() + src_off, as<usize>(count) * elem_bytes);
        return;
    }

    u64 rem = count;
    u64 cur_ord = ord_start;
    usize dst_off = 0u;
    u64 prefix = 0u;
    usize r_idx = 0u;
    while (r_idx < mem_runs.size() && prefix + mem_runs[r_idx].count <= cur_ord) {
        prefix += mem_runs[r_idx].count;
        ++r_idx;
    }
    while (rem > 0u && r_idx < mem_runs.size()) {
        const u64 in_r = cur_ord - prefix;
        const u64 avail = mem_runs[r_idx].count - in_r;
        const u64 take = min(rem, avail);
        const usize nb = as<usize>(take) * elem_bytes;
        const usize src_off = as<usize>(mem_runs[r_idx].linear_index + in_r) * elem_bytes;
        mem_copy(dst_mem_elems.data() + dst_off, in_buf.data() + src_off, nb);
        dst_off += nb;
        cur_ord += take;
        rem -= take;
        if (in_r + take == mem_runs[r_idx].count) {
            prefix += mem_runs[r_idx].count;
            ++r_idx;
        }
    }
}

[[nodiscard]] Error convert_mem_to_disk(const Datatype& mem_dt, ByteRef src_mem, const Datatype& file_dt,
                                        u8 sizeof_addr, MutByteRef dst_disk, usize numel) noexcept {
    if (numel == 0u) return Error::ok();
    if (mem_dt.kind == TypeClass::Opaque && file_dt.kind == TypeClass::VarLen &&
        mem_dt.byte_size == on_disk_type_size(file_dt, sizeof_addr)) {
        const usize nb = numel * as<usize>(mem_dt.byte_size);
        if (src_mem.size() < nb || dst_disk.size() < nb) return Error{ErrorCode::InvalidArgument, 0};
        mem_copy(dst_disk.data(), src_mem.data(), nb);
        return Error::ok();
    }
    if (mem_dt.kind == TypeClass::Reference && file_dt.kind == TypeClass::Reference &&
        mem_dt.ref_kind == file_dt.ref_kind) {
        if (file_dt.ref_kind == RefType::Object1) {
            for (usize i = 0u; i < numel; ++i) {
                const u64 addr = read_le64(src_mem.data() + i * 8u);
                if (addr == kUndefAddr) {
                    mem_set(dst_disk.data() + i * sizeof_addr, 0xFF, sizeof_addr);
                } else {
                    for (u8 b = 0u; b < sizeof_addr; ++b) {
                        dst_disk[i * sizeof_addr + b] = as<u8>((addr >> (as<u32>(b) * 8u)) & 0xFFu);
                    }
                }
            }
            return Error::ok();
        }
        if (file_dt.ref_kind == RefType::DatasetRegion1) {
            const usize disk_stride = as<usize>(sizeof_addr) + 4u;
            for (usize i = 0u; i < numel; ++i) {
                const u64 haddr = read_le64(src_mem.data() + i * 12u);
                const u32 hidx = read_le32(src_mem.data() + i * 12u + 8u);
                for (u8 b = 0u; b < sizeof_addr; ++b) {
                    dst_disk[i * disk_stride + b] = as<u8>((haddr >> (as<u32>(b) * 8u)) & 0xFFu);
                }
                write_le32(dst_disk.data() + i * disk_stride + sizeof_addr, hidx);
            }
            return Error::ok();
        }
    }
    return convert_elements(mem_dt, src_mem, file_dt, dst_disk, numel);
}

} // namespace

Error write_dataset_selection(FileState& st, Addr dset_addr, const Datatype& mem_type, const Dataspace& mem_space,
                              const Dataspace& file_space, ByteRef in_buf) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (st.has_active_stream(dset_addr)) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(st.alloc);
    KEEL_TRY_ASSIGN(ParsedObjectHeader oh,
                    read_object_header(st.reader(), st.sb, dset_addr, st.fapl.max_nesting_depth, scratch.allocator()));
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
    const u32 disk_elem_sz32 = on_disk_type_size(oh.datatype, st.sb.sizeof_addr);
    const usize disk_elem_sz = as<usize>(disk_elem_sz32);

    const auto mem_ext = mem_space.extent_numel();
    usize min_in_bytes = 0u;
    if (!mem_ext.has_value() || !mul_usize(as<usize>(*mem_ext), mem_elem_sz, min_in_bytes) ||
        in_buf.size() < min_in_bytes) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    KEEL_TRY_ASSIGN(Array<LinearRun> mem_runs, build_selection_runs(mem_space, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<LinearRun> file_runs, build_selection_runs(file_space, scratch.allocator()));

    Array<u8> disk_fill(scratch.allocator());
    disk_fill.resize(disk_elem_sz, 0u);
    if (oh.has_fill_value && oh.fill_value.size() == disk_elem_sz) {
        mem_copy(disk_fill.data(), oh.fill_value.data(), disk_elem_sz);
    }

    if (oh.layout.layout_class == LayoutClass::Compact) {
        const auto ext_n = oh.dataspace.extent_numel();
        if (!ext_n.has_value()) return Error{ErrorCode::Overflow, 0};
        const usize tot_disk = as<usize>(*ext_n) * disk_elem_sz;
        if (oh.layout.compact_data.size() < tot_disk) {
            const usize old_sz = oh.layout.compact_data.size();
            oh.layout.compact_data.resize(tot_disk, 0u);
            for (usize p = old_sz; p + disk_elem_sz <= tot_disk; p += disk_elem_sz) {
                mem_copy(oh.layout.compact_data.data() + p, disk_fill.data(), disk_elem_sz);
            }
        }

        Array<u8> mem_tmp(scratch.allocator());
        u64 ord = 0u;
        for (usize r = 0u; r < file_runs.size(); ++r) {
            const usize cnt = as<usize>(file_runs[r].count);
            mem_tmp.resize(cnt * mem_elem_sz);
            gather_from_mem_runs(mem_runs.as_ref(), ord, file_runs[r].count, mem_elem_sz, in_buf, mem_tmp.as_mut_ref());
            const usize dst_off = as<usize>(file_runs[r].linear_index) * disk_elem_sz;
            KEEL_TRY(convert_mem_to_disk(mem_type, mem_tmp.as_ref(), oh.datatype, st.sb.sizeof_addr,
                                         MutByteRef(oh.layout.compact_data.data() + dst_off, cnt * disk_elem_sz), cnt));
            ord += file_runs[r].count;
        }

        KEEL_TRY_ASSIGN(Array<u8> new_lmsg,
                        encode_layout_message(oh.layout, st.sb, disk_elem_sz32, scratch.allocator()));
        const RawOhMessage msg(MsgType::kDataLayout, 0u, keel::move(new_lmsg));
        return modify_object_header(
            st, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataLayout; },
            ArrayRef<RawOhMessage>(&msg, 1u));
    }

    if (oh.layout.layout_class == LayoutClass::Contiguous) {
        const auto ext_n = oh.dataspace.extent_numel();
        if (!ext_n.has_value()) return Error{ErrorCode::Overflow, 0};
        u64 tot_disk64 = 0u;
        if (!mul_u64(*ext_n, as<u64>(disk_elem_sz), tot_disk64)) return Error{ErrorCode::Overflow, 0};

        if (oh.layout.data_addr == kUndefAddr) {
            KEEL_TRY_ASSIGN(oh.layout.data_addr, st.alloc_space(tot_disk64));
            oh.layout.data_size = tot_disk64;

            const bool full_overwrite =
                (file_runs.size() == 1u && file_runs[0].linear_index == 0u && file_runs[0].count == *ext_n);
            if (!full_overwrite && *ext_n > 0u) {
                KEEL_TRY_ASSIGN(const u64 base_foff, st.sb.to_file_offset(oh.layout.data_addr));
                bool fill_zero = !oh.has_fill_value;
                if (oh.has_fill_value) {
                    fill_zero = true;
                    for (usize b = 0u; b < disk_fill.size(); ++b) {
                        if (disk_fill[b] != 0u) {
                            fill_zero = false;
                            break;
                        }
                    }
                }
                if (fill_zero) {
                    KEEL_TRY(st.store->truncate(base_foff + tot_disk64));
                } else {
                    const usize target_batch = max(usize{1u}, usize{262144u} / max(disk_elem_sz, usize{1u}));
                    const usize batch_elems = min(as<usize>(*ext_n), target_batch);
                    Array<u8> fill_blk(scratch.allocator());
                    fill_blk.resize(batch_elems * disk_elem_sz);
                    for (usize i = 0u; i < batch_elems; ++i) {
                        mem_copy(fill_blk.data() + i * disk_elem_sz, disk_fill.data(), disk_elem_sz);
                    }
                    u64 rem_elems = *ext_n;
                    u64 cur_foff = base_foff;
                    while (rem_elems > 0u) {
                        const usize take = as<usize>(min(rem_elems, as<u64>(batch_elems)));
                        KEEL_TRY(st.store->write_at(cur_foff, ByteRef(fill_blk.data(), take * disk_elem_sz)));
                        cur_foff += as<u64>(take * disk_elem_sz);
                        rem_elems -= take;
                    }
                }
            }

            KEEL_TRY_ASSIGN(Array<u8> new_lmsg,
                            encode_layout_message(oh.layout, st.sb, disk_elem_sz32, scratch.allocator()));
            const RawOhMessage msg(MsgType::kDataLayout, 0u, keel::move(new_lmsg));
            KEEL_TRY(modify_object_header(
                st, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataLayout; },
                ArrayRef<RawOhMessage>(&msg, 1u)));
        }

        KEEL_TRY_ASSIGN(const u64 base_foff, st.sb.to_file_offset(oh.layout.data_addr));
        Array<u8> mem_tmp(scratch.allocator());
        Array<u8> disk_tmp(scratch.allocator());
        u64 ord = 0u;

        for (usize r = 0u; r < file_runs.size(); ++r) {
            const usize cnt = as<usize>(file_runs[r].count);
            const u64 dst_foff = base_foff + file_runs[r].linear_index * as<u64>(disk_elem_sz);

            if (mem_runs.size() == 1u && mem_type.equals(oh.datatype) && oh.datatype.kind != TypeClass::Reference) {
                const usize src_off = as<usize>(mem_runs[0].linear_index + ord) * mem_elem_sz;
                KEEL_TRY(st.store->write_at(dst_foff, ByteRef(in_buf.data() + src_off, cnt * disk_elem_sz)));
            } else {
                mem_tmp.resize(cnt * mem_elem_sz);
                disk_tmp.resize(cnt * disk_elem_sz);
                gather_from_mem_runs(mem_runs.as_ref(), ord, file_runs[r].count, mem_elem_sz, in_buf,
                                     mem_tmp.as_mut_ref());
                KEEL_TRY(convert_mem_to_disk(mem_type, mem_tmp.as_ref(), oh.datatype, st.sb.sizeof_addr,
                                             disk_tmp.as_mut_ref(), cnt));
                KEEL_TRY(st.store->write_at(dst_foff, disk_tmp.as_ref()));
            }
            ord += file_runs[r].count;
        }
        return Error::ok();
    }

    if (oh.layout.layout_class == LayoutClass::Chunked) {
        const usize rank = oh.dataspace.rank();
        if (rank == 0u || oh.layout.chunk_dims.size() != rank) return Error{ErrorCode::InvalidData, 0};

        const auto fdims = oh.dataspace.dims();
        const auto cdims = oh.layout.chunk_dims.as_ref();
        const SmallArray<u64, 4> file_strides = row_major_strides_w(fdims, scratch.allocator());
        const SmallArray<u64, 4> chunk_strides = row_major_strides_w(cdims, scratch.allocator());

        u64 chunk_numel = 1u;
        for (usize d = 0u; d < rank; ++d) {
            if (!mul_u64(chunk_numel, cdims[d], chunk_numel)) return Error{ErrorCode::Overflow, 0};
        }
        usize uncomp_chunk_bytes = 0u;
        if (!mul_usize(as<usize>(chunk_numel), disk_elem_sz, uncomp_chunk_bytes)) return Error{ErrorCode::Overflow, 0};

        const bool is_filt = oh.has_filters && !oh.filters.empty();
        FilterEncodeScratch filter_ws(scratch.allocator());
        filter_ws.preallocate_for_chunk(uncomp_chunk_bytes, oh.filters);

        const bool use_ea_incr =
            (oh.layout.version == 4u && oh.layout.chunk_index_type == ChunkIndexType::ExtensibleArray);

        // O(1) incremental path for Layout v4 ExtensibleArray (zero full-index scan, zero B-tree rebuild!)
        if (use_ea_incr) {
            const Addr prev_ea_addr = oh.layout.chunk_index_addr;
            ExtArrayIncrementalWriter ea_writer(scratch.allocator());
            KEEL_TRY(ea_writer.open_or_create(st, oh.layout, as<u64>(uncomp_chunk_bytes), is_filt));

            bool full_inner_chunks = true;
            SmallArray<u64, 4> inner_grid(scratch.allocator());
            inner_grid.resize(rank, 1u);
            for (usize d = 1u; d < rank; ++d) {
                if (cdims[d] != fdims[d]) full_inner_chunks = false;
                inner_grid[d] = (fdims[d] == 0u) ? 1u : ((fdims[d] - 1u) / cdims[d] + 1u);
            }

            // Whole-chunk contiguous axis-0 fast path (zero row splitting, zero extra copies!)
            if (full_inner_chunks && mem_runs.size() == 1u && file_runs.size() == 1u && chunk_numel > 0u &&
                (file_runs[0].linear_index % chunk_numel == 0u) && (file_runs[0].count % chunk_numel == 0u)) {
                const u64 start_c0 = file_runs[0].linear_index / chunk_numel;
                const u64 nchunks = file_runs[0].count / chunk_numel;
                const bool direct_mem = (mem_type.equals(oh.datatype) && oh.datatype.kind != TypeClass::Reference);

                Array<u8> conv_chunk(scratch.allocator());
                if (!direct_mem) conv_chunk.resize(uncomp_chunk_bytes);

                for (u64 k = 0u; k < nchunks; ++k) {
                    const u64 c_lin = start_c0 + k;
                    const usize src_elem_off = as<usize>(mem_runs[0].linear_index + k * chunk_numel);
                    ByteRef uncomp_ref{};
                    if (direct_mem) {
                        uncomp_ref = ByteRef(in_buf.data() + src_elem_off * disk_elem_sz, uncomp_chunk_bytes);
                    } else {
                        const ByteRef src_bytes(in_buf.data() + src_elem_off * mem_elem_sz,
                                                as<usize>(chunk_numel) * mem_elem_sz);
                        KEEL_TRY(convert_mem_to_disk(mem_type, src_bytes, oh.datatype, st.sb.sizeof_addr,
                                                     conv_chunk.as_mut_ref(), as<usize>(chunk_numel)));
                        uncomp_ref = conv_chunk.as_ref();
                    }

                    u32 fmask = 0u;
                    ByteRef enc_ref = uncomp_ref;
                    if (is_filt) {
                        KEEL_TRY_ASSIGN(enc_ref, apply_filters_encode_reusable(oh.filters, uncomp_ref, fmask, st.fapl,
                                                                               filter_ws));
                    }

                    Addr old_addr = kUndefAddr;
                    u64 old_nb = 0u;
                    u32 old_fm = 0u;
                    KEEL_TRY_ASSIGN(const bool existed, ea_writer.get_chunk(st, c_lin, old_addr, old_nb, old_fm));
                    if (existed && as<u64>(enc_ref.size()) <= old_nb) {
                        KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(old_addr));
                        KEEL_TRY(st.store->write_at(foff, enc_ref));
                        KEEL_TRY(ea_writer.set_chunk(st, c_lin, old_addr, as<u64>(enc_ref.size()), fmask));
                    } else {
                        KEEL_TRY_ASSIGN(const Addr new_addr, st.alloc_space(as<u64>(enc_ref.size())));
                        KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(new_addr));
                        KEEL_TRY(st.store->write_at(foff, enc_ref));
                        KEEL_TRY(ea_writer.set_chunk(st, c_lin, new_addr, as<u64>(enc_ref.size()), fmask));
                    }
                }

                KEEL_TRY(ea_writer.flush(st));
                if (prev_ea_addr != oh.layout.chunk_index_addr) {
                    KEEL_TRY_ASSIGN(Array<u8> new_lmsg,
                                    encode_layout_message(oh.layout, st.sb, disk_elem_sz32, scratch.allocator()));
                    const RawOhMessage msg(MsgType::kDataLayout, 0u, keel::move(new_lmsg));
                    return modify_object_header(
                        st, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataLayout; },
                        ArrayRef<RawOhMessage>(&msg, 1u));
                }
                return Error::ok();
            }

            // Arbitrary partial hyperslab/point selection on ExtensibleArray (still O(touched chunks)!)
            auto make_ea_key = [&](ArrayRef<u64> elem_off) -> String {
                String k(scratch.allocator());
                k.resize(rank * 8u);
                for (usize d = 0u; d < rank; ++d) {
                    write_le64(reinterpret_cast<u8*>(k.data()) + d * 8u, elem_off[d] / cdims[d]);
                }
                return k;
            };
            struct EaSpan {
                u64 in_chunk_linear = 0u;
                u64 mem_ord = 0u;
                usize count = 0u;
            };
            struct EaTouched {
                SmallArray<u64, 4> elem_offset;
                Array<EaSpan> spans;
                u64 total_written_elems = 0u;
                explicit EaTouched(Allocator* a) noexcept : elem_offset(a), spans(a) {}
            };
            Array<EaTouched> touched_ea(scratch.allocator());
            HashMap<String, usize> touched_ea_map(scratch.allocator());
            SmallArray<u64, 4> tc_coords(scratch.allocator());
            SmallArray<u64, 4> tc_off(scratch.allocator());
            tc_coords.resize(rank);
            tc_off.resize(rank);

            u64 ord_cur = 0u;
            for (usize r = 0u; r < file_runs.size(); ++r) {
                u64 rem = file_runs[r].count;
                u64 cur_lin = file_runs[r].linear_index;
                while (rem > 0u) {
                    u64 t = cur_lin;
                    for (usize d = 0u; d < rank; ++d) {
                        tc_coords[d] = t / file_strides[d];
                        t %= file_strides[d];
                        tc_off[d] = (tc_coords[d] / cdims[d]) * cdims[d];
                    }
                    const u64 in_last = tc_coords[rank - 1u] - tc_off[rank - 1u];
                    const u64 avail_c = cdims[rank - 1u] - in_last;
                    const u64 avail_f = fdims[rank - 1u] - tc_coords[rank - 1u];
                    const u64 step = min(rem, min(avail_c, avail_f));

                    u64 in_chunk_lin = 0u;
                    for (usize d = 0u; d < rank; ++d) {
                        in_chunk_lin += (tc_coords[d] - tc_off[d]) * chunk_strides[d];
                    }
                    String ckey = make_ea_key(tc_off.as_ref());
                    usize idx = 0u;
                    if (const usize* found = touched_ea_map.get(ckey)) {
                        idx = *found;
                    } else {
                        idx = touched_ea.size();
                        EaTouched tc(scratch.allocator());
                        tc.elem_offset = tc_off.clone(scratch.allocator());
                        touched_ea.push_back(keel::move(tc));
                        touched_ea_map.put(keel::move(ckey), idx);
                    }
                    touched_ea[idx].spans.push_back(EaSpan{in_chunk_lin, ord_cur, as<usize>(step)});
                    touched_ea[idx].total_written_elems += step;
                    cur_lin += step;
                    ord_cur += step;
                    rem -= step;
                }
            }

            Array<u8> cbuf(scratch.allocator());
            Array<u8> mspan(scratch.allocator());
            for (usize ti = 0u; ti < touched_ea.size(); ++ti) {
                const EaTouched& tc = touched_ea[ti];
                u64 c_lin = tc.elem_offset[0] / cdims[0];
                for (usize d = 1u; d < rank; ++d) {
                    c_lin = c_lin * inner_grid[d] + (tc.elem_offset[d] / cdims[d]);
                }

                Addr old_addr = kUndefAddr;
                u64 old_nb = 0u;
                u32 old_fm = 0u;
                KEEL_TRY_ASSIGN(const bool existed, ea_writer.get_chunk(st, c_lin, old_addr, old_nb, old_fm));

                const bool covers_all = (tc.total_written_elems == chunk_numel);
                cbuf.resize(uncomp_chunk_bytes);
                if (!covers_all) {
                    if (existed && old_nb > 0u) {
                        KEEL_TRY_ASSIGN(const u64 old_foff, st.sb.to_file_offset(old_addr));
                        Array<u8> old_raw(scratch.allocator());
                        old_raw.resize(as<usize>(old_nb));
                        KEEL_TRY(st.reader().read_exact(old_foff, old_raw.as_mut_ref()));
                        KEEL_TRY_ASSIGN(cbuf, apply_filters_decode(oh.filters, old_fm, old_raw.as_ref(),
                                                                   uncomp_chunk_bytes, st.fapl, scratch.allocator()));
                    } else {
                        for (usize e = 0u; e < as<usize>(chunk_numel); ++e) {
                            mem_copy(cbuf.data() + e * disk_elem_sz, disk_fill.data(), disk_elem_sz);
                        }
                    }
                }
                for (usize s = 0u; s < tc.spans.size(); ++s) {
                    const EaSpan& sp = tc.spans[s];
                    mspan.resize(sp.count * mem_elem_sz);
                    gather_from_mem_runs(mem_runs.as_ref(), sp.mem_ord, as<u64>(sp.count), mem_elem_sz, in_buf,
                                         mspan.as_mut_ref());
                    const usize dst_off = as<usize>(sp.in_chunk_linear) * disk_elem_sz;
                    KEEL_TRY(convert_mem_to_disk(mem_type, mspan.as_ref(), oh.datatype, st.sb.sizeof_addr,
                                                 MutByteRef(cbuf.data() + dst_off, sp.count * disk_elem_sz), sp.count));
                }

                u32 fmask = 0u;
                ByteRef enc_ref = cbuf.as_ref();
                if (is_filt) {
                    KEEL_TRY_ASSIGN(enc_ref,
                                    apply_filters_encode_reusable(oh.filters, cbuf.as_ref(), fmask, st.fapl, filter_ws));
                }
                if (existed && as<u64>(enc_ref.size()) <= old_nb) {
                    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(old_addr));
                    KEEL_TRY(st.store->write_at(foff, enc_ref));
                    KEEL_TRY(ea_writer.set_chunk(st, c_lin, old_addr, as<u64>(enc_ref.size()), fmask));
                } else {
                    KEEL_TRY_ASSIGN(const Addr new_addr, st.alloc_space(as<u64>(enc_ref.size())));
                    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(new_addr));
                    KEEL_TRY(st.store->write_at(foff, enc_ref));
                    KEEL_TRY(ea_writer.set_chunk(st, c_lin, new_addr, as<u64>(enc_ref.size()), fmask));
                }
            }

            KEEL_TRY(ea_writer.flush(st));
            if (prev_ea_addr != oh.layout.chunk_index_addr) {
                KEEL_TRY_ASSIGN(Array<u8> new_lmsg,
                                encode_layout_message(oh.layout, st.sb, disk_elem_sz32, scratch.allocator()));
                const RawOhMessage msg(MsgType::kDataLayout, 0u, keel::move(new_lmsg));
                return modify_object_header(
                    st, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataLayout; },
                    ArrayRef<RawOhMessage>(&msg, 1u));
            }
            return Error::ok();
        }

        const SmallArray<u64, 4> empty_box;
        KEEL_TRY_ASSIGN(Array<ChunkRecord> all_chunks,
                        query_chunk_index(st.reader(), st.sb, oh.layout, fdims, disk_elem_sz32, oh.has_filters,
                                          empty_box.as_ref(), empty_box.as_ref(), st.fapl, scratch.allocator()));

        auto make_chunk_key = [&](ArrayRef<u64> elem_off) -> String {
            String k(scratch.allocator());
            k.resize(rank * 8u);
            for (usize d = 0u; d < rank; ++d) {
                write_le64(reinterpret_cast<u8*>(k.data()) + d * 8u, elem_off[d] / cdims[d]);
            }
            return k;
        };

        HashMap<String, usize> existing_map(scratch.allocator());
        for (usize i = 0u; i < all_chunks.size(); ++i) {
            existing_map.put(make_chunk_key(all_chunks[i].elem_offset.as_ref()), i);
        }

        struct PendingWriteSpan {
            u64 in_chunk_linear = 0u;
            u64 mem_ord = 0u;
            usize count = 0u;
        };
        struct TouchedChunk {
            SmallArray<u64, 4> elem_offset;
            Array<PendingWriteSpan> spans;
            u64 total_written_elems = 0u;
            explicit TouchedChunk(Allocator* a) noexcept : elem_offset(a), spans(a) {}
        };

        Array<TouchedChunk> touched(scratch.allocator());
        HashMap<String, usize> touched_map(scratch.allocator());

        SmallArray<u64, 4> tmp_coords(scratch.allocator());
        SmallArray<u64, 4> tmp_coff(scratch.allocator());
        tmp_coords.resize(rank);
        tmp_coff.resize(rank);

        u64 ord_cursor = 0u;
        for (usize r = 0u; r < file_runs.size(); ++r) {
            u64 rem = file_runs[r].count;
            u64 cur_lin = file_runs[r].linear_index;
            while (rem > 0u) {
                u64 t = cur_lin;
                for (usize d = 0u; d < rank; ++d) {
                    tmp_coords[d] = t / file_strides[d];
                    t %= file_strides[d];
                    tmp_coff[d] = (tmp_coords[d] / cdims[d]) * cdims[d];
                }
                const u64 in_last = tmp_coords[rank - 1u] - tmp_coff[rank - 1u];
                const u64 avail_in_chunk_row = cdims[rank - 1u] - in_last;
                const u64 avail_in_file_row = fdims[rank - 1u] - tmp_coords[rank - 1u];
                const u64 step = min(rem, min(avail_in_chunk_row, avail_in_file_row));

                u64 in_chunk_lin = 0u;
                for (usize d = 0u; d < rank; ++d) {
                    in_chunk_lin += (tmp_coords[d] - tmp_coff[d]) * chunk_strides[d];
                }

                String ckey = make_chunk_key(tmp_coff.as_ref());
                usize tc_idx = 0u;
                if (const usize* found = touched_map.get(ckey)) {
                    tc_idx = *found;
                } else {
                    tc_idx = touched.size();
                    TouchedChunk tc(scratch.allocator());
                    tc.elem_offset = tmp_coff.clone(scratch.allocator());
                    touched.push_back(keel::move(tc));
                    touched_map.put(keel::move(ckey), tc_idx);
                }

                touched[tc_idx].spans.push_back(PendingWriteSpan{in_chunk_lin, ord_cursor, as<usize>(step)});
                touched[tc_idx].total_written_elems += step;

                cur_lin += step;
                ord_cursor += step;
                rem -= step;
            }
        }

        Array<u8> chunk_buf(scratch.allocator());
        Array<u8> mem_span(scratch.allocator());

        for (usize ti = 0u; ti < touched.size(); ++ti) {
            const TouchedChunk& tc = touched[ti];
            const String ckey = make_chunk_key(tc.elem_offset.as_ref());
            const usize* ex_ptr = existing_map.get(ckey);
            const bool covers_entire_chunk = (tc.total_written_elems == chunk_numel);

            chunk_buf.resize(uncomp_chunk_bytes);
            if (!covers_entire_chunk) {
                if (ex_ptr) {
                    const ChunkRecord& old_cr = all_chunks[*ex_ptr];
                    KEEL_TRY_ASSIGN(const u64 old_foff, st.sb.to_file_offset(old_cr.chunk_addr));
                    Array<u8> old_raw(scratch.allocator());
                    old_raw.resize(as<usize>(old_cr.nbytes));
                    KEEL_TRY(st.reader().read_exact(old_foff, old_raw.as_mut_ref()));
                    KEEL_TRY_ASSIGN(chunk_buf,
                                    apply_filters_decode(oh.filters, old_cr.filter_mask, old_raw.as_ref(),
                                                         uncomp_chunk_bytes, st.fapl, scratch.allocator()));
                } else {
                    for (usize e = 0u; e < as<usize>(chunk_numel); ++e) {
                        mem_copy(chunk_buf.data() + e * disk_elem_sz, disk_fill.data(), disk_elem_sz);
                    }
                }
            }

            for (usize s = 0u; s < tc.spans.size(); ++s) {
                const PendingWriteSpan& sp = tc.spans[s];
                mem_span.resize(sp.count * mem_elem_sz);
                gather_from_mem_runs(mem_runs.as_ref(), sp.mem_ord, as<u64>(sp.count), mem_elem_sz, in_buf,
                                     mem_span.as_mut_ref());
                const usize dst_off = as<usize>(sp.in_chunk_linear) * disk_elem_sz;
                KEEL_TRY(convert_mem_to_disk(mem_type, mem_span.as_ref(), oh.datatype, st.sb.sizeof_addr,
                                             MutByteRef(chunk_buf.data() + dst_off, sp.count * disk_elem_sz),
                                             sp.count));
            }

            u32 fmask = 0u;
            ByteRef encoded_chunk = chunk_buf.as_ref();
            if (is_filt) {
                KEEL_TRY_ASSIGN(encoded_chunk, apply_filters_encode_reusable(oh.filters, chunk_buf.as_ref(), fmask,
                                                                             st.fapl, filter_ws));
            }

            if (ex_ptr) {
                ChunkRecord& cr = all_chunks[*ex_ptr];
                if (as<u64>(encoded_chunk.size()) <= cr.nbytes) {
                    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(cr.chunk_addr));
                    KEEL_TRY(st.store->write_at(foff, encoded_chunk));
                    cr.nbytes = as<u64>(encoded_chunk.size());
                    cr.filter_mask = fmask;
                } else {
                    KEEL_TRY_ASSIGN(const Addr new_caddr, st.alloc_space(as<u64>(encoded_chunk.size())));
                    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(new_caddr));
                    KEEL_TRY(st.store->write_at(foff, encoded_chunk));
                    cr.chunk_addr = new_caddr;
                    cr.nbytes = as<u64>(encoded_chunk.size());
                    cr.filter_mask = fmask;
                }
            } else {
                KEEL_TRY_ASSIGN(const Addr new_caddr, st.alloc_space(as<u64>(encoded_chunk.size())));
                KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(new_caddr));
                KEEL_TRY(st.store->write_at(foff, encoded_chunk));

                ChunkRecord cr(scratch.allocator());
                cr.elem_offset = tc.elem_offset.clone(scratch.allocator());
                cr.chunk_addr = new_caddr;
                cr.nbytes = as<u64>(encoded_chunk.size());
                cr.filter_mask = fmask;
                const usize new_idx = all_chunks.size();
                all_chunks.push_back(keel::move(cr));
                existing_map.put(make_chunk_key(tc.elem_offset.as_ref()), new_idx);
            }
        }

        if (oh.layout.version == 4u) {
            if (oh.layout.chunk_index_type == ChunkIndexType::SingleChunk && all_chunks.size() == 1u) {
                oh.layout.chunk_index_addr = all_chunks[0].chunk_addr;
                if (is_filt) {
                    oh.layout.chunk_flags |= 0x02u;
                    oh.layout.single_chunk_filtered_size = all_chunks[0].nbytes;
                    oh.layout.single_chunk_filter_mask = all_chunks[0].filter_mask;
                }
            } else if (oh.layout.chunk_index_type == ChunkIndexType::FixedArray) {
                KEEL_TRY_ASSIGN(oh.layout.chunk_index_addr,
                                write_fixed_array_chunk_index(st, fdims, cdims, as<u64>(uncomp_chunk_bytes), is_filt,
                                                              all_chunks.as_ref()));
            } else {
                oh.layout.chunk_index_type = ChunkIndexType::BTreeV2;
                KEEL_TRY_ASSIGN(oh.layout.chunk_index_addr,
                                write_btree_v2_chunk_index(st, cdims, as<u64>(uncomp_chunk_bytes), is_filt,
                                                           all_chunks.as_ref()));
            }
        } else {
            oh.layout.version = 3u;
            oh.layout.chunk_index_type = ChunkIndexType::BTreeV1;
            KEEL_TRY_ASSIGN(oh.layout.chunk_index_addr,
                            write_btree_v1_chunk_index(st, rank, disk_elem_sz32, cdims, all_chunks.as_ref()));
        }

        KEEL_TRY_ASSIGN(Array<u8> new_lmsg,
                        encode_layout_message(oh.layout, st.sb, disk_elem_sz32, scratch.allocator()));
        const RawOhMessage msg(MsgType::kDataLayout, 0u, keel::move(new_lmsg));
        return modify_object_header(
            st, dset_addr, [](u16 mt, ByteRef) noexcept { return mt == MsgType::kDataLayout; },
            ArrayRef<RawOhMessage>(&msg, 1u));
    }

    return Error{ErrorCode::NotSupported, 0};
}

} // namespace keel::hdf5::detail
