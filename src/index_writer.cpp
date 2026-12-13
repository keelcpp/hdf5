#include "internal/writer_core.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "keel/algo.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

// ============================================================================
// Group Symbol Table (`LocalHeap` + `SNOD` + `TREE` type 0) Writer
// ============================================================================

Result<Pair<Addr, Addr>> write_symbol_table_structures(FileState& st, ArrayRef<LinkInfo> links) {
    ArenaTemp scratch = get_scratch(st.alloc);
    Array<LinkInfo> sorted(scratch.allocator());
    sorted.reserve(links.size());
    for (usize i = 0u; i < links.size(); ++i) sorted.push_back(links[i].clone(scratch.allocator()));
    sort(sorted.as_mut_ref(), [](const LinkInfo& a, const LinkInfo& b) noexcept {
        return a.name.as_ref() < b.name.as_ref();
    });

    // 1. Build Local Heap data segment: offset 0 is ALWAYS an empty string `""` (8 bytes zeroed)
    BinaryBuilder heap_seg(scratch.allocator());
    heap_seg.write_zeros(8u);

    SmallArray<u64, 32> name_offsets(scratch.allocator());
    SmallArray<u32, 32> soft_offsets(scratch.allocator());
    name_offsets.resize(sorted.size(), 0u);
    soft_offsets.resize(sorted.size(), 0u);

    for (usize i = 0u; i < sorted.size(); ++i) {
        name_offsets[i] = as<u64>(heap_seg.size());
        heap_seg.write_str(sorted[i].name.as_ref());
        heap_seg.write_u8(0u);
        heap_seg.pad_to_multiple(8u);
        if (sorted[i].type == LinkType::Soft) {
            soft_offsets[i] = as<u32>(heap_seg.size());
            heap_seg.write_str(sorted[i].soft_target.as_ref());
            heap_seg.write_u8(0u);
            heap_seg.pad_to_multiple(8u);
        }
    }

    const usize free_off = heap_seg.size();
    const usize free_blk_sz = max(usize{64u}, as<usize>(st.sb.sizeof_size) * 2u);
    heap_seg.write_len(1u, st.sb.sizeof_size);
    heap_seg.write_len(as<u64>(free_blk_sz), st.sb.sizeof_size);
    heap_seg.write_zeros(free_blk_sz - as<usize>(st.sb.sizeof_size) * 2u);

    KEEL_TRY_ASSIGN(const Addr seg_addr, st.alloc_space(as<u64>(heap_seg.size())));
    KEEL_TRY_ASSIGN(const u64 seg_foff, st.sb.to_file_offset(seg_addr));
    KEEL_TRY(st.store->write_at(seg_foff, heap_seg.bytes()));

    BinaryBuilder lheap_hdr(scratch.allocator());
    lheap_hdr.write_str("HEAP");
    lheap_hdr.write_u8(0u);
    lheap_hdr.write_zeros(3u);
    lheap_hdr.write_len(as<u64>(heap_seg.size()), st.sb.sizeof_size);
    lheap_hdr.write_len(as<u64>(free_off), st.sb.sizeof_size);
    lheap_hdr.write_addr(seg_addr, st.sb.sizeof_addr);

    KEEL_TRY_ASSIGN(const Addr lheap_addr, st.alloc_space(as<u64>(lheap_hdr.size())));
    KEEL_TRY_ASSIGN(const u64 lh_foff, st.sb.to_file_offset(lheap_addr));
    KEEL_TRY(st.store->write_at(lh_foff, lheap_hdr.bytes()));

    // 2. Pack sorted entries into `SNOD` leaf nodes (`max_syms = 2 * group_leaf_k`)
    const usize max_syms = max(usize{2u}, as<usize>(st.sb.group_leaf_k) * 2u);
    const usize sym_entry_sz = as<usize>(st.sb.sizeof_size) + as<usize>(st.sb.sizeof_addr) + 24u;
    const usize snod_disk_sz = 8u + max_syms * sym_entry_sz;

    struct SymChild {
        u64 lo_key = 0u;
        u64 hi_key = 0u;
        Addr addr = kUndefAddr;
    };
    Array<SymChild> cur_level(scratch.allocator());

    for (usize base = 0u; base < sorted.size(); base += max_syms) {
        const usize cnt = min(max_syms, sorted.size() - base);
        BinaryBuilder snod(scratch.allocator());
        snod.reserve(snod_disk_sz);
        snod.write_str("SNOD");
        snod.write_u8(1u);
        snod.write_u8(0u);
        snod.write_le16(as<u16>(cnt));
        for (usize i = 0u; i < cnt; ++i) {
            const LinkInfo& li = sorted[base + i];
            snod.write_len(name_offsets[base + i], st.sb.sizeof_size);
            if (li.type == LinkType::Soft) {
                snod.write_addr(kUndefAddr, st.sb.sizeof_addr);
                snod.write_le32(2u);
                snod.write_le32(0u);
                snod.write_le32(soft_offsets[base + i]);
                snod.write_zeros(12u);
            } else {
                snod.write_addr(li.target_addr, st.sb.sizeof_addr);
                snod.write_le32(0u);
                snod.write_le32(0u);
                snod.write_zeros(16u);
            }
        }
        if (snod.size() < snod_disk_sz) snod.write_zeros(snod_disk_sz - snod.size());
        KEEL_TRY_ASSIGN(const Addr s_addr, st.alloc_space(as<u64>(snod.size())));
        KEEL_TRY_ASSIGN(const u64 s_foff, st.sb.to_file_offset(s_addr));
        KEEL_TRY(st.store->write_at(s_foff, snod.bytes()));
        cur_level.push_back(SymChild{
            (base == 0u) ? 0u : name_offsets[base - 1u],
            name_offsets[base + cnt - 1u],
            s_addr,
        });
    }

    // 3. Build `TREE` type 0 levels bottom-up
    const usize max_children = max(usize{2u}, as<usize>(st.sb.group_internal_k) * 2u);
    const usize tree_hdr_sz = 8u + as<usize>(st.sb.sizeof_addr) * 2u;
    const usize tree_disk_sz =
        tree_hdr_sz + max_children * as<usize>(st.sb.sizeof_addr) + (max_children + 1u) * as<usize>(st.sb.sizeof_size);

    if (cur_level.empty()) {
        BinaryBuilder empty_tree(scratch.allocator());
        empty_tree.reserve(tree_disk_sz);
        empty_tree.write_str("TREE");
        empty_tree.write_u8(0u);
        empty_tree.write_u8(0u);
        empty_tree.write_le16(0u);
        empty_tree.write_addr(kUndefAddr, st.sb.sizeof_addr);
        empty_tree.write_addr(kUndefAddr, st.sb.sizeof_addr);
        empty_tree.write_zeros(tree_disk_sz - empty_tree.size());
        KEEL_TRY_ASSIGN(const Addr t_addr, st.alloc_space(as<u64>(empty_tree.size())));
        KEEL_TRY_ASSIGN(const u64 t_foff, st.sb.to_file_offset(t_addr));
        KEEL_TRY(st.store->write_at(t_foff, empty_tree.bytes()));
        return make_pair(t_addr, lheap_addr);
    }

    u8 level = 0u;
    while (true) {
        const usize num_nodes = (cur_level.size() + max_children - 1u) / max_children;
        SmallArray<Addr, 16> node_addrs(scratch.allocator());
        node_addrs.resize(num_nodes);
        for (usize n = 0u; n < num_nodes; ++n) {
            KEEL_TRY_ASSIGN(node_addrs[n], st.alloc_space(as<u64>(tree_disk_sz)));
        }

        Array<SymChild> next_level(scratch.allocator());
        for (usize n = 0u; n < num_nodes; ++n) {
            const usize base = n * max_children;
            const usize cnt = min(max_children, cur_level.size() - base);
            const Addr left_sib = (n > 0u) ? node_addrs[n - 1u] : kUndefAddr;
            const Addr right_sib = (n + 1u < num_nodes) ? node_addrs[n + 1u] : kUndefAddr;

            BinaryBuilder tb(scratch.allocator());
            tb.reserve(tree_disk_sz);
            tb.write_str("TREE");
            tb.write_u8(0u);
            tb.write_u8(level);
            tb.write_le16(as<u16>(cnt));
            tb.write_addr(left_sib, st.sb.sizeof_addr);
            tb.write_addr(right_sib, st.sb.sizeof_addr);
            for (usize i = 0u; i < cnt; ++i) {
                tb.write_len((i == 0u) ? cur_level[base].lo_key : cur_level[base + i - 1u].hi_key, st.sb.sizeof_size);
                tb.write_addr(cur_level[base + i].addr, st.sb.sizeof_addr);
            }
            tb.write_len(cur_level[base + cnt - 1u].hi_key, st.sb.sizeof_size);
            if (tb.size() < tree_disk_sz) tb.write_zeros(tree_disk_sz - tb.size());

            KEEL_TRY_ASSIGN(const u64 t_foff, st.sb.to_file_offset(node_addrs[n]));
            KEEL_TRY(st.store->write_at(t_foff, tb.bytes()));
            next_level.push_back(SymChild{cur_level[base].lo_key, cur_level[base + cnt - 1u].hi_key, node_addrs[n]});
        }

        if (next_level.size() == 1u) {
            return make_pair(next_level[0].addr, lheap_addr);
        }
        cur_level = keel::move(next_level);
        ++level;
    }
}

// ============================================================================
// Chunk Index Writers (`BTreeV1`, `FixedArray`, `BTreeV2`)
// ============================================================================

namespace {

[[nodiscard]] bool chunk_coords_less_idx(ArrayRef<u64> a, ArrayRef<u64> b) noexcept {
    const usize r = min(a.size(), b.size());
    for (usize d = 0u; d < r; ++d) {
        if (a[d] < b[d]) return true;
        if (a[d] > b[d]) return false;
    }
    return a.size() < b.size();
}

} // namespace

Result<Addr> write_btree_v1_chunk_index(FileState& st, usize rank, u32 disk_elem_bytes, ArrayRef<u64> chunk_dims,
                                        ArrayRef<ChunkRecord> chunks) {
    if (chunks.empty()) return kUndefAddr;
    ArenaTemp scratch = get_scratch(st.alloc);

    Array<usize> order(scratch.allocator());
    order.resize(chunks.size());
    for (usize i = 0u; i < chunks.size(); ++i) order[i] = i;
    sort(order.as_mut_ref(), [&](usize ia, usize ib) noexcept {
        return chunk_coords_less_idx(chunks[ia].elem_offset.as_ref(), chunks[ib].elem_offset.as_ref());
    });

    const usize max_children = max(usize{2u}, as<usize>(st.sb.indexed_storage_k) * 2u);
    const usize key_len = 8u + (rank + 1u) * 8u;
    const usize hdr_len = 8u + as<usize>(st.sb.sizeof_addr) * 2u;
    const usize node_disk_sz = hdr_len + max_children * as<usize>(st.sb.sizeof_addr) + (max_children + 1u) * key_len;

    struct B1NodeItem {
        SmallArray<u64, 4> lo_coords;
        SmallArray<u64, 4> hi_sentinel;
        u32 nbytes = 0u;
        u32 filter_mask = 0u;
        Addr addr = kUndefAddr;
        explicit B1NodeItem(Allocator* a) noexcept : lo_coords(a), hi_sentinel(a) {}
    };

    Array<B1NodeItem> cur_items(scratch.allocator());
    cur_items.reserve(order.size());
    for (usize i = 0u; i < order.size(); ++i) {
        const ChunkRecord& cr = chunks[order[i]];
        B1NodeItem item(scratch.allocator());
        item.lo_coords = cr.elem_offset.clone(scratch.allocator());
        item.hi_sentinel.resize(rank);
        for (usize d = 0u; d < rank; ++d) item.hi_sentinel[d] = cr.elem_offset[d] + chunk_dims[d];
        item.nbytes = saturate<u32>(cr.nbytes);
        item.filter_mask = cr.filter_mask;
        item.addr = cr.chunk_addr;
        cur_items.push_back(keel::move(item));
    }

    u8 level = 0u;
    while (true) {
        const usize num_nodes = (cur_items.size() + max_children - 1u) / max_children;
        SmallArray<Addr, 16> node_addrs(scratch.allocator());
        node_addrs.resize(num_nodes);
        for (usize n = 0u; n < num_nodes; ++n) {
            KEEL_TRY_ASSIGN(node_addrs[n], st.alloc_space(as<u64>(node_disk_sz)));
        }

        Array<B1NodeItem> next_items(scratch.allocator());
        for (usize n = 0u; n < num_nodes; ++n) {
            const usize base = n * max_children;
            const usize cnt = min(max_children, cur_items.size() - base);
            const Addr left_sib = (n > 0u) ? node_addrs[n - 1u] : kUndefAddr;
            const Addr right_sib = (n + 1u < num_nodes) ? node_addrs[n + 1u] : kUndefAddr;

            BinaryBuilder tb(scratch.allocator());
            tb.reserve(node_disk_sz);
            tb.write_str("TREE");
            tb.write_u8(1u);
            tb.write_u8(level);
            tb.write_le16(as<u16>(cnt));
            tb.write_addr(left_sib, st.sb.sizeof_addr);
            tb.write_addr(right_sib, st.sb.sizeof_addr);

            for (usize i = 0u; i < cnt; ++i) {
                const B1NodeItem& it = cur_items[base + i];
                tb.write_le32((level == 0u) ? it.nbytes : 0u);
                tb.write_le32((level == 0u) ? it.filter_mask : 0u);
                for (usize d = 0u; d < rank; ++d) tb.write_le64(it.lo_coords[d]);
                tb.write_le64(0u);
                tb.write_addr(it.addr, st.sb.sizeof_addr);
            }
            const B1NodeItem& last = cur_items[base + cnt - 1u];
            tb.write_le32(0u);
            tb.write_le32(0u);
            for (usize d = 0u; d < rank; ++d) tb.write_le64(last.hi_sentinel[d]);
            tb.write_le64(disk_elem_bytes);
            if (tb.size() < node_disk_sz) tb.write_zeros(node_disk_sz - tb.size());

            KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(node_addrs[n]));
            KEEL_TRY(st.store->write_at(foff, tb.bytes()));

            B1NodeItem parent(scratch.allocator());
            parent.lo_coords = cur_items[base].lo_coords.clone(scratch.allocator());
            parent.hi_sentinel = last.hi_sentinel.clone(scratch.allocator());
            parent.addr = node_addrs[n];
            next_items.push_back(keel::move(parent));
        }

        if (next_items.size() == 1u) {
            return next_items[0].addr;
        }
        cur_items = keel::move(next_items);
        ++level;
    }
}

Result<Addr> write_fixed_array_chunk_index(FileState& st, ArrayRef<u64> dset_dims, ArrayRef<u64> chunk_dims,
                                           u64 uncomp_chunk_bytes, bool is_filtered, ArrayRef<ChunkRecord> chunks) {
    ArenaTemp scratch = get_scratch(st.alloc);
    const usize rank = chunk_dims.size();
    SmallArray<u64, 4> grid(scratch.allocator());
    grid.resize(rank);
    u64 max_nelmts = 1u;
    for (usize d = 0u; d < rank; ++d) {
        grid[d] = (dset_dims[d] == 0u) ? 0u : ((dset_dims[d] - 1u) / chunk_dims[d] + 1u);
        if (!mul_u64(max_nelmts, grid[d], max_nelmts)) return Error{ErrorCode::Overflow, 0};
    }

    const u8 client_id = is_filtered ? 1u : 0u;
    const u8 nb_w = is_filtered ? min(u8{8u}, as<u8>(1u + min_uint_bytes_exact(uncomp_chunk_bytes))) : 0u;
    const u8 entry_sz = as<u8>(st.sb.sizeof_addr + (is_filtered ? (nb_w + 4u) : 0u));
    const u8 page_bits = 10u;
    const u64 page_nelmts = u64{1u} << page_bits;

    const usize fahd_len = 8u + as<usize>(st.sb.sizeof_size) + as<usize>(st.sb.sizeof_addr) + 4u;
    KEEL_TRY_ASSIGN(const Addr fahd_addr, st.alloc_space(as<u64>(fahd_len)));

    Addr fadb_addr = kUndefAddr;
    if (max_nelmts > 0u && !chunks.empty()) {
        HashMap<u64, usize> cmap(scratch.allocator());
        for (usize i = 0u; i < chunks.size(); ++i) {
            u64 lin = 0u;
            for (usize d = 0u; d < rank; ++d) {
                lin = lin * grid[d] + (chunks[i].elem_offset[d] / chunk_dims[d]);
            }
            cmap.put(lin, i);
        }

        auto write_entry = [&](BinaryBuilder& b, u64 lin_idx) {
            if (const usize* ci = cmap.get(lin_idx)) {
                b.write_addr(chunks[*ci].chunk_addr, st.sb.sizeof_addr);
                if (is_filtered) {
                    b.write_uint_le(chunks[*ci].nbytes, nb_w);
                    b.write_le32(chunks[*ci].filter_mask);
                }
            } else {
                b.write_addr(kUndefAddr, st.sb.sizeof_addr);
                if (is_filtered) {
                    b.write_zeros(as<usize>(nb_w) + 4u);
                }
            }
        };

        if (max_nelmts <= page_nelmts) {
            BinaryBuilder fadb(scratch.allocator());
            fadb.write_str("FADB");
            fadb.write_u8(0u);
            fadb.write_u8(client_id);
            fadb.write_addr(fahd_addr, st.sb.sizeof_addr);
            for (u64 idx = 0u; idx < max_nelmts; ++idx) write_entry(fadb, idx);
            fadb.write_le32(lookup3_checksum(fadb.bytes()));

            KEEL_TRY_ASSIGN(fadb_addr, st.alloc_space(as<u64>(fadb.size())));
            KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(fadb_addr));
            KEEL_TRY(st.store->write_at(foff, fadb.bytes()));
        } else {
            const usize num_pages = as<usize>((max_nelmts + page_nelmts - 1u) / page_nelmts);
            const usize bitmap_bytes = (num_pages + 7u) / 8u;
            Array<u8> bitmap(scratch.allocator());
            bitmap.resize(bitmap_bytes, 0xFFu);
            const usize tail_bits = num_pages & 7u;
            if (tail_bits != 0u) {
                bitmap[bitmap_bytes - 1u] = as<u8>(0xFFu << (8u - tail_bits));
            }

            BinaryBuilder fadb_all(scratch.allocator());
            fadb_all.write_str("FADB");
            fadb_all.write_u8(0u);
            fadb_all.write_u8(client_id);
            fadb_all.write_addr(fahd_addr, st.sb.sizeof_addr);
            fadb_all.write_bytes(bitmap.as_ref());
            fadb_all.write_le32(lookup3_checksum(fadb_all.bytes()));

            for (usize p = 0u; p < num_pages; ++p) {
                const u64 p_start = as<u64>(p) * page_nelmts;
                const u64 p_cnt = min(page_nelmts, max_nelmts - p_start);
                BinaryBuilder page_bb(scratch.allocator());
                for (u64 k = 0u; k < p_cnt; ++k) write_entry(page_bb, p_start + k);
                page_bb.write_le32(lookup3_checksum(page_bb.bytes()));
                fadb_all.write_bytes(page_bb.bytes());
            }

            KEEL_TRY_ASSIGN(fadb_addr, st.alloc_space(as<u64>(fadb_all.size())));
            KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(fadb_addr));
            KEEL_TRY(st.store->write_at(foff, fadb_all.bytes()));
        }
    }

    BinaryBuilder fahd(scratch.allocator());
    fahd.write_str("FAHD");
    fahd.write_u8(0u);
    fahd.write_u8(client_id);
    fahd.write_u8(entry_sz);
    fahd.write_u8(page_bits);
    fahd.write_len(max_nelmts, st.sb.sizeof_size);
    fahd.write_addr(fadb_addr, st.sb.sizeof_addr);
    fahd.write_le32(lookup3_checksum(fahd.bytes()));

    KEEL_TRY_ASSIGN(const u64 h_foff, st.sb.to_file_offset(fahd_addr));
    KEEL_TRY(st.store->write_at(h_foff, fahd.bytes()));
    return fahd_addr;
}

Result<Addr> write_btree_v2_chunk_index(FileState& st, ArrayRef<u64> chunk_dims, u64 uncomp_chunk_bytes,
                                        bool is_filtered, ArrayRef<ChunkRecord> chunks) {
    ArenaTemp scratch = get_scratch(st.alloc);
    const usize rank = chunk_dims.size();
    const u8 bt_type = is_filtered ? 11u : 10u;

    const u8 nb_w = is_filtered ? min(u8{8u}, as<u8>(1u + min_uint_bytes_exact(uncomp_chunk_bytes))) : 0u;
    const u16 rec_sz = as<u16>(st.sb.sizeof_addr + (is_filtered ? (nb_w + 4u) : 0u) + rank * 8u);
    const u32 node_sz = 2048u;

    Array<usize> order(scratch.allocator());
    order.resize(chunks.size());
    for (usize i = 0u; i < chunks.size(); ++i) order[i] = i;
    sort(order.as_mut_ref(), [&](usize ia, usize ib) noexcept {
        return chunk_coords_less_idx(chunks[ia].elem_offset.as_ref(), chunks[ib].elem_offset.as_ref());
    });

    Array<Array<u8>> encoded_recs(scratch.allocator());
    encoded_recs.reserve(order.size());
    for (usize i = 0u; i < order.size(); ++i) {
        const ChunkRecord& cr = chunks[order[i]];
        BinaryBuilder rb(scratch.allocator());
        rb.reserve(rec_sz);
        rb.write_addr(cr.chunk_addr, st.sb.sizeof_addr);
        if (is_filtered) {
            rb.write_uint_le(cr.nbytes, nb_w);
            rb.write_le32(cr.filter_mask);
        }
        for (usize d = 0u; d < rank; ++d) {
            rb.write_le64(cr.elem_offset[d] / chunk_dims[d]);
        }
        encoded_recs.push_back(rb.take());
    }

    Addr root_addr = kUndefAddr;
    u16 root_nrec = 0u;
    u16 depth = 0u;

    if (!encoded_recs.empty()) {
        const usize leaf_max = as<usize>(node_sz - 10u) / as<usize>(rec_sz);
        if (encoded_recs.size() <= leaf_max) {
            BinaryBuilder leaf(scratch.allocator());
            leaf.reserve(node_sz);
            leaf.write_str("BTLF");
            leaf.write_u8(0u);
            leaf.write_u8(bt_type);
            for (usize i = 0u; i < encoded_recs.size(); ++i) leaf.write_bytes(encoded_recs[i].as_ref());
            leaf.write_le32(lookup3_checksum(leaf.bytes()));
            KEEL_TRY_ASSIGN(root_addr, st.alloc_space(as<u64>(node_sz)));
            KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(root_addr));
            KEEL_TRY(st.store->write_at(foff, leaf.bytes()));
            root_nrec = as<u16>(encoded_recs.size());
            depth = 0u;
        } else {
            struct Bt2Subtree {
                Addr addr = kUndefAddr;
                u16 nrec = 0u;
                u64 total_rec = 0u;
            };

            u64 cur_max_nrec = leaf_max;
            u64 cur_tot_max = leaf_max;

            const usize stride_leaf = leaf_max + 1u;
            Array<Bt2Subtree> children(scratch.allocator());
            Array<Array<u8>> dividers(scratch.allocator());

            usize pos = 0u;
            while (pos < encoded_recs.size()) {
                usize rem = encoded_recs.size() - pos;
                usize take = min(leaf_max, rem);
                if (rem == stride_leaf) {
                    take = leaf_max / 2u;
                }
                BinaryBuilder leaf(scratch.allocator());
                leaf.write_str("BTLF");
                leaf.write_u8(0u);
                leaf.write_u8(bt_type);
                for (usize k = 0u; k < take; ++k) leaf.write_bytes(encoded_recs[pos + k].as_ref());
                leaf.write_le32(lookup3_checksum(leaf.bytes()));
                KEEL_TRY_ASSIGN(const Addr laddr, st.alloc_space(as<u64>(node_sz)));
                KEEL_TRY_ASSIGN(const u64 lfoff, st.sb.to_file_offset(laddr));
                KEEL_TRY(st.store->write_at(lfoff, leaf.bytes()));
                children.push_back(Bt2Subtree{laddr, as<u16>(take), as<u64>(take)});
                pos += take;
                if (pos < encoded_recs.size()) {
                    dividers.push_back(encoded_recs[pos].clone(scratch.allocator()));
                    ++pos;
                }
            }

            u16 cur_level = 1u;
            while (true) {
                const u8 nrec_w = min_uint_bytes_exact(cur_max_nrec);
                const u8 tot_w = (cur_level == 1u) ? 0u : min_uint_bytes_exact(cur_tot_max);
                const usize ptr_stride = as<usize>(st.sb.sizeof_addr) + as<usize>(nrec_w) + as<usize>(tot_w);
                const usize int_max_r = (as<usize>(node_sz) - 10u - ptr_stride) / (as<usize>(rec_sz) + ptr_stride);

                if (dividers.size() <= int_max_r) {
                    BinaryBuilder btin(scratch.allocator());
                    btin.write_str("BTIN");
                    btin.write_u8(0u);
                    btin.write_u8(bt_type);
                    for (usize i = 0u; i < dividers.size(); ++i) btin.write_bytes(dividers[i].as_ref());
                    for (usize i = 0u; i < children.size(); ++i) {
                        btin.write_addr(children[i].addr, st.sb.sizeof_addr);
                        btin.write_uint_le(children[i].nrec, nrec_w);
                        if (tot_w > 0u) btin.write_uint_le(children[i].total_rec, tot_w);
                    }
                    btin.write_le32(lookup3_checksum(btin.bytes()));
                    KEEL_TRY_ASSIGN(root_addr, st.alloc_space(as<u64>(node_sz)));
                    KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(root_addr));
                    KEEL_TRY(st.store->write_at(foff, btin.bytes()));
                    root_nrec = as<u16>(dividers.size());
                    depth = cur_level;
                    break;
                }

                Array<Bt2Subtree> next_children(scratch.allocator());
                Array<Array<u8>> next_dividers(scratch.allocator());
                usize dpos = 0u;
                while (dpos < dividers.size()) {
                    const usize rem_d = dividers.size() - dpos;
                    usize take_d = min(int_max_r, rem_d);
                    if (rem_d == int_max_r + 1u) take_d = int_max_r / 2u;

                    BinaryBuilder btin(scratch.allocator());
                    btin.write_str("BTIN");
                    btin.write_u8(0u);
                    btin.write_u8(bt_type);
                    u64 sub_total = as<u64>(take_d);
                    for (usize k = 0u; k < take_d; ++k) btin.write_bytes(dividers[dpos + k].as_ref());
                    for (usize k = 0u; k <= take_d; ++k) {
                        const Bt2Subtree& ch = children[dpos + k];
                        btin.write_addr(ch.addr, st.sb.sizeof_addr);
                        btin.write_uint_le(ch.nrec, nrec_w);
                        if (tot_w > 0u) btin.write_uint_le(ch.total_rec, tot_w);
                        sub_total += ch.total_rec;
                    }
                    btin.write_le32(lookup3_checksum(btin.bytes()));
                    KEEL_TRY_ASSIGN(const Addr iaddr, st.alloc_space(as<u64>(node_sz)));
                    KEEL_TRY_ASSIGN(const u64 ifoff, st.sb.to_file_offset(iaddr));
                    KEEL_TRY(st.store->write_at(ifoff, btin.bytes()));
                    next_children.push_back(Bt2Subtree{iaddr, as<u16>(take_d), sub_total});
                    dpos += take_d;
                    if (dpos < dividers.size()) {
                        next_dividers.push_back(keel::move(dividers[dpos]));
                        ++dpos;
                    }
                }

                u64 sub_prod = 0u;
                u64 next_tot = 0u;
                if (!mul_u64(as<u64>(int_max_r) + 1u, cur_tot_max, sub_prod) ||
                    !add_u64(sub_prod, as<u64>(int_max_r), next_tot)) {
                    next_tot = Limits<u64>::kMax;
                }
                cur_max_nrec = int_max_r;
                cur_tot_max = next_tot;
                children = keel::move(next_children);
                dividers = keel::move(next_dividers);
                ++cur_level;
            }
        }
    }

    BinaryBuilder bthd(scratch.allocator());
    bthd.write_str("BTHD");
    bthd.write_u8(0u);
    bthd.write_u8(bt_type);
    bthd.write_le32(node_sz);
    bthd.write_le16(rec_sz);
    bthd.write_le16(depth);
    bthd.write_u8(100u);
    bthd.write_u8(40u);
    bthd.write_addr(root_addr, st.sb.sizeof_addr);
    bthd.write_le16(root_nrec);
    bthd.write_len(as<u64>(encoded_recs.size()), st.sb.sizeof_size);
    bthd.write_le32(lookup3_checksum(bthd.bytes()));

    KEEL_TRY_ASSIGN(const Addr bthd_addr, st.alloc_space(as<u64>(bthd.size())));
    KEEL_TRY_ASSIGN(const u64 hfoff, st.sb.to_file_offset(bthd_addr));
    KEEL_TRY(st.store->write_at(hfoff, bthd.bytes()));
    return bthd_addr;
}

// ============================================================================
// VLen String / Sequence Encoders -> Global Heap (`GCOL`)
// ============================================================================

Result<Array<u8>> encode_vlen_strings_to_gcol(FileState& st, ArrayRef<StringRef> strings, const Datatype& vlen_str_dt,
                                              Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    const usize rec_sz = 4u + as<usize>(st.sb.sizeof_addr) + 4u;
    BinaryBuilder bb(a);
    bb.reserve(strings.size() * rec_sz);

    for (usize i = 0u; i < strings.size(); ++i) {
        const StringRef s = strings[i];
        keel::unused(vlen_str_dt);
        KEEL_TRY_ASSIGN(const auto gobj,
                        st.alloc_gcol_object(ByteRef(reinterpret_cast<const u8*>(s.data()), s.size())));
        bb.write_le32(saturate<u32>(s.size()));
        bb.write_addr(gobj.first, st.sb.sizeof_addr);
        bb.write_le32(as<u32>(gobj.second));
    }
    return bb.take();
}

Result<Array<u8>> encode_vlen_sequences_to_gcol(FileState& st, ArrayRef<ByteRef> sequences,
                                                usize base_elem_disk_bytes, Allocator* alloc) {
    if (base_elem_disk_bytes == 0u) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = resolve_alloc(alloc);
    const usize rec_sz = 4u + as<usize>(st.sb.sizeof_addr) + 4u;
    BinaryBuilder bb(a);
    bb.reserve(sequences.size() * rec_sz);

    for (usize i = 0u; i < sequences.size(); ++i) {
        const ByteRef seq = sequences[i];
        if ((seq.size() % base_elem_disk_bytes) != 0u) return Error{ErrorCode::InvalidArgument, 0};
        const usize elem_cnt = seq.size() / base_elem_disk_bytes;
        if (elem_cnt == 0u) {
            bb.write_le32(0u);
            bb.write_addr(0u, st.sb.sizeof_addr);
            bb.write_le32(0u);
            continue;
        }
        KEEL_TRY_ASSIGN(const auto gobj, st.alloc_gcol_object(seq));
        bb.write_le32(saturate<u32>(elem_cnt));
        bb.write_addr(gobj.first, st.sb.sizeof_addr);
        bb.write_le32(as<u32>(gobj.second));
    }
    return bb.take();
}

} // namespace keel::hdf5::detail
