#include "internal/writer_core.h"

#include "internal/binary_io.h"
#include "internal/type_codec.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

// ============================================================================
// Object Header Message Encoders
// ============================================================================

Result<Array<u8>> encode_dataspace_message(const Dataspace& ds, const Superblock& sb, bool use_v2, Allocator* alloc) {
    BinaryBuilder bb(alloc);
    const SpaceClass sc = ds.space_class();
    const auto dims = ds.dims();
    const auto mdims = ds.max_dims();

    bool has_max = false;
    for (usize d = 0u; d < dims.size(); ++d) {
        if (mdims[d] != dims[d]) {
            has_max = true;
            break;
        }
    }

    if (use_v2 || sc == SpaceClass::Null) {
        bb.write_u8(2u);
        bb.write_u8(as<u8>(dims.size()));
        bb.write_u8(has_max ? 0x01u : 0x00u);
        bb.write_u8(to_underlying(sc));
    } else {
        bb.write_u8(1u);
        bb.write_u8(as<u8>(dims.size()));
        bb.write_u8(has_max ? 0x01u : 0x00u);
        bb.write_zeros(5u);
    }

    if (sc == SpaceClass::Simple) {
        for (usize d = 0u; d < dims.size(); ++d) bb.write_len(dims[d], sb.sizeof_size);
        if (has_max) {
            for (usize d = 0u; d < mdims.size(); ++d) bb.write_len(mdims[d], sb.sizeof_size);
        }
    }
    return bb.take();
}

Result<Array<u8>> encode_link_message(const LinkInfo& li, const Superblock& sb, Allocator* alloc) {
    if (li.name.empty()) return Error{ErrorCode::InvalidArgument, 0};
    BinaryBuilder bb(alloc);

    const usize nlen = li.name.size();
    u8 len_code = 0u;
    u8 len_bytes = 1u;
    if (nlen <= 0xFFu) {
        len_code = 0u;
        len_bytes = 1u;
    } else if (nlen <= 0xFFFFu) {
        len_code = 1u;
        len_bytes = 2u;
    } else if (nlen <= 0xFFFFFFFFu) {
        len_code = 2u;
        len_bytes = 4u;
    } else {
        len_code = 3u;
        len_bytes = 8u;
    }

    u8 flags = len_code;
    if (li.creation_order_valid) flags |= 0x04u;
    if (li.type != LinkType::Hard) flags |= 0x08u;
    if (li.name_encoding == CharEncoding::Utf8) flags |= 0x10u;

    bb.write_u8(1u); // version 1
    bb.write_u8(flags);
    if (li.type != LinkType::Hard) bb.write_u8(to_underlying(li.type));
    if (li.creation_order_valid) bb.write_le64(bit_cast<u64>(li.creation_order));
    if (li.name_encoding == CharEncoding::Utf8) bb.write_u8(1u);
    bb.write_uint_le(as<u64>(nlen), len_bytes);
    bb.write_str(li.name.as_ref());

    if (li.type == LinkType::Hard) {
        bb.write_addr(li.target_addr, sb.sizeof_addr);
    } else if (li.type == LinkType::Soft) {
        if (li.soft_target.size() > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
        bb.write_le16(as<u16>(li.soft_target.size()));
        bb.write_str(li.soft_target.as_ref());
    } else if (li.type == LinkType::External) {
        const usize ext_total = 1u + li.ext_file.size() + 1u + li.ext_object_path.size() + 1u;
        if (ext_total > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
        bb.write_le16(as<u16>(ext_total));
        bb.write_u8(0u); // version 0, flags 0
        bb.write_str(li.ext_file.as_ref());
        bb.write_u8(0u);
        bb.write_str(li.ext_object_path.as_ref());
        bb.write_u8(0u);
    }
    return bb.take();
}

Result<Array<u8>> encode_layout_message(const LayoutMessage& lm, const Superblock& sb, u32 disk_elem_sz,
                                        Allocator* alloc) {
    BinaryBuilder bb(alloc);

    if (lm.layout_class == LayoutClass::Virtual || lm.version == 4u) {
        bb.write_u8(4u);
        bb.write_u8(to_underlying(lm.layout_class));
        if (lm.layout_class == LayoutClass::Compact) {
            if (lm.compact_data.size() > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
            bb.write_le16(as<u16>(lm.compact_data.size()));
            bb.write_bytes(lm.compact_data.as_ref());
            return bb.take();
        }
        if (lm.layout_class == LayoutClass::Contiguous) {
            bb.write_addr(lm.data_addr, sb.sizeof_addr);
            bb.write_len(lm.data_size, sb.sizeof_size);
            return bb.take();
        }
        if (lm.layout_class == LayoutClass::Virtual) {
            bb.write_addr(lm.vds_heap_addr, sb.sizeof_addr);
            bb.write_le32(lm.vds_heap_index);
            return bb.take();
        }
        if (lm.layout_class == LayoutClass::Chunked) {
            bb.write_u8(lm.chunk_flags);
            u64 max_cdim = disk_elem_sz;
            for (usize d = 0u; d < lm.chunk_dims.size(); ++d) {
                if (lm.chunk_dims[d] > max_cdim) max_cdim = lm.chunk_dims[d];
            }
            const u8 enc_w = min_uint_bytes_exact(max_cdim);
            bb.write_u8(as<u8>(lm.chunk_dims.size() + 1u));
            bb.write_u8(enc_w);
            for (usize d = 0u; d < lm.chunk_dims.size(); ++d) {
                bb.write_uint_le(lm.chunk_dims[d], enc_w);
            }
            bb.write_uint_le(disk_elem_sz, enc_w);
            bb.write_u8(to_underlying(lm.chunk_index_type));
            if (lm.chunk_index_type == ChunkIndexType::SingleChunk) {
                if ((lm.chunk_flags & 0x02u) != 0u) {
                    bb.write_len(lm.single_chunk_filtered_size, sb.sizeof_size);
                    bb.write_le32(lm.single_chunk_filter_mask);
                }
            } else if (lm.chunk_index_type == ChunkIndexType::FixedArray) {
                bb.write_u8((lm.fa_page_bits == 0u) ? 10u : lm.fa_page_bits);
            } else if (lm.chunk_index_type == ChunkIndexType::ExtensibleArray) {
                bb.write_u8((lm.ea_max_nelmts_bits == 0u) ? 32u : lm.ea_max_nelmts_bits);
                bb.write_u8((lm.ea_idx_blk_elmts == 0u) ? 4u : lm.ea_idx_blk_elmts);
                bb.write_u8((lm.ea_data_blk_min_elmts == 0u) ? 16u : lm.ea_data_blk_min_elmts);
                bb.write_u8((lm.ea_sup_blk_min_data_ptrs == 0u) ? 4u : lm.ea_sup_blk_min_data_ptrs);
                bb.write_u8((lm.ea_max_data_blk_page_bits == 0u) ? 10u : lm.ea_max_data_blk_page_bits);
            } else if (lm.chunk_index_type == ChunkIndexType::BTreeV2) {
                bb.write_le32((lm.bt2_node_size == 0u) ? 2048u : lm.bt2_node_size);
                bb.write_u8((lm.bt2_split_percent == 0u) ? 100u : lm.bt2_split_percent);
                bb.write_u8((lm.bt2_merge_percent == 0u) ? 40u : lm.bt2_merge_percent);
            }
            bb.write_addr(lm.chunk_index_addr, sb.sizeof_addr);
            return bb.take();
        }
    }

    // Standard Layout v3 (universal across HDF5 1.6, 1.8, 1.10, 1.12, 1.14)
    bb.write_u8(3u);
    bb.write_u8(to_underlying(lm.layout_class));
    if (lm.layout_class == LayoutClass::Compact) {
        if (lm.compact_data.size() > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
        bb.write_le16(as<u16>(lm.compact_data.size()));
        bb.write_bytes(lm.compact_data.as_ref());
        return bb.take();
    }
    if (lm.layout_class == LayoutClass::Contiguous) {
        bb.write_addr(lm.data_addr, sb.sizeof_addr);
        bb.write_len(lm.data_size, sb.sizeof_size);
        return bb.take();
    }
    if (lm.layout_class == LayoutClass::Chunked) {
        bb.write_u8(as<u8>(lm.chunk_dims.size() + 1u));
        bb.write_addr(lm.chunk_index_addr, sb.sizeof_addr);
        for (usize d = 0u; d < lm.chunk_dims.size(); ++d) {
            bb.write_le32(saturate<u32>(lm.chunk_dims[d]));
        }
        bb.write_le32(disk_elem_sz);
        return bb.take();
    }
    return Error{ErrorCode::NotSupported, 0};
}

Result<Array<u8>> encode_filter_pipeline_message(const FilterPipeline& fp, bool use_v2, Allocator* alloc) {
    if (fp.filters.size() > 32u) return Error{ErrorCode::OutOfRange, 0};
    BinaryBuilder bb(alloc);
    if (use_v2) {
        bb.write_u8(2u);
        bb.write_u8(as<u8>(fp.filters.size()));
        for (usize i = 0u; i < fp.filters.size(); ++i) {
            const FilterSpec& f = fp.filters[i];
            bb.write_le16(f.id);
            const bool write_name = (f.id >= 256u);
            if (write_name) {
                bb.write_le16(as<u16>(f.name.size() + 1u));
            }
            bb.write_le16(f.flags);
            bb.write_le16(as<u16>(f.cd_values.size()));
            if (write_name) {
                bb.write_str(f.name.as_ref());
                bb.write_u8(0u);
            }
            for (usize k = 0u; k < f.cd_values.size(); ++k) {
                bb.write_le32(f.cd_values[k]);
            }
        }
    } else {
        bb.write_u8(1u);
        bb.write_u8(as<u8>(fp.filters.size()));
        bb.write_zeros(6u);
        for (usize i = 0u; i < fp.filters.size(); ++i) {
            const FilterSpec& f = fp.filters[i];
            bb.write_le16(f.id);
            const usize raw_nlen = f.name.empty() ? 0u : (f.name.size() + 1u);
            const usize pad_nlen = (raw_nlen + 7u) & ~usize{7u};
            bb.write_le16(as<u16>(pad_nlen));
            bb.write_le16(f.flags);
            bb.write_le16(as<u16>(f.cd_values.size()));
            if (pad_nlen > 0u) {
                bb.write_str(f.name.as_ref());
                bb.write_zeros(pad_nlen - f.name.size());
            }
            for (usize k = 0u; k < f.cd_values.size(); ++k) bb.write_le32(f.cd_values[k]);
            if ((f.cd_values.size() & 1u) != 0u) bb.write_le32(0u);
        }
    }
    return bb.take();
}

Result<Array<u8>> encode_fill_value_message(FillTime fill_time, AllocTime alloc_time, bool has_explicit_fill,
                                            ByteRef fill_bytes, bool use_v3, Allocator* alloc) {
    BinaryBuilder bb(alloc);
    if (use_v3) {
        bb.write_u8(3u);
        u8 flags = as<u8>((to_underlying(alloc_time) & 0x03u) | ((to_underlying(fill_time) & 0x03u) << 2u));
        if (has_explicit_fill) {
            flags |= 0x20u;
        } else {
            flags |= 0x08u; // default fill value (zero)
        }
        bb.write_u8(flags);
        if (has_explicit_fill) {
            bb.write_le32(as<u32>(fill_bytes.size()));
            bb.write_bytes(fill_bytes);
        }
        return bb.take();
    }

    bb.write_u8(2u);
    bb.write_u8(to_underlying(alloc_time));
    bb.write_u8(to_underlying(fill_time));
    bb.write_u8(has_explicit_fill ? 1u : 0u);
    if (has_explicit_fill) {
        bb.write_le32(as<u32>(fill_bytes.size()));
        bb.write_bytes(fill_bytes);
    }
    return bb.take();
}

Array<u8> encode_group_info_message(u16 max_compact, u16 min_dense, Allocator* alloc) {
    BinaryBuilder bb(alloc);
    bb.write_u8(0u);
    if (max_compact != 8u || min_dense != 6u) {
        bb.write_u8(0x01u);
        bb.write_le16(max_compact);
        bb.write_le16(min_dense);
    } else {
        bb.write_u8(0x00u);
    }
    return bb.take();
}

Array<u8> encode_link_info_message(bool track_order, bool index_order, i64 max_corder, const Superblock& sb,
                                   Allocator* alloc) {
    BinaryBuilder bb(alloc);
    bb.write_u8(0u);
    u8 flags = 0u;
    if (track_order) flags |= 0x01u;
    if (index_order) flags |= 0x02u;
    bb.write_u8(flags);
    if (track_order) bb.write_le64(bit_cast<u64>(max_corder));
    bb.write_addr(kUndefAddr, sb.sizeof_addr);
    bb.write_addr(kUndefAddr, sb.sizeof_addr);
    if (index_order) bb.write_addr(kUndefAddr, sb.sizeof_addr);
    return bb.take();
}

Array<u8> encode_symbol_table_message(Addr btree_addr, Addr lheap_addr, u8 sizeof_addr, Allocator* alloc) {
    BinaryBuilder bb(alloc);
    bb.write_addr(btree_addr, sizeof_addr);
    bb.write_addr(lheap_addr, sizeof_addr);
    return bb.take();
}

Result<Array<u8>> encode_attribute_message(StringRef name, CharEncoding name_enc, const Datatype& dt,
                                           const Dataspace& ds, ByteRef raw_data, const Superblock& sb, bool use_v3,
                                           Allocator* alloc) {
    if (name.empty()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<u8> dt_b, encode_datatype(dt, sb.sizeof_addr, use_v3, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<u8> ds_b, encode_dataspace_message(ds, sb, use_v3, scratch.allocator()));

    BinaryBuilder bb(alloc);
    if (use_v3 || name_enc == CharEncoding::Utf8) {
        bb.write_u8(3u);
        bb.write_u8(0u);
        bb.write_le16(as<u16>(name.size() + 1u));
        bb.write_le16(as<u16>(dt_b.size()));
        bb.write_le16(as<u16>(ds_b.size()));
        bb.write_u8((name_enc == CharEncoding::Utf8) ? 1u : 0u);
        bb.write_str(name);
        bb.write_u8(0u);
        bb.write_bytes(dt_b.as_ref());
        bb.write_bytes(ds_b.as_ref());
        bb.write_bytes(raw_data);
        return bb.take();
    }

    const usize name_raw = name.size() + 1u;
    const usize name_pad = (name_raw + 7u) & ~usize{7u};
    const usize dt_pad = (dt_b.size() + 7u) & ~usize{7u};
    const usize ds_pad = (ds_b.size() + 7u) & ~usize{7u};

    bb.write_u8(1u);
    bb.write_u8(0u);
    bb.write_le16(as<u16>(name_raw));
    bb.write_le16(as<u16>(dt_b.size()));
    bb.write_le16(as<u16>(ds_b.size()));
    bb.write_str(name);
    bb.write_zeros(name_pad - name.size());
    bb.write_bytes(dt_b.as_ref());
    bb.write_zeros(dt_pad - dt_b.size());
    bb.write_bytes(ds_b.as_ref());
    bb.write_zeros(ds_pad - ds_b.size());
    bb.write_bytes(raw_data);
    return bb.take();
}

Result<Array<u8>> encode_serialized_selection(const Dataspace& space, bool always_include_header, Allocator* alloc) {
    BinaryBuilder bb(alloc);
    const Selection& sel = space.selection();
    const usize rank = space.rank();

    if (space.space_class() == SpaceClass::Null || sel.kind() == SelectionKind::None) {
        bb.write_le32(0u); // H5S_SEL_NONE
        if (always_include_header) {
            bb.write_le32(1u);
            bb.write_le32(0u);
            bb.write_le32(0u);
        }
        return bb.take();
    }

    if (sel.kind() == SelectionKind::All && sel.offset().empty()) {
        bb.write_le32(3u); // H5S_SEL_ALL
        if (always_include_header) {
            bb.write_le32(1u);
            bb.write_le32(0u);
            bb.write_le32(0u);
        }
        return bb.take();
    }

    if (sel.kind() == SelectionKind::Points) {
        const auto pts = sel.point_coords_flat();
        const usize npts = (rank == 0u) ? 0u : (pts.size() / rank);
        const auto off = sel.offset();
        bb.write_le32(1u); // H5S_SEL_POINTS
        bb.write_le32(1u); // version 1
        bb.write_le32(0u); // reserved
        bb.write_le32(as<u32>(8u + npts * rank * 4u));
        bb.write_le32(as<u32>(rank));
        bb.write_le32(as<u32>(npts));
        for (usize p = 0u; p < npts; ++p) {
            for (usize d = 0u; d < rank; ++d) {
                i64 c = as<i64>(pts[p * rank + d]) + (off.empty() ? 0 : off[d]);
                bb.write_le32(saturate<u32>(c < 0 ? 0 : c));
            }
        }
        return bb.take();
    }

    ArenaTemp scratch = get_scratch(alloc);
    Array<HyperBox> boxes(scratch.allocator());
    if (sel.kind() == SelectionKind::RegularHyperslab) {
        const Hyperslab& hs = sel.regular_hyperslab();
        Dataspace tmp = space.clone(scratch.allocator());
        tmp.select_none();
        KEEL_TRY(tmp.select_hyperslab(SelectOp::Or, hs.start.as_ref(), hs.stride.as_ref(), hs.count.as_ref(),
                                      hs.block.as_ref()));
        const auto ir = tmp.selection().irregular_boxes();
        for (usize i = 0u; i < ir.size(); ++i) boxes.push_back(ir[i].clone(scratch.allocator()));
    } else if (sel.kind() == SelectionKind::IrregularHyperslab) {
        const auto ir = sel.irregular_boxes();
        for (usize i = 0u; i < ir.size(); ++i) boxes.push_back(ir[i].clone(scratch.allocator()));
    } else if (sel.kind() == SelectionKind::All) {
        HyperBox b(scratch.allocator());
        b.lo.resize(rank, 0u);
        b.hi.resize(rank);
        for (usize d = 0u; d < rank; ++d) b.hi[d] = space.dims()[d];
        boxes.push_back(keel::move(b));
    }

    const auto off = sel.offset();
    bb.write_le32(2u); // H5S_SEL_HYPERSLABS
    bb.write_le32(1u); // version 1
    bb.write_le32(0u); // reserved
    bb.write_le32(as<u32>(8u + boxes.size() * rank * 8u));
    bb.write_le32(as<u32>(rank));
    bb.write_le32(as<u32>(boxes.size()));
    for (usize i = 0u; i < boxes.size(); ++i) {
        for (usize d = 0u; d < rank; ++d) {
            const i64 lo = as<i64>(boxes[i].lo[d]) + (off.empty() ? 0 : off[d]);
            bb.write_le32(saturate<u32>(lo < 0 ? 0 : lo));
        }
        for (usize d = 0u; d < rank; ++d) {
            const i64 hi_inc = as<i64>(boxes[i].hi[d] - 1u) + (off.empty() ? 0 : off[d]);
            bb.write_le32(saturate<u32>(hi_inc < 0 ? 0 : hi_inc));
        }
    }
    return bb.take();
}

} // namespace keel::hdf5::detail
