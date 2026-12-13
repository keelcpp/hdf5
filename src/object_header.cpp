#include "internal/object_header.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/heaps.h"
#include "internal/type_codec.h"
#include "keel/arena.h"

namespace keel::hdf5::detail {

// ============================================================================
// Individual OH Message Decoders
// ============================================================================

Result<Dataspace> decode_dataspace_message(ByteRef payload, const Superblock& sb, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    BinaryCursor cur(payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 rank, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 flags, cur.read_u8());
    if (rank > kMaxRank) return Error{ErrorCode::OutOfRange, 0};

    SpaceClass scls = SpaceClass::Simple;
    if (ver == 1u) {
        KEEL_TRY(cur.skip(5u)); // 1B reserved + 4B reserved
        scls = (rank == 0u) ? SpaceClass::Scalar : SpaceClass::Simple;
    } else if (ver == 2u) {
        KEEL_TRY_ASSIGN(const u8 type_byte, cur.read_u8());
        if (type_byte == 0u) scls = SpaceClass::Scalar;
        else if (type_byte == 1u) scls = SpaceClass::Simple;
        else if (type_byte == 2u) scls = SpaceClass::Null;
        else return Error{ErrorCode::InvalidData, 0};
    } else {
        return Error{ErrorCode::NotSupported, 0};
    }

    if (scls == SpaceClass::Null) return Dataspace::null_space(a);
    if (scls == SpaceClass::Scalar || rank == 0u) return Dataspace::scalar(a);

    SmallArray<u64, 4> dims(a);
    SmallArray<u64, 4> max_dims(a);
    dims.resize(rank);
    max_dims.resize(rank);
    for (u8 d = 0u; d < rank; ++d) {
        KEEL_TRY_ASSIGN(dims[d], cur.read_len(sb.sizeof_size));
        max_dims[d] = dims[d];
    }
    if ((flags & 0x01u) != 0u) {
        for (u8 d = 0u; d < rank; ++d) {
            KEEL_TRY_ASSIGN(max_dims[d], cur.read_len(sb.sizeof_size));
        }
    }
    return Dataspace::simple(dims.as_ref(), max_dims.as_ref(), a);
}

Result<LinkInfo> decode_link_message(ByteRef payload, const Superblock& sb, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    BinaryCursor cur(payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    if (ver != 1u) return Error{ErrorCode::NotSupported, 0};
    KEEL_TRY_ASSIGN(const u8 flags, cur.read_u8());

    LinkInfo li(a);
    u8 link_type_raw = 0u;
    if ((flags & 0x08u) != 0u) {
        KEEL_TRY_ASSIGN(link_type_raw, cur.read_u8());
    }
    if ((flags & 0x04u) != 0u) {
        KEEL_TRY_ASSIGN(const u64 cord, cur.read_le64());
        li.creation_order_valid = true;
        li.creation_order = bit_cast<i64>(cord);
    }
    if ((flags & 0x10u) != 0u) {
        KEEL_TRY_ASSIGN(const u8 cset, cur.read_u8());
        li.name_encoding = (cset == 1u) ? CharEncoding::Utf8 : CharEncoding::Ascii;
    } else {
        li.name_encoding = CharEncoding::Ascii;
    }

    const u8 name_len_width = as<u8>(1u << (flags & 0x03u));
    KEEL_TRY_ASSIGN(const u64 name_len64, cur.read_uint_le(name_len_width));
    if (name_len64 > as<u64>(cur.remaining())) return Error{ErrorCode::InvalidData, 0};
    KEEL_TRY_ASSIGN(const ByteRef name_bytes, cur.read_bytes(as<usize>(name_len64)));
    li.name = String::from(StringRef(reinterpret_cast<const char*>(name_bytes.data()), name_bytes.size()), a);

    if (link_type_raw == 0u) {
        li.type = LinkType::Hard;
        KEEL_TRY_ASSIGN(li.target_addr, cur.read_addr(sb.sizeof_addr));
    } else if (link_type_raw == 1u) {
        li.type = LinkType::Soft;
        KEEL_TRY_ASSIGN(const u16 slen, cur.read_le16());
        KEEL_TRY_ASSIGN(const ByteRef sbytes, cur.read_bytes(slen));
        li.soft_target = String::from(StringRef(reinterpret_cast<const char*>(sbytes.data()), sbytes.size()), a);
    } else if (link_type_raw == 64u) {
        li.type = LinkType::External;
        KEEL_TRY_ASSIGN(const u16 elen, cur.read_le16());
        KEEL_TRY_ASSIGN(const ByteRef ebytes, cur.read_bytes(elen));
        // External link payload: [u8 ver_flags][null-term file_name][null-term object_path]
        if (ebytes.size() < 3u) return Error{ErrorCode::InvalidData, 0};
        usize pos1 = 1u;
        while (pos1 < ebytes.size() && ebytes[pos1] != 0u) ++pos1;
        if (pos1 >= ebytes.size()) return Error{ErrorCode::InvalidData, 0};
        li.ext_file = String::from(StringRef(reinterpret_cast<const char*>(ebytes.data() + 1u), pos1 - 1u), a);
        const usize start2 = pos1 + 1u;
        usize pos2 = start2;
        while (pos2 < ebytes.size() && ebytes[pos2] != 0u) ++pos2;
        li.ext_object_path =
            String::from(StringRef(reinterpret_cast<const char*>(ebytes.data() + start2), pos2 - start2), a);
    } else {
        return Error{ErrorCode::NotSupported, 0};
    }
    return li;
}

namespace {

// Resolves a Shared Object Header Message reference (when OH message flag bit 1 `0x02` is set!).
// Supports Shared Message v1/v2/v3 pointing to another Object Header (`type == 0` in v1/v2 or `type >= 1` in v3 OH).
Result<Array<u8>> resolve_shared_message_bytes(const ByteReader& reader, const Superblock& sb, ByteRef shared_payload,
                                               u16 target_msg_type, usize depth, usize max_depth, Allocator* alloc);

Result<Datatype> decode_possibly_shared_datatype(const ByteReader& reader, const Superblock& sb, ByteRef bytes,
                                                 bool is_shared, usize depth, usize max_depth, Allocator* alloc) {
    if (!is_shared) {
        return decode_datatype_bytes(bytes, sb.sizeof_addr, max_depth, alloc);
    }
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<u8> raw,
                    resolve_shared_message_bytes(reader, sb, bytes, MsgType::kDatatype, depth + 1u, max_depth,
                                                 scratch.allocator()));
    return decode_datatype_bytes(raw.as_ref(), sb.sizeof_addr, max_depth, alloc);
}

Result<Dataspace> decode_possibly_shared_dataspace(const ByteReader& reader, const Superblock& sb, ByteRef bytes,
                                                   bool is_shared, usize depth, usize max_depth, Allocator* alloc) {
    if (!is_shared) {
        return decode_dataspace_message(bytes, sb, alloc);
    }
    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(Array<u8> raw,
                    resolve_shared_message_bytes(reader, sb, bytes, MsgType::kDataspace, depth + 1u, max_depth,
                                                 scratch.allocator()));
    return decode_dataspace_message(raw.as_ref(), sb, alloc);
}

Error parse_layout_message(ByteRef payload, const Superblock& sb, LayoutMessage& out) {
    BinaryCursor cur(payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    out.version = ver;

    if (ver == 1u || ver == 2u) {
        KEEL_TRY_ASSIGN(const u8 ndims, cur.read_u8());
        KEEL_TRY_ASSIGN(const u8 cls_id, cur.read_u8());
        if (cls_id > 2u || ndims > kMaxRank + 1u) return Error{ErrorCode::InvalidData, 0};
        out.layout_class = from_underlying<LayoutClass>(cls_id);
        KEEL_TRY(cur.skip(5u)); // reserved
        if (out.layout_class != LayoutClass::Compact) {
            KEEL_TRY_ASSIGN(out.data_addr, cur.read_addr(sb.sizeof_addr));
        }
        SmallArray<u32, 8> dims_v12;
        dims_v12.resize(ndims);
        for (u8 d = 0u; d < ndims; ++d) {
            KEEL_TRY_ASSIGN(dims_v12[d], cur.read_le32());
        }
        if (out.layout_class == LayoutClass::Compact) {
            KEEL_TRY_ASSIGN(const u32 csz, cur.read_le32());
            KEEL_TRY_ASSIGN(const ByteRef cbytes, cur.read_bytes(csz));
            out.compact_data.resize(cbytes.size());
            if (!cbytes.empty()) mem_copy(out.compact_data.data(), cbytes.data(), cbytes.size());
        } else if (out.layout_class == LayoutClass::Chunked) {
            if (ndims == 0u) return Error{ErrorCode::InvalidData, 0};
            out.chunk_index_type = ChunkIndexType::BTreeV1;
            out.chunk_index_addr = out.data_addr;
            // In v1/v2/v3 chunked layout, the last dimension is the datatype byte size; first `ndims - 1` are chunk dims
            const usize rank = as<usize>(ndims - 1u);
            out.chunk_dims.resize(rank);
            for (usize d = 0u; d < rank; ++d) out.chunk_dims[d] = dims_v12[d];
        } else if (out.layout_class == LayoutClass::Contiguous) {
            u64 prod = 1u;
            for (u8 d = 0u; d < ndims; ++d) prod *= dims_v12[d];
            out.data_size = prod;
        }
        return Error::ok();
    }

    if (ver == 3u) {
        KEEL_TRY_ASSIGN(const u8 cls_id, cur.read_u8());
        if (cls_id > 2u) return Error{ErrorCode::InvalidData, 0};
        out.layout_class = from_underlying<LayoutClass>(cls_id);
        if (out.layout_class == LayoutClass::Compact) {
            KEEL_TRY_ASSIGN(const u16 csz, cur.read_le16());
            KEEL_TRY_ASSIGN(const ByteRef cbytes, cur.read_bytes(csz));
            out.compact_data.resize(cbytes.size());
            if (!cbytes.empty()) mem_copy(out.compact_data.data(), cbytes.data(), cbytes.size());
        } else if (out.layout_class == LayoutClass::Contiguous) {
            KEEL_TRY_ASSIGN(out.data_addr, cur.read_addr(sb.sizeof_addr));
            KEEL_TRY_ASSIGN(out.data_size, cur.read_len(sb.sizeof_size));
        } else if (out.layout_class == LayoutClass::Chunked) {
            KEEL_TRY_ASSIGN(const u8 ndims_p1, cur.read_u8());
            if (ndims_p1 == 0u || ndims_p1 > kMaxRank + 1u) return Error{ErrorCode::InvalidData, 0};
            KEEL_TRY_ASSIGN(out.chunk_index_addr, cur.read_addr(sb.sizeof_addr));
            out.chunk_index_type = ChunkIndexType::BTreeV1;
            const usize rank = as<usize>(ndims_p1 - 1u);
            out.chunk_dims.resize(rank);
            for (usize d = 0u; d < rank; ++d) {
                KEEL_TRY_ASSIGN(const u32 cdim, cur.read_le32());
                out.chunk_dims[d] = cdim;
            }
            KEEL_TRY(cur.skip(4u)); // trailing datatype element byte size
        }
        return Error::ok();
    }

    if (ver == 4u) {
        KEEL_TRY_ASSIGN(const u8 cls_id, cur.read_u8());
        if (cls_id > 3u) return Error{ErrorCode::InvalidData, 0};
        out.layout_class = from_underlying<LayoutClass>(cls_id);
        if (out.layout_class == LayoutClass::Compact) {
            KEEL_TRY_ASSIGN(const u16 csz, cur.read_le16());
            KEEL_TRY_ASSIGN(const ByteRef cbytes, cur.read_bytes(csz));
            out.compact_data.resize(cbytes.size());
            if (!cbytes.empty()) mem_copy(out.compact_data.data(), cbytes.data(), cbytes.size());
            return Error::ok();
        }
        if (out.layout_class == LayoutClass::Contiguous) {
            KEEL_TRY_ASSIGN(out.data_addr, cur.read_addr(sb.sizeof_addr));
            KEEL_TRY_ASSIGN(out.data_size, cur.read_len(sb.sizeof_size));
            return Error::ok();
        }
        if (out.layout_class == LayoutClass::Chunked) {
            KEEL_TRY_ASSIGN(out.chunk_flags, cur.read_u8());
            KEEL_TRY_ASSIGN(const u8 ndims_raw, cur.read_u8());
            KEEL_TRY_ASSIGN(const u8 dim_enc_bytes, cur.read_u8());
            if (dim_enc_bytes == 0u || dim_enc_bytes > 8u || ndims_raw == 0u || ndims_raw > kMaxRank + 1u) {
                return Error{ErrorCode::InvalidData, 0};
            }
            // Note: In Layout v4, if DONT_FILTER_PARTIAL_BOUND_CHUNKS or legacy +1 dim is absent:
            // Per HDF5 Layout v4 spec, `dimensionality` in v4 is `rank` (OR `rank + 1`? Wait: in Layout v4,
            // `dimensionality` is `ndims` WITHOUT the +1 element-size dimension, EXCEPT libhdf5 writes `ndims`!).
            // Let's store all `ndims_raw` dims here; if `ndims_raw == dataspace.rank() + 1`, dataset reader trims last.
            out.chunk_dims.resize(ndims_raw);
            for (u8 d = 0u; d < ndims_raw; ++d) {
                KEEL_TRY_ASSIGN(out.chunk_dims[d], cur.read_uint_le(dim_enc_bytes));
            }
            KEEL_TRY_ASSIGN(const u8 idx_type_id, cur.read_u8());
            if (idx_type_id < 1u || idx_type_id > 5u) return Error{ErrorCode::InvalidData, 0};
            out.chunk_index_type = from_underlying<ChunkIndexType>(idx_type_id);

            switch (out.chunk_index_type) {
                case ChunkIndexType::SingleChunk: {
                    if ((out.chunk_flags & 0x02u) != 0u) {
                        KEEL_TRY_ASSIGN(out.single_chunk_filtered_size, cur.read_len(sb.sizeof_size));
                        KEEL_TRY_ASSIGN(out.single_chunk_filter_mask, cur.read_le32());
                    }
                    break;
                }
                case ChunkIndexType::Implicit:
                    break;
                case ChunkIndexType::FixedArray: {
                    KEEL_TRY_ASSIGN(out.fa_page_bits, cur.read_u8());
                    break;
                }
                case ChunkIndexType::ExtensibleArray: {
                    KEEL_TRY_ASSIGN(out.ea_max_nelmts_bits, cur.read_u8());
                    KEEL_TRY_ASSIGN(out.ea_idx_blk_elmts, cur.read_u8());
                    KEEL_TRY_ASSIGN(out.ea_data_blk_min_elmts, cur.read_u8());
                    KEEL_TRY_ASSIGN(out.ea_sup_blk_min_data_ptrs, cur.read_u8());
                    KEEL_TRY_ASSIGN(out.ea_max_data_blk_page_bits, cur.read_u8());
                    break;
                }
                case ChunkIndexType::BTreeV2: {
                    KEEL_TRY_ASSIGN(out.bt2_node_size, cur.read_le32());
                    KEEL_TRY_ASSIGN(out.bt2_split_percent, cur.read_u8());
                    KEEL_TRY_ASSIGN(out.bt2_merge_percent, cur.read_u8());
                    break;
                }
                case ChunkIndexType::BTreeV1:
                    break;
            }
            KEEL_TRY_ASSIGN(out.chunk_index_addr, cur.read_addr(sb.sizeof_addr));
            return Error::ok();
        }
        if (out.layout_class == LayoutClass::Virtual) {
            KEEL_TRY_ASSIGN(out.vds_heap_addr, cur.read_addr(sb.sizeof_addr));
            KEEL_TRY_ASSIGN(out.vds_heap_index, cur.read_le32());
            return Error::ok();
        }
    }

    return Error{ErrorCode::NotSupported, 0};
}

Error parse_filter_pipeline_message(ByteRef payload, FilterPipeline& out) {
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
            const usize read_n = (ver == 1u) ? ((as<usize>(name_len) + 7u) & ~usize{7u}) : as<usize>(name_len);
            KEEL_TRY_ASSIGN(const ByteRef nb, cur.read_bytes(read_n));
            usize actual = 0u;
            while (actual < nb.size() && nb[actual] != 0u) ++actual;
            fs.name = String::from(StringRef(reinterpret_cast<const char*>(nb.data()), actual), a);
        } else {
            if (fs.id == FilterId::kDeflate) fs.name = String::from("deflate", a);
            else if (fs.id == FilterId::kShuffle) fs.name = String::from("shuffle", a);
            else if (fs.id == FilterId::kFletcher32) fs.name = String::from("fletcher32", a);
            else if (fs.id == FilterId::kSzip) fs.name = String::from("szip", a);
            else if (fs.id == FilterId::kNBit) fs.name = String::from("nbit", a);
            else if (fs.id == FilterId::kScaleOffset) fs.name = String::from("scaleoffset", a);
        }
        fs.cd_values.resize(ncd);
        for (u16 k = 0u; k < ncd; ++k) {
            KEEL_TRY_ASSIGN(fs.cd_values[k], cur.read_le32());
        }
        if (ver == 1u && (ncd & 1u) != 0u) {
            KEEL_TRY(cur.skip(4u)); // v1 pads odd number of 32-bit cd_values with 4 zero bytes!
        }
        out.filters.push_back(keel::move(fs));
    }
    return Error::ok();
}

Error parse_fill_value_message(ByteRef payload, bool is_old_msg, ParsedObjectHeader& oh) {
    BinaryCursor cur(payload);
    oh.has_fill_value = true;
    if (is_old_msg) {
        KEEL_TRY_ASSIGN(const u32 sz, cur.read_le32());
        KEEL_TRY_ASSIGN(const ByteRef fb, cur.read_bytes(sz));
        oh.fill_value_defined = true;
        oh.fill_value.resize(fb.size());
        if (!fb.empty()) mem_copy(oh.fill_value.data(), fb.data(), fb.size());
        return Error::ok();
    }

    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    if (ver == 1u || ver == 2u) {
        KEEL_TRY_ASSIGN(const u8 alloc_t, cur.read_u8());
        KEEL_TRY_ASSIGN(const u8 fill_t, cur.read_u8());
        KEEL_TRY_ASSIGN(const u8 defined, cur.read_u8());
        if (alloc_t <= 3u) oh.alloc_time = from_underlying<AllocTime>(alloc_t);
        if (fill_t <= 2u) oh.fill_time = from_underlying<FillTime>(fill_t);
        oh.fill_value_defined = (defined != 0u);
        if (ver == 1u || oh.fill_value_defined) {
            if (cur.remaining() >= 4u) {
                KEEL_TRY_ASSIGN(const u32 sz, cur.read_le32());
                if (sz > 0u) {
                    KEEL_TRY_ASSIGN(const ByteRef fb, cur.read_bytes(sz));
                    oh.fill_value.resize(fb.size());
                    mem_copy(oh.fill_value.data(), fb.data(), fb.size());
                }
            }
        }
        return Error::ok();
    }
    if (ver == 3u) {
        KEEL_TRY_ASSIGN(const u8 flags, cur.read_u8());
        const u8 alloc_t = as<u8>(flags & 0x03u);
        const u8 fill_t = as<u8>((flags >> 2u) & 0x03u);
        const bool undefined = ((flags & 0x10u) != 0u);
        const bool user_defined = ((flags & 0x20u) != 0u);
        if (alloc_t <= 3u) oh.alloc_time = from_underlying<AllocTime>(alloc_t);
        if (fill_t <= 2u) oh.fill_time = from_underlying<FillTime>(fill_t);
        oh.fill_value_defined = !undefined;
        if (user_defined) {
            KEEL_TRY_ASSIGN(const u32 sz, cur.read_le32());
            KEEL_TRY_ASSIGN(const ByteRef fb, cur.read_bytes(sz));
            oh.fill_value.resize(fb.size());
            if (!fb.empty()) mem_copy(oh.fill_value.data(), fb.data(), fb.size());
        }
        return Error::ok();
    }
    return Error{ErrorCode::NotSupported, 0};
}

Error parse_external_files_message(const ByteReader& reader, const Superblock& sb, ByteRef payload,
                                   ParsedObjectHeader& oh, Allocator* alloc) {
    BinaryCursor cur(payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    if (ver != 1u) return Error{ErrorCode::NotSupported, 0};
    KEEL_TRY(cur.skip(3u));
    KEEL_TRY_ASSIGN(const u16 slots_alloc, cur.read_le16());
    keel::unused(slots_alloc);
    KEEL_TRY_ASSIGN(const u16 slots_used, cur.read_le16());
    KEEL_TRY_ASSIGN(const Addr heap_addr, cur.read_addr(sb.sizeof_addr));

    ArenaTemp scratch = get_scratch(alloc);
    KEEL_TRY_ASSIGN(LocalHeap lh, read_local_heap(reader, sb, heap_addr, 0u, scratch.allocator()));

    oh.external_segments.reserve(slots_used);
    for (u16 i = 0u; i < slots_used; ++i) {
        KEEL_TRY_ASSIGN(const u64 name_off, cur.read_len(sb.sizeof_size));
        KEEL_TRY_ASSIGN(const u64 file_off, cur.read_len(sb.sizeof_size));
        KEEL_TRY_ASSIGN(const u64 seg_sz, cur.read_len(sb.sizeof_size));
        KEEL_TRY_ASSIGN(const StringRef fn, lh.get_string(name_off));
        ExternalSegment seg(alloc);
        seg.file_name = String::from(fn, alloc);
        seg.offset = file_off;
        seg.byte_size = seg_sz;
        oh.external_segments.push_back(keel::move(seg));
    }
    return Error::ok();
}

// Forward declaration of raw message scanner to resolve shared messages pointing to another Object Header.
Error scan_object_header_messages(const ByteReader& reader, const Superblock& sb, Addr ohdr_addr, usize depth,
                                  usize max_depth, FunctionRef<Error(u16, u8, ByteRef)> visitor, Allocator* alloc);

Result<Array<u8>> resolve_shared_message_bytes(const ByteReader& reader, const Superblock& sb, ByteRef shared_payload,
                                               u16 target_msg_type, usize depth, usize max_depth, Allocator* alloc) {
    if (depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    BinaryCursor cur(shared_payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 loc_type, cur.read_u8());

    Addr target_ohdr = kUndefAddr;
    if (ver == 1u) {
        if (loc_type != 0u) return Error{ErrorCode::NotSupported, 0};
        KEEL_TRY(cur.skip(6u)); // reserved
        KEEL_TRY(cur.skip(sb.sizeof_size + sb.sizeof_addr + 8u)); // skip symbol-table prefix up to ohdr?
        // Wait: in Shared Message v1: [u8 ver=1][u8 type=0][6B res][SymbolTableEntry: link_off(sizeof_size), ohdr_addr(sizeof_addr), 24B]
        BinaryCursor c2(shared_payload, 8u + as<usize>(sb.sizeof_size));
        KEEL_TRY_ASSIGN(target_ohdr, c2.read_addr(sb.sizeof_addr));
    } else if (ver == 2u) {
        if (loc_type != 0u) return Error{ErrorCode::NotSupported, 0};
        KEEL_TRY_ASSIGN(target_ohdr, cur.read_addr(sb.sizeof_addr));
    } else if (ver == 3u) {
        if (loc_type == 0u) {
            // Stored in SOHM Fractal Heap (8-byte heap ID) referenced by `sb.super_ext_addr` -> `SMTB`!
            if (sb.super_ext_addr == kUndefAddr) return Error{ErrorCode::InvalidData, 0};
            KEEL_TRY_ASSIGN(const ByteRef hid, cur.read_bytes(8u));
            Addr sohm_tbl_addr = kUndefAddr;
            u8 sohm_nidx = 0u;
            KEEL_TRY(scan_object_header_messages(
                reader, sb, sb.super_ext_addr, depth + 1u, max_depth,
                [&](u16 mt, u8 /*mf*/, ByteRef mp) -> Error {
                    if (mt == MsgType::kSharedMsgTable && mp.size() >= as<usize>(2u + sb.sizeof_addr)) {
                        BinaryCursor sc(mp, 1u);
                        KEEL_TRY_ASSIGN(sohm_tbl_addr, sc.read_addr(sb.sizeof_addr));
                        KEEL_TRY_ASSIGN(sohm_nidx, sc.read_u8());
                    }
                    return Error::ok();
                },
                alloc));
            if (sohm_tbl_addr == kUndefAddr || sohm_nidx == 0u) return Error{ErrorCode::NotFound, 0};

            // Each SMTB entry: [u8 index_type][u16 msg_type_flags][u32 min_msg_size][u16 list_max][u16 btree_min]
            //                  [u16 num_msgs][sizeof_addr index_addr][sizeof_addr fheap_addr]
            const usize entry_sz = 13u + as<usize>(sb.sizeof_addr) * 2u;
            const usize smtb_len = 4u + as<usize>(sohm_nidx) * entry_sz + 4u;
            KEEL_TRY_ASSIGN(const u64 smtb_off, sb.to_file_offset(sohm_tbl_addr));
            Array<u8> smtb(alloc);
            smtb.resize(smtb_len);
            KEEL_TRY(reader.read_exact(smtb_off, smtb.as_mut_ref()));
            if (!mem_eq(smtb.data(), "SMTB", 4u)) return Error{ErrorCode::InvalidData, 0};

            const u16 needed_flag = as<u16>(1u << target_msg_type);
            Addr fheap_addr = kUndefAddr;
            for (u8 idx = 0u; idx < sohm_nidx; ++idx) {
                const u8* ep = smtb.data() + 4u + as<usize>(idx) * entry_sz;
                const u16 mtype_flags = read_le16(ep + 1u);
                if ((mtype_flags & needed_flag) != 0u) {
                    BinaryCursor ec(ByteRef(ep + 13u + sb.sizeof_addr, sb.sizeof_addr));
                    KEEL_TRY_ASSIGN(fheap_addr, ec.read_addr(sb.sizeof_addr));
                    break;
                }
            }
            if (fheap_addr == kUndefAddr) return Error{ErrorCode::NotFound, 0};
            KEEL_TRY_ASSIGN(FractalHeap fh, read_fractal_heap(reader, sb, fheap_addr, alloc));
            FileAccessProps default_fapl{};
            return fh.read_object(reader, sb, hid, default_fapl, alloc);
        }
        KEEL_TRY_ASSIGN(target_ohdr, cur.read_addr(sb.sizeof_addr));
    } else {
        return Error{ErrorCode::NotSupported, 0};
    }

    Array<u8> found(alloc);
    bool got = false;
    auto err = scan_object_header_messages(
        reader, sb, target_ohdr, depth + 1u, max_depth,
        [&](u16 mtype, u8 mflags, ByteRef mbytes) -> Error {
            if (!got && mtype == target_msg_type && (mflags & 0x02u) == 0u) {
                found.resize(mbytes.size());
                if (!mbytes.empty()) mem_copy(found.data(), mbytes.data(), mbytes.size());
                got = true;
            }
            return Error::ok();
        },
        alloc);
    if (err.is_err()) return err;
    if (!got) return Error{ErrorCode::NotFound, 0};
    return found;
}

} // namespace

Result<DecodedAttribute> decode_attribute_message(const ByteReader& reader, const Superblock& sb, ByteRef payload,
                                                  usize depth, usize max_depth, Allocator* alloc) {
    if (depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    Allocator* a = resolve_alloc(alloc);
    BinaryCursor cur(payload);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());
    if (ver < 1u || ver > 3u) return Error{ErrorCode::NotSupported, 0};

    u8 flags = 0u;
    if (ver == 1u) {
        KEEL_TRY(cur.skip(1u)); // reserved
    } else {
        KEEL_TRY_ASSIGN(flags, cur.read_u8());
    }
    KEEL_TRY_ASSIGN(const u16 name_sz, cur.read_le16());
    KEEL_TRY_ASSIGN(const u16 dt_sz, cur.read_le16());
    KEEL_TRY_ASSIGN(const u16 ds_sz, cur.read_le16());

    DecodedAttribute attr(a);
    if (ver == 3u) {
        KEEL_TRY_ASSIGN(const u8 cset, cur.read_u8());
        attr.name_encoding = (cset == 1u) ? CharEncoding::Utf8 : CharEncoding::Ascii;
    }

    const usize padded_name = (ver == 1u) ? ((as<usize>(name_sz) + 7u) & ~usize{7u}) : as<usize>(name_sz);
    KEEL_TRY_ASSIGN(const ByteRef name_b, cur.read_bytes(padded_name));
    usize actual_name_len = 0u;
    while (actual_name_len < name_b.size() && name_b[actual_name_len] != 0u) ++actual_name_len;
    attr.name = String::from(StringRef(reinterpret_cast<const char*>(name_b.data()), actual_name_len), a);

    const usize padded_dt = (ver == 1u) ? ((as<usize>(dt_sz) + 7u) & ~usize{7u}) : as<usize>(dt_sz);
    KEEL_TRY_ASSIGN(const ByteRef dt_b, cur.read_bytes(padded_dt));
    KEEL_TRY_ASSIGN(attr.datatype,
                    decode_possibly_shared_datatype(reader, sb, dt_b, (flags & 0x01u) != 0u, depth, max_depth, a));

    const usize padded_ds = (ver == 1u) ? ((as<usize>(ds_sz) + 7u) & ~usize{7u}) : as<usize>(ds_sz);
    KEEL_TRY_ASSIGN(const ByteRef ds_b, cur.read_bytes(padded_ds));
    KEEL_TRY_ASSIGN(attr.dataspace,
                    decode_possibly_shared_dataspace(reader, sb, ds_b, (flags & 0x02u) != 0u, depth, max_depth, a));

    const ByteRef rem_data = cur.read_bytes(cur.remaining()).value();
    attr.raw_data.resize(rem_data.size());
    if (!rem_data.empty()) mem_copy(attr.raw_data.data(), rem_data.data(), rem_data.size());
    return attr;
}

namespace {

struct ContinuationBlock {
    Addr addr = kUndefAddr;
    u64 length = 0u;
};

Error scan_object_header_messages(const ByteReader& reader, const Superblock& sb, Addr ohdr_addr, usize depth,
                                  usize max_depth, FunctionRef<Error(u16, u8, ByteRef)> visitor, Allocator* alloc) {
    if (depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(ohdr_addr));

    u8 peek[32] = {};
    const u64 avail0 = (file_off < reader.size()) ? (reader.size() - file_off) : 0u;
    if (avail0 < 12u) return Error{ErrorCode::EndOfFile, 0};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(peek, as<usize>(min(avail0, u64{32u})))));

    ArenaTemp scratch = get_scratch(alloc);
    SmallArray<ContinuationBlock, 8> cont_queue(scratch.allocator());

    if (mem_eq(peek, "OHDR", 4u)) {
        // ====================================================================
        // Object Header Version 2 (`OHDR` + `OCHK`)
        // ====================================================================
        BinaryCursor hcur(ByteRef(peek, as<usize>(min(avail0, u64{32u}))), 4u);
        KEEL_TRY_ASSIGN(const u8 ver, hcur.read_u8());
        if (ver != 2u) return Error{ErrorCode::NotSupported, 0};
        KEEL_TRY_ASSIGN(const u8 oh_flags, hcur.read_u8());

        if ((oh_flags & 0x20u) != 0u) KEEL_TRY(hcur.skip(16u)); // 4 x u32 timestamps
        if ((oh_flags & 0x10u) != 0u) KEEL_TRY(hcur.skip(4u));  // 2 x u16 attr phase change

        const u8 chunk0_sz_width = as<u8>(1u << (oh_flags & 0x03u));
        KEEL_TRY_ASSIGN(const u64 chunk0_sz, hcur.read_uint_le(chunk0_sz_width));
        const usize prefix_len = hcur.pos();

        u64 total_chunk0 = 0u;
        const u64 rsize = reader.size();
        if (!add_u64(as<u64>(prefix_len), chunk0_sz, total_chunk0) || !add_u64(total_chunk0, 4u, total_chunk0) ||
            file_off > rsize || total_chunk0 > rsize - file_off || total_chunk0 > as<u64>(Limits<usize>::kMax)) {
            return Error{ErrorCode::EndOfFile, 0};
        }

        Array<u8> chunk0(scratch.allocator());
        chunk0.resize(as<usize>(total_chunk0));
        KEEL_TRY(reader.read_exact(file_off, chunk0.as_mut_ref()));

        const usize csum_off0 = chunk0.size() - 4u;
        if (lookup3_checksum(ByteRef(chunk0.data(), csum_off0)) != read_le32(chunk0.data() + csum_off0)) {
            return Error{ErrorCode::VerificationFailed, 0};
        }

        const bool track_msg_corder = ((oh_flags & 0x04u) != 0u);
        const usize msg_hdr_len = track_msg_corder ? 6u : 4u;

        auto parse_v2_messages = [&](ByteRef msg_region) -> Error {
            BinaryCursor mcur(msg_region);
            // Note: v2 chunks may have a 1..3 byte gap at the very end (< 4 bytes, smaller than any message header)
            while (mcur.remaining() >= msg_hdr_len) {
                KEEL_TRY_ASSIGN(const u8 mtype, mcur.read_u8());
                KEEL_TRY_ASSIGN(const u16 msize, mcur.read_le16());
                KEEL_TRY_ASSIGN(const u8 mflags, mcur.read_u8());
                if (track_msg_corder) KEEL_TRY(mcur.skip(2u));
                KEEL_TRY_ASSIGN(const ByteRef mpayload, mcur.read_bytes(msize));
                if (mtype == MsgType::kNil) continue;
                if (mtype == MsgType::kContinuation) {
                    BinaryCursor ccur(mpayload);
                    ContinuationBlock cb{};
                    KEEL_TRY_ASSIGN(cb.addr, ccur.read_addr(sb.sizeof_addr));
                    KEEL_TRY_ASSIGN(cb.length, ccur.read_len(sb.sizeof_size));
                    cont_queue.push_back(cb);
                } else {
                    KEEL_TRY(visitor(mtype, mflags, mpayload));
                }
            }
            return Error::ok();
        };

        KEEL_TRY(parse_v2_messages(ByteRef(chunk0.data() + prefix_len, as<usize>(chunk0_sz))));

        usize q_idx = 0u;
        const u64 max_cont_blocks = rsize / 8u + 1u;
        while (q_idx < cont_queue.size()) {
            if (as<u64>(q_idx) > max_cont_blocks) return Error{ErrorCode::InvalidData, 0};
            const ContinuationBlock cb = cont_queue[q_idx++];
            if (cb.length < 8u || cb.length > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::InvalidData, 0};
            KEEL_TRY_ASSIGN(const u64 c_off, sb.to_file_offset(cb.addr));
            if (c_off > rsize || cb.length > rsize - c_off) return Error{ErrorCode::EndOfFile, 0};
            Array<u8> ochk(scratch.allocator());
            ochk.resize(as<usize>(cb.length));
            KEEL_TRY(reader.read_exact(c_off, ochk.as_mut_ref()));
            if (!mem_eq(ochk.data(), "OCHK", 4u)) return Error{ErrorCode::InvalidData, 0};
            const usize csum_off = ochk.size() - 4u;
            if (lookup3_checksum(ByteRef(ochk.data(), csum_off)) != read_le32(ochk.data() + csum_off)) {
                return Error{ErrorCode::VerificationFailed, 0};
            }
            KEEL_TRY(parse_v2_messages(ByteRef(ochk.data() + 4u, csum_off - 4u)));
        }
        return Error::ok();
    }

    // ========================================================================
    // Object Header Version 1
    // ========================================================================
    BinaryCursor hcur(ByteRef(peek, 16u));
    KEEL_TRY_ASSIGN(const u8 ver, hcur.read_u8());
    if (ver != 1u) return Error{ErrorCode::InvalidData, 0};
    KEEL_TRY(hcur.skip(1u)); // reserved
    KEEL_TRY_ASSIGN(const u16 total_msgs, hcur.read_le16());
    keel::unused(total_msgs);
    KEEL_TRY_ASSIGN(const u32 ref_cnt, hcur.read_le32());
    keel::unused(ref_cnt);
    KEEL_TRY_ASSIGN(const u32 chunk0_sz, hcur.read_le32());
    const u64 rsize = reader.size();
    if (file_off + 16u > rsize || as<u64>(chunk0_sz) > rsize - (file_off + 16u)) {
        return Error{ErrorCode::EndOfFile, 0};
    }

    // Note: v1 header prefix is 12 bytes, aligned to 8-byte boundary -> 4 bytes padding -> messages start at +16!
    Array<u8> chunk0(scratch.allocator());
    chunk0.resize(chunk0_sz);
    KEEL_TRY(reader.read_exact(file_off + 16u, chunk0.as_mut_ref()));

    auto parse_v1_messages = [&](ByteRef msg_region) -> Error {
        BinaryCursor mcur(msg_region);
        while (mcur.remaining() >= 8u) {
            KEEL_TRY_ASSIGN(const u16 mtype, mcur.read_le16());
            KEEL_TRY_ASSIGN(const u16 msize, mcur.read_le16());
            KEEL_TRY_ASSIGN(const u8 mflags, mcur.read_u8());
            KEEL_TRY(mcur.skip(3u)); // reserved
            if ((msize % 8u) != 0u && msize > mcur.remaining()) return Error{ErrorCode::EndOfFile, 0};
            KEEL_TRY_ASSIGN(const ByteRef mpayload, mcur.read_bytes(msize));
            if (mtype == MsgType::kNil) continue;
            if (mtype == MsgType::kContinuation) {
                BinaryCursor ccur(mpayload);
                ContinuationBlock cb{};
                KEEL_TRY_ASSIGN(cb.addr, ccur.read_addr(sb.sizeof_addr));
                KEEL_TRY_ASSIGN(cb.length, ccur.read_len(sb.sizeof_size));
                cont_queue.push_back(cb);
            } else {
                KEEL_TRY(visitor(mtype, mflags, mpayload));
            }
        }
        return Error::ok();
    };

    KEEL_TRY(parse_v1_messages(chunk0.as_ref()));

    usize q_idx = 0u;
    const u64 max_cont_blocks = rsize / 8u + 1u;
    while (q_idx < cont_queue.size()) {
        if (as<u64>(q_idx) > max_cont_blocks) return Error{ErrorCode::InvalidData, 0};
        const ContinuationBlock cb = cont_queue[q_idx++];
        if (cb.length > as<u64>(Limits<usize>::kMax)) return Error{ErrorCode::OutOfRange, 0};
        KEEL_TRY_ASSIGN(const u64 c_off, sb.to_file_offset(cb.addr));
        if (c_off > rsize || cb.length > rsize - c_off) return Error{ErrorCode::EndOfFile, 0};
        Array<u8> cblk(scratch.allocator());
        cblk.resize(as<usize>(cb.length));
        KEEL_TRY(reader.read_exact(c_off, cblk.as_mut_ref()));
        KEEL_TRY(parse_v1_messages(cblk.as_ref()));
    }
    return Error::ok();
}

} // namespace

Result<ParsedObjectHeader> read_object_header(const ByteReader& reader, const Superblock& sb, Addr ohdr_addr,
                                              usize max_depth, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    ParsedObjectHeader oh(a);
    oh.addr = ohdr_addr;

    KEEL_TRY_ASSIGN(const u64 file_off, sb.to_file_offset(ohdr_addr));
    u8 hdr_peek[24] = {};
    const u64 avail = (file_off < reader.size()) ? (reader.size() - file_off) : 0u;
    if (avail < 12u) return Error{ErrorCode::EndOfFile, 0};
    KEEL_TRY(reader.read_exact(file_off, MutByteRef(hdr_peek, as<usize>(min(avail, u64{24u})))));

    if (mem_eq(hdr_peek, "OHDR", 4u)) {
        oh.version = 2u;
        oh.flags = hdr_peek[5];
        if ((oh.flags & 0x20u) != 0u && avail >= 22u) {
            oh.atime = read_le32(hdr_peek + 6u);
            oh.mtime = read_le32(hdr_peek + 10u);
            oh.ctime = read_le32(hdr_peek + 14u);
            oh.btime = read_le32(hdr_peek + 18u);
        }
    } else {
        oh.version = 1u;
        oh.ref_count = read_le32(hdr_peek + 4u);
    }

    KEEL_TRY(scan_object_header_messages(
        reader, sb, ohdr_addr, 0u, max_depth,
        [&](u16 mtype, u8 mflags, ByteRef mpayload) -> Error {
            const bool is_shared = ((mflags & 0x02u) != 0u);
            switch (mtype) {
                case MsgType::kDataspace: {
                    KEEL_TRY_ASSIGN(oh.dataspace, decode_possibly_shared_dataspace(reader, sb, mpayload, is_shared, 0u,
                                                                                   max_depth, a));
                    oh.has_dataspace = true;
                    return Error::ok();
                }
                case MsgType::kDatatype: {
                    KEEL_TRY_ASSIGN(oh.datatype,
                                    decode_possibly_shared_datatype(reader, sb, mpayload, is_shared, 0u, max_depth, a));
                    oh.has_datatype = true;
                    return Error::ok();
                }
                case MsgType::kFillValueOld:
                    return parse_fill_value_message(mpayload, true, oh);
                case MsgType::kFillValue: {
                    if (is_shared) {
                        ArenaTemp scratch = get_scratch(a);
                        KEEL_TRY_ASSIGN(Array<u8> raw,
                                        resolve_shared_message_bytes(reader, sb, mpayload, MsgType::kFillValue, 0u,
                                                                     max_depth, scratch.allocator()));
                        return parse_fill_value_message(raw.as_ref(), false, oh);
                    }
                    return parse_fill_value_message(mpayload, false, oh);
                }
                case MsgType::kDataLayout:
                    oh.has_layout = true;
                    return parse_layout_message(mpayload, sb, oh.layout);
                case MsgType::kFilterPipeline: {
                    oh.has_filters = true;
                    if (is_shared) {
                        ArenaTemp scratch = get_scratch(a);
                        KEEL_TRY_ASSIGN(Array<u8> raw,
                                        resolve_shared_message_bytes(reader, sb, mpayload, MsgType::kFilterPipeline, 0u,
                                                                     max_depth, scratch.allocator()));
                        return parse_filter_pipeline_message(raw.as_ref(), oh.filters);
                    }
                    return parse_filter_pipeline_message(mpayload, oh.filters);
                }
                case MsgType::kSymbolTable: {
                    BinaryCursor c(mpayload);
                    KEEL_TRY_ASSIGN(oh.symbol_table.btree_addr, c.read_addr(sb.sizeof_addr));
                    KEEL_TRY_ASSIGN(oh.symbol_table.local_heap_addr, c.read_addr(sb.sizeof_addr));
                    oh.has_symbol_table = true;
                    return Error::ok();
                }
                case MsgType::kLinkInfo: {
                    BinaryCursor c(mpayload);
                    KEEL_TRY_ASSIGN(const u8 lver, c.read_u8());
                    if (lver != 0u) return Error{ErrorCode::NotSupported, 0};
                    KEEL_TRY_ASSIGN(const u8 lflags, c.read_u8());
                    oh.link_info.track_creation_order = ((lflags & 0x01u) != 0u);
                    oh.link_info.index_creation_order = ((lflags & 0x02u) != 0u);
                    if (oh.link_info.track_creation_order) {
                        KEEL_TRY_ASSIGN(const u64 mc, c.read_le64());
                        oh.link_info.max_creation_index = bit_cast<i64>(mc);
                    }
                    KEEL_TRY_ASSIGN(oh.link_info.fractal_heap_addr, c.read_addr(sb.sizeof_addr));
                    KEEL_TRY_ASSIGN(oh.link_info.name_btree_v2_addr, c.read_addr(sb.sizeof_addr));
                    if (oh.link_info.index_creation_order) {
                        KEEL_TRY_ASSIGN(oh.link_info.order_btree_v2_addr, c.read_addr(sb.sizeof_addr));
                    }
                    oh.has_link_info = true;
                    return Error::ok();
                }
                case MsgType::kLink: {
                    KEEL_TRY_ASSIGN(LinkInfo li, decode_link_message(mpayload, sb, a));
                    oh.compact_links.push_back(keel::move(li));
                    return Error::ok();
                }
                case MsgType::kGroupInfo: {
                    BinaryCursor c(mpayload);
                    KEEL_TRY_ASSIGN(const u8 gver, c.read_u8());
                    if (gver != 0u) return Error{ErrorCode::NotSupported, 0};
                    KEEL_TRY_ASSIGN(const u8 gflags, c.read_u8());
                    if ((gflags & 0x01u) != 0u) {
                        KEEL_TRY_ASSIGN(oh.max_compact_links, c.read_le16());
                        KEEL_TRY_ASSIGN(oh.min_dense_links, c.read_le16());
                    }
                    oh.has_group_info = true;
                    return Error::ok();
                }
                case MsgType::kAttribute: {
                    if (is_shared) {
                        ArenaTemp scratch = get_scratch(a);
                        KEEL_TRY_ASSIGN(Array<u8> raw,
                                        resolve_shared_message_bytes(reader, sb, mpayload, MsgType::kAttribute, 0u,
                                                                     max_depth, scratch.allocator()));
                        KEEL_TRY_ASSIGN(DecodedAttribute da,
                                        decode_attribute_message(reader, sb, raw.as_ref(), 0u, max_depth, a));
                        oh.compact_attrs.push_back(keel::move(da));
                        return Error::ok();
                    }
                    KEEL_TRY_ASSIGN(DecodedAttribute da,
                                    decode_attribute_message(reader, sb, mpayload, 0u, max_depth, a));
                    oh.compact_attrs.push_back(keel::move(da));
                    return Error::ok();
                }
                case MsgType::kAttributeInfo: {
                    BinaryCursor c(mpayload);
                    KEEL_TRY_ASSIGN(const u8 aver, c.read_u8());
                    if (aver != 0u) return Error{ErrorCode::NotSupported, 0};
                    KEEL_TRY_ASSIGN(const u8 aflags, c.read_u8());
                    oh.attr_info.track_creation_order = ((aflags & 0x01u) != 0u);
                    oh.attr_info.index_creation_order = ((aflags & 0x02u) != 0u);
                    if (oh.attr_info.track_creation_order) {
                        KEEL_TRY_ASSIGN(oh.attr_info.max_creation_index, c.read_le16());
                    }
                    KEEL_TRY_ASSIGN(oh.attr_info.fractal_heap_addr, c.read_addr(sb.sizeof_addr));
                    KEEL_TRY_ASSIGN(oh.attr_info.name_btree_v2_addr, c.read_addr(sb.sizeof_addr));
                    if (oh.attr_info.index_creation_order) {
                        KEEL_TRY_ASSIGN(oh.attr_info.order_btree_v2_addr, c.read_addr(sb.sizeof_addr));
                    }
                    oh.has_attr_info = true;
                    return Error::ok();
                }
                case MsgType::kExternalFiles:
                    return parse_external_files_message(reader, sb, mpayload, oh, a);
                case MsgType::kObjectComment: {
                    usize len = 0u;
                    while (len < mpayload.size() && mpayload[len] != 0u) ++len;
                    oh.comment = String::from(StringRef(reinterpret_cast<const char*>(mpayload.data()), len), a);
                    return Error::ok();
                }
                case MsgType::kModTime: {
                    if (mpayload.size() >= 8u) {
                        oh.mtime = read_le32(mpayload.data() + 4u);
                    }
                    return Error::ok();
                }
                case MsgType::kRefCount: {
                    if (mpayload.size() >= 5u) {
                        oh.ref_count = read_le32(mpayload.data() + 1u);
                    }
                    return Error::ok();
                }
                default:
                    return Error::ok();
            }
        },
        a));

    // Trim Layout v4 trailing element-size dimension if present (`chunk_dims.size() == dataspace.rank() + 1`)
    if (oh.has_layout && oh.layout.layout_class == LayoutClass::Chunked && oh.has_dataspace &&
        oh.layout.chunk_dims.size() == oh.dataspace.rank() + 1u) {
        oh.layout.chunk_dims.resize(oh.dataspace.rank());
    }

    return oh;
}

} // namespace keel::hdf5::detail
