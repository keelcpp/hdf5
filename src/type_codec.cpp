#include "internal/type_codec.h"

namespace keel::hdf5::detail {

namespace {

[[nodiscard]] Result<String> read_null_term_string(BinaryCursor& cur, bool pad8, Allocator* alloc) {
    const usize start_pos = cur.pos();
    const ByteRef all = cur.full_bytes();
    usize nul_pos = start_pos;
    while (nul_pos < all.size() && all[nul_pos] != 0u) {
        ++nul_pos;
    }
    if (nul_pos >= all.size()) {
        return Error{ErrorCode::EndOfFile, 0};
    }
    const usize str_len = nul_pos - start_pos;
    String out = String::from(StringRef(reinterpret_cast<const char*>(all.data() + start_pos), str_len), alloc);

    usize consume = str_len + 1u;
    if (pad8) {
        const usize rem = consume % 8u;
        if (rem != 0u) consume += (8u - rem);
    }
    KEEL_TRY(cur.skip(consume));
    return out;
}

void write_null_term_string(BinaryBuilder& bb, StringRef s, bool pad8) {
    bb.write_str(s);
    bb.write_u8(0u);
    if (pad8) {
        const usize written = s.size() + 1u;
        const usize rem = written % 8u;
        if (rem != 0u) bb.write_zeros(8u - rem);
    }
}

Error encode_datatype_into(const Datatype& dt, u8 sizeof_addr, bool use_v3, BinaryBuilder& bb) {
    const u32 disk_sz = on_disk_type_size(dt, sizeof_addr);

    switch (dt.kind) {
        case TypeClass::FixedPoint: {
            u8 bf0 = (dt.fixed.endian == Endian::Big) ? 0x01u : 0x00u;
            if (dt.fixed.lo_pad) bf0 |= 0x02u;
            if (dt.fixed.hi_pad) bf0 |= 0x04u;
            if (dt.fixed.is_signed) bf0 |= 0x08u;
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::FixedPoint)));
            bb.write_u8(bf0);
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            bb.write_le16(dt.fixed.bit_offset);
            bb.write_le16((dt.fixed.bit_precision == 0u) ? as<u16>(disk_sz * 8u) : dt.fixed.bit_precision);
            return Error::ok();
        }
        case TypeClass::FloatingPoint: {
            // Bit 0 + Bit 6: endianness; Bits 4..5: mantissa normalization = 2 (H5T_NORM_IMPLIED -> 0x20)
            u8 bf0 = 0x20u;
            if (dt.flt.endian == Endian::Big) bf0 |= 0x01u;
            else if (dt.flt.endian == Endian::Vax) bf0 |= 0x41u;
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::FloatingPoint)));
            bb.write_u8(bf0);
            bb.write_u8(dt.flt.sign_location);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            bb.write_le16(dt.flt.bit_offset);
            bb.write_le16(dt.flt.bit_precision);
            bb.write_u8(dt.flt.exp_location);
            bb.write_u8(dt.flt.exp_size);
            bb.write_u8(dt.flt.mant_location);
            bb.write_u8(dt.flt.mant_size);
            bb.write_le32(dt.flt.exp_bias);
            return Error::ok();
        }
        case TypeClass::Time: {
            const u8 bf0 = (dt.fixed.endian == Endian::Big) ? 0x01u : 0x00u;
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::Time)));
            bb.write_u8(bf0);
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            bb.write_le16((dt.fixed.bit_precision == 0u) ? as<u16>(disk_sz * 8u) : dt.fixed.bit_precision);
            return Error::ok();
        }
        case TypeClass::String: {
            const u8 pad_bits = to_underlying(dt.str.pad) & 0x0Fu;
            const u8 cset_bits = as<u8>((to_underlying(dt.str.encoding) & 0x0Fu) << 4u);
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::String)));
            bb.write_u8(as<u8>(pad_bits | cset_bits));
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            return Error::ok();
        }
        case TypeClass::Bitfield: {
            u8 bf0 = (dt.fixed.endian == Endian::Big) ? 0x01u : 0x00u;
            if (dt.fixed.lo_pad) bf0 |= 0x02u;
            if (dt.fixed.hi_pad) bf0 |= 0x04u;
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::Bitfield)));
            bb.write_u8(bf0);
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            bb.write_le16(dt.fixed.bit_offset);
            bb.write_le16((dt.fixed.bit_precision == 0u) ? as<u16>(disk_sz * 8u) : dt.fixed.bit_precision);
            return Error::ok();
        }
        case TypeClass::Opaque: {
            if (dt.opaque_tag.size() > 255u) return Error{ErrorCode::InvalidArgument, 0};
            const usize tag_len = dt.opaque_tag.size();
            const usize padded_tag = (tag_len == 0u) ? 0u : ((tag_len + 7u) & ~usize{7u});
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::Opaque)));
            bb.write_u8(as<u8>(padded_tag));
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            if (padded_tag > 0u) {
                bb.write_str(dt.opaque_tag.as_ref());
                bb.write_zeros(padded_tag - tag_len);
            }
            return Error::ok();
        }
        case TypeClass::Compound: {
            if (dt.members.size() > 0xFFFFu) return Error{ErrorCode::OutOfRange, 0};
            const u16 nmem = as<u16>(dt.members.size());
            const u8 ver = use_v3 ? 3u : 1u;
            bb.write_u8(as<u8>((ver << 4u) | to_underlying(TypeClass::Compound)));
            bb.write_u8(as<u8>(nmem & 0xFFu));
            bb.write_u8(as<u8>((nmem >> 8u) & 0xFFu));
            bb.write_u8(0u);
            bb.write_le32(disk_sz);

            const u8 off_width = min_uint_bytes_exact(disk_sz);
            for (usize i = 0u; i < dt.members.size(); ++i) {
                const CompoundMember& m = dt.members[i];
                if (!m.type) return Error{ErrorCode::InvalidArgument, 0};
                if (ver >= 3u) {
                    write_null_term_string(bb, m.name.as_ref(), false);
                    bb.write_uint_le(m.byte_offset, off_width);
                    KEEL_TRY(encode_datatype_into(*m.type, sizeof_addr, true, bb));
                } else {
                    write_null_term_string(bb, m.name.as_ref(), true);
                    bb.write_le32(m.byte_offset);
                    if (m.type->kind == TypeClass::Array && m.type->base_type && m.type->array_dims.size() <= 4u) {
                        bb.write_u8(as<u8>(m.type->array_dims.size()));
                        bb.write_zeros(3u);
                        bb.write_le32(0u); // dimension permutation
                        bb.write_le32(0u); // reserved
                        for (usize d = 0u; d < 4u; ++d) {
                            const u32 dim_v = (d < m.type->array_dims.size()) ? saturate<u32>(m.type->array_dims[d]) : 0u;
                            bb.write_le32(dim_v);
                        }
                        KEEL_TRY(encode_datatype_into(*m.type->base_type, sizeof_addr, false, bb));
                    } else {
                        bb.write_zeros(28u); // ndims=0 + 3B + perm(4B) + res(4B) + 4*dim(16B)
                        KEEL_TRY(encode_datatype_into(*m.type, sizeof_addr, false, bb));
                    }
                }
            }
            return Error::ok();
        }
        case TypeClass::Reference: {
            const u8 rtype = (dt.ref_kind == RefType::DatasetRegion1) ? 1u : 0u;
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::Reference)));
            bb.write_u8(rtype);
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            return Error::ok();
        }
        case TypeClass::Enum: {
            if (!dt.base_type || dt.enum_members.size() > 0xFFFFu) return Error{ErrorCode::InvalidArgument, 0};
            const u16 nmem = as<u16>(dt.enum_members.size());
            const u8 ver = use_v3 ? 3u : 1u;
            bb.write_u8(as<u8>((ver << 4u) | to_underlying(TypeClass::Enum)));
            bb.write_u8(as<u8>(nmem & 0xFFu));
            bb.write_u8(as<u8>((nmem >> 8u) & 0xFFu));
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            KEEL_TRY(encode_datatype_into(*dt.base_type, sizeof_addr, use_v3, bb));
            for (usize i = 0u; i < dt.enum_members.size(); ++i) {
                write_null_term_string(bb, dt.enum_members[i].name.as_ref(), !use_v3);
            }
            for (usize i = 0u; i < dt.enum_members.size(); ++i) {
                if (dt.enum_members[i].raw_value.size() != as<usize>(disk_sz)) {
                    return Error{ErrorCode::InvalidArgument, 0};
                }
                bb.write_bytes(dt.enum_members[i].raw_value.as_ref());
            }
            return Error::ok();
        }
        case TypeClass::VarLen: {
            if (!dt.base_type) return Error{ErrorCode::InvalidArgument, 0};
            const u8 vl_type = dt.str.is_vlen ? 1u : 0u;
            const u8 pad_bits = dt.str.is_vlen ? as<u8>((to_underlying(dt.str.pad) & 0x0Fu) << 4u) : 0u;
            const u8 cset_bits = dt.str.is_vlen ? to_underlying(dt.str.encoding) & 0x0Fu : 0u;
            bb.write_u8(as<u8>((1u << 4u) | to_underlying(TypeClass::VarLen)));
            bb.write_u8(as<u8>(vl_type | pad_bits));
            bb.write_u8(cset_bits);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            KEEL_TRY(encode_datatype_into(*dt.base_type, sizeof_addr, use_v3, bb));
            return Error::ok();
        }
        case TypeClass::Array: {
            if (!dt.base_type || dt.array_dims.empty() || dt.array_dims.size() > kMaxRank) {
                return Error{ErrorCode::InvalidArgument, 0};
            }
            const u8 ver = use_v3 ? 3u : 2u;
            bb.write_u8(as<u8>((ver << 4u) | to_underlying(TypeClass::Array)));
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_u8(0u);
            bb.write_le32(disk_sz);
            bb.write_u8(as<u8>(dt.array_dims.size()));
            if (ver == 2u) bb.write_zeros(3u);
            for (usize d = 0u; d < dt.array_dims.size(); ++d) {
                bb.write_le32(saturate<u32>(dt.array_dims[d]));
            }
            if (ver == 2u) {
                for (usize d = 0u; d < dt.array_dims.size(); ++d) {
                    bb.write_le32(as<u32>(d));
                }
            }
            KEEL_TRY(encode_datatype_into(*dt.base_type, sizeof_addr, use_v3, bb));
            return Error::ok();
        }
    }
    return Error{ErrorCode::NotSupported, 0};
}

} // namespace

Result<Datatype> decode_datatype(BinaryCursor& cur, u8 sizeof_addr, usize depth, usize max_depth, Allocator* alloc) {
    if (depth > max_depth) return Error{ErrorCode::OutOfRange, 0};
    Allocator* a = resolve_alloc(alloc);

    KEEL_TRY_ASSIGN(const u8 cls_ver, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 bf0, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 bf1, cur.read_u8());
    KEEL_TRY_ASSIGN(const u8 bf2, cur.read_u8());
    KEEL_TRY_ASSIGN(const u32 size_bytes, cur.read_le32());

    const u8 ver = as<u8>((cls_ver >> 4u) & 0x0Fu);
    const u8 cls_raw = as<u8>(cls_ver & 0x0Fu);
    if (ver == 0u || ver > 4u || cls_raw > 10u) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const u32 bf = as<u32>(bf0) | (as<u32>(bf1) << 8u) | (as<u32>(bf2) << 16u);
    Datatype dt(a);
    dt.kind = from_underlying<TypeClass>(cls_raw);
    dt.byte_size = size_bytes;

    switch (dt.kind) {
        case TypeClass::FixedPoint: {
            KEEL_TRY_ASSIGN(dt.fixed.bit_offset, cur.read_le16());
            KEEL_TRY_ASSIGN(dt.fixed.bit_precision, cur.read_le16());
            dt.fixed.endian = ((bf0 & 0x01u) != 0u) ? Endian::Big : Endian::Little;
            dt.fixed.lo_pad = ((bf0 & 0x02u) != 0u);
            dt.fixed.hi_pad = ((bf0 & 0x04u) != 0u);
            dt.fixed.is_signed = ((bf0 & 0x08u) != 0u);
            return dt;
        }
        case TypeClass::FloatingPoint: {
            KEEL_TRY_ASSIGN(dt.flt.bit_offset, cur.read_le16());
            KEEL_TRY_ASSIGN(dt.flt.bit_precision, cur.read_le16());
            KEEL_TRY_ASSIGN(dt.flt.exp_location, cur.read_u8());
            KEEL_TRY_ASSIGN(dt.flt.exp_size, cur.read_u8());
            KEEL_TRY_ASSIGN(dt.flt.mant_location, cur.read_u8());
            KEEL_TRY_ASSIGN(dt.flt.mant_size, cur.read_u8());
            KEEL_TRY_ASSIGN(dt.flt.exp_bias, cur.read_le32());
            dt.flt.sign_location = bf1;
            const u8 ord = as<u8>((bf0 & 0x01u) | ((bf0 >> 5u) & 0x02u));
            if (ord == 0u) dt.flt.endian = Endian::Little;
            else if (ord == 1u) dt.flt.endian = Endian::Big;
            else dt.flt.endian = Endian::Vax;
            return dt;
        }
        case TypeClass::Time: {
            KEEL_TRY_ASSIGN(dt.fixed.bit_precision, cur.read_le16());
            dt.fixed.endian = ((bf0 & 0x01u) != 0u) ? Endian::Big : Endian::Little;
            return dt;
        }
        case TypeClass::String: {
            const u8 pad_id = as<u8>(bf0 & 0x0Fu);
            const u8 cset_id = as<u8>((bf0 >> 4u) & 0x0Fu);
            if (pad_id > 2u || cset_id > 1u) return Error{ErrorCode::InvalidData, 0};
            dt.str.pad = from_underlying<StringPad>(pad_id);
            dt.str.encoding = from_underlying<CharEncoding>(cset_id);
            dt.str.is_vlen = false;
            return dt;
        }
        case TypeClass::Bitfield: {
            KEEL_TRY_ASSIGN(dt.fixed.bit_offset, cur.read_le16());
            KEEL_TRY_ASSIGN(dt.fixed.bit_precision, cur.read_le16());
            dt.fixed.endian = ((bf0 & 0x01u) != 0u) ? Endian::Big : Endian::Little;
            dt.fixed.lo_pad = ((bf0 & 0x02u) != 0u);
            dt.fixed.hi_pad = ((bf0 & 0x04u) != 0u);
            dt.fixed.is_signed = false;
            return dt;
        }
        case TypeClass::Opaque: {
            const usize tag_bytes = as<usize>(bf0);
            KEEL_TRY_ASSIGN(const ByteRef raw_tag, cur.read_bytes(tag_bytes));
            usize actual_len = 0u;
            while (actual_len < raw_tag.size() && raw_tag[actual_len] != 0u) ++actual_len;
            dt.opaque_tag = String::from(StringRef(reinterpret_cast<const char*>(raw_tag.data()), actual_len), a);
            return dt;
        }
        case TypeClass::Compound: {
            const usize nmem = as<usize>(bf & 0xFFFFu);
            dt.members.reserve(nmem);
            const u8 off_width = min_uint_bytes_exact(size_bytes);
            for (usize i = 0u; i < nmem; ++i) {
                CompoundMember cm(a);
                if (ver == 1u) {
                    KEEL_TRY_ASSIGN(cm.name, read_null_term_string(cur, true, a));
                    KEEL_TRY_ASSIGN(cm.byte_offset, cur.read_le32());
                    KEEL_TRY_ASSIGN(const u8 ndims, cur.read_u8());
                    KEEL_TRY(cur.skip(3u + 4u + 4u)); // reserved + perm + reserved
                    u64 arr_dims[4] = {};
                    for (usize d = 0u; d < 4u; ++d) {
                        KEEL_TRY_ASSIGN(const u32 dv, cur.read_le32());
                        arr_dims[d] = dv;
                    }
                    KEEL_TRY_ASSIGN(Datatype elem_dt, decode_datatype(cur, sizeof_addr, depth + 1u, max_depth, a));
                    if (ndims > 0u) {
                        if (ndims > 4u) return Error{ErrorCode::InvalidData, 0};
                        Datatype wrapped = Datatype::array_type(keel::move(elem_dt), ArrayRef<u64>(arr_dims, ndims), a);
                        cm.type = make_unique_in<Datatype>(a, keel::move(wrapped));
                    } else {
                        cm.type = make_unique_in<Datatype>(a, keel::move(elem_dt));
                    }
                } else if (ver == 2u) {
                    KEEL_TRY_ASSIGN(cm.name, read_null_term_string(cur, true, a));
                    KEEL_TRY_ASSIGN(cm.byte_offset, cur.read_le32());
                    KEEL_TRY_ASSIGN(Datatype elem_dt, decode_datatype(cur, sizeof_addr, depth + 1u, max_depth, a));
                    cm.type = make_unique_in<Datatype>(a, keel::move(elem_dt));
                } else {
                    KEEL_TRY_ASSIGN(cm.name, read_null_term_string(cur, false, a));
                    KEEL_TRY_ASSIGN(const u64 off64, cur.read_uint_le(off_width));
                    cm.byte_offset = saturate<u32>(off64);
                    KEEL_TRY_ASSIGN(Datatype elem_dt, decode_datatype(cur, sizeof_addr, depth + 1u, max_depth, a));
                    cm.type = make_unique_in<Datatype>(a, keel::move(elem_dt));
                }
                u64 end_off = 0u;
                if (!cm.type || !add_u64(cm.byte_offset, cm.type->byte_size, end_off) || end_off > size_bytes) {
                    return Error{ErrorCode::InvalidData, 0};
                }
                dt.members.push_back(keel::move(cm));
            }
            return dt;
        }
        case TypeClass::Reference: {
            const u8 rtype = as<u8>(bf0 & 0x0Fu);
            if (rtype == 0u) {
                dt.ref_kind = RefType::Object1;
                dt.byte_size = 8u; // Normalized in-memory ObjectRef size (u64)
            } else if (rtype == 1u) {
                dt.ref_kind = RefType::DatasetRegion1;
                dt.byte_size = 12u;
            } else {
                dt.ref_kind = RefType::Object2;
            }
            if (ver == 4u && cur.remaining() >= 2u) {
                // HDF5 1.12+ v4 reference carries 2-byte version/type info if extended
            }
            keel::unused(sizeof_addr);
            return dt;
        }
        case TypeClass::Enum: {
            const usize nmem = as<usize>(bf & 0xFFFFu);
            KEEL_TRY_ASSIGN(Datatype base_dt, decode_datatype(cur, sizeof_addr, depth + 1u, max_depth, a));
            dt.fixed = base_dt.fixed;
            dt.base_type = make_unique_in<Datatype>(a, keel::move(base_dt));
            dt.enum_members.reserve(nmem);
            for (usize i = 0u; i < nmem; ++i) {
                EnumMember em(a);
                KEEL_TRY_ASSIGN(em.name, read_null_term_string(cur, ver < 3u, a));
                dt.enum_members.push_back(keel::move(em));
            }
            for (usize i = 0u; i < nmem; ++i) {
                KEEL_TRY_ASSIGN(const ByteRef val_b, cur.read_bytes(as<usize>(size_bytes)));
                dt.enum_members[i].raw_value.resize(val_b.size());
                if (!val_b.empty()) mem_copy(dt.enum_members[i].raw_value.data(), val_b.data(), val_b.size());
            }
            return dt;
        }
        case TypeClass::VarLen: {
            const u8 vl_type = as<u8>(bf0 & 0x0Fu);
            const u8 pad_id = as<u8>((bf0 >> 4u) & 0x0Fu);
            const u8 cset_id = as<u8>(bf1 & 0x0Fu);
            dt.str.is_vlen = (vl_type == 1u);
            if (dt.str.is_vlen) {
                if (pad_id <= 2u) dt.str.pad = from_underlying<StringPad>(pad_id);
                if (cset_id <= 1u) dt.str.encoding = from_underlying<CharEncoding>(cset_id);
            }
            dt.byte_size = 16u; // Normalized runtime VLenElement descriptor size
            KEEL_TRY_ASSIGN(Datatype base_dt, decode_datatype(cur, sizeof_addr, depth + 1u, max_depth, a));
            dt.base_type = make_unique_in<Datatype>(a, keel::move(base_dt));
            return dt;
        }
        case TypeClass::Array: {
            KEEL_TRY_ASSIGN(const u8 ndims, cur.read_u8());
            if (ndims == 0u || ndims > kMaxRank) return Error{ErrorCode::InvalidData, 0};
            if (ver == 2u) KEEL_TRY(cur.skip(3u));
            dt.array_dims.resize(ndims);
            for (u8 d = 0u; d < ndims; ++d) {
                KEEL_TRY_ASSIGN(const u32 dv, cur.read_le32());
                dt.array_dims[d] = dv;
            }
            if (ver == 2u) {
                KEEL_TRY(cur.skip(as<usize>(ndims) * 4u)); // Skip unused permutation indices
            }
            KEEL_TRY_ASSIGN(Datatype base_dt, decode_datatype(cur, sizeof_addr, depth + 1u, max_depth, a));
            dt.base_type = make_unique_in<Datatype>(a, keel::move(base_dt));
            return dt;
        }
    }
    return Error{ErrorCode::InvalidData, 0};
}

Result<Datatype> decode_datatype_bytes(ByteRef bytes, u8 sizeof_addr, usize max_depth, Allocator* alloc) {
    BinaryCursor cur(bytes);
    return decode_datatype(cur, sizeof_addr, 0u, max_depth, alloc);
}

Result<Array<u8>> encode_datatype(const Datatype& dt, u8 sizeof_addr, bool use_v3, Allocator* alloc) {
    BinaryBuilder bb(alloc);
    KEEL_TRY(encode_datatype_into(dt, sizeof_addr, use_v3, bb));
    return bb.take();
}

} // namespace keel::hdf5::detail
