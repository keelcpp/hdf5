#include "keel/hdf5/file.h"

#include "internal/binary_io.h"
#include "internal/file_state.h"
#include "internal/type_codec.h"
#include "internal/writer_core.h"
#include "keel/arena.h"

namespace keel::hdf5 {

namespace detail {

namespace {

[[nodiscard]] bool attribute_msg_has_name(const ByteReader& reader, const Superblock& sb, ByteRef payload,
                                          usize max_depth, StringRef target_name, Allocator* scratch_alloc) noexcept {
    auto res = decode_attribute_message(reader, sb, payload, 0u, max_depth, scratch_alloc);
    return res.is_ok() && res.value().name.as_ref() == target_name;
}

} // namespace

Result<Pair<Datatype, Dataspace>> create_object_attribute(FileState& st, Addr obj_addr, StringRef attr_name,
                                                          const Datatype& type, const Dataspace& space,
                                                          const AttributeCreateProps& acpl, Allocator* alloc) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (attr_name.empty() || obj_addr == kUndefAddr) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = resolve_alloc(alloc ? alloc : st.alloc);
    ArenaTemp scratch = get_scratch(a);

    KEEL_TRY_ASSIGN(ParsedObjectHeader oh,
                    read_object_header(st.reader(), st.sb, obj_addr, st.fapl.max_nesting_depth, st.alloc));
    KEEL_TRY_ASSIGN(Array<DecodedAttribute> attrs,
                    st.read_all_attributes(obj_addr, IndexField::CreationOrder, IterOrder::Increasing, st.alloc));
    for (usize i = 0u; i < attrs.size(); ++i) {
        if (attrs[i].name.as_ref() == attr_name) return Error{ErrorCode::AlreadyExists, 0};
    }

    const auto numel = space.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    const u32 disk_sz = on_disk_type_size(type, st.sb.sizeof_addr);
    usize raw_len = 0u;
    if (*numel > as<u64>(Limits<usize>::kMax) || !mul_usize(as<usize>(*numel), as<usize>(disk_sz), raw_len)) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    Array<u8> init_raw(scratch.allocator());
    const u8 fill_b = (type.kind == TypeClass::Reference && type.ref_kind == RefType::Object1) ? 0xFFu : 0x00u;
    init_raw.resize(raw_len, fill_b);

    const bool use_v3 =
        (oh.version >= 2u) || (acpl.char_encoding == CharEncoding::Utf8) || (type.str.encoding == CharEncoding::Utf8);

    if (oh.has_attr_info && oh.attr_info.fractal_heap_addr != kUndefAddr) {
        Array<RawOhMessage> to_add(st.alloc);
        to_add.reserve(attrs.size() + 1u);
        for (usize i = 0u; i < attrs.size(); ++i) {
            const bool v3_i = (oh.version >= 2u) || (attrs[i].name_encoding == CharEncoding::Utf8);
            KEEL_TRY_ASSIGN(Array<u8> enc_i,
                            encode_attribute_message(attrs[i].name.as_ref(), attrs[i].name_encoding, attrs[i].datatype,
                                                     attrs[i].dataspace, attrs[i].raw_data.as_ref(), st.sb, v3_i,
                                                     st.alloc));
            to_add.push_back(RawOhMessage(MsgType::kAttribute, 0u, keel::move(enc_i)));
        }
        KEEL_TRY_ASSIGN(Array<u8> enc_new,
                        encode_attribute_message(attr_name, acpl.char_encoding, type, space, init_raw.as_ref(), st.sb,
                                                 use_v3, st.alloc));
        to_add.push_back(RawOhMessage(MsgType::kAttribute, 0u, keel::move(enc_new)));
        KEEL_TRY(modify_object_header(
            st, obj_addr,
            [](u16 mt, ByteRef) noexcept { return mt == MsgType::kAttribute || mt == MsgType::kAttributeInfo; },
            to_add.as_ref()));
    } else {
        KEEL_TRY_ASSIGN(Array<u8> enc_new,
                        encode_attribute_message(attr_name, acpl.char_encoding, type, space, init_raw.as_ref(), st.sb,
                                                 use_v3, st.alloc));
        const RawOhMessage msg(MsgType::kAttribute, 0u, keel::move(enc_new));
        KEEL_TRY(modify_object_header(
            st, obj_addr, [](u16, ByteRef) noexcept { return false; }, ArrayRef<RawOhMessage>(&msg, 1u)));
    }

    return make_pair(type.clone(a), space.clone(a));
}

Error write_object_attribute_raw(FileState& st, Addr obj_addr, StringRef attr_name, ByteRef raw_bytes) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};

    KEEL_TRY_ASSIGN(ParsedObjectHeader oh,
                    read_object_header(st.reader(), st.sb, obj_addr, st.fapl.max_nesting_depth, st.alloc));
    KEEL_TRY_ASSIGN(Array<DecodedAttribute> attrs,
                    st.read_all_attributes(obj_addr, IndexField::CreationOrder, IterOrder::Increasing, st.alloc));

    usize found_idx = Limits<usize>::kMax;
    for (usize i = 0u; i < attrs.size(); ++i) {
        if (attrs[i].name.as_ref() == attr_name) {
            found_idx = i;
            break;
        }
    }
    if (found_idx == Limits<usize>::kMax) return Error{ErrorCode::NotFound, 0};

    const DecodedAttribute& target = attrs[found_idx];
    const auto numel = target.dataspace.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    const u32 disk_sz = on_disk_type_size(target.datatype, st.sb.sizeof_addr);
    usize expected = 0u;
    if (!mul_usize(as<usize>(*numel), as<usize>(disk_sz), expected) || raw_bytes.size() != expected) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    if (oh.has_attr_info && oh.attr_info.fractal_heap_addr != kUndefAddr) {
        Array<RawOhMessage> to_add(st.alloc);
        to_add.reserve(attrs.size());
        for (usize i = 0u; i < attrs.size(); ++i) {
            const ByteRef pay = (i == found_idx) ? raw_bytes : attrs[i].raw_data.as_ref();
            const bool v3_i = (oh.version >= 2u) || (attrs[i].name_encoding == CharEncoding::Utf8);
            KEEL_TRY_ASSIGN(Array<u8> enc_i,
                            encode_attribute_message(attrs[i].name.as_ref(), attrs[i].name_encoding, attrs[i].datatype,
                                                     attrs[i].dataspace, pay, st.sb, v3_i, st.alloc));
            to_add.push_back(RawOhMessage(MsgType::kAttribute, 0u, keel::move(enc_i)));
        }
        return modify_object_header(
            st, obj_addr,
            [](u16 mt, ByteRef) noexcept { return mt == MsgType::kAttribute || mt == MsgType::kAttributeInfo; },
            to_add.as_ref());
    }

    const bool use_v3 = (oh.version >= 2u) || (target.name_encoding == CharEncoding::Utf8) ||
                        (target.datatype.str.encoding == CharEncoding::Utf8);
    KEEL_TRY_ASSIGN(Array<u8> enc_updated,
                    encode_attribute_message(target.name.as_ref(), target.name_encoding, target.datatype,
                                             target.dataspace, raw_bytes, st.sb, use_v3, st.alloc));
    const RawOhMessage msg(MsgType::kAttribute, 0u, keel::move(enc_updated));
    return modify_object_header(
        st, obj_addr,
        [&](u16 mt, ByteRef mp) noexcept {
            if (mt != MsgType::kAttribute) return false;
            return attribute_msg_has_name(st.reader(), st.sb, mp, st.fapl.max_nesting_depth, attr_name, st.alloc);
        },
        ArrayRef<RawOhMessage>(&msg, 1u));
}

Error delete_object_attribute(FileState& st, Addr obj_addr, StringRef attr_name) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};

    KEEL_TRY_ASSIGN(ParsedObjectHeader oh,
                    read_object_header(st.reader(), st.sb, obj_addr, st.fapl.max_nesting_depth, st.alloc));
    KEEL_TRY_ASSIGN(Array<DecodedAttribute> attrs,
                    st.read_all_attributes(obj_addr, IndexField::CreationOrder, IterOrder::Increasing, st.alloc));

    bool exists = false;
    for (usize i = 0u; i < attrs.size(); ++i) {
        if (attrs[i].name.as_ref() == attr_name) {
            exists = true;
            break;
        }
    }
    if (!exists) return Error{ErrorCode::NotFound, 0};

    if (oh.has_attr_info && oh.attr_info.fractal_heap_addr != kUndefAddr) {
        Array<RawOhMessage> to_add(st.alloc);
        for (usize i = 0u; i < attrs.size(); ++i) {
            if (attrs[i].name.as_ref() == attr_name) continue;
            const bool v3_i = (oh.version >= 2u) || (attrs[i].name_encoding == CharEncoding::Utf8);
            KEEL_TRY_ASSIGN(Array<u8> enc_i,
                            encode_attribute_message(attrs[i].name.as_ref(), attrs[i].name_encoding, attrs[i].datatype,
                                                     attrs[i].dataspace, attrs[i].raw_data.as_ref(), st.sb, v3_i,
                                                     st.alloc));
            to_add.push_back(RawOhMessage(MsgType::kAttribute, 0u, keel::move(enc_i)));
        }
        return modify_object_header(
            st, obj_addr,
            [](u16 mt, ByteRef) noexcept { return mt == MsgType::kAttribute || mt == MsgType::kAttributeInfo; },
            to_add.as_ref());
    }

    const ArrayRef<RawOhMessage> none{};
    return modify_object_header(
        st, obj_addr,
        [&](u16 mt, ByteRef mp) noexcept {
            if (mt != MsgType::kAttribute) return false;
            return attribute_msg_has_name(st.reader(), st.sb, mp, st.fapl.max_nesting_depth, attr_name, st.alloc);
        },
        none);
}

} // namespace detail

Result<AttributeInfo> Attribute::info(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_owner_addr, m_name.as_ref(), scratch.allocator()));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};

    AttributeInfo ai(a);
    ai.name = found->name.clone(a);
    ai.name_encoding = found->name_encoding;
    ai.creation_order_valid = found->creation_order_valid;
    ai.creation_order = found->creation_order;
    ai.data_size_bytes = as<u64>(found->raw_data.size());
    return ai;
}

Result<Array<u8>> Attribute::read_raw(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_owner_addr, m_name.as_ref(), a));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};
    return keel::move(found->raw_data);
}

Error Attribute::read_into(const Datatype& mem_type, MutByteRef out_buf) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_owner_addr, m_name.as_ref(), scratch.allocator()));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};

    const auto numel = found->dataspace.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    if (*numel == 0u) return Error::ok();

    if (found->datatype.kind == TypeClass::Reference && mem_type.kind == TypeClass::Reference &&
        found->datatype.ref_kind == mem_type.ref_kind) {
        const u8 sa = m_state->sb.sizeof_addr;
        const usize n = as<usize>(*numel);
        if (found->datatype.ref_kind == RefType::Object1) {
            if (found->raw_data.size() < n * sa || out_buf.size() < n * 8u) return Error{ErrorCode::InvalidData, 0};
            for (usize i = 0u; i < n; ++i) {
                u64 addr = 0u;
                for (u8 b = 0u; b < sa; ++b) addr |= as<u64>(found->raw_data[i * sa + b]) << (as<u32>(b) * 8u);
                if (addr == low_bits_mask<u64>(as<u32>(sa) * 8u)) addr = kUndefAddr;
                write_le64(out_buf.data() + i * 8u, addr);
            }
            return Error::ok();
        }
        if (found->datatype.ref_kind == RefType::DatasetRegion1) {
            const usize disk_stride = as<usize>(sa) + 4u;
            if (found->raw_data.size() < n * disk_stride || out_buf.size() < n * 12u) {
                return Error{ErrorCode::InvalidData, 0};
            }
            for (usize i = 0u; i < n; ++i) {
                u64 haddr = 0u;
                for (u8 b = 0u; b < sa; ++b) {
                    haddr |= as<u64>(found->raw_data[i * disk_stride + b]) << (as<u32>(b) * 8u);
                }
                if (haddr == low_bits_mask<u64>(as<u32>(sa) * 8u)) haddr = kUndefAddr;
                const u32 hidx = read_le32(found->raw_data.data() + i * disk_stride + sa);
                write_le64(out_buf.data() + i * 12u, haddr);
                write_le32(out_buf.data() + i * 12u + 8u, hidx);
            }
            return Error::ok();
        }
    }

    return convert_elements(found->datatype, found->raw_data.as_ref(), mem_type, out_buf, as<usize>(*numel));
}

Result<Array<u8>> Attribute::read_as(const Datatype& mem_type, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    const auto numel = m_space.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    usize need = 0u;
    if (!detail::mul_usize(as<usize>(*numel), as<usize>(mem_type.byte_size), need)) {
        return Error{ErrorCode::Overflow, 0};
    }
    Array<u8> out(a);
    out.resize(need);
    if (*numel > 0u) KEEL_TRY(read_into(mem_type, out.as_mut_ref()));
    return out;
}

Result<Array<String>> Attribute::read_strings(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_owner_addr, m_name.as_ref(), scratch.allocator()));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};

    const auto numel = found->dataspace.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    if (*numel == 0u) return Array<String>(a);

    if (found->datatype.is_fixed_string()) {
        return detail::decode_fixed_strings(found->raw_data.as_ref(), as<usize>(*numel), found->datatype, a);
    }
    if (found->datatype.is_vlen_string()) {
        return m_state->decode_vlen_strings(found->raw_data.as_ref(), as<usize>(*numel), a);
    }
    return Error{ErrorCode::InvalidData, 0};
}

Result<String> Attribute::read_string_scalar(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc ? (m_state ? alloc : nullptr) : (m_state ? m_state->alloc : nullptr));
    KEEL_TRY_ASSIGN(Array<String> strs, read_strings(a));
    if (strs.empty()) return String(a);
    return keel::move(strs[0]);
}

Result<Array<Array<u8>>> Attribute::read_vlen_sequences(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_owner_addr, m_name.as_ref(), scratch.allocator()));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};
    if (found->datatype.kind != TypeClass::VarLen || !found->datatype.base_type) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const auto numel = found->dataspace.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    if (*numel == 0u) return Array<Array<u8>>(a);

    const usize base_disk_sz = as<usize>(detail::on_disk_type_size(*found->datatype.base_type, m_state->sb.sizeof_addr));
    return m_state->decode_vlen_sequences(found->raw_data.as_ref(), as<usize>(*numel), base_disk_sz, a);
}

Error Attribute::write_raw(ByteRef raw_bytes) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    return detail::write_object_attribute_raw(*m_state, m_owner_addr, m_name.as_ref(), raw_bytes);
}

Error Attribute::write_from(const Datatype& mem_type, ByteRef mem_bytes) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const auto numel = m_space.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    const usize n = as<usize>(*numel);
    usize need_mem = 0u;
    if (!detail::mul_usize(n, as<usize>(mem_type.byte_size), need_mem) || mem_bytes.size() < need_mem) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const u32 disk_sz = detail::on_disk_type_size(m_type, m_state->sb.sizeof_addr);
    usize need_disk = 0u;
    if (!detail::mul_usize(n, as<usize>(disk_sz), need_disk)) return Error{ErrorCode::Overflow, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    Array<u8> disk_buf(scratch.allocator());
    disk_buf.resize(need_disk, 0u);

    if (n > 0u) {
        const u8 sa = m_state->sb.sizeof_addr;
        if (m_type.kind == TypeClass::Reference && mem_type.kind == TypeClass::Reference &&
            m_type.ref_kind == mem_type.ref_kind) {
            if (m_type.ref_kind == RefType::Object1) {
                for (usize i = 0u; i < n; ++i) {
                    const u64 addr = read_le64(mem_bytes.data() + i * 8u);
                    if (addr == kUndefAddr) {
                        mem_set(disk_buf.data() + i * sa, 0xFF, sa);
                    } else {
                        for (u8 b = 0u; b < sa; ++b) {
                            disk_buf[i * sa + b] = as<u8>((addr >> (as<u32>(b) * 8u)) & 0xFFu);
                        }
                    }
                }
            } else if (m_type.ref_kind == RefType::DatasetRegion1) {
                const usize ds = as<usize>(sa) + 4u;
                for (usize i = 0u; i < n; ++i) {
                    const u64 haddr = read_le64(mem_bytes.data() + i * 12u);
                    const u32 hidx = read_le32(mem_bytes.data() + i * 12u + 8u);
                    for (u8 b = 0u; b < sa; ++b) {
                        disk_buf[i * ds + b] = as<u8>((haddr >> (as<u32>(b) * 8u)) & 0xFFu);
                    }
                    write_le32(disk_buf.data() + i * ds + sa, hidx);
                }
            }
        } else {
            KEEL_TRY(convert_elements(mem_type, ByteRef(mem_bytes.data(), need_mem), m_type, disk_buf.as_mut_ref(), n));
        }
    }
    return write_raw(disk_buf.as_ref());
}

Error Attribute::write_strings(ArrayRef<StringRef> strings) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const auto numel = m_space.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    if (strings.size() != as<usize>(*numel)) return Error{ErrorCode::InvalidArgument, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    if (m_type.is_vlen_string()) {
        KEEL_TRY_ASSIGN(Array<u8> raw_gcol,
                        detail::encode_vlen_strings_to_gcol(*m_state, strings, m_type, scratch.allocator()));
        return write_raw(raw_gcol.as_ref());
    }
    if (m_type.is_fixed_string()) {
        const usize stride = as<usize>(m_type.byte_size);
        const u8 pad_b = (m_type.str.pad == StringPad::SpacePad) ? as<u8>(' ') : 0u;
        Array<u8> raw(scratch.allocator());
        raw.resize(strings.size() * stride, pad_b);
        for (usize i = 0u; i < strings.size(); ++i) {
            const StringRef s = strings[i];
            const usize copy_n = min(s.size(), stride);
            if (copy_n > 0u) mem_copy(raw.data() + i * stride, s.data(), copy_n);
            if (m_type.str.pad == StringPad::NullTerm && stride > 0u && s.size() >= stride) {
                raw[i * stride + stride - 1u] = 0u;
            }
        }
        return write_raw(raw.as_ref());
    }
    return Error{ErrorCode::InvalidData, 0};
}

Error Attribute::write_vlen_sequences(ArrayRef<ByteRef> sequences) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (m_type.kind != TypeClass::VarLen || !m_type.base_type) return Error{ErrorCode::InvalidData, 0};

    const auto numel = m_space.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    if (sequences.size() != as<usize>(*numel)) return Error{ErrorCode::InvalidArgument, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    const usize base_disk_sz = as<usize>(detail::on_disk_type_size(*m_type.base_type, m_state->sb.sizeof_addr));
    KEEL_TRY_ASSIGN(Array<u8> raw_gcol,
                    detail::encode_vlen_sequences_to_gcol(*m_state, sequences, base_disk_sz, scratch.allocator()));
    return write_raw(raw_gcol.as_ref());
}

} // namespace keel::hdf5
