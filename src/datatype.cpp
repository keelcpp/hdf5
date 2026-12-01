#include "keel/hdf5/datatype.h"

#include "internal/binary_io.h"
#include "keel/bits.h"
#include "keel/math.h"

namespace keel::hdf5 {

// ============================================================================
// IEEE-754 binary16 <-> binary32 exact round-to-nearest-even conversion
// ============================================================================

f32 f16_bits_to_f32(u16 bits) noexcept {
    const u32 sign = as<u32>(bits & 0x8000u) << 16u;
    const u32 exp = as<u32>(bits >> 10u) & 0x1Fu;
    const u32 mant = as<u32>(bits & 0x03FFu);

    if (exp == 0u) {
        if (mant == 0u) {
            return bit_cast<f32>(sign);
        }
        // Subnormal binary16 -> normalized binary32
        u32 m = mant;
        u32 e = 127u - 14u;
        while ((m & 0x0400u) == 0u) {
            m <<= 1u;
            --e;
        }
        m &= 0x03FFu;
        return bit_cast<f32>(sign | (e << 23u) | (m << 13u));
    }
    if (exp == 0x1Fu) {
        // Inf or NaN (preserve payload and force quiet NaN bit if non-zero mantissa)
        const u32 f32_mant = (mant != 0u) ? ((mant << 13u) | 0x00400000u) : 0u;
        return bit_cast<f32>(sign | 0x7F800000u | f32_mant);
    }
    const u32 f32_exp = exp + (127u - 15u);
    return bit_cast<f32>(sign | (f32_exp << 23u) | (mant << 13u));
}

u16 f32_to_f16_bits(f32 val) noexcept {
    const u32 f = bit_cast<u32>(val);
    const u16 sign = as<u16>((f >> 16u) & 0x8000u);
    const i32 exp = as<i32>((f >> 23u) & 0xFFu) - 127 + 15;
    u32 mant = f & 0x007FFFFFu;

    if (((f >> 23u) & 0xFFu) == 0xFFu) {
        if (mant == 0u) {
            return as<u16>(sign | 0x7C00u); // +/- Inf
        }
        const u16 nan_payload = as<u16>((mant >> 13u) | 0x0200u);
        return as<u16>(sign | 0x7C00u | nan_payload);
    }

    if (exp <= 0) {
        if (exp < -10) {
            return sign; // Underflow to signed zero
        }
        mant |= 0x00800000u;
        const u32 shift = as<u32>(14 - exp);
        const u32 half = 1u << (shift - 1u);
        const u32 rem = mant & ((1u << shift) - 1u);
        u32 sub = mant >> shift;
        if (rem > half || (rem == half && (sub & 1u) != 0u)) {
            ++sub;
        }
        return as<u16>(sign | sub);
    }

    if (exp >= 31) {
        return as<u16>(sign | 0x7C00u); // Overflow to signed Inf
    }

    // Round-to-nearest-even from 23-bit mantissa to 10-bit mantissa (drop 13 bits)
    const u32 rem = mant & 0x1FFFu;
    u32 m10 = mant >> 13u;
    u32 e16 = as<u32>(exp);
    if (rem > 0x1000u || (rem == 0x1000u && (m10 & 1u) != 0u)) {
        ++m10;
        if (m10 == 0x0400u) {
            m10 = 0u;
            ++e16;
            if (e16 >= 31u) {
                return as<u16>(sign | 0x7C00u);
            }
        }
    }
    return as<u16>(sign | (e16 << 10u) | m10);
}

// ============================================================================
// CompoundMember, EnumMember, Datatype Clone & Equality
// ============================================================================

CompoundMember CompoundMember::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    CompoundMember out(a);
    out.name = name.clone(a);
    out.byte_offset = byte_offset;
    if (type) {
        out.type = make_unique_in<Datatype>(a, type->clone(a));
    }
    return out;
}

EnumMember EnumMember::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    EnumMember out(a);
    out.name = name.clone(a);
    out.raw_value = raw_value.clone(a);
    return out;
}

Datatype Datatype::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    Datatype out(a);
    out.kind = kind;
    out.byte_size = byte_size;
    out.fixed = fixed;
    out.flt = flt;
    out.str = str;
    out.ref_kind = ref_kind;
    out.opaque_tag = opaque_tag.clone(a);
    if (base_type) {
        out.base_type = make_unique_in<Datatype>(a, base_type->clone(a));
    }
    out.array_dims = array_dims.clone(a);
    out.members.reserve(members.size());
    for (usize i = 0u; i < members.size(); ++i) {
        out.members.push_back(members[i].clone(a));
    }
    out.enum_members.reserve(enum_members.size());
    for (usize i = 0u; i < enum_members.size(); ++i) {
        out.enum_members.push_back(enum_members[i].clone(a));
    }
    return out;
}

bool Datatype::equals(const Datatype& other) const noexcept {
    if (kind != other.kind || byte_size != other.byte_size) return false;
    switch (kind) {
        case TypeClass::FixedPoint:
        case TypeClass::Bitfield:
        case TypeClass::Time:
            return fixed == other.fixed;
        case TypeClass::FloatingPoint:
            return flt == other.flt;
        case TypeClass::String:
            return str == other.str;
        case TypeClass::Opaque:
            return opaque_tag.as_ref() == other.opaque_tag.as_ref();
        case TypeClass::Reference:
            return ref_kind == other.ref_kind;
        case TypeClass::Compound: {
            if (members.size() != other.members.size()) return false;
            for (usize i = 0u; i < members.size(); ++i) {
                if (members[i].name.as_ref() != other.members[i].name.as_ref()) return false;
                if (members[i].byte_offset != other.members[i].byte_offset) return false;
                if (static_cast<bool>(members[i].type) != static_cast<bool>(other.members[i].type)) return false;
                if (members[i].type && !members[i].type->equals(*other.members[i].type)) return false;
            }
            return true;
        }
        case TypeClass::Enum: {
            if (!base_type || !other.base_type || !base_type->equals(*other.base_type)) return false;
            if (enum_members.size() != other.enum_members.size()) return false;
            for (usize i = 0u; i < enum_members.size(); ++i) {
                if (enum_members[i].name.as_ref() != other.enum_members[i].name.as_ref()) return false;
                if (enum_members[i].raw_value.size() != other.enum_members[i].raw_value.size()) return false;
                if (!mem_eq(enum_members[i].raw_value.data(), other.enum_members[i].raw_value.data(),
                               enum_members[i].raw_value.size())) {
                    return false;
                }
            }
            return true;
        }
        case TypeClass::VarLen: {
            if (str.is_vlen != other.str.is_vlen) return false;
            if (str.is_vlen) return str == other.str;
            if (!base_type || !other.base_type) return false;
            return base_type->equals(*other.base_type);
        }
        case TypeClass::Array: {
            if (!base_type || !other.base_type || !base_type->equals(*other.base_type)) return false;
            if (array_dims.size() != other.array_dims.size()) return false;
            for (usize i = 0u; i < array_dims.size(); ++i) {
                if (array_dims[i] != other.array_dims[i]) return false;
            }
            return true;
        }
    }
    return false;
}

// ============================================================================
// Datatype Factories
// ============================================================================

namespace {

Datatype make_int_type(u32 byte_width, bool is_signed, Endian e, Allocator* alloc) noexcept {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::FixedPoint;
    dt.byte_size = byte_width;
    dt.fixed.endian = e;
    dt.fixed.is_signed = is_signed;
    dt.fixed.bit_offset = 0u;
    dt.fixed.bit_precision = as<u16>(byte_width * 8u);
    return dt;
}

} // namespace

Datatype Datatype::int8(Allocator* alloc) noexcept { return make_int_type(1u, true, Endian::Little, alloc); }
Datatype Datatype::uint8(Allocator* alloc) noexcept { return make_int_type(1u, false, Endian::Little, alloc); }
Datatype Datatype::int16(Endian e, Allocator* alloc) noexcept { return make_int_type(2u, true, e, alloc); }
Datatype Datatype::uint16(Endian e, Allocator* alloc) noexcept { return make_int_type(2u, false, e, alloc); }
Datatype Datatype::int32(Endian e, Allocator* alloc) noexcept { return make_int_type(4u, true, e, alloc); }
Datatype Datatype::uint32(Endian e, Allocator* alloc) noexcept { return make_int_type(4u, false, e, alloc); }
Datatype Datatype::int64(Endian e, Allocator* alloc) noexcept { return make_int_type(8u, true, e, alloc); }
Datatype Datatype::uint64(Endian e, Allocator* alloc) noexcept { return make_int_type(8u, false, e, alloc); }

Datatype Datatype::float16(Endian e, Allocator* alloc) noexcept {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::FloatingPoint;
    dt.byte_size = 2u;
    dt.flt = FloatLayout::ieee_f16(e);
    return dt;
}

Datatype Datatype::float32(Endian e, Allocator* alloc) noexcept {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::FloatingPoint;
    dt.byte_size = 4u;
    dt.flt = FloatLayout::ieee_f32(e);
    return dt;
}

Datatype Datatype::float64(Endian e, Allocator* alloc) noexcept {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::FloatingPoint;
    dt.byte_size = 8u;
    dt.flt = FloatLayout::ieee_f64(e);
    return dt;
}

Datatype Datatype::fixed_string(u32 byte_len, CharEncoding enc, StringPad pad, Allocator* alloc) {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::String;
    dt.byte_size = (byte_len == 0u) ? 1u : byte_len;
    dt.str.encoding = enc;
    dt.str.pad = pad;
    dt.str.is_vlen = false;
    return dt;
}

Datatype Datatype::vlen_string(CharEncoding enc, StringPad pad, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    Datatype dt(a);
    dt.kind = TypeClass::VarLen;
    dt.byte_size = 16u;
    dt.str.encoding = enc;
    dt.str.pad = pad;
    dt.str.is_vlen = true;
    dt.base_type = make_unique_in<Datatype>(a, Datatype::uint8(a));
    return dt;
}

Datatype Datatype::vlen_sequence(Datatype element_type, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    Datatype dt(a);
    dt.kind = TypeClass::VarLen;
    dt.byte_size = 16u;
    dt.str.is_vlen = false;
    dt.base_type = make_unique_in<Datatype>(a, keel::move(element_type));
    return dt;
}

Datatype Datatype::array_type(Datatype element_type, ArrayRef<u64> dims, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    Datatype dt(a);
    dt.kind = TypeClass::Array;
    u64 total = as<u64>(element_type.byte_size);
    dt.array_dims.reserve(dims.size());
    for (usize i = 0u; i < dims.size(); ++i) {
        dt.array_dims.push_back(dims[i]);
        total *= dims[i];
    }
    dt.byte_size = saturate<u32>(total);
    dt.base_type = make_unique_in<Datatype>(a, keel::move(element_type));
    return dt;
}

Datatype Datatype::opaque(u32 byte_len, StringRef tag, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    Datatype dt(a);
    dt.kind = TypeClass::Opaque;
    dt.byte_size = (byte_len == 0u) ? 1u : byte_len;
    dt.opaque_tag = String::from(tag, a);
    return dt;
}

Datatype Datatype::bitfield(u32 byte_len, Endian e, Allocator* alloc) {
    Datatype dt = make_int_type((byte_len == 0u) ? 1u : byte_len, false, e, alloc);
    dt.kind = TypeClass::Bitfield;
    return dt;
}

Datatype Datatype::object_ref(Allocator* alloc) noexcept {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::Reference;
    dt.byte_size = 8u;
    dt.ref_kind = RefType::Object1;
    return dt;
}

Datatype Datatype::region_ref(Allocator* alloc) noexcept {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::Reference;
    dt.byte_size = 12u;
    dt.ref_kind = RefType::DatasetRegion1;
    return dt;
}

Datatype Datatype::compound_empty(u32 total_byte_size, Allocator* alloc) {
    Datatype dt(detail::resolve_alloc(alloc));
    dt.kind = TypeClass::Compound;
    dt.byte_size = total_byte_size;
    return dt;
}

Error Datatype::compound_insert(StringRef field_name, u32 byte_offset, Datatype field_type) {
    if (kind != TypeClass::Compound || field_name.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (find_member(field_name).has_value()) {
        return Error{ErrorCode::AlreadyExists, 0};
    }
    u64 end_off = 0u;
    if (!detail::add_u64(as<u64>(byte_offset), as<u64>(field_type.byte_size), end_off) ||
        end_off > as<u64>(byte_size)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    Allocator* a = members.allocator();
    CompoundMember m(a);
    m.name = String::from(field_name, a);
    m.byte_offset = byte_offset;
    m.type = make_unique_in<Datatype>(a, keel::move(field_type));
    members.push_back(keel::move(m));
    return Error::ok();
}

void Datatype::compound_pack() noexcept {
    if (kind != TypeClass::Compound) return;
    u32 offset = 0u;
    for (usize i = 0u; i < members.size(); ++i) {
        members[i].byte_offset = offset;
        if (members[i].type) {
            offset += members[i].type->byte_size;
        }
    }
    byte_size = offset;
}

Optional<usize> Datatype::find_member(StringRef field_name) const noexcept {
    for (usize i = 0u; i < members.size(); ++i) {
        if (members[i].name.as_ref() == field_name) return i;
    }
    return kNullOpt;
}

Datatype Datatype::enum_empty(Datatype base_int_type, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    Datatype dt(a);
    dt.kind = TypeClass::Enum;
    dt.byte_size = base_int_type.byte_size;
    dt.fixed = base_int_type.fixed;
    dt.base_type = make_unique_in<Datatype>(a, keel::move(base_int_type));
    return dt;
}

Error Datatype::enum_insert(StringRef member_name, ByteRef raw_val) {
    if (kind != TypeClass::Enum || !base_type || member_name.empty()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (raw_val.size() != as<usize>(byte_size)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize i = 0u; i < enum_members.size(); ++i) {
        if (enum_members[i].name.as_ref() == member_name) {
            return Error{ErrorCode::AlreadyExists, 0};
        }
    }
    Allocator* a = enum_members.allocator();
    EnumMember em(a);
    em.name = String::from(member_name, a);
    em.raw_value.resize(raw_val.size());
    mem_copy(em.raw_value.data(), raw_val.data(), raw_val.size());
    enum_members.push_back(keel::move(em));
    return Error::ok();
}

// ============================================================================
// General Element Type Converter
// ============================================================================

namespace {

struct NumericValue {
    bool is_float = false;
    bool is_signed = false;
    u64 u = 0u;
    i64 s = 0;
    f64 f = 0.0;
};

[[nodiscard]] u64 load_int_bytes(const u8* p, u32 width, Endian e) noexcept {
    u64 v = 0u;
    if (e == Endian::Little) {
        for (u32 i = 0u; i < width && i < 8u; ++i) {
            v |= as<u64>(p[i]) << (i * 8u);
        }
    } else {
        for (u32 i = 0u; i < width && i < 8u; ++i) {
            v = (v << 8u) | as<u64>(p[i]);
        }
    }
    return v;
}

void store_int_bytes(u8* p, u32 width, Endian e, u64 v) noexcept {
    if (e == Endian::Little) {
        for (u32 i = 0u; i < width && i < 8u; ++i) {
            p[i] = as<u8>((v >> (i * 8u)) & 0xFFu);
        }
    } else {
        for (u32 i = 0u; i < width && i < 8u; ++i) {
            const u32 shift = (width - 1u - i) * 8u;
            p[i] = as<u8>((v >> shift) & 0xFFu);
        }
    }
}

[[nodiscard]] bool decode_numeric_scalar(const Datatype& dt, const u8* src, NumericValue& out) noexcept {
    const Datatype* eff = (dt.kind == TypeClass::Enum && dt.base_type) ? dt.base_type.get() : &dt;
    if (eff->kind == TypeClass::FixedPoint || eff->kind == TypeClass::Bitfield) {
        if (eff->byte_size == 0u || eff->byte_size > 8u) return false;
        u64 raw = load_int_bytes(src, eff->byte_size, eff->fixed.endian);
        const u16 prec = (eff->fixed.bit_precision == 0u || eff->fixed.bit_precision > eff->byte_size * 8u)
                             ? as<u16>(eff->byte_size * 8u)
                             : eff->fixed.bit_precision;
        if (eff->fixed.bit_offset > 0u && eff->fixed.bit_offset < 64u) {
            raw >>= eff->fixed.bit_offset;
        }
        raw &= low_bits_mask<u64>(prec);

        if (eff->kind == TypeClass::FixedPoint && eff->fixed.is_signed && prec > 0u) {
            const u64 sign_bit = u64{1u} << (prec - 1u);
            if ((raw & sign_bit) != 0u && prec < 64u) {
                raw |= ~low_bits_mask<u64>(prec);
            }
            out.is_float = false;
            out.is_signed = true;
            out.s = bit_cast<i64>(raw);
        } else {
            out.is_float = false;
            out.is_signed = false;
            out.u = raw;
        }
        return true;
    }
    if (eff->kind == TypeClass::FloatingPoint) {
        out.is_float = true;
        if (eff->byte_size == 2u) {
            const u16 bits = (eff->flt.endian == Endian::Big) ? read_be16(src) : read_le16(src);
            out.f = as<f64>(f16_bits_to_f32(bits));
            return true;
        }
        if (eff->byte_size == 4u) {
            const u32 bits = (eff->flt.endian == Endian::Big) ? read_be32(src) : read_le32(src);
            out.f = as<f64>(bit_cast<f32>(bits));
            return true;
        }
        if (eff->byte_size == 8u) {
            const u64 bits = (eff->flt.endian == Endian::Big) ? read_be64(src) : read_le64(src);
            out.f = bit_cast<f64>(bits);
            return true;
        }
    }
    return false;
}

[[nodiscard]] bool encode_numeric_scalar(const Datatype& dt, const NumericValue& in, u8* dst) noexcept {
    const Datatype* eff = (dt.kind == TypeClass::Enum && dt.base_type) ? dt.base_type.get() : &dt;
    if (eff->kind == TypeClass::FixedPoint || eff->kind == TypeClass::Bitfield) {
        if (eff->byte_size == 0u || eff->byte_size > 8u) return false;
        const bool dst_signed = (eff->kind == TypeClass::FixedPoint) && eff->fixed.is_signed;
        u64 raw = 0u;
        if (dst_signed) {
            i64 sv = 0;
            if (in.is_float) {
                sv = saturate<i64>(in.f);
            } else if (in.is_signed) {
                sv = in.s;
            } else {
                sv = (in.u > as<u64>(Limits<i64>::kMax)) ? Limits<i64>::kMax : as<i64>(in.u);
            }
            if (eff->byte_size == 1u) sv = as<i64>(saturate<i8>(sv));
            else if (eff->byte_size == 2u) sv = as<i64>(saturate<i16>(sv));
            else if (eff->byte_size == 4u) sv = as<i64>(saturate<i32>(sv));
            raw = bit_cast<u64>(sv);
        } else {
            u64 uv = 0u;
            if (in.is_float) {
                uv = saturate<u64>(in.f);
            } else if (in.is_signed) {
                uv = (in.s <= 0) ? 0u : as<u64>(in.s);
            } else {
                uv = in.u;
            }
            if (eff->byte_size == 1u) uv = as<u64>(saturate<u8>(uv));
            else if (eff->byte_size == 2u) uv = as<u64>(saturate<u16>(uv));
            else if (eff->byte_size == 4u) uv = as<u64>(saturate<u32>(uv));
            raw = uv;
        }
        store_int_bytes(dst, eff->byte_size, eff->fixed.endian, raw);
        return true;
    }
    if (eff->kind == TypeClass::FloatingPoint) {
        f64 fv = 0.0;
        if (in.is_float) fv = in.f;
        else if (in.is_signed) fv = as<f64>(in.s);
        else fv = as<f64>(in.u);

        if (eff->byte_size == 2u) {
            const u16 bits = f32_to_f16_bits(saturate<f32>(fv));
            if (eff->flt.endian == Endian::Big) write_be16(dst, bits);
            else write_le16(dst, bits);
            return true;
        }
        if (eff->byte_size == 4u) {
            const u32 bits = bit_cast<u32>(saturate<f32>(fv));
            if (eff->flt.endian == Endian::Big) write_be32(dst, bits);
            else write_le32(dst, bits);
            return true;
        }
        if (eff->byte_size == 8u) {
            const u64 bits = bit_cast<u64>(fv);
            if (eff->flt.endian == Endian::Big) write_be64(dst, bits);
            else write_le64(dst, bits);
            return true;
        }
    }
    return false;
}

} // namespace

Error convert_elements(const Datatype& src_type, ByteRef src_bytes, const Datatype& dst_type, MutByteRef dst_bytes,
                       usize numel) noexcept {
    if (numel == 0u) return Error::ok();

    usize src_need = 0u;
    usize dst_need = 0u;
    if (!detail::mul_usize(numel, as<usize>(src_type.byte_size), src_need) ||
        !detail::mul_usize(numel, as<usize>(dst_type.byte_size), dst_need)) {
        return Error{ErrorCode::Overflow, 0};
    }
    if (src_bytes.size() < src_need || dst_bytes.size() < dst_need) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    // Fast path: identical representation -> direct mem_copy
    if (src_type.equals(dst_type)) {
        mem_copy(dst_bytes.data(), src_bytes.data(), dst_need);
        return Error::ok();
    }

    // Fixed-length string padding / truncation conversion
    if (src_type.is_fixed_string() && dst_type.is_fixed_string()) {
        const usize s_len = as<usize>(src_type.byte_size);
        const usize d_len = as<usize>(dst_type.byte_size);
        const u8 pad_byte = (dst_type.str.pad == StringPad::SpacePad) ? as<u8>(' ') : 0u;
        for (usize i = 0u; i < numel; ++i) {
            const u8* sp = src_bytes.data() + i * s_len;
            u8* dp = dst_bytes.data() + i * d_len;
            usize active = s_len;
            if (src_type.str.pad == StringPad::SpacePad) {
                while (active > 0u && sp[active - 1u] == as<u8>(' ')) {
                    --active;
                }
            } else {
                usize nul = 0u;
                while (nul < active && sp[nul] != 0u) {
                    ++nul;
                }
                active = nul;
            }
            const usize copy_n = (active < d_len) ? active : d_len;
            if (copy_n > 0u) mem_copy(dp, sp, copy_n);
            if (copy_n < d_len) mem_set(dp + copy_n, pad_byte, d_len - copy_n);
            if (dst_type.str.pad == StringPad::NullTerm && d_len > 0u && active >= d_len) {
                dp[d_len - 1u] = 0u;
            }
        }
        return Error::ok();
    }

    // Array type with identical element counts -> convert flattened base elements
    if (src_type.kind == TypeClass::Array && dst_type.kind == TypeClass::Array && src_type.base_type &&
        dst_type.base_type && src_type.array_dims.size() == dst_type.array_dims.size()) {
        usize arr_elems = 1u;
        bool same_dims = true;
        for (usize d = 0u; d < src_type.array_dims.size(); ++d) {
            if (src_type.array_dims[d] != dst_type.array_dims[d]) {
                same_dims = false;
                break;
            }
            if (!detail::mul_usize(arr_elems, as<usize>(src_type.array_dims[d]), arr_elems)) {
                return Error{ErrorCode::Overflow, 0};
            }
        }
        if (same_dims) {
            usize flat_numel = 0u;
            if (!detail::mul_usize(numel, arr_elems, flat_numel)) return Error{ErrorCode::Overflow, 0};
            return convert_elements(*src_type.base_type, src_bytes, *dst_type.base_type, dst_bytes, flat_numel);
        }
    }

    // Compound member-by-name conversion (supports subset/reordered fields & different member offsets/types)
    if (src_type.kind == TypeClass::Compound && dst_type.kind == TypeClass::Compound) {
        mem_set(dst_bytes.data(), 0, dst_need);
        const usize s_stride = as<usize>(src_type.byte_size);
        const usize d_stride = as<usize>(dst_type.byte_size);
        for (usize m = 0u; m < dst_type.members.size(); ++m) {
            const CompoundMember& dm = dst_type.members[m];
            if (!dm.type) continue;
            const auto sm_idx = src_type.find_member(dm.name.as_ref());
            if (!sm_idx.has_value()) continue;
            const CompoundMember& sm = src_type.members[*sm_idx];
            if (!sm.type) continue;
            for (usize i = 0u; i < numel; ++i) {
                const ByteRef s_field(src_bytes.data() + i * s_stride + sm.byte_offset, sm.type->byte_size);
                const MutByteRef d_field(dst_bytes.data() + i * d_stride + dm.byte_offset, dm.type->byte_size);
                KEEL_TRY(convert_elements(*sm.type, s_field, *dm.type, d_field, 1u));
            }
        }
        return Error::ok();
    }

    // Numeric / Bitfield / Enum scalar conversion loop
    const usize s_sz = as<usize>(src_type.byte_size);
    const usize d_sz = as<usize>(dst_type.byte_size);
    for (usize i = 0u; i < numel; ++i) {
        NumericValue nv{};
        if (!decode_numeric_scalar(src_type, src_bytes.data() + i * s_sz, nv)) {
            return Error{ErrorCode::NotSupported, 0};
        }
        if (!encode_numeric_scalar(dst_type, nv, dst_bytes.data() + i * d_sz)) {
            return Error{ErrorCode::NotSupported, 0};
        }
    }
    return Error::ok();
}

} // namespace keel::hdf5
