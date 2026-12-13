#pragma once

#include "keel/array.h"
#include "keel/hdf5/types.h"
#include "keel/optional.h"
#include "keel/result.h"
#include "keel/smart_ptr.h"
#include "keel/string.h"

namespace keel::hdf5 {

struct Datatype;

struct FloatLayout {
    u16 bit_offset = 0u;
    u16 bit_precision = 64u;
    u8 exp_location = 52u;
    u8 exp_size = 11u;
    u8 mant_location = 0u;
    u8 mant_size = 52u;
    u32 exp_bias = 1023u;
    u8 sign_location = 63u;
    Endian endian = Endian::Little;

    [[nodiscard]] constexpr bool operator==(const FloatLayout&) const noexcept = default;

    [[nodiscard]] static constexpr FloatLayout ieee_f16(Endian e = native_endian()) noexcept {
        return FloatLayout{0u, 16u, 10u, 5u, 0u, 10u, 15u, 15u, e};
    }
    [[nodiscard]] static constexpr FloatLayout ieee_f32(Endian e = native_endian()) noexcept {
        return FloatLayout{0u, 32u, 23u, 8u, 0u, 23u, 127u, 31u, e};
    }
    [[nodiscard]] static constexpr FloatLayout ieee_f64(Endian e = native_endian()) noexcept {
        return FloatLayout{0u, 64u, 52u, 11u, 0u, 52u, 1023u, 63u, e};
    }
};

struct FixedPointInfo {
    Endian endian = Endian::Little;
    bool is_signed = true;
    bool lo_pad = false;
    bool hi_pad = false;
    u16 bit_offset = 0u;
    u16 bit_precision = 32u;

    [[nodiscard]] constexpr bool operator==(const FixedPointInfo&) const noexcept = default;
};

struct StringTypeInfo {
    CharEncoding encoding = CharEncoding::Utf8;
    StringPad pad = StringPad::NullTerm;
    bool is_vlen = false;

    [[nodiscard]] constexpr bool operator==(const StringTypeInfo&) const noexcept = default;
};

struct CompoundMember {
    String name;
    u32 byte_offset = 0u;
    UniquePtr<Datatype> type;

    CompoundMember() noexcept = default;
    explicit CompoundMember(Allocator* alloc) noexcept : name(alloc), type(nullptr) {}
    CompoundMember(CompoundMember&&) noexcept = default;
    CompoundMember& operator=(CompoundMember&&) noexcept = default;
    CompoundMember(const CompoundMember&) = delete;
    CompoundMember& operator=(const CompoundMember&) = delete;

    [[nodiscard]] CompoundMember clone(Allocator* alloc = nullptr) const;
};

struct EnumMember {
    String name;
    Array<u8> raw_value; // Stored in base integer datatype's byte order & byte size

    EnumMember() noexcept = default;
    explicit EnumMember(Allocator* alloc) noexcept : name(alloc), raw_value(alloc) {}
    EnumMember(EnumMember&&) noexcept = default;
    EnumMember& operator=(EnumMember&&) noexcept = default;
    EnumMember(const EnumMember&) = delete;
    EnumMember& operator=(const EnumMember&) = delete;

    [[nodiscard]] EnumMember clone(Allocator* alloc = nullptr) const;
};

template <typename T>
concept Hdf5Scalar =
    IsSame<RemoveCv<T>, i8> || IsSame<RemoveCv<T>, u8> || IsSame<RemoveCv<T>, i16> || IsSame<RemoveCv<T>, u16> ||
    IsSame<RemoveCv<T>, i32> || IsSame<RemoveCv<T>, u32> || IsSame<RemoveCv<T>, i64> || IsSame<RemoveCv<T>, u64> ||
    IsSame<RemoveCv<T>, f32> || IsSame<RemoveCv<T>, f64>;

// Complete recursive HDF5 Datatype descriptor (move-only, allocator-aware).
struct Datatype {
    TypeClass kind = TypeClass::FloatingPoint;
    u32 byte_size = 8u; // Element byte size (for VLen, logical runtime descriptor size = 16; on-disk depends on sizeof_addr)

    FixedPointInfo fixed{};
    FloatLayout flt = FloatLayout::ieee_f64();
    StringTypeInfo str{};
    RefType ref_kind = RefType::Object1;
    String opaque_tag;
    UniquePtr<Datatype> base_type;        // Used by Enum, VarLen, Array
    Array<u64> array_dims;                // Used by Array
    Array<CompoundMember> members;        // Used by Compound
    Array<EnumMember> enum_members;       // Used by Enum

    Datatype() noexcept = default;
    explicit Datatype(Allocator* alloc) noexcept
        : opaque_tag(alloc), base_type(nullptr), array_dims(alloc), members(alloc), enum_members(alloc) {}

    Datatype(Datatype&&) noexcept = default;
    Datatype& operator=(Datatype&&) noexcept = default;
    Datatype(const Datatype&) = delete;
    Datatype& operator=(const Datatype&) = delete;
    ~Datatype() noexcept = default;

    [[nodiscard]] Datatype clone(Allocator* alloc = nullptr) const;
    [[nodiscard]] bool equals(const Datatype& other) const noexcept;

    [[nodiscard]] bool is_numeric() const noexcept {
        return kind == TypeClass::FixedPoint || kind == TypeClass::FloatingPoint;
    }
    [[nodiscard]] bool is_vlen_string() const noexcept {
        return (kind == TypeClass::VarLen && str.is_vlen) || (kind == TypeClass::String && str.is_vlen);
    }
    [[nodiscard]] bool is_fixed_string() const noexcept { return kind == TypeClass::String && !str.is_vlen; }

    // Primitive integer & IEEE floating-point factories
    [[nodiscard]] static Datatype int8(Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype uint8(Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype int16(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype uint16(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype int32(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype uint32(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype int64(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype uint64(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;

    [[nodiscard]] static Datatype float16(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype float32(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype float64(Endian e = native_endian(), Allocator* alloc = nullptr) noexcept;

    template <Hdf5Scalar T>
    [[nodiscard]] static Datatype of([[maybe_unused]] Endian e = native_endian(),
                                   Allocator* alloc = nullptr) noexcept {
        using U = RemoveCv<T>;
        if constexpr (IsSame<U, i8>) {
            return int8(alloc);
        } else if constexpr (IsSame<U, u8>) {
            return uint8(alloc);
        } else if constexpr (IsSame<U, i16>) {
            return int16(e, alloc);
        } else if constexpr (IsSame<U, u16>) {
            return uint16(e, alloc);
        } else if constexpr (IsSame<U, i32>) {
            return int32(e, alloc);
        } else if constexpr (IsSame<U, u32>) {
            return uint32(e, alloc);
        } else if constexpr (IsSame<U, i64>) {
            return int64(e, alloc);
        } else if constexpr (IsSame<U, u64>) {
            return uint64(e, alloc);
        } else if constexpr (IsSame<U, f32>) {
            return float32(e, alloc);
        } else {
            return float64(e, alloc);
        }
    }

    // String, Reference, Opaque, Bitfield, Compound, Enum, VarLen, Array factories
    [[nodiscard]] static Datatype fixed_string(u32 byte_len, CharEncoding enc = CharEncoding::Utf8,
                                               StringPad pad = StringPad::NullPad, Allocator* alloc = nullptr);
    [[nodiscard]] static Datatype vlen_string(CharEncoding enc = CharEncoding::Utf8,
                                              StringPad pad = StringPad::NullTerm, Allocator* alloc = nullptr);
    [[nodiscard]] static Datatype vlen_sequence(Datatype element_type, Allocator* alloc = nullptr);
    [[nodiscard]] static Datatype array_type(Datatype element_type, ArrayRef<u64> dims, Allocator* alloc = nullptr);
    [[nodiscard]] static Datatype opaque(u32 byte_len, StringRef tag = {}, Allocator* alloc = nullptr);
    [[nodiscard]] static Datatype bitfield(u32 byte_len, Endian e = native_endian(), Allocator* alloc = nullptr);
    [[nodiscard]] static Datatype object_ref(Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Datatype region_ref(Allocator* alloc = nullptr) noexcept;

    [[nodiscard]] static Datatype compound_empty(u32 total_byte_size, Allocator* alloc = nullptr);
    [[nodiscard]] Error compound_insert(StringRef field_name, u32 byte_offset, Datatype field_type);
    void compound_pack() noexcept;
    [[nodiscard]] Optional<usize> find_member(StringRef field_name) const noexcept;

    [[nodiscard]] static Datatype enum_empty(Datatype base_int_type, Allocator* alloc = nullptr);
    [[nodiscard]] Error enum_insert(StringRef member_name, ByteRef raw_val);
};

// Converts `numel` elements from `src_type` into `dst_type` (numeric widening/narrowing, endian swap,
// float16<->float32/64, compound member name matching). Returns NotSupported if types are incompatible.
[[nodiscard]] Error convert_elements(const Datatype& src_type, ByteRef src_bytes, const Datatype& dst_type,
                                     MutByteRef dst_bytes, usize numel) noexcept;

// IEEE-754 binary16 <-> binary32/binary64 exact conversion helpers.
[[nodiscard]] f32 f16_bits_to_f32(u16 bits) noexcept;
[[nodiscard]] u16 f32_to_f16_bits(f32 val) noexcept;

} // namespace keel::hdf5
