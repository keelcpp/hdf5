#pragma once

#include "keel/array.h"
#include "keel/bits.h"
#include "keel/core.h"
#include "keel/hdf5/types.h"
#include "keel/memory.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

[[nodiscard]] inline Allocator* resolve_alloc(Allocator* alloc) noexcept {
    return alloc ? alloc : default_allocator();
}

[[nodiscard]] constexpr bool add_u64(u64 a, u64 b, u64& out) noexcept {
    if (const auto r = checked_add(a, b)) {
        out = *r;
        return true;
    }
    return false;
}

[[nodiscard]] constexpr bool mul_u64(u64 a, u64 b, u64& out) noexcept {
    if (const auto r = checked_mul(a, b)) {
        out = *r;
        return true;
    }
    return false;
}

[[nodiscard]] constexpr bool add_usize(usize a, usize b, usize& out) noexcept {
    if (const auto r = checked_add(a, b)) {
        out = *r;
        return true;
    }
    return false;
}

[[nodiscard]] constexpr bool mul_usize(usize a, usize b, usize& out) noexcept {
    if (const auto r = checked_mul(a, b)) {
        out = *r;
        return true;
    }
    return false;
}

// Minimum number of bytes (1, 2, 4, or 8 — or exact 1..8) needed to encode `val` in HDF5 variable-width fields.
[[nodiscard]] constexpr u8 min_uint_bytes_pow2(u64 val) noexcept {
    if (val <= 0xFFULL) return 1u;
    if (val <= 0xFFFFULL) return 2u;
    if (val <= 0xFFFFFFFFULL) return 4u;
    return 8u;
}

[[nodiscard]] constexpr u8 min_uint_bytes_exact(u64 val) noexcept {
    u8 n = 1u;
    u64 v = val >> 8;
    while (v != 0u && n < 8u) {
        v >>= 8;
        ++n;
    }
    return n;
}

[[nodiscard]] constexpr u64 align_up_u64(u64 val, u64 alignment) noexcept {
    if (alignment <= 1u) return val;
    const u64 rem = val % alignment;
    return (rem == 0u) ? val : (val + (alignment - rem));
}

// Zero-copy bounds-checked binary reader over an in-memory `ByteRef`.
class BinaryCursor {
public:
    constexpr BinaryCursor() noexcept = default;
    constexpr explicit BinaryCursor(ByteRef data, usize pos = 0u) noexcept : m_data(data), m_pos(pos) {}

    [[nodiscard]] constexpr usize pos() const noexcept { return m_pos; }
    [[nodiscard]] constexpr usize size() const noexcept { return m_data.size(); }
    [[nodiscard]] constexpr usize remaining() const noexcept {
        return (m_pos <= m_data.size()) ? (m_data.size() - m_pos) : 0u;
    }
    [[nodiscard]] constexpr bool empty() const noexcept { return remaining() == 0u; }
    [[nodiscard]] constexpr ByteRef full_bytes() const noexcept { return m_data; }

    [[nodiscard]] Error seek(usize new_pos) noexcept {
        if (new_pos > m_data.size()) return Error{ErrorCode::EndOfFile, 0};
        m_pos = new_pos;
        return Error::ok();
    }

    [[nodiscard]] Error skip(usize n) noexcept {
        if (n > remaining()) return Error{ErrorCode::EndOfFile, 0};
        m_pos += n;
        return Error::ok();
    }

    [[nodiscard]] Error align_to(usize alignment, usize base = 0u) noexcept {
        if (alignment <= 1u || m_pos < base) return Error::ok();
        const usize rel = m_pos - base;
        const usize rem = rel % alignment;
        if (rem == 0u) return Error::ok();
        return skip(alignment - rem);
    }

    [[nodiscard]] Result<ByteRef> read_bytes(usize n) noexcept {
        if (n > remaining()) return Error{ErrorCode::EndOfFile, 0};
        const ByteRef out(m_data.data() + m_pos, n);
        m_pos += n;
        return out;
    }

    [[nodiscard]] Result<u8> read_u8() noexcept {
        if (remaining() < 1u) return Error{ErrorCode::EndOfFile, 0};
        return m_data[m_pos++];
    }

    [[nodiscard]] Result<u16> read_le16() noexcept {
        if (remaining() < 2u) return Error{ErrorCode::EndOfFile, 0};
        const u16 v = keel::read_le16(m_data.data() + m_pos);
        m_pos += 2u;
        return v;
    }

    [[nodiscard]] Result<u32> read_le32() noexcept {
        if (remaining() < 4u) return Error{ErrorCode::EndOfFile, 0};
        const u32 v = keel::read_le32(m_data.data() + m_pos);
        m_pos += 4u;
        return v;
    }

    [[nodiscard]] Result<u64> read_le64() noexcept {
        if (remaining() < 8u) return Error{ErrorCode::EndOfFile, 0};
        const u64 v = keel::read_le64(m_data.data() + m_pos);
        m_pos += 8u;
        return v;
    }

    [[nodiscard]] Result<u16> read_be16() noexcept {
        if (remaining() < 2u) return Error{ErrorCode::EndOfFile, 0};
        const u16 v = keel::read_be16(m_data.data() + m_pos);
        m_pos += 2u;
        return v;
    }

    [[nodiscard]] Result<u32> read_be32() noexcept {
        if (remaining() < 4u) return Error{ErrorCode::EndOfFile, 0};
        const u32 v = keel::read_be32(m_data.data() + m_pos);
        m_pos += 4u;
        return v;
    }

    [[nodiscard]] Result<u64> read_be64() noexcept {
        if (remaining() < 8u) return Error{ErrorCode::EndOfFile, 0};
        const u64 v = keel::read_be64(m_data.data() + m_pos);
        m_pos += 8u;
        return v;
    }

    // Reads a 1..8-byte little-endian unsigned integer (used throughout HDF5 v2 headers, heaps, and B-trees).
    [[nodiscard]] Result<u64> read_uint_le(u8 byte_width) noexcept {
        if (byte_width == 0u || byte_width > 8u) return Error{ErrorCode::InvalidData, 0};
        if (remaining() < as<usize>(byte_width)) return Error{ErrorCode::EndOfFile, 0};
        u64 val = 0u;
        for (u8 i = 0u; i < byte_width; ++i) {
            val |= as<u64>(m_data[m_pos + i]) << (as<u32>(i) * 8u);
        }
        m_pos += as<usize>(byte_width);
        return val;
    }

    // Reads an HDF5 file address of `sizeof_addr` (2, 4, or 8 bytes), mapping all-1s to `kUndefAddr`.
    [[nodiscard]] Result<Addr> read_addr(u8 sizeof_addr) noexcept {
        if (sizeof_addr != 2u && sizeof_addr != 4u && sizeof_addr != 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }
        KEEL_TRY_ASSIGN(const u64 raw, read_uint_le(sizeof_addr));
        const u64 undef_mask = low_bits_mask<u64>(as<u32>(sizeof_addr) * 8u);
        if (raw == undef_mask) return kUndefAddr;
        return raw;
    }

    // Reads an HDF5 length/size field of `sizeof_size` (2, 4, or 8 bytes), mapping all-1s to `kUnlimitedDim`.
    [[nodiscard]] Result<u64> read_len(u8 sizeof_size) noexcept {
        if (sizeof_size != 2u && sizeof_size != 4u && sizeof_size != 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }
        KEEL_TRY_ASSIGN(const u64 raw, read_uint_le(sizeof_size));
        const u64 undef_mask = low_bits_mask<u64>(as<u32>(sizeof_size) * 8u);
        if (raw == undef_mask) return kUnlimitedDim;
        return raw;
    }

private:
    ByteRef m_data{};
    usize m_pos = 0u;
};

// Allocator-aware binary buffer builder for encoding HDF5 headers, messages, heaps, and B-tree nodes.
class BinaryBuilder {
public:
    explicit BinaryBuilder(Allocator* alloc = nullptr) noexcept : m_buf(resolve_alloc(alloc)) {}

    [[nodiscard]] usize size() const noexcept { return m_buf.size(); }
    [[nodiscard]] ByteRef bytes() const noexcept KEEL_LIFETIMEBOUND { return m_buf.as_ref(); }
    [[nodiscard]] MutByteRef bytes_mut() noexcept KEEL_LIFETIMEBOUND { return m_buf.as_mut_ref(); }
    [[nodiscard]] Array<u8> take() noexcept { return keel::move(m_buf); }

    void reserve(usize cap) { m_buf.reserve(cap); }
    void clear() noexcept { m_buf.clear(); }

    void write_u8(u8 v) { m_buf.push_back(v); }

    void write_le16(u16 v) {
        u8 tmp[2];
        keel::write_le16(tmp, v);
        write_bytes(ByteRef(tmp, 2u));
    }

    void write_le32(u32 v) {
        u8 tmp[4];
        keel::write_le32(tmp, v);
        write_bytes(ByteRef(tmp, 4u));
    }

    void write_le64(u64 v) {
        u8 tmp[8];
        keel::write_le64(tmp, v);
        write_bytes(ByteRef(tmp, 8u));
    }

    void write_be16(u16 v) {
        u8 tmp[2];
        keel::write_be16(tmp, v);
        write_bytes(ByteRef(tmp, 2u));
    }

    void write_be32(u32 v) {
        u8 tmp[4];
        keel::write_be32(tmp, v);
        write_bytes(ByteRef(tmp, 4u));
    }

    void write_be64(u64 v) {
        u8 tmp[8];
        keel::write_be64(tmp, v);
        write_bytes(ByteRef(tmp, 8u));
    }

    void write_uint_le(u64 val, u8 byte_width) {
        KEEL_ASSERT(byte_width >= 1u && byte_width <= 8u);
        for (u8 i = 0u; i < byte_width; ++i) {
            m_buf.push_back(as<u8>((val >> (as<u32>(i) * 8u)) & 0xFFu));
        }
    }

    void write_addr(Addr addr, u8 sizeof_addr) {
        KEEL_ASSERT(sizeof_addr == 2u || sizeof_addr == 4u || sizeof_addr == 8u);
        if (addr == kUndefAddr) {
            for (u8 i = 0u; i < sizeof_addr; ++i) {
                m_buf.push_back(0xFFu);
            }
            return;
        }
        write_uint_le(addr, sizeof_addr);
    }

    void write_len(u64 len, u8 sizeof_size) {
        KEEL_ASSERT(sizeof_size == 2u || sizeof_size == 4u || sizeof_size == 8u);
        if (len == kUnlimitedDim) {
            for (u8 i = 0u; i < sizeof_size; ++i) {
                m_buf.push_back(0xFFu);
            }
            return;
        }
        write_uint_le(len, sizeof_size);
    }

    void write_bytes(ByteRef data) {
        if (data.empty()) return;
        const usize old_sz = m_buf.size();
        m_buf.resize(old_sz + data.size());
        mem_copy(m_buf.data() + old_sz, data.data(), data.size());
    }

    void write_str(StringRef str) { write_bytes(ByteRef(reinterpret_cast<const u8*>(str.data()), str.size())); }

    void write_zeros(usize count) {
        if (count == 0u) return;
        const usize old_sz = m_buf.size();
        m_buf.resize(old_sz + count, 0u);
    }

    void pad_to_multiple(usize alignment, usize base = 0u) {
        if (alignment <= 1u || m_buf.size() < base) return;
        const usize rel = m_buf.size() - base;
        const usize rem = rel % alignment;
        if (rem != 0u) {
            write_zeros(alignment - rem);
        }
    }

    void patch_le32(usize offset, u32 val) noexcept {
        KEEL_ASSERT(offset + 4u <= m_buf.size());
        keel::write_le32(m_buf.data() + offset, val);
    }

    void patch_addr(usize offset, Addr addr, u8 sizeof_addr) noexcept {
        KEEL_ASSERT(offset + as<usize>(sizeof_addr) <= m_buf.size());
        if (addr == kUndefAddr) {
            mem_set(m_buf.data() + offset, 0xFF, as<usize>(sizeof_addr));
            return;
        }
        for (u8 i = 0u; i < sizeof_addr; ++i) {
            m_buf[offset + i] = as<u8>((addr >> (as<u32>(i) * 8u)) & 0xFFu);
        }
    }

private:
    Array<u8> m_buf;
};

} // namespace keel::hdf5::detail
