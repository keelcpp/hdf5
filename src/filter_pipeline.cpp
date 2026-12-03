#include "internal/filter_pipeline.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/hdf5_simd.h"
#include "keel/arena.h"
#include "keel/compress.h"
#include "keel/math.h"

namespace keel::hdf5::detail {

namespace {

// ============================================================================
// MSB-first Bitstream Reader / Writer (used by HDF5 N-Bit & ScaleOffset)
// ============================================================================

class MsbBitWriter {
public:
    explicit MsbBitWriter(Allocator* alloc) noexcept : m_buf(alloc) {}

    void reserve(usize bytes_cap) { m_buf.reserve(bytes_cap); }

    void write_bits(u64 val, u32 nbits) {
        if (nbits == 0u) return;
        u32 rem = nbits;
        while (rem > 0u) {
            const u32 avail = 8u - m_bit_used;
            const u32 take = (rem < avail) ? rem : avail;
            const u32 shift = rem - take;
            const u8 chunk = as<u8>((val >> shift) & low_bits_mask<u64>(take));
            m_cur_byte = as<u8>(m_cur_byte | as<u8>(chunk << (avail - take)));
            m_bit_used += take;
            rem -= take;
            if (m_bit_used == 8u) {
                m_buf.push_back(m_cur_byte);
                m_cur_byte = 0u;
                m_bit_used = 0u;
            }
        }
    }

    // Matches libhdf5 H5Znbit / H5Zscaleoffset: flushes partial byte AND appends 1 safety zero byte when aligned.
    [[nodiscard]] Array<u8> finish_hdf5() {
        m_buf.push_back(m_cur_byte);
        m_cur_byte = 0u;
        m_bit_used = 0u;
        return keel::move(m_buf);
    }

private:
    Array<u8> m_buf;
    u8 m_cur_byte = 0u;
    u32 m_bit_used = 0u;
};

class MsbBitReader {
public:
    constexpr explicit MsbBitReader(ByteRef data, usize start_byte = 0u) noexcept
        : m_data(data), m_byte_pos(start_byte) {}

    [[nodiscard]] Result<u64> read_bits(u32 nbits) noexcept {
        if (nbits == 0u) return u64{0u};
        if (nbits > 64u) return Error{ErrorCode::InvalidData, 0};
        u64 out = 0u;
        u32 rem = nbits;
        while (rem > 0u) {
            if (m_byte_pos >= m_data.size()) return Error{ErrorCode::EndOfFile, 0};
            const u32 avail = 8u - m_bit_pos;
            const u32 take = (rem < avail) ? rem : avail;
            const u8 cur = m_data[m_byte_pos];
            const u8 bits = as<u8>((cur >> (avail - take)) & low_bits_mask<u32>(take));
            out = (out << take) | as<u64>(bits);
            m_bit_pos += take;
            rem -= take;
            if (m_bit_pos == 8u) {
                m_bit_pos = 0u;
                ++m_byte_pos;
            }
        }
        return out;
    }

private:
    ByteRef m_data{};
    usize m_byte_pos = 0u;
    u32 m_bit_pos = 0u;
};

// ============================================================================
// Filter 2: Shuffle (byte transpose / untranspose, Highway SIMD for 2/4/8B)
// ============================================================================

} // namespace

void shuffle_forward_scalar(ByteRef src, u32 elem_bytes, u8* dst) noexcept {
    if (elem_bytes <= 1u || src.size() < as<usize>(elem_bytes)) {
        if (!src.empty()) mem_copy(dst, src.data(), src.size());
        return;
    }
    const usize s = as<usize>(elem_bytes);
    const usize numel = src.size() / s;
    const usize main_bytes = numel * s;
    for (usize b = 0u; b < s; ++b) {
        u8* dp = dst + b * numel;
        const u8* sp = src.data() + b;
        for (usize i = 0u; i < numel; ++i) {
            dp[i] = sp[i * s];
        }
    }
    if (main_bytes < src.size()) {
        mem_copy(dst + main_bytes, src.data() + main_bytes, src.size() - main_bytes);
    }
}

void shuffle_reverse_scalar(ByteRef src, u32 elem_bytes, u8* dst) noexcept {
    if (elem_bytes <= 1u || src.size() < as<usize>(elem_bytes)) {
        if (!src.empty()) mem_copy(dst, src.data(), src.size());
        return;
    }
    const usize s = as<usize>(elem_bytes);
    const usize numel = src.size() / s;
    const usize main_bytes = numel * s;
    for (usize b = 0u; b < s; ++b) {
        const u8* sp = src.data() + b * numel;
        u8* dp = dst + b;
        for (usize i = 0u; i < numel; ++i) {
            dp[i * s] = sp[i];
        }
    }
    if (main_bytes < src.size()) {
        mem_copy(dst + main_bytes, src.data() + main_bytes, src.size() - main_bytes);
    }
}

namespace {

[[nodiscard]] Array<u8> shuffle_forward(ByteRef src, u32 elem_bytes, Allocator* alloc) {
    Array<u8> dst(alloc);
    dst.resize(src.size());
    if (!src.empty()) {
        shuffle_forward_simd(src, elem_bytes, dst.data());
    }
    return dst;
}

[[nodiscard]] Array<u8> shuffle_reverse(ByteRef src, u32 elem_bytes, Allocator* alloc) {
    Array<u8> dst(alloc);
    dst.resize(src.size());
    if (!src.empty()) {
        shuffle_reverse_simd(src, elem_bytes, dst.data());
    }
    return dst;
}

// ============================================================================
// Filter 5: N-Bit (`H5Znbit.c` compatible recursive parameter tree & coder)
// ============================================================================

enum NBitClass : u32 {
    kNBitAtomic = 1u,
    kNBitArray = 2u,
    kNBitCompound = 3u,
    kNBitNoop = 4u,
};

bool build_nbit_params(const Datatype& dt, SmallArray<u32, 8>& cd, bool& any_compressible) {
    switch (dt.kind) {
        case TypeClass::FixedPoint:
        case TypeClass::Bitfield: {
            cd.push_back(kNBitAtomic);
            cd.push_back(dt.byte_size);
            cd.push_back((dt.fixed.endian == Endian::Big) ? 1u : 0u);
            const u32 prec = (dt.fixed.bit_precision == 0u) ? (dt.byte_size * 8u) : as<u32>(dt.fixed.bit_precision);
            cd.push_back(prec);
            cd.push_back(as<u32>(dt.fixed.bit_offset));
            if (prec < dt.byte_size * 8u) any_compressible = true;
            return true;
        }
        case TypeClass::FloatingPoint: {
            cd.push_back(kNBitAtomic);
            cd.push_back(dt.byte_size);
            cd.push_back((dt.flt.endian == Endian::Big) ? 1u : 0u);
            const u32 prec = (dt.flt.bit_precision == 0u) ? (dt.byte_size * 8u) : as<u32>(dt.flt.bit_precision);
            cd.push_back(prec);
            cd.push_back(as<u32>(dt.flt.bit_offset));
            if (prec < dt.byte_size * 8u) any_compressible = true;
            return true;
        }
        case TypeClass::Array: {
            if (!dt.base_type) return false;
            cd.push_back(kNBitArray);
            cd.push_back(dt.byte_size);
            return build_nbit_params(*dt.base_type, cd, any_compressible);
        }
        case TypeClass::Compound: {
            cd.push_back(kNBitCompound);
            cd.push_back(dt.byte_size);
            cd.push_back(as<u32>(dt.members.size()));
            u32 packed_sum = 0u;
            for (usize i = 0u; i < dt.members.size(); ++i) {
                if (!dt.members[i].type) return false;
                cd.push_back(dt.members[i].byte_offset);
                packed_sum += dt.members[i].type->byte_size;
                if (!build_nbit_params(*dt.members[i].type, cd, any_compressible)) return false;
            }
            if (packed_sum < dt.byte_size) any_compressible = true;
            return true;
        }
        default: {
            cd.push_back(kNBitNoop);
            cd.push_back(dt.byte_size);
            return true;
        }
    }
}

Error nbit_encode_one(ByteRef elem_buf, ArrayRef<u32> cd, usize& cd_idx, MsbBitWriter& bw) {
    if (cd_idx >= cd.size()) return Error{ErrorCode::InvalidData, 0};
    const u32 cls = cd[cd_idx++];
    if (cls == kNBitAtomic) {
        if (cd_idx + 4u > cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 size = cd[cd_idx++];
        const u32 order = cd[cd_idx++];
        const u32 prec = cd[cd_idx++];
        const u32 offset = cd[cd_idx++];
        if (size == 0u || size > 8u || elem_buf.size() < as<usize>(size) || prec + offset > size * 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }
        u64 val = 0u;
        if (order == 0u) { // Little-endian
            for (u32 i = 0u; i < size; ++i) val |= as<u64>(elem_buf[i]) << (i * 8u);
        } else { // Big-endian
            for (u32 i = 0u; i < size; ++i) val = (val << 8u) | as<u64>(elem_buf[i]);
        }
        const u64 sig = (val >> offset) & low_bits_mask<u64>(prec);
        bw.write_bits(sig, prec);
        return Error::ok();
    }
    if (cls == kNBitNoop) {
        if (cd_idx >= cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 size = cd[cd_idx++];
        if (elem_buf.size() < as<usize>(size)) return Error{ErrorCode::InvalidData, 0};
        for (u32 i = 0u; i < size; ++i) bw.write_bits(elem_buf[i], 8u);
        return Error::ok();
    }
    if (cls == kNBitArray) {
        if (cd_idx + 2u > cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 total_sz = cd[cd_idx++];
        const u32 base_sz = cd[cd_idx + 1u];
        if (base_sz == 0u || total_sz < base_sz || elem_buf.size() < as<usize>(total_sz)) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const u32 n = total_sz / base_sz;
        const usize saved = cd_idx;
        for (u32 i = 0u; i < n; ++i) {
            cd_idx = saved;
            KEEL_TRY(nbit_encode_one(ByteRef(elem_buf.data() + as<usize>(i * base_sz), base_sz), cd, cd_idx, bw));
        }
        return Error::ok();
    }
    if (cls == kNBitCompound) {
        if (cd_idx + 2u > cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 total_sz = cd[cd_idx++];
        const u32 nmembers = cd[cd_idx++];
        if (elem_buf.size() < as<usize>(total_sz)) return Error{ErrorCode::InvalidData, 0};
        for (u32 m = 0u; m < nmembers; ++m) {
            if (cd_idx >= cd.size()) return Error{ErrorCode::InvalidData, 0};
            const u32 m_off = cd[cd_idx++];
            if (m_off > total_sz) return Error{ErrorCode::InvalidData, 0};
            KEEL_TRY(nbit_encode_one(ByteRef(elem_buf.data() + m_off, total_sz - m_off), cd, cd_idx, bw));
        }
        return Error::ok();
    }
    return Error{ErrorCode::InvalidData, 0};
}

Error nbit_decode_one(MutByteRef elem_buf, ArrayRef<u32> cd, usize& cd_idx, MsbBitReader& br) {
    if (cd_idx >= cd.size()) return Error{ErrorCode::InvalidData, 0};
    const u32 cls = cd[cd_idx++];
    if (cls == kNBitAtomic) {
        if (cd_idx + 4u > cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 size = cd[cd_idx++];
        const u32 order = cd[cd_idx++];
        const u32 prec = cd[cd_idx++];
        const u32 offset = cd[cd_idx++];
        if (size == 0u || size > 8u || elem_buf.size() < as<usize>(size) || prec + offset > size * 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }
        KEEL_TRY_ASSIGN(const u64 sig, br.read_bits(prec));
        const u64 val = (sig & low_bits_mask<u64>(prec)) << offset;
        if (order == 0u) {
            for (u32 i = 0u; i < size; ++i) elem_buf[i] = as<u8>((val >> (i * 8u)) & 0xFFu);
        } else {
            for (u32 i = 0u; i < size; ++i) {
                elem_buf[i] = as<u8>((val >> ((size - 1u - i) * 8u)) & 0xFFu);
            }
        }
        return Error::ok();
    }
    if (cls == kNBitNoop) {
        if (cd_idx >= cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 size = cd[cd_idx++];
        if (elem_buf.size() < as<usize>(size)) return Error{ErrorCode::InvalidData, 0};
        for (u32 i = 0u; i < size; ++i) {
            KEEL_TRY_ASSIGN(const u64 b, br.read_bits(8u));
            elem_buf[i] = as<u8>(b);
        }
        return Error::ok();
    }
    if (cls == kNBitArray) {
        if (cd_idx + 2u > cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 total_sz = cd[cd_idx++];
        const u32 base_sz = cd[cd_idx + 1u];
        if (base_sz == 0u || total_sz < base_sz || elem_buf.size() < as<usize>(total_sz)) {
            return Error{ErrorCode::InvalidData, 0};
        }
        const u32 n = total_sz / base_sz;
        const usize saved = cd_idx;
        for (u32 i = 0u; i < n; ++i) {
            cd_idx = saved;
            KEEL_TRY(nbit_decode_one(MutByteRef(elem_buf.data() + as<usize>(i * base_sz), base_sz), cd, cd_idx, br));
        }
        return Error::ok();
    }
    if (cls == kNBitCompound) {
        if (cd_idx + 2u > cd.size()) return Error{ErrorCode::InvalidData, 0};
        const u32 total_sz = cd[cd_idx++];
        const u32 nmembers = cd[cd_idx++];
        if (elem_buf.size() < as<usize>(total_sz)) return Error{ErrorCode::InvalidData, 0};
        mem_set(elem_buf.data(), 0, as<usize>(total_sz));
        for (u32 m = 0u; m < nmembers; ++m) {
            if (cd_idx >= cd.size()) return Error{ErrorCode::InvalidData, 0};
            const u32 m_off = cd[cd_idx++];
            if (m_off > total_sz) return Error{ErrorCode::InvalidData, 0};
            KEEL_TRY(nbit_decode_one(MutByteRef(elem_buf.data() + m_off, total_sz - m_off), cd, cd_idx, br));
        }
        return Error::ok();
    }
    return Error{ErrorCode::InvalidData, 0};
}

[[nodiscard]] Result<Array<u8>> nbit_forward(ByteRef src, ArrayRef<u32> cd, Allocator* alloc) {
    if (cd.size() < 5u) return Error{ErrorCode::InvalidData, 0};
    if (cd[1] != 0u) {
        Array<u8> passthrough(alloc);
        passthrough.resize(src.size());
        if (!src.empty()) mem_copy(passthrough.data(), src.data(), src.size());
        return passthrough;
    }
    const usize numel = as<usize>(cd[2]);
    const usize elem_sz = as<usize>(cd[4]);
    usize total_need = 0u;
    if (!mul_usize(numel, elem_sz, total_need) || src.size() != total_need) {
        return Error{ErrorCode::InvalidData, 0};
    }
    MsbBitWriter bw(alloc);
    bw.reserve(src.size() + 4u);
    for (usize i = 0u; i < numel; ++i) {
        usize idx = 3u;
        KEEL_TRY(nbit_encode_one(ByteRef(src.data() + i * elem_sz, elem_sz), cd, idx, bw));
    }
    return bw.finish_hdf5();
}

[[nodiscard]] Result<Array<u8>> nbit_reverse(ByteRef src, ArrayRef<u32> cd, usize max_bytes, Allocator* alloc) {
    if (cd.size() < 5u) return Error{ErrorCode::InvalidData, 0};
    const usize numel = as<usize>(cd[2]);
    const usize elem_sz = as<usize>(cd[4]);
    usize total_out = 0u;
    if (!mul_usize(numel, elem_sz, total_out) || (max_bytes > 0u && total_out > max_bytes)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    if (cd[1] != 0u) {
        if (src.size() < total_out) return Error{ErrorCode::EndOfFile, 0};
        Array<u8> out(alloc);
        out.resize(total_out);
        if (total_out > 0u) mem_copy(out.data(), src.data(), total_out);
        return out;
    }
    Array<u8> out(alloc);
    out.resize(total_out, 0u);
    MsbBitReader br(src, 0u);
    for (usize i = 0u; i < numel; ++i) {
        usize idx = 3u;
        KEEL_TRY(nbit_decode_one(MutByteRef(out.data() + i * elem_sz, elem_sz), cd, idx, br));
    }
    return out;
}

// ============================================================================
// Filter 6: ScaleOffset (`H5Zscaleoffset.c` Int & Float D-Scale compatible)
// ============================================================================

[[nodiscard]] u64 load_so_int_u64(const u8* p, u32 sz, bool is_signed, bool is_be) noexcept {
    u64 v = 0u;
    if (!is_be) {
        for (u32 i = 0u; i < sz && i < 8u; ++i) v |= as<u64>(p[i]) << (i * 8u);
    } else {
        for (u32 i = 0u; i < sz && i < 8u; ++i) v = (v << 8u) | as<u64>(p[i]);
    }
    if (is_signed && sz < 8u && sz > 0u) {
        const u32 bits = sz * 8u;
        if ((v & (u64{1u} << (bits - 1u))) != 0u) {
            v |= ~low_bits_mask<u64>(bits);
        }
    }
    return v;
}

void store_so_int_u64(u8* p, u32 sz, bool is_be, u64 v) noexcept {
    if (!is_be) {
        for (u32 i = 0u; i < sz && i < 8u; ++i) p[i] = as<u8>((v >> (i * 8u)) & 0xFFu);
    } else {
        for (u32 i = 0u; i < sz && i < 8u; ++i) p[i] = as<u8>((v >> ((sz - 1u - i) * 8u)) & 0xFFu);
    }
}

[[nodiscard]] f64 pow10_i32(i32 exp) noexcept {
    f64 p = 1.0;
    const i32 a = (exp < 0) ? -exp : exp;
    for (i32 i = 0; i < a; ++i) p *= 10.0;
    return (exp < 0) ? (1.0 / p) : p;
}

[[nodiscard]] u32 compute_so_minbits(u64 span, bool has_fill) noexcept {
    // Values 0..span need `span + 1` codepoints, plus 1 codepoint (all-1s) if `has_fill` is active.
    // Note: when span == u64::kMax, full precision is needed (64 bits).
    if (span == Limits<u64>::kMax) return 64u;
    const u64 states_minus_1 = has_fill ? ((span == Limits<u64>::kMax - 1u) ? Limits<u64>::kMax : (span + 1u)) : span;
    if (states_minus_1 == 0u) return has_fill ? 1u : 0u;
    return as<u32>(bit_width(states_minus_1));
}

[[nodiscard]] Result<Array<u8>> scaleoffset_forward(ByteRef src, ArrayRef<u32> cd, Allocator* alloc) {
    if (cd.size() < 8u) return Error{ErrorCode::InvalidData, 0};
    const u32 scale_type = cd[0];
    const i32 scale_factor = bit_cast<i32>(cd[1]);
    const usize numel = as<usize>(cd[2]);
    const u32 dtype_class = cd[3]; // 0 = int, 1 = float
    const u32 dtype_size = cd[4];
    const bool is_signed = (cd[5] != 0u);
    const bool is_be = (cd[6] != 0u);
    const bool filavail = (cd[7] != 0u);

    usize expected_in = 0u;
    if (dtype_size == 0u || dtype_size > 8u || !mul_usize(numel, as<usize>(dtype_size), expected_in) ||
        src.size() != expected_in) {
        return Error{ErrorCode::InvalidData, 0};
    }

    u8 fill_bytes[16] = {};
    if (filavail) {
        for (usize w = 0u; w < 4u && (8u + w) < cd.size(); ++w) {
            write_le32(fill_bytes + w * 4u, cd[8u + w]);
        }
    }

    if (dtype_class == 0u && scale_type == to_underlying(ScaleOffsetType::Int)) {
        if (scale_factor < 0) return Error{ErrorCode::InvalidArgument, 0};
        const u64 fill_u = filavail ? load_so_int_u64(fill_bytes, dtype_size, is_signed, is_be) : 0u;

        bool any_non_fill = false;
        u64 min_u = Limits<u64>::kMax;
        u64 max_u = 0u;
        i64 min_s = Limits<i64>::kMax;
        i64 max_s = Limits<i64>::kMin;

        for (usize i = 0u; i < numel; ++i) {
            const u64 v = load_so_int_u64(src.data() + i * dtype_size, dtype_size, is_signed, is_be);
            if (filavail && v == fill_u) continue;
            any_non_fill = true;
            if (is_signed) {
                const i64 sv = bit_cast<i64>(v);
                if (sv < min_s) min_s = sv;
                if (sv > max_s) max_s = sv;
            } else {
                if (v < min_u) min_u = v;
                if (v > max_u) max_u = v;
            }
        }

        u32 minbits = 0u;
        u64 minval_raw = 0u;
        if (any_non_fill) {
            const u64 span = is_signed ? (as<u64>(max_s) - as<u64>(min_s)) : (max_u - min_u);
            minval_raw = is_signed ? bit_cast<u64>(min_s) : min_u;
            minbits = (scale_factor > 0) ? as<u32>(scale_factor) : compute_so_minbits(span, filavail);
        }

        const u32 full_bits = dtype_size * 8u;
        if (minbits >= full_bits) minbits = full_bits;

        BinaryBuilder hdr(alloc);
        hdr.reserve(21u + src.size() + 4u);
        hdr.write_le32(minbits);
        hdr.write_u8(8u);
        hdr.write_le64(minval_raw);
        hdr.write_le64(0u);

        if (minbits == full_bits) {
            for (usize i = 0u; i < numel; ++i) {
                const u64 v = load_so_int_u64(src.data() + i * dtype_size, dtype_size, false, is_be);
                u8 le_elem[8] = {};
                write_le64(le_elem, v);
                hdr.write_bytes(ByteRef(le_elem, dtype_size));
            }
            return hdr.take();
        }
        if (minbits == 0u) {
            return hdr.take();
        }

        MsbBitWriter bw(alloc);
        const u64 fill_code = low_bits_mask<u64>(minbits);
        for (usize i = 0u; i < numel; ++i) {
            const u64 v = load_so_int_u64(src.data() + i * dtype_size, dtype_size, is_signed, is_be);
            if (filavail && v == fill_u) {
                bw.write_bits(fill_code, minbits);
            } else {
                const u64 delta = v - minval_raw;
                bw.write_bits(delta & low_bits_mask<u64>(minbits), minbits);
            }
        }
        Array<u8> packed = bw.finish_hdf5();
        hdr.write_bytes(packed.as_ref());
        return hdr.take();
    }

    if (dtype_class == 1u && scale_type == to_underlying(ScaleOffsetType::FloatDScale) &&
        (dtype_size == 4u || dtype_size == 8u)) {
        const f64 factor = pow10_i32(scale_factor);
        auto read_flt = [&](const u8* p) noexcept -> f64 {
            if (dtype_size == 4u) {
                const u32 b = is_be ? read_be32(p) : read_le32(p);
                return as<f64>(bit_cast<f32>(b));
            }
            const u64 b = is_be ? read_be64(p) : read_le64(p);
            return bit_cast<f64>(b);
        };
        auto is_fill_elem = [&](const u8* p) noexcept -> bool {
            return filavail && mem_eq(p, fill_bytes, dtype_size);
        };

        bool any_non_fill = false;
        f64 min_f = Limits<f64>::kMax;
        i64 min_scaled = Limits<i64>::kMax;
        i64 max_scaled = Limits<i64>::kMin;

        for (usize i = 0u; i < numel; ++i) {
            const u8* ep = src.data() + i * dtype_size;
            if (is_fill_elem(ep)) continue;
            const f64 v = read_flt(ep);
            if (!is_finite(v)) return Error{ErrorCode::InvalidData, 0};
            const i64 sc = round_i64(v * factor);
            if (!any_non_fill || v < min_f) min_f = v;
            if (sc < min_scaled) min_scaled = sc;
            if (sc > max_scaled) max_scaled = sc;
            any_non_fill = true;
        }

        u32 minbits = 0u;
        if (any_non_fill) {
            const u64 span = as<u64>(max_scaled) - as<u64>(min_scaled);
            minbits = compute_so_minbits(span, filavail);
        }

        BinaryBuilder hdr(alloc);
        hdr.write_le32(minbits);
        hdr.write_u8(8u);
        hdr.write_le64(any_non_fill ? bit_cast<u64>(min_f) : 0u);
        hdr.write_le64(0u);

        if (minbits == 0u) return hdr.take();
        if (minbits >= 64u) return Error{ErrorCode::OutOfRange, 0};

        MsbBitWriter bw(alloc);
        const u64 fill_code = low_bits_mask<u64>(minbits);
        const i64 base_sc = any_non_fill ? round_i64(min_f * factor) : 0;
        for (usize i = 0u; i < numel; ++i) {
            const u8* ep = src.data() + i * dtype_size;
            if (is_fill_elem(ep)) {
                bw.write_bits(fill_code, minbits);
            } else {
                const i64 sc = round_i64(read_flt(ep) * factor);
                const u64 delta = as<u64>(sc - base_sc);
                bw.write_bits(delta, minbits);
            }
        }
        Array<u8> packed = bw.finish_hdf5();
        hdr.write_bytes(packed.as_ref());
        return hdr.take();
    }

    return Error{ErrorCode::NotSupported, 0};
}

[[nodiscard]] Result<Array<u8>> scaleoffset_reverse(ByteRef src, ArrayRef<u32> cd, usize max_bytes, Allocator* alloc) {
    if (cd.size() < 8u || src.size() < 21u) return Error{ErrorCode::InvalidData, 0};
    const u32 scale_type = cd[0];
    const i32 scale_factor = bit_cast<i32>(cd[1]);
    const usize numel = as<usize>(cd[2]);
    const u32 dtype_class = cd[3];
    const u32 dtype_size = cd[4];
    const bool is_signed = (cd[5] != 0u);
    const bool is_be = (cd[6] != 0u);
    const bool filavail = (cd[7] != 0u);

    usize total_out = 0u;
    if (dtype_size == 0u || dtype_size > 8u || !mul_usize(numel, as<usize>(dtype_size), total_out) ||
        (max_bytes > 0u && total_out > max_bytes)) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    const u32 minbits = read_le32(src.data());
    const u8 minval_sz = src[4];
    if (minval_sz > 16u || minbits > 64u) return Error{ErrorCode::InvalidData, 0};
    u64 minval_raw = 0u;
    for (u8 i = 0u; i < minval_sz && i < 8u; ++i) {
        minval_raw |= as<u64>(src[5u + i]) << (as<u32>(i) * 8u);
    }

    u8 fill_bytes[16] = {};
    if (filavail) {
        for (usize w = 0u; w < 4u && (8u + w) < cd.size(); ++w) {
            write_le32(fill_bytes + w * 4u, cd[8u + w]);
        }
    }

    Array<u8> out(alloc);
    out.resize(total_out, 0u);

    if (dtype_class == 0u && scale_type == to_underlying(ScaleOffsetType::Int)) {
        const u32 full_bits = dtype_size * 8u;
        const u64 fill_u = filavail ? load_so_int_u64(fill_bytes, dtype_size, is_signed, is_be) : 0u;

        if (minbits == full_bits) {
            if (src.size() < 21u + total_out) return Error{ErrorCode::EndOfFile, 0};
            for (usize i = 0u; i < numel; ++i) {
                const u64 v = load_so_int_u64(src.data() + 21u + i * dtype_size, dtype_size, false, false);
                store_so_int_u64(out.data() + i * dtype_size, dtype_size, is_be, v);
            }
            return out;
        }
        if (minbits == 0u) {
            for (usize i = 0u; i < numel; ++i) {
                store_so_int_u64(out.data() + i * dtype_size, dtype_size, is_be, minval_raw);
            }
            return out;
        }

        MsbBitReader br(src, 21u);
        const u64 fill_code = low_bits_mask<u64>(minbits);
        for (usize i = 0u; i < numel; ++i) {
            KEEL_TRY_ASSIGN(const u64 code, br.read_bits(minbits));
            const u64 val = (filavail && code == fill_code) ? fill_u : (minval_raw + code);
            store_so_int_u64(out.data() + i * dtype_size, dtype_size, is_be, val);
        }
        return out;
    }

    if (dtype_class == 1u && scale_type == to_underlying(ScaleOffsetType::FloatDScale) &&
        (dtype_size == 4u || dtype_size == 8u)) {
        const f64 min_f = bit_cast<f64>(minval_raw);
        const f64 inv_factor = pow10_i32(-scale_factor);
        auto write_flt = [&](u8* p, f64 v) noexcept {
            if (dtype_size == 4u) {
                const u32 b = bit_cast<u32>(saturate<f32>(v));
                if (is_be) write_be32(p, b);
                else write_le32(p, b);
            } else {
                const u64 b = bit_cast<u64>(v);
                if (is_be) write_be64(p, b);
                else write_le64(p, b);
            }
        };

        if (minbits == 0u) {
            for (usize i = 0u; i < numel; ++i) write_flt(out.data() + i * dtype_size, min_f);
            return out;
        }

        MsbBitReader br(src, 21u);
        const u64 fill_code = low_bits_mask<u64>(minbits);
        for (usize i = 0u; i < numel; ++i) {
            KEEL_TRY_ASSIGN(const u64 code, br.read_bits(minbits));
            u8* dp = out.data() + i * dtype_size;
            if (filavail && code == fill_code) {
                mem_copy(dp, fill_bytes, dtype_size);
            } else {
                write_flt(dp, min_f + as<f64>(code) * inv_factor);
            }
        }
        return out;
    }

    return Error{ErrorCode::NotSupported, 0};
}

// ============================================================================
// Filter 32004: HDF5 Registered LZ4 Filter
// ============================================================================

[[nodiscard]] usize hdf5_lz4_max_encoded_bytes(usize src_size, u32 req_block_size) noexcept {
    usize block_sz = (req_block_size == 0u || req_block_size > (1u << 30u)) ? (1u << 30u) : as<usize>(req_block_size);
    if (block_sz > src_size && src_size > 0u) block_sz = src_size;
    if (block_sz == 0u) block_sz = 1u;
    const usize nblocks = (src_size == 0u) ? 0u : ((src_size - 1u) / block_sz + 1u);
    return 12u + nblocks * 4u + compress::lz4_compress_bound(src_size) + nblocks * 16u;
}

void hdf5_lz4_forward_into(ByteRef src, u32 req_block_size, Array<u8>& dst) {
    usize block_sz = (req_block_size == 0u || req_block_size > (1u << 30u)) ? (1u << 30u) : as<usize>(req_block_size);
    if (block_sz > src.size() && !src.empty()) block_sz = src.size();
    if (block_sz == 0u) block_sz = 1u;

    const usize max_out = hdf5_lz4_max_encoded_bytes(src.size(), req_block_size);
    dst.resize(max_out);

    write_be64(dst.data(), as<u64>(src.size()));
    write_be32(dst.data() + 8u, as<u32>(block_sz));

    usize pos = 0u;
    usize out_pos = 12u;
    while (pos < src.size()) {
        const usize chunk_n = min(block_sz, src.size() - pos);
        const ByteRef blk(src.data() + pos, chunk_n);
        const usize bound_n = compress::lz4_compress_bound(chunk_n);
        const auto cres = compress::lz4_compress_block_into(blk, MutByteRef(dst.data() + out_pos + 4u, bound_n));
        if (cres.is_ok() && *cres < chunk_n) {
            write_be32(dst.data() + out_pos, as<u32>(*cres));
            out_pos += 4u + *cres;
        } else {
            // HDF5 LZ4 convention: compressed_size == chunk_n means uncompressed raw block
            write_be32(dst.data() + out_pos, as<u32>(chunk_n));
            mem_copy(dst.data() + out_pos + 4u, blk.data(), chunk_n);
            out_pos += 4u + chunk_n;
        }
        pos += chunk_n;
    }
    dst.resize(out_pos);
}

[[nodiscard]] Result<Array<u8>> hdf5_lz4_forward(ByteRef src, u32 req_block_size, Allocator* alloc) {
    Array<u8> out(alloc);
    hdf5_lz4_forward_into(src, req_block_size, out);
    return out;
}

[[nodiscard]] Result<Array<u8>> hdf5_lz4_reverse(ByteRef src, usize max_bytes, Allocator* alloc) {
    if (src.size() < 12u) return Error{ErrorCode::InvalidData, 0};
    const u64 orig_sz64 = read_be64(src.data());
    const u32 blk_sz32 = read_be32(src.data() + 8u);
    if (orig_sz64 > as<u64>(Limits<usize>::kMax) || (max_bytes > 0u && orig_sz64 > as<u64>(max_bytes))) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    const usize orig_sz = as<usize>(orig_sz64);
    Array<u8> out(alloc);
    out.resize(orig_sz);
    if (orig_sz == 0u) return out;
    if (blk_sz32 == 0u) return Error{ErrorCode::InvalidData, 0};

    usize in_pos = 12u;
    usize out_pos = 0u;
    while (out_pos < orig_sz) {
        if (in_pos + 4u > src.size()) return Error{ErrorCode::EndOfFile, 0};
        const usize comp_sz = as<usize>(read_be32(src.data() + in_pos));
        in_pos += 4u;
        if (in_pos + comp_sz > src.size()) return Error{ErrorCode::EndOfFile, 0};
        const usize expected_blk = min(as<usize>(blk_sz32), orig_sz - out_pos);
        if (comp_sz == expected_blk) {
            mem_copy(out.data() + out_pos, src.data() + in_pos, expected_blk);
        } else {
            KEEL_TRY_ASSIGN(const usize dec_n,
                            compress::lz4_decompress_block_into(ByteRef(src.data() + in_pos, comp_sz),
                                                                MutByteRef(out.data() + out_pos, expected_blk)));
            if (dec_n != expected_blk) return Error{ErrorCode::InvalidData, 0};
        }
        in_pos += comp_sz;
        out_pos += expected_blk;
    }
    return out;
}

} // namespace

// ============================================================================
// Public Internal Filter Pipeline Functions
// ============================================================================

Error populate_local_filter_params(FilterPipeline& pl, const Datatype& dtype, ArrayRef<u64> chunk_dims,
                                   ByteRef fill_value, bool has_fill_value) {
    u64 chunk_numel64 = 1u;
    for (usize d = 0u; d < chunk_dims.size(); ++d) {
        if (!mul_u64(chunk_numel64, chunk_dims[d], chunk_numel64)) {
            return Error{ErrorCode::Overflow, 0};
        }
    }
    const u32 chunk_numel32 = saturate<u32>(chunk_numel64);

    for (usize i = 0u; i < pl.filters.size(); ++i) {
        FilterSpec& f = pl.filters[i];
        if (f.id == FilterId::kShuffle) {
            f.cd_values.clear();
            f.cd_values.push_back(dtype.byte_size);
        } else if (f.id == FilterId::kNBit) {
            f.cd_values.clear();
            f.cd_values.push_back(0u); // Placeholder for total cd_values count
            f.cd_values.push_back(0u); // Placeholder for need_not_compress
            f.cd_values.push_back(chunk_numel32);
            bool any_comp = false;
            if (!build_nbit_params(dtype, f.cd_values, any_comp)) {
                return Error{ErrorCode::InvalidArgument, 0};
            }
            f.cd_values[0] = as<u32>(f.cd_values.size());
            f.cd_values[1] = any_comp ? 0u : 1u;
        } else if (f.id == FilterId::kScaleOffset) {
            const u32 stype = f.cd_values.size() >= 1u ? f.cd_values[0] : to_underlying(ScaleOffsetType::Int);
            const u32 sfac = f.cd_values.size() >= 2u ? f.cd_values[1] : 0u;
            if (dtype.kind != TypeClass::FixedPoint && dtype.kind != TypeClass::FloatingPoint) {
                return Error{ErrorCode::InvalidArgument, 0};
            }
            f.cd_values.clear();
            f.cd_values.resize(20u, 0u);
            f.cd_values[0] = stype;
            f.cd_values[1] = sfac;
            f.cd_values[2] = chunk_numel32;
            f.cd_values[3] = (dtype.kind == TypeClass::FloatingPoint) ? 1u : 0u;
            f.cd_values[4] = dtype.byte_size;
            f.cd_values[5] = (dtype.kind == TypeClass::FixedPoint && dtype.fixed.is_signed) ? 1u : 0u;
            const Endian end = (dtype.kind == TypeClass::FloatingPoint) ? dtype.flt.endian : dtype.fixed.endian;
            f.cd_values[6] = (end == Endian::Big) ? 1u : 0u;
            f.cd_values[7] = 1u; // Default zero fill or explicit fill is available
            if (has_fill_value && !fill_value.empty()) {
                u8 tmp[16] = {};
                const usize copy_n = min(fill_value.size(), usize{16u});
                mem_copy(tmp, fill_value.data(), copy_n);
                for (usize w = 0u; w < 4u; ++w) {
                    f.cd_values[8u + w] = read_le32(tmp + w * 4u);
                }
            }
        }
    }
    return Error::ok();
}

Result<Array<u8>> apply_filters_decode(const FilterPipeline& pl, u32 filter_mask, ByteRef raw_chunk,
                                       usize expected_uncompressed_bytes, const FileAccessProps& fapl,
                                       Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    if (pl.filters.size() > 32u) return Error{ErrorCode::InvalidData, 0};

    Array<u8> cur(a);
    ByteRef active_view = raw_chunk;
    bool cur_owned = false;

    for (usize rev = pl.filters.size(); rev > 0u; --rev) {
        const usize idx = rev - 1u;
        if ((filter_mask & (1u << as<u32>(idx))) != 0u) {
            continue; // Filter was skipped when this chunk was written
        }
        const FilterSpec& f = pl.filters[idx];
        const ByteRef in_ref = cur_owned ? cur.as_ref() : active_view;

        if (f.id == FilterId::kDeflate) {
            // Check whether all remaining active filters at indices < idx preserve byte length (e.g., Shuffle).
            bool exact_dst_known = (expected_uncompressed_bytes > 0u) &&
                                   (fapl.max_decompress_bytes == 0u ||
                                    expected_uncompressed_bytes <= fapl.max_decompress_bytes);
            if (exact_dst_known) {
                for (usize rem = 0u; rem < idx; ++rem) {
                    if ((filter_mask & (1u << as<u32>(rem))) != 0u) continue;
                    if (pl.filters[rem].id != FilterId::kShuffle) {
                        exact_dst_known = false;
                        break;
                    }
                }
            }
            if (exact_dst_known) {
                Array<u8> dec(a);
                dec.resize(expected_uncompressed_bytes);
                ArenaTemp scratch = get_scratch(a);
                auto dres = compress::zlib_decompress_into(in_ref, dec.as_mut_ref(), scratch.allocator());
                if (dres.is_ok()) {
                    dec.resize(*dres);
                    cur = keel::move(dec);
                    cur_owned = true;
                } else if (dres.error().code == ErrorCode::OutOfRange && expected_uncompressed_bytes > 0u) {
                    compress::InflateOptions iopts{};
                    iopts.expected_size_hint = expected_uncompressed_bytes;
                    iopts.max_output_bytes = fapl.max_decompress_bytes;
                    KEEL_TRY_ASSIGN(cur, compress::zlib_decompress(in_ref, iopts, a));
                    cur_owned = true;
                } else {
                    return dres.error();
                }
            } else {
                compress::InflateOptions iopts{};
                iopts.expected_size_hint = expected_uncompressed_bytes;
                iopts.max_output_bytes = fapl.max_decompress_bytes;
                KEEL_TRY_ASSIGN(cur, compress::zlib_decompress(in_ref, iopts, a));
                cur_owned = true;
            }
        } else if (f.id == FilterId::kShuffle) {
            const u32 elem_sz = f.cd_values.empty() ? 1u : f.cd_values[0];
            cur = shuffle_reverse(in_ref, elem_sz, a);
            cur_owned = true;
        } else if (f.id == FilterId::kFletcher32) {
            if (in_ref.size() < 4u) return Error{ErrorCode::InvalidData, 0};
            const usize payload_len = in_ref.size() - 4u;
            const u32 stored = read_le32(in_ref.data() + payload_len);
            const ByteRef payload(in_ref.data(), payload_len);
            if (fletcher32_hdf5(payload) != stored && fletcher32_hdf5_legacy_le(payload) != stored) {
                return Error{ErrorCode::VerificationFailed, 0};
            }
            if (cur_owned) {
                cur.resize(payload_len);
            } else {
                active_view = payload;
            }
        } else if (f.id == FilterId::kNBit) {
            KEEL_TRY_ASSIGN(cur, nbit_reverse(in_ref, f.cd_values.as_ref(), fapl.max_decompress_bytes, a));
            cur_owned = true;
        } else if (f.id == FilterId::kScaleOffset) {
            KEEL_TRY_ASSIGN(cur, scaleoffset_reverse(in_ref, f.cd_values.as_ref(), fapl.max_decompress_bytes, a));
            cur_owned = true;
        } else if (f.id == FilterId::kLz4) {
            KEEL_TRY_ASSIGN(cur, hdf5_lz4_reverse(in_ref, fapl.max_decompress_bytes, a));
            cur_owned = true;
        } else {
            bool handled = false;
            if (fapl.filter_registry) {
                const auto entries = fapl.filter_registry->entries();
                for (usize k = 0u; k < entries.size(); ++k) {
                    if (entries[k].id == f.id) {
                        KEEL_TRY_ASSIGN(cur, entries[k].fn(true, f.flags, f.cd_values.as_ref(), in_ref, a));
                        cur_owned = true;
                        handled = true;
                        break;
                    }
                }
            }
            if (!handled) {
                return Error{ErrorCode::NotSupported, 0};
            }
        }
    }

    if (!cur_owned) {
        cur.resize(active_view.size());
        if (!active_view.empty()) mem_copy(cur.data(), active_view.data(), active_view.size());
    }
    if (expected_uncompressed_bytes > 0u && cur.size() != expected_uncompressed_bytes) {
        return Error{ErrorCode::InvalidData, 0};
    }
    return cur;
}

Result<Array<u8>> apply_filters_encode(const FilterPipeline& pl, ByteRef uncompressed_chunk, u32& out_filter_mask,
                                       const FileAccessProps& fapl, Allocator* alloc) {
    Allocator* a = resolve_alloc(alloc);
    out_filter_mask = 0u;
    if (pl.filters.size() > 32u) return Error{ErrorCode::InvalidArgument, 0};

    Array<u8> cur(a);
    cur.resize(uncompressed_chunk.size());
    if (!uncompressed_chunk.empty()) mem_copy(cur.data(), uncompressed_chunk.data(), uncompressed_chunk.size());

    for (usize idx = 0u; idx < pl.filters.size(); ++idx) {
        const FilterSpec& f = pl.filters[idx];
        const ByteRef in_ref = cur.as_ref();

        if (f.id == FilterId::kDeflate) {
            const i32 level = f.cd_values.empty() ? 6 : as<i32>(min(f.cd_values[0], u32{9u}));
            Array<u8> compressed = compress::zlib_compress(in_ref, level, a);
            if ((f.flags & FilterFlags::kOptional) != 0u && compressed.size() >= in_ref.size()) {
                out_filter_mask |= (1u << as<u32>(idx));
            } else {
                cur = keel::move(compressed);
            }
        } else if (f.id == FilterId::kShuffle) {
            const u32 elem_sz = f.cd_values.empty() ? 1u : f.cd_values[0];
            cur = shuffle_forward(in_ref, elem_sz, a);
        } else if (f.id == FilterId::kFletcher32) {
            const u32 csum = fletcher32_hdf5(in_ref);
            const usize old_sz = cur.size();
            cur.resize(old_sz + 4u);
            write_le32(cur.data() + old_sz, csum);
        } else if (f.id == FilterId::kNBit) {
            auto res = nbit_forward(in_ref, f.cd_values.as_ref(), a);
            if (res.is_err()) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return res.error();
                }
            } else {
                cur = keel::move(res.value());
            }
        } else if (f.id == FilterId::kScaleOffset) {
            auto res = scaleoffset_forward(in_ref, f.cd_values.as_ref(), a);
            if (res.is_err()) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return res.error();
                }
            } else {
                cur = keel::move(res.value());
            }
        } else if (f.id == FilterId::kLz4) {
            const u32 blk_sz = f.cd_values.empty() ? (1u << 30u) : f.cd_values[0];
            KEEL_TRY_ASSIGN(cur, hdf5_lz4_forward(in_ref, blk_sz, a));
        } else {
            bool handled = false;
            if (fapl.filter_registry) {
                const auto entries = fapl.filter_registry->entries();
                for (usize k = 0u; k < entries.size(); ++k) {
                    if (entries[k].id == f.id) {
                        auto res = entries[k].fn(false, f.flags, f.cd_values.as_ref(), in_ref, a);
                        if (res.is_err()) {
                            if ((f.flags & FilterFlags::kOptional) != 0u) {
                                out_filter_mask |= (1u << as<u32>(idx));
                            } else {
                                return res.error();
                            }
                        } else {
                            cur = keel::move(res.value());
                        }
                        handled = true;
                        break;
                    }
                }
            }
            if (!handled) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return Error{ErrorCode::NotSupported, 0};
                }
            }
        }
    }
    return cur;
}

void FilterEncodeScratch::preallocate_for_chunk(usize uncomp_chunk_bytes, const FilterPipeline& pl) {
    if (pl.empty()) return;
    usize worst = uncomp_chunk_bytes + 64u;
    for (usize i = 0u; i < pl.filters.size(); ++i) {
        const FilterSpec& f = pl.filters[i];
        if (f.id == FilterId::kDeflate) {
            worst = max(worst, compress::zlib_compress_bound(worst));
        } else if (f.id == FilterId::kLz4) {
            const u32 blk_sz = f.cd_values.empty() ? (1u << 30u) : f.cd_values[0];
            worst = max(worst, hdf5_lz4_max_encoded_bytes(worst, blk_sz));
        } else if (f.id == FilterId::kFletcher32) {
            worst += 4u;
        } else if (f.id == FilterId::kScaleOffset || f.id == FilterId::kNBit) {
            worst += 64u;
        }
    }
    if (buf_a.capacity() < worst) buf_a.reserve(worst);
    if (pl.filters.size() >= 2u && buf_b.capacity() < worst) buf_b.reserve(worst);
}

Result<ByteRef> apply_filters_encode_reusable(const FilterPipeline& pl, ByteRef uncompressed_chunk,
                                              u32& out_filter_mask, const FileAccessProps& fapl,
                                              FilterEncodeScratch& ws) {
    out_filter_mask = 0u;
    if (pl.empty()) return uncompressed_chunk;
    if (pl.filters.size() > 32u) return Error{ErrorCode::InvalidArgument, 0};

    ByteRef cur_view = uncompressed_chunk;
    usize active_slot = 2u; // 2 = uncompressed_chunk, 0 = ws.buf_a, 1 = ws.buf_b

    auto pick_dst = [&]() noexcept -> Pair<Array<u8>*, usize> {
        if (active_slot == 0u) return make_pair(&ws.buf_b, usize{1u});
        return make_pair(&ws.buf_a, usize{0u});
    };

    for (usize idx = 0u; idx < pl.filters.size(); ++idx) {
        const FilterSpec& f = pl.filters[idx];

        if (f.id == FilterId::kShuffle) {
            const u32 elem_sz = f.cd_values.empty() ? 1u : f.cd_values[0];
            auto [dst, next_slot] = pick_dst();
            dst->resize(cur_view.size());
            if (!cur_view.empty()) {
                shuffle_forward_simd(cur_view, elem_sz, dst->data());
            }
            active_slot = next_slot;
            cur_view = dst->as_ref();
        } else if (f.id == FilterId::kLz4) {
            const u32 blk_sz = f.cd_values.empty() ? (1u << 30u) : f.cd_values[0];
            auto [dst, next_slot] = pick_dst();
            hdf5_lz4_forward_into(cur_view, blk_sz, *dst);
            active_slot = next_slot;
            cur_view = dst->as_ref();
        } else if (f.id == FilterId::kDeflate) {
            const i32 level = f.cd_values.empty() ? 6 : as<i32>(min(f.cd_values[0], u32{9u}));
            auto [dst, next_slot] = pick_dst();
            const usize bound = compress::zlib_compress_bound(cur_view.size());
            dst->resize(bound);
            ArenaTemp scratch = get_scratch(dst->allocator());
            const auto cres = compress::zlib_compress_into(cur_view, level, dst->as_mut_ref(), scratch.allocator());
            if (!cres.is_ok()) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return cres.error();
                }
            } else if ((f.flags & FilterFlags::kOptional) != 0u && *cres >= cur_view.size()) {
                out_filter_mask |= (1u << as<u32>(idx));
            } else {
                dst->resize(*cres);
                active_slot = next_slot;
                cur_view = dst->as_ref();
            }
        } else if (f.id == FilterId::kFletcher32) {
            const u32 csum = fletcher32_hdf5(cur_view);
            if (active_slot == 0u || active_slot == 1u) {
                Array<u8>& cur_arr = (active_slot == 0u) ? ws.buf_a : ws.buf_b;
                const usize old_sz = cur_arr.size();
                cur_arr.resize(old_sz + 4u);
                write_le32(cur_arr.data() + old_sz, csum);
                cur_view = cur_arr.as_ref();
            } else {
                ws.buf_a.resize(cur_view.size() + 4u);
                if (!cur_view.empty()) mem_copy(ws.buf_a.data(), cur_view.data(), cur_view.size());
                write_le32(ws.buf_a.data() + cur_view.size(), csum);
                active_slot = 0u;
                cur_view = ws.buf_a.as_ref();
            }
        } else if (f.id == FilterId::kNBit) {
            ArenaTemp scratch = get_scratch(ws.buf_a.allocator());
            auto res = nbit_forward(cur_view, f.cd_values.as_ref(), scratch.allocator());
            if (res.is_err()) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return res.error();
                }
            } else {
                auto [dst, next_slot] = pick_dst();
                dst->resize(res->size());
                if (!res->empty()) mem_copy(dst->data(), res->data(), res->size());
                active_slot = next_slot;
                cur_view = dst->as_ref();
            }
        } else if (f.id == FilterId::kScaleOffset) {
            ArenaTemp scratch = get_scratch(ws.buf_a.allocator());
            auto res = scaleoffset_forward(cur_view, f.cd_values.as_ref(), scratch.allocator());
            if (res.is_err()) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return res.error();
                }
            } else {
                auto [dst, next_slot] = pick_dst();
                dst->resize(res->size());
                if (!res->empty()) mem_copy(dst->data(), res->data(), res->size());
                active_slot = next_slot;
                cur_view = dst->as_ref();
            }
        } else {
            bool handled = false;
            if (fapl.filter_registry) {
                const auto entries = fapl.filter_registry->entries();
                for (usize k = 0u; k < entries.size(); ++k) {
                    if (entries[k].id == f.id) {
                        ArenaTemp scratch = get_scratch(ws.buf_a.allocator());
                        auto res = entries[k].fn(false, f.flags, f.cd_values.as_ref(), cur_view, scratch.allocator());
                        if (res.is_err()) {
                            if ((f.flags & FilterFlags::kOptional) != 0u) {
                                out_filter_mask |= (1u << as<u32>(idx));
                            } else {
                                return res.error();
                            }
                        } else {
                            auto [dst, next_slot] = pick_dst();
                            dst->resize(res->size());
                            if (!res->empty()) mem_copy(dst->data(), res->data(), res->size());
                            active_slot = next_slot;
                            cur_view = dst->as_ref();
                        }
                        handled = true;
                        break;
                    }
                }
            }
            if (!handled) {
                if ((f.flags & FilterFlags::kOptional) != 0u) {
                    out_filter_mask |= (1u << as<u32>(idx));
                } else {
                    return Error{ErrorCode::NotSupported, 0};
                }
            }
        }
    }

    return cur_view;
}

} // namespace keel::hdf5::detail
