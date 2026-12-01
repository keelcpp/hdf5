#include "internal/checksum.h"

#include "keel/bits.h"

namespace keel::hdf5::detail {

namespace {

constexpr void jlookup_mix(u32& a, u32& b, u32& c) noexcept {
    a -= c;
    a ^= rotl(c, 4);
    c += b;
    b -= a;
    b ^= rotl(a, 6);
    a += c;
    c -= b;
    c ^= rotl(b, 8);
    b += a;
    a -= c;
    a ^= rotl(c, 16);
    c += b;
    b -= a;
    b ^= rotl(a, 19);
    a += c;
    c -= b;
    c ^= rotl(b, 4);
    b += a;
}

constexpr void jlookup_final(u32& a, u32& b, u32& c) noexcept {
    c ^= b;
    c -= rotl(b, 14);
    a ^= c;
    a -= rotl(c, 11);
    b ^= a;
    b -= rotl(a, 25);
    c ^= b;
    c -= rotl(b, 16);
    a ^= c;
    a -= rotl(c, 4);
    b ^= a;
    b -= rotl(a, 14);
    c ^= b;
    c -= rotl(b, 24);
}

} // namespace

u32 lookup3_checksum(ByteRef data, u32 initval) noexcept {
    usize length = data.size();
    u32 a = 0xDEADBEEFu + as<u32>(length) + initval;
    u32 b = a;
    u32 c = a;

    const u8* k = data.data();
    while (length > 12u) {
        a += read_le32(k);
        b += read_le32(k + 4u);
        c += read_le32(k + 8u);
        jlookup_mix(a, b, c);
        length -= 12u;
        k += 12u;
    }

    switch (length) {
        case 12u:
            c += read_le32(k + 8u);
            b += read_le32(k + 4u);
            a += read_le32(k);
            break;
        case 11u:
            c += as<u32>(k[10]) << 16u;
            [[fallthrough]];
        case 10u:
            c += as<u32>(k[9]) << 8u;
            [[fallthrough]];
        case 9u:
            c += as<u32>(k[8]);
            [[fallthrough]];
        case 8u:
            b += read_le32(k + 4u);
            a += read_le32(k);
            break;
        case 7u:
            b += as<u32>(k[6]) << 16u;
            [[fallthrough]];
        case 6u:
            b += as<u32>(k[5]) << 8u;
            [[fallthrough]];
        case 5u:
            b += as<u32>(k[4]);
            [[fallthrough]];
        case 4u:
            a += read_le32(k);
            break;
        case 3u:
            a += as<u32>(k[2]) << 16u;
            [[fallthrough]];
        case 2u:
            a += as<u32>(k[1]) << 8u;
            [[fallthrough]];
        case 1u:
            a += as<u32>(k[0]);
            break;
        case 0u:
            return c;
    }

    jlookup_final(a, b, c);
    return c;
}

u32 fletcher32_hdf5(ByteRef data) noexcept {
    const u8* p = data.data();
    usize len_words = data.size() / 2u;
    u32 sum1 = 0u;
    u32 sum2 = 0u;

    while (len_words != 0u) {
        usize tlen = (len_words > 360u) ? 360u : len_words;
        len_words -= tlen;
        do {
            sum1 += (as<u32>(p[0]) << 8u) | as<u32>(p[1]);
            p += 2u;
            sum2 += sum1;
        } while (--tlen != 0u);
        sum1 = (sum1 & 0xFFFFu) + (sum1 >> 16u);
        sum2 = (sum2 & 0xFFFFu) + (sum2 >> 16u);
    }

    if ((data.size() & 1u) != 0u) {
        sum1 += as<u32>(*p) << 8u;
        sum2 += sum1;
        sum1 = (sum1 & 0xFFFFu) + (sum1 >> 16u);
        sum2 = (sum2 & 0xFFFFu) + (sum2 >> 16u);
    }

    // Second reduction guarantees sums fit in 16 bits (matches H5_checksum_fletcher32).
    sum1 = (sum1 & 0xFFFFu) + (sum1 >> 16u);
    sum2 = (sum2 & 0xFFFFu) + (sum2 >> 16u);

    return (sum2 << 16u) | sum1;
}

u32 fletcher32_hdf5_legacy_le(ByteRef data) noexcept {
    const u8* p = data.data();
    usize len_words = data.size() / 2u;
    u32 sum1 = 0u;
    u32 sum2 = 0u;

    while (len_words != 0u) {
        usize tlen = (len_words > 360u) ? 360u : len_words;
        len_words -= tlen;
        do {
            sum1 += as<u32>(p[0]) | (as<u32>(p[1]) << 8u);
            p += 2u;
            sum2 += sum1;
        } while (--tlen != 0u);
        sum1 = (sum1 & 0xFFFFu) + (sum1 >> 16u);
        sum2 = (sum2 & 0xFFFFu) + (sum2 >> 16u);
    }

    if ((data.size() & 1u) != 0u) {
        sum1 += as<u32>(*p);
        sum2 += sum1;
        sum1 = (sum1 & 0xFFFFu) + (sum1 >> 16u);
        sum2 = (sum2 & 0xFFFFu) + (sum2 >> 16u);
    }

    sum1 = (sum1 & 0xFFFFu) + (sum1 >> 16u);
    sum2 = (sum2 & 0xFFFFu) + (sum2 >> 16u);

    return (sum2 << 16u) | sum1;
}

} // namespace keel::hdf5::detail
