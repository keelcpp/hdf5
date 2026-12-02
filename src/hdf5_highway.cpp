#include "internal/hdf5_simd.h"

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "hdf5_highway.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

HWY_BEFORE_NAMESPACE();
namespace keel::hdf5::detail {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void ShuffleForwardHwy(ByteRef src, u32 elem_bytes, u8* dst) {
#if HWY_TARGET == HWY_SCALAR
    shuffle_forward_scalar(src, elem_bytes, dst);
#else
    const usize total = src.size();
    if (elem_bytes == 2u) {
        const usize numel = total / 2u;
        const usize main_bytes = numel * 2u;
        u8* p0 = dst;
        u8* p1 = dst + numel;
        const hn::ScalableTag<u8> du8;
        const usize lanes = hn::Lanes(du8);
        usize i = 0u;
        for (; i + lanes <= numel; i += lanes) {
            hn::Vec<decltype(du8)> v0;
            hn::Vec<decltype(du8)> v1;
            hn::LoadInterleaved2(du8, src.data() + i * 2u, v0, v1);
            hn::StoreU(v0, du8, p0 + i);
            hn::StoreU(v1, du8, p1 + i);
        }
        for (; i < numel; ++i) {
            p0[i] = src[i * 2u];
            p1[i] = src[i * 2u + 1u];
        }
        if (main_bytes < total) {
            mem_copy(dst + main_bytes, src.data() + main_bytes, total - main_bytes);
        }
        return;
    }

    if (elem_bytes == 4u) {
        const usize numel = total / 4u;
        const usize main_bytes = numel * 4u;
        u8* p0 = dst;
        u8* p1 = dst + numel;
        u8* p2 = dst + numel * 2u;
        u8* p3 = dst + numel * 3u;
        const hn::ScalableTag<u8> du8;
        const usize lanes = hn::Lanes(du8);
        usize i = 0u;
        for (; i + lanes <= numel; i += lanes) {
            hn::Vec<decltype(du8)> v0;
            hn::Vec<decltype(du8)> v1;
            hn::Vec<decltype(du8)> v2;
            hn::Vec<decltype(du8)> v3;
            hn::LoadInterleaved4(du8, src.data() + i * 4u, v0, v1, v2, v3);
            hn::StoreU(v0, du8, p0 + i);
            hn::StoreU(v1, du8, p1 + i);
            hn::StoreU(v2, du8, p2 + i);
            hn::StoreU(v3, du8, p3 + i);
        }
        for (; i < numel; ++i) {
            const u8* sp = src.data() + i * 4u;
            p0[i] = sp[0];
            p1[i] = sp[1];
            p2[i] = sp[2];
            p3[i] = sp[3];
        }
        if (main_bytes < total) {
            mem_copy(dst + main_bytes, src.data() + main_bytes, total - main_bytes);
        }
        return;
    }

    if (elem_bytes == 8u) {
        const usize numel = total / 8u;
        const usize main_bytes = numel * 8u;
        u8* p0 = dst;
        u8* p1 = dst + numel;
        u8* p2 = dst + numel * 2u;
        u8* p3 = dst + numel * 3u;
        u8* p4 = dst + numel * 4u;
        u8* p5 = dst + numel * 5u;
        u8* p6 = dst + numel * 6u;
        u8* p7 = dst + numel * 7u;

        // 16 elements x 8 bytes = 128 bytes transposed in 3 logarithmic ConcatEven/ConcatOdd passes.
        const hn::FixedTag<u8, 16> d16;
        usize i = 0u;
        for (; i + 16u <= numel; i += 16u) {
            const u8* sp = src.data() + i * 8u;
            const auto r0 = hn::LoadU(d16, sp + 0u);
            const auto r1 = hn::LoadU(d16, sp + 16u);
            const auto r2 = hn::LoadU(d16, sp + 32u);
            const auto r3 = hn::LoadU(d16, sp + 48u);
            const auto r4 = hn::LoadU(d16, sp + 64u);
            const auto r5 = hn::LoadU(d16, sp + 80u);
            const auto r6 = hn::LoadU(d16, sp + 96u);
            const auto r7 = hn::LoadU(d16, sp + 112u);

            const auto u0 = hn::ConcatEven(d16, r1, r0);
            const auto u1 = hn::ConcatOdd(d16, r1, r0);
            const auto u2 = hn::ConcatEven(d16, r3, r2);
            const auto u3 = hn::ConcatOdd(d16, r3, r2);
            const auto u4 = hn::ConcatEven(d16, r5, r4);
            const auto u5 = hn::ConcatOdd(d16, r5, r4);
            const auto u6 = hn::ConcatEven(d16, r7, r6);
            const auto u7 = hn::ConcatOdd(d16, r7, r6);

            const auto v0 = hn::ConcatEven(d16, u2, u0);
            const auto v2 = hn::ConcatOdd(d16, u2, u0);
            const auto v1 = hn::ConcatEven(d16, u3, u1);
            const auto v3 = hn::ConcatOdd(d16, u3, u1);
            const auto v4 = hn::ConcatEven(d16, u6, u4);
            const auto v6 = hn::ConcatOdd(d16, u6, u4);
            const auto v5 = hn::ConcatEven(d16, u7, u5);
            const auto v7 = hn::ConcatOdd(d16, u7, u5);

            hn::StoreU(hn::ConcatEven(d16, v4, v0), d16, p0 + i);
            hn::StoreU(hn::ConcatOdd(d16, v4, v0), d16, p4 + i);
            hn::StoreU(hn::ConcatEven(d16, v5, v1), d16, p1 + i);
            hn::StoreU(hn::ConcatOdd(d16, v5, v1), d16, p5 + i);
            hn::StoreU(hn::ConcatEven(d16, v6, v2), d16, p2 + i);
            hn::StoreU(hn::ConcatOdd(d16, v6, v2), d16, p6 + i);
            hn::StoreU(hn::ConcatEven(d16, v7, v3), d16, p3 + i);
            hn::StoreU(hn::ConcatOdd(d16, v7, v3), d16, p7 + i);
        }
        for (; i < numel; ++i) {
            const u8* sp = src.data() + i * 8u;
            p0[i] = sp[0];
            p1[i] = sp[1];
            p2[i] = sp[2];
            p3[i] = sp[3];
            p4[i] = sp[4];
            p5[i] = sp[5];
            p6[i] = sp[6];
            p7[i] = sp[7];
        }
        if (main_bytes < total) {
            mem_copy(dst + main_bytes, src.data() + main_bytes, total - main_bytes);
        }
        return;
    }

    shuffle_forward_scalar(src, elem_bytes, dst);
#endif
}

void ShuffleReverseHwy(ByteRef src, u32 elem_bytes, u8* dst) {
#if HWY_TARGET == HWY_SCALAR
    shuffle_reverse_scalar(src, elem_bytes, dst);
#else
    const usize total = src.size();
    if (elem_bytes == 2u) {
        const usize numel = total / 2u;
        const usize main_bytes = numel * 2u;
        const u8* p0 = src.data();
        const u8* p1 = src.data() + numel;
        const hn::ScalableTag<u8> du8;
        const usize lanes = hn::Lanes(du8);
        usize i = 0u;
        for (; i + lanes <= numel; i += lanes) {
            const auto v0 = hn::LoadU(du8, p0 + i);
            const auto v1 = hn::LoadU(du8, p1 + i);
            hn::StoreInterleaved2(v0, v1, du8, dst + i * 2u);
        }
        for (; i < numel; ++i) {
            dst[i * 2u] = p0[i];
            dst[i * 2u + 1u] = p1[i];
        }
        if (main_bytes < total) {
            mem_copy(dst + main_bytes, src.data() + main_bytes, total - main_bytes);
        }
        return;
    }

    if (elem_bytes == 4u) {
        const usize numel = total / 4u;
        const usize main_bytes = numel * 4u;
        const u8* p0 = src.data();
        const u8* p1 = src.data() + numel;
        const u8* p2 = src.data() + numel * 2u;
        const u8* p3 = src.data() + numel * 3u;
        const hn::ScalableTag<u8> du8;
        const usize lanes = hn::Lanes(du8);
        usize i = 0u;
        for (; i + lanes <= numel; i += lanes) {
            const auto v0 = hn::LoadU(du8, p0 + i);
            const auto v1 = hn::LoadU(du8, p1 + i);
            const auto v2 = hn::LoadU(du8, p2 + i);
            const auto v3 = hn::LoadU(du8, p3 + i);
            hn::StoreInterleaved4(v0, v1, v2, v3, du8, dst + i * 4u);
        }
        for (; i < numel; ++i) {
            u8* dp = dst + i * 4u;
            dp[0] = p0[i];
            dp[1] = p1[i];
            dp[2] = p2[i];
            dp[3] = p3[i];
        }
        if (main_bytes < total) {
            mem_copy(dst + main_bytes, src.data() + main_bytes, total - main_bytes);
        }
        return;
    }

    if (elem_bytes == 8u) {
        const usize numel = total / 8u;
        const usize main_bytes = numel * 8u;
        const u8* p0 = src.data();
        const u8* p1 = src.data() + numel;
        const u8* p2 = src.data() + numel * 2u;
        const u8* p3 = src.data() + numel * 3u;
        const u8* p4 = src.data() + numel * 4u;
        const u8* p5 = src.data() + numel * 5u;
        const u8* p6 = src.data() + numel * 6u;
        const u8* p7 = src.data() + numel * 7u;

        // Exact inverse of 3-pass ConcatEven/ConcatOdd: 3 logarithmic InterleaveLower/InterleaveUpper passes.
        const hn::FixedTag<u8, 16> d16;
        usize i = 0u;
        for (; i + 16u <= numel; i += 16u) {
            const auto b0 = hn::LoadU(d16, p0 + i);
            const auto b1 = hn::LoadU(d16, p1 + i);
            const auto b2 = hn::LoadU(d16, p2 + i);
            const auto b3 = hn::LoadU(d16, p3 + i);
            const auto b4 = hn::LoadU(d16, p4 + i);
            const auto b5 = hn::LoadU(d16, p5 + i);
            const auto b6 = hn::LoadU(d16, p6 + i);
            const auto b7 = hn::LoadU(d16, p7 + i);

            const auto v0 = hn::InterleaveLower(d16, b0, b4);
            const auto v4 = hn::InterleaveUpper(d16, b0, b4);
            const auto v1 = hn::InterleaveLower(d16, b1, b5);
            const auto v5 = hn::InterleaveUpper(d16, b1, b5);
            const auto v2 = hn::InterleaveLower(d16, b2, b6);
            const auto v6 = hn::InterleaveUpper(d16, b2, b6);
            const auto v3 = hn::InterleaveLower(d16, b3, b7);
            const auto v7 = hn::InterleaveUpper(d16, b3, b7);

            const auto u0 = hn::InterleaveLower(d16, v0, v2);
            const auto u2 = hn::InterleaveUpper(d16, v0, v2);
            const auto u1 = hn::InterleaveLower(d16, v1, v3);
            const auto u3 = hn::InterleaveUpper(d16, v1, v3);
            const auto u4 = hn::InterleaveLower(d16, v4, v6);
            const auto u6 = hn::InterleaveUpper(d16, v4, v6);
            const auto u5 = hn::InterleaveLower(d16, v5, v7);
            const auto u7 = hn::InterleaveUpper(d16, v5, v7);

            u8* dp = dst + i * 8u;
            hn::StoreU(hn::InterleaveLower(d16, u0, u1), d16, dp + 0u);
            hn::StoreU(hn::InterleaveUpper(d16, u0, u1), d16, dp + 16u);
            hn::StoreU(hn::InterleaveLower(d16, u2, u3), d16, dp + 32u);
            hn::StoreU(hn::InterleaveUpper(d16, u2, u3), d16, dp + 48u);
            hn::StoreU(hn::InterleaveLower(d16, u4, u5), d16, dp + 64u);
            hn::StoreU(hn::InterleaveUpper(d16, u4, u5), d16, dp + 80u);
            hn::StoreU(hn::InterleaveLower(d16, u6, u7), d16, dp + 96u);
            hn::StoreU(hn::InterleaveUpper(d16, u6, u7), d16, dp + 112u);
        }
        for (; i < numel; ++i) {
            u8* dp = dst + i * 8u;
            dp[0] = p0[i];
            dp[1] = p1[i];
            dp[2] = p2[i];
            dp[3] = p3[i];
            dp[4] = p4[i];
            dp[5] = p5[i];
            dp[6] = p6[i];
            dp[7] = p7[i];
        }
        if (main_bytes < total) {
            mem_copy(dst + main_bytes, src.data() + main_bytes, total - main_bytes);
        }
        return;
    }

    shuffle_reverse_scalar(src, elem_bytes, dst);
#endif
}

} // namespace HWY_NAMESPACE
} // namespace keel::hdf5::detail
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace keel::hdf5::detail {

HWY_EXPORT(ShuffleForwardHwy);
HWY_EXPORT(ShuffleReverseHwy);

void shuffle_forward_simd(ByteRef src, u32 elem_bytes, u8* dst) noexcept {
    if (elem_bytes != 2u && elem_bytes != 4u && elem_bytes != 8u) {
        shuffle_forward_scalar(src, elem_bytes, dst);
        return;
    }
    if (src.size() < 64u) {
        shuffle_forward_scalar(src, elem_bytes, dst);
        return;
    }
    HWY_DYNAMIC_DISPATCH(ShuffleForwardHwy)(src, elem_bytes, dst);
}

void shuffle_reverse_simd(ByteRef src, u32 elem_bytes, u8* dst) noexcept {
    if (elem_bytes != 2u && elem_bytes != 4u && elem_bytes != 8u) {
        shuffle_reverse_scalar(src, elem_bytes, dst);
        return;
    }
    if (src.size() < 64u) {
        shuffle_reverse_scalar(src, elem_bytes, dst);
        return;
    }
    HWY_DYNAMIC_DISPATCH(ShuffleReverseHwy)(src, elem_bytes, dst);
}

} // namespace keel::hdf5::detail
#endif
