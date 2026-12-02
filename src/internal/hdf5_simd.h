#pragma once

#include "keel/core.h"
#include "keel/memory.h"
#include "keel/ref.h"

namespace keel::hdf5::detail {

void shuffle_forward_scalar(ByteRef src, u32 elem_bytes, u8* dst) noexcept;
void shuffle_reverse_scalar(ByteRef src, u32 elem_bytes, u8* dst) noexcept;

#if defined(KEEL_HDF5_WITH_HIGHWAY)
void shuffle_forward_simd(ByteRef src, u32 elem_bytes, u8* dst) noexcept;
void shuffle_reverse_simd(ByteRef src, u32 elem_bytes, u8* dst) noexcept;
#else
inline void shuffle_forward_simd(ByteRef src, u32 elem_bytes, u8* dst) noexcept {
    shuffle_forward_scalar(src, elem_bytes, dst);
}
inline void shuffle_reverse_simd(ByteRef src, u32 elem_bytes, u8* dst) noexcept {
    shuffle_reverse_scalar(src, elem_bytes, dst);
}
#endif

} // namespace keel::hdf5::detail
