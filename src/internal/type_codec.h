#pragma once

#include "internal/binary_io.h"
#include "keel/hdf5/datatype.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

// Decodes an HDF5 Datatype message (versions 1..4) advancing `cur` past the exact datatype bytes.
[[nodiscard]] Result<Datatype> decode_datatype(BinaryCursor& cur, u8 sizeof_addr, usize depth, usize max_depth,
                                               Allocator* alloc = nullptr);

[[nodiscard]] Result<Datatype> decode_datatype_bytes(ByteRef bytes, u8 sizeof_addr, usize max_depth = 64u,
                                                     Allocator* alloc = nullptr);

// Encodes `dt` into an HDF5 Datatype message (`use_v3 == true` emits compact v3 Compound/Enum/Array for V18+).
[[nodiscard]] Result<Array<u8>> encode_datatype(const Datatype& dt, u8 sizeof_addr, bool use_v3 = true,
                                                Allocator* alloc = nullptr);

// On-disk byte width of a single element of `dt` inside a dataset/attribute (differs from `dt.byte_size` only for
// VarLen and Reference when `sizeof_addr != 8`).
[[nodiscard]] constexpr u32 on_disk_type_size(const Datatype& dt, u8 sizeof_addr) noexcept {
    if (dt.kind == TypeClass::VarLen) {
        return 4u + as<u32>(sizeof_addr) + 4u;
    }
    if (dt.kind == TypeClass::Reference) {
        if (dt.ref_kind == RefType::Object1) return as<u32>(sizeof_addr);
        if (dt.ref_kind == RefType::DatasetRegion1) return as<u32>(sizeof_addr) + 4u;
    }
    return dt.byte_size;
}

} // namespace keel::hdf5::detail
