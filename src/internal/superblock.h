#pragma once

#include "keel/array.h"
#include "keel/bits.h"
#include "keel/hdf5/types.h"
#include "keel/io.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

struct Superblock {
    u64 signature_offset = 0u; // Userblock byte length (0, 512, 1024, ...)
    u8 version = 2u;           // 0, 1, 2, or 3
    u8 sizeof_addr = 8u;       // 2, 4, or 8
    u8 sizeof_size = 8u;       // 2, 4, or 8
    u8 consistency_flags = 0u;

    // v0 / v1 B-tree K parameters
    u16 group_leaf_k = 4u;
    u16 group_internal_k = 16u;
    u16 indexed_storage_k = 32u;

    Addr base_addr = 0u; // File-relative byte offset corresponding to logical address 0
    Addr freespace_addr = kUndefAddr;
    Addr eoa = 0u; // Absolute end-of-file address (`base_addr + logical_eoa` per HDF5 Spec IV.A.1)
    Addr driver_info_addr = kUndefAddr;
    Addr super_ext_addr = kUndefAddr;

    // Root group location:
    // - Always populated with `root_group_ohdr_addr`.
    // - On v0/v1, `root_btree_addr` and `root_local_heap_addr` may also be cached in the root symbol-table entry.
    Addr root_group_ohdr_addr = kUndefAddr;
    Addr root_btree_addr = kUndefAddr;
    Addr root_local_heap_addr = kUndefAddr;

    // Converts a logical HDF5 `Addr` to an absolute byte offset in the `ByteReader` / `ReadWriteStore`.
    [[nodiscard]] constexpr Result<u64> to_file_offset(Addr logical_addr) const noexcept {
        if (logical_addr == kUndefAddr) return Error{ErrorCode::InvalidData, 0};
        if (const auto r = checked_add(base_addr, logical_addr)) return *r;
        return Error{ErrorCode::Overflow, 0};
    }
};

// Detects and decodes Superblock v0, v1, v2, or v3 from `reader`.
[[nodiscard]] Result<Superblock> read_superblock(const ByteReader& reader);

// Encodes Superblock (v0, v2, or v3) into bytes ready to be written at `sb.signature_offset`.
[[nodiscard]] Result<Array<u8>> encode_superblock(const Superblock& sb, Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
