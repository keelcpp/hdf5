#pragma once

#include "internal/superblock.h"
#include "keel/array.h"
#include "keel/function_ref.h"
#include "keel/io.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

struct BTreeV2Header {
    Addr header_addr = kUndefAddr;
    u8 version = 0u;
    u8 type = 0u; // 1..11
    u32 node_size = 0u;
    u16 record_size = 0u;
    u16 depth = 0u;
    u8 split_percent = 100u;
    u8 merge_percent = 40u;
    Addr root_node_addr = kUndefAddr;
    u16 num_records_in_root = 0u;
    u64 total_records = 0u;
};

[[nodiscard]] Result<BTreeV2Header> read_btree_v2_header(const ByteReader& reader, const Superblock& sb,
                                                         Addr bthd_addr);

// Visits every record (`record_size` bytes) in an HDF5 v2 B-tree in in-order traversal.
// Return `false` from `on_record` (with `Error::ok()`) to stop early.
[[nodiscard]] Error iterate_btree_v2(const ByteReader& reader, const Superblock& sb, const BTreeV2Header& hdr,
                                     usize max_depth, FunctionRef<Result<bool>(ByteRef record)> on_record,
                                     Allocator* alloc = nullptr);

// Targeted ordered search in an HDF5 v2 B-tree:
// `cmp_record(rec)` returns `< 0` if target < rec, `0` if target may match rec (calls `on_candidate` AND checks both
// sides in case of hash collisions!), or `> 0` if target > rec.
[[nodiscard]] Error search_btree_v2(const ByteReader& reader, const Superblock& sb, const BTreeV2Header& hdr,
                                    usize max_depth, FunctionRef<i32(ByteRef record)> cmp_record,
                                    FunctionRef<Result<bool>(ByteRef record)> on_candidate,
                                    Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
