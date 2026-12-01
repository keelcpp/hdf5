#pragma once

#include "internal/heaps.h"
#include "internal/superblock.h"
#include "keel/array.h"
#include "keel/function_ref.h"
#include "keel/hdf5/metadata.h"
#include "keel/io.h"
#include "keel/result.h"
#include "keel/small_array.h"

namespace keel::hdf5::detail {

struct ChunkRecord {
    SmallArray<u64, 4> elem_offset; // Element start coordinates [0..rank-1] (multiples of chunk_dims)
    Addr chunk_addr = kUndefAddr;
    u64 nbytes = 0u;
    u32 filter_mask = 0u;

    ChunkRecord() noexcept = default;
    explicit ChunkRecord(Allocator* alloc) noexcept : elem_offset(alloc) {}
};

// Iterates all links stored in an old-style Group Symbol Table (`TREE` type 0 + `SNOD` + `LocalHeap`).
[[nodiscard]] Result<Array<LinkInfo>> read_symbol_table_links(const ByteReader& reader, const Superblock& sb,
                                                              Addr btree_addr, const LocalHeap& lheap, usize max_depth,
                                                              Allocator* alloc = nullptr);

// O(log N) lookup of a single link by name in a Group Symbol Table.
[[nodiscard]] Result<Optional<LinkInfo>> find_symbol_table_link(const ByteReader& reader, const Superblock& sb,
                                                                Addr btree_addr, const LocalHeap& lheap,
                                                                StringRef target_name, usize max_depth,
                                                                Allocator* alloc = nullptr);

// Collects all allocated chunks in a v1 B-tree (`TREE` type 1, Layout v3) whose `[elem_offset, elem_offset + chunk_dims)`
// intersects `[box_lo, box_hi_inclusive]` (pass empty `box_lo` to collect all chunks).
[[nodiscard]] Result<Array<ChunkRecord>> query_btree_v1_chunks(const ByteReader& reader, const Superblock& sb,
                                                               Addr btree_addr, ArrayRef<u64> chunk_dims,
                                                               ArrayRef<u64> box_lo, ArrayRef<u64> box_hi_inclusive,
                                                               usize max_depth, usize max_chunks,
                                                               Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
