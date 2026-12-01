#pragma once

#include "internal/btree_v1.h"
#include "internal/object_header.h"
#include "keel/hdf5/property.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

// Queries any HDF5 chunked layout (v3 BTreeV1 or v4 SingleChunk / Implicit / FixedArray / ExtensibleArray / BTreeV2)
// and returns all allocated chunks intersecting `[box_lo, box_hi_inclusive]` (or all chunks if `box_lo` is empty).
[[nodiscard]] Result<Array<ChunkRecord>> query_chunk_index(const ByteReader& reader, const Superblock& sb,
                                                           const LayoutMessage& layout, ArrayRef<u64> dset_dims,
                                                           u32 disk_elem_bytes, bool has_filters,
                                                           ArrayRef<u64> box_lo, ArrayRef<u64> box_hi_inclusive,
                                                           const FileAccessProps& fapl, Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
