#pragma once

#include "keel/array.h"
#include "keel/hdf5/datatype.h"
#include "keel/hdf5/filter.h"
#include "keel/hdf5/property.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

// Populates dataset-local `cd_values` on `pl` at dataset creation time (Shuffle elem size, NBit tree, ScaleOffset).
[[nodiscard]] Error populate_local_filter_params(FilterPipeline& pl, const Datatype& dtype, ArrayRef<u64> chunk_dims,
                                                 ByteRef fill_value, bool has_fill_value);

// Runs the reverse filter pipeline (from last filter down to 0, skipping filters whose bit in `filter_mask` is set).
[[nodiscard]] Result<Array<u8>> apply_filters_decode(const FilterPipeline& pl, u32 filter_mask, ByteRef raw_chunk,
                                                     usize expected_uncompressed_bytes, const FileAccessProps& fapl,
                                                     Allocator* alloc = nullptr);

// Runs the forward filter pipeline (0..N-1), setting `out_filter_mask` bits for skipped optional filters.
[[nodiscard]] Result<Array<u8>> apply_filters_encode(const FilterPipeline& pl, ByteRef uncompressed_chunk,
                                                     u32& out_filter_mask, const FileAccessProps& fapl,
                                                     Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
