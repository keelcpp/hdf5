#pragma once

#include "internal/binary_io.h"
#include "internal/object_header.h"
#include "keel/hdf5/dataspace.h"
#include "keel/hdf5/datatype.h"
#include "keel/hdf5/property.h"
#include "keel/io.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

struct LinearRun {
    u64 linear_index = 0u;
    u64 count = 0u;
};

// Materializes the ordered list of 1D linear runs (in row-major dataspace coordinates) for `space`.
[[nodiscard]] Result<Array<LinearRun>> build_selection_runs(const Dataspace& space, Allocator* alloc = nullptr);

// Decodes an HDF5 serialized dataspace selection (`H5S_SEL_NONE/POINTS/HYPERSLABS/ALL`) from `cur` into `space`.
[[nodiscard]] Error decode_serialized_selection(BinaryCursor& cur, Dataspace& space, Allocator* scratch_alloc);

// Reads selected elements from `oh` (Compact, Contiguous, External, or Chunked) in `file_space`,
// converts from `oh.datatype` to `mem_type`, and scatters into `mem_space` within `out_buf`.
[[nodiscard]] Error read_dataset_selection(const ByteReader& reader, const Superblock& sb, const ParsedObjectHeader& oh,
                                           const Datatype& mem_type, const Dataspace& mem_space,
                                           const Dataspace& file_space, MutByteRef out_buf, const FileAccessProps& fapl,
                                           const DatasetAccessProps& dapl, Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
