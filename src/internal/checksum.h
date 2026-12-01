#pragma once

#include "keel/core.h"
#include "keel/ref.h"

namespace keel::hdf5::detail {

// Exact HDF5 metadata checksum: Bob Jenkins `lookup3` (`hashlittle`) with `initval` (0 in HDF5 v2/v3).
[[nodiscard]] u32 lookup3_checksum(ByteRef data, u32 initval = 0u) noexcept;

// Exact HDF5 filter ID 3 checksum (`H5_checksum_fletcher32`, portable big-endian 16-bit word accumulation).
[[nodiscard]] u32 fletcher32_hdf5(ByteRef data) noexcept;

// Pre-HDF5-1.6.4 legacy little-endian 16-bit word variant accepted on read as fallback by libhdf5.
[[nodiscard]] u32 fletcher32_hdf5_legacy_le(ByteRef data) noexcept;

} // namespace keel::hdf5::detail
