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

// Reusable ping-pong buffer workspace for zero-allocation chunk encoding in streaming writers.
struct FilterEncodeScratch {
    Array<u8> buf_a;
    Array<u8> buf_b;

    explicit FilterEncodeScratch(Allocator* alloc = nullptr) noexcept : buf_a(alloc), buf_b(alloc) {}

    void preallocate_for_chunk(usize uncomp_chunk_bytes, const FilterPipeline& pl);
};

// Runs the forward filter pipeline (0..N-1), setting `out_filter_mask` bits for skipped optional filters.
[[nodiscard]] Result<Array<u8>> apply_filters_encode(const FilterPipeline& pl, ByteRef uncompressed_chunk,
                                                     u32& out_filter_mask, const FileAccessProps& fapl,
                                                     Allocator* alloc = nullptr);

// Zero-allocation forward filter pipeline returning a `ByteRef` pointing into `uncompressed_chunk` (if unfiltered or
// all optional filters skipped) or into `ws.buf_a` / `ws.buf_b`. Valid until `ws` is reused or destroyed.
[[nodiscard]] Result<ByteRef> apply_filters_encode_reusable(const FilterPipeline& pl, ByteRef uncompressed_chunk,
                                                            u32& out_filter_mask, const FileAccessProps& fapl,
                                                            FilterEncodeScratch& ws);

} // namespace keel::hdf5::detail
