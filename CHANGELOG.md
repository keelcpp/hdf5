# Changelog

All notable changes to `keel::hdf5` (`keel_hdf5`) will be documented in this file.

## [1.2.1] - 2026-12-03

### Changed
- **Domain-Neutral N-D Streaming & Arbitrary Chunk Tiling (`StreamDatasetSpec` / `DatasetStreamWriter`)**:
  - Generalized streaming API to domain-neutral N-D slices/records (`slice_dims`, `chunk_dims`, `records_per_chunk`, `record_byte_size`, `records_written`, `published_records`) supporting arbitrary fixed-size HDF5 datatypes (`Compound`, multi-channel arrays, scalars, N-D tensors) and arbitrary inner `chunk_dims` sub-tiling (including non-divisor edge-padded tiles and partial-slab resume in `Dataset::open_stream_writer`).
  - Removed function-local `static` fallback object in `DatasetStreamWriter::datatype()`.
- **Removed Hardcoded Byte & Chunk Ceilings (`0` = Unlimited by Default)**:
  - Set `kDefaultMaxDecompressBytes = 0`, `kDefaultMaxChunks = 0`, `kDefaultChunkCacheBytes = 0`, and `DatasetTransferProps::max_temp_buffer_bytes = 0`, replacing internal `4M` / `16 MiB` / `64 MiB` / `512 MiB` magic caps across `heaps.cpp`, `object_header.cpp`, `dataspace.cpp`, `chunk_index.cpp`, `btree_v1.cpp`, `selection_iter.cpp`, and `writer_core.cpp` with exact `reader.size()` and `usize` overflow bounds checks (while still honoring explicit non-zero sandboxing limits in `FileAccessProps`).
- **Zero-Copy Axis-0 Slice Fast Path in `Dataset::read`**:
  - Added direct single-read / single-decode fast path in `read_dataset_selection` for contiguous slices along dimension `0` when inner chunk dimensions match dataset dimensions, eliminating intermediate buffers and row-by-row copy loops.

## [1.2.0] - 2026-12-03

### Added
- **Deterministic `O(1)` Streaming Writer (`DatasetStreamWriter` & `StreamDatasetSpec`)**:
  - `File::create_stream_dataset`, `Group::create_stream_dataset`, and `Dataset::open_stream_writer` for continuous open-ended frame and telemetry recording (`append_raw`, `append`, `append_elements<T>`, `checkpoint`, `flush`, `close`) with strictly `0` heap allocations per frame in steady state and concurrent multi-stream support on the same `File`.
  - Full disk-resident HDF5 Layout v4 **Extensible Array** incremental index writer (`EAHD` / `EAIB` / `EASB` / `EADB`, `idx_type = 4`, unpaged and `1024`-entry paged data blocks with MSB page-init bitmaps) operating in `O(1)` time and `O(1)` RAM with zero dead space in the `.h5` container.
  - Crash-atomic SWMR bottom-up checkpointing (`checkpoint_every_chunks` and `File::flush()`) with fast in-place `OHDR` v2 `Dataspace` `dims[0]` + `lookup3` patching.
- **`Datatype::of<T>()` & `Hdf5Scalar` Concept**: Compile-time native scalar factory for primitive integer and IEEE floating-point types.
- **Convenience `Dataset::append` & `Dataset::append_raw`**: One-call axis-0 extension and write for chunked datasets.
- **Rolling OS File Preallocation**: `ReadWriteStore::preallocate`, `FileAccessProps::prealloc_window_bytes`, and `StreamDatasetSpec::prealloc_window_bytes` backed by `keel` `1.5.1` (`File::preallocate` / `File::resize`).
- **Streaming Benchmark**: `benchmarks/bench_hdf5_stream.cpp` measuring throughput and `p50` / `p99` / `max` per-frame latency on `1024 × 1024 × 16-bit` streams.

### Changed
- **Zero-Allocation Filter Encoding (`FilterEncodeScratch`)**: Reusable ping-pong filter workspace eliminating intermediate copies and heap allocations across `Shuffle`, `LZ4`, `Deflate`, and `Fletcher32`.
- **`Dataset::write` Fast Paths**: `O(1)` `store->truncate` zero-fill for contiguous datasets, incremental `O(1)` chunk updates for `ExtensibleArray` datasets, and zero-split whole-chunk fast path along axis `0`.

### Fixed
- **`ExtensibleArray` Header Reader (`chunk_index.cpp`)**: Fixed `EAHD` `max_idx_set` field offset (5th `sizeof_size` stat field before `nelmts`, matching `H5EAcache.c`).

## [1.1.0] - 2026-12-02

### Added
- Google Highway SIMD byte-shuffle/unshuffle (`AVX2` / `SSE2` / `NEON`) and zero-reallocation `Deflate` chunk decoding.

## [1.0.0] - 2026-12-01

### Added
- Initial clean-room C++20 HDF5 Superblock v0/v1/v2/v3 reader and writer (`Compact`, `Contiguous`, `Chunked` v3/v4, `Virtual` datasets, groups, attributes, references, and filter pipeline).
