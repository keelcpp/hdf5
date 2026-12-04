# keel::hdf5

General-purpose, zero-STL C++20 HDF5 library for the [keel](https://github.com/keelcpp/keel) ecosystem — supporting Superblock v0–v3, Object Header v1–v2, Data Layout v3/v4 (`Compact`, `Contiguous`, `SingleChunk`, `Implicit`, `FixedArray`, `ExtensibleArray`, `BTreeV1`, `BTreeV2`, `Virtual` datasets, external data segments), full filter pipeline (`Shuffle` with Highway SIMD, `Deflate`, `LZ4`, `Fletcher32`, `NBit`, `ScaleOffset`, custom plugins), hyperslab & point selections, references, MAT v7.3 compatibility, and zero-allocation deterministic `O(1)` streaming writes.

- Zero STL headers in public headers; `-fno-exceptions -fno-rtti` compatible.
- No artificial byte or chunk ceilings by default (`0` = bounded only by file size, address space, and allocator; optional sandboxing limits in `FileAccessProps`).

## SAST Tools

[![PVS-Studio](https://img.shields.io/badge/PVS--Studio-SAST%20Verified-01a8e5?style=for-the-badge)](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source)

[PVS-Studio](https://pvs-studio.com/pvs-studio/?utm_source=website&utm_medium=github&utm_campaign=open_source) - static code analyzer for Enterprise (C, C++, C#, Go, and Java) and Web (JS and TS) development.

## Continuous Streaming (`DatasetStreamWriter`)

`DatasetStreamWriter` writes open-ended streams of **any fixed-size HDF5 `Datatype`** (scalars, multi-channel vectors, `Compound` telemetry records, N-D tensors, images) backed by a disk-resident Layout v4 `ExtensibleArray` (`EAHD`/`EAIB`/`EASB`/`EADB`) in `O(1)` time and `O(1)` RAM with `0` steady-state heap allocations:

```cpp
#include "keel/hdf5.h"

using namespace keel::hdf5;

auto f_res = File::create("acquisition.h5");
File f = keel::move(f_res.value());

// 1. N-D tensor stream {0, D1, D2} -> {kUnlimitedDim, D1, D2} with Shuffle + LZ4
const keel::u64 slice_shape[2] = {256u, 512u};
StreamDatasetSpec sig_spec{};
sig_spec.set_slice_dims(keel::ArrayRef<const keel::u64>(slice_shape, 2u));
sig_spec.records_per_chunk = 1u; // or arbitrary N-D tiling via `sig_spec.set_chunk_dims(...)`
sig_spec.filters.add_shuffle();
sig_spec.filters.add_lz4();
sig_spec.checkpoint_every_chunks = 100u; // crash-atomic SWMR checkpoint

// 2. Concurrent Compound / scalar stream on the same file
StreamDatasetSpec ts_spec{};
ts_spec.records_per_chunk = 256u;

auto w_sig = f.create_stream_dataset("/channels", Datatype::float32(), sig_spec);
auto w_ts  = f.create_stream_dataset("/timestamps_ns", Datatype::uint64(), ts_spec);

// Hot loop: 0 heap allocations per record
// w_sig->append_elements<keel::f32>(slice_buf, 1u);
// w_ts->append_elements<keel::u64>(keel::ArrayRef<const keel::u64>(&ts_ns, 1u), 1u);

(void)w_sig->close();
(void)w_ts->close();
(void)f.close();
```

## License

Zero-Clause BSD ([0BSD](LICENSE)).
