#pragma once

#include "keel/array.h"
#include "keel/hdf5/dataspace.h"
#include "keel/hdf5/datatype.h"
#include "keel/hdf5/metadata.h"
#include "keel/hdf5/property.h"
#include "keel/hdf5/storage.h"
#include "keel/result.h"
#include "keel/smart_ptr.h"
#include "keel/string.h"

namespace keel::hdf5 {

namespace detail {
struct FileState;
struct DatasetStreamState;
} // namespace detail

class Group;
class Dataset;
class DatasetStreamWriter;
class CommittedDatatype;
class File;

// Move-only RAII handle to an HDF5 Attribute attached to a Group, Dataset, or CommittedDatatype.
class Attribute {
public:
    Attribute() noexcept = default;
    Attribute(Attribute&&) noexcept = default;
    Attribute& operator=(Attribute&&) noexcept = default;
    Attribute(const Attribute&) = delete;
    Attribute& operator=(const Attribute&) = delete;
    ~Attribute() noexcept = default;

    [[nodiscard]] bool is_valid() const noexcept { return static_cast<bool>(m_state); }
    [[nodiscard]] explicit operator bool() const noexcept { return is_valid(); }

    [[nodiscard]] StringRef name() const noexcept KEEL_LIFETIMEBOUND { return m_name.as_ref(); }
    [[nodiscard]] Addr owner_addr() const noexcept { return m_owner_addr; }
    [[nodiscard]] const Datatype& datatype() const noexcept KEEL_LIFETIMEBOUND { return m_type; }
    [[nodiscard]] const Dataspace& dataspace() const noexcept KEEL_LIFETIMEBOUND { return m_space; }
    [[nodiscard]] Result<AttributeInfo> info(Allocator* alloc = nullptr) const;

    // Reads raw or type-converted attribute payload into caller buffer or newly allocated byte array.
    [[nodiscard]] Result<Array<u8>> read_raw(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Array<u8>> read_as(const Datatype& mem_type, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error read_into(const Datatype& mem_type, MutByteRef out_buf) const;

    // Convenience string & VLen sequence readers (handles fixed-length, VLen string, and VLen sequence attributes).
    [[nodiscard]] Result<Array<String>> read_strings(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<String> read_string_scalar(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Array<Array<u8>>> read_vlen_sequences(Allocator* alloc = nullptr) const;

    // Writes raw or type-converted attribute payload (for fixed-size or VLen attributes).
    [[nodiscard]] Error write_raw(ByteRef raw_bytes);
    [[nodiscard]] Error write_from(const Datatype& mem_type, ByteRef mem_bytes);
    [[nodiscard]] Error write_strings(ArrayRef<StringRef> strings);
    [[nodiscard]] Error write_vlen_sequences(ArrayRef<ByteRef> sequences);

    void close() noexcept { m_state.reset(); }

private:
    friend class Group;
    friend class Dataset;
    friend class CommittedDatatype;
    friend class File;

    Attribute(Arc<detail::FileState> state, Addr owner_addr, String attr_name, Datatype dt, Dataspace ds) noexcept
        : m_state(keel::move(state)), m_owner_addr(owner_addr), m_name(keel::move(attr_name)),
          m_type(keel::move(dt)), m_space(keel::move(ds)) {}

    Arc<detail::FileState> m_state;
    Addr m_owner_addr = kUndefAddr;
    String m_name;
    Datatype m_type;
    Dataspace m_space;
};

// Move-only RAII handle to an HDF5 Dataset (shares ownership of `FileState` so closing `File` first is safe).
class Dataset {
public:
    Dataset() noexcept = default;
    Dataset(Dataset&&) noexcept = default;
    Dataset& operator=(Dataset&&) noexcept = default;
    Dataset(const Dataset&) = delete;
    Dataset& operator=(const Dataset&) = delete;
    ~Dataset() noexcept = default;

    [[nodiscard]] bool is_valid() const noexcept { return static_cast<bool>(m_state) && m_addr != kUndefAddr; }
    [[nodiscard]] explicit operator bool() const noexcept { return is_valid(); }
    [[nodiscard]] Addr addr() const noexcept { return m_addr; }

    [[nodiscard]] Result<Datatype> datatype(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Dataspace> dataspace(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<DatasetInfo> info(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<ObjectInfo> object_info() const;

    // Full or hyperslab/point selection read (maps `file_space` selection -> `mem_space` selection + type conversion).
    [[nodiscard]] Result<Array<u8>> read_all_raw(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Array<u8>> read_all(const Datatype& mem_type, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error read(const Datatype& mem_type, const Dataspace& mem_space, const Dataspace& file_space,
                             MutByteRef out_buf, const DatasetTransferProps& dxpl = {}) const;

    // String & VLen sequence convenience readers (handles both fixed-length and VLen `GCOL` datasets).
    [[nodiscard]] Result<Array<String>> read_strings(const Dataspace& file_space, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Array<String>> read_all_strings(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Array<Array<u8>>> read_vlen_sequences(const Dataspace& file_space,
                                                               Allocator* alloc = nullptr) const;

    // Full or partial (hyperslab/point) write + extent resizing for chunked datasets.
    [[nodiscard]] Error write_all_raw(ByteRef raw_bytes);
    [[nodiscard]] Error write_all(const Datatype& mem_type, ByteRef mem_bytes);
    [[nodiscard]] Error write(const Datatype& mem_type, const Dataspace& mem_space, const Dataspace& file_space,
                              ByteRef in_buf, const DatasetTransferProps& dxpl = {});
    [[nodiscard]] Error write_strings(const Dataspace& file_space, ArrayRef<StringRef> strings);
    [[nodiscard]] Error write_vlen_sequences(const Dataspace& file_space, ArrayRef<ByteRef> sequences);

    [[nodiscard]] Error set_extent(ArrayRef<u64> new_dims);

    // Appends `record_count` slices along dimension 0 (growing `dims[0]` by `record_count`).
    [[nodiscard]] Error append_raw(ByteRef raw_records, u64 record_count = 1u);
    [[nodiscard]] Error append(const Datatype& mem_type, ByteRef records, u64 record_count = 1u);

    // Opens a deterministic O(1) zero-allocation streaming writer resuming at the current end of dimension 0
    // (supports any fixed-size Datatype and any Layout v4 `ExtensibleArray` dataset with fixed inner dimensions,
    // including sub-tiled inner `chunk_dims`).
    [[nodiscard]] Result<DatasetStreamWriter> open_stream_writer(u64 checkpoint_every_chunks = 0u,
                                                                 u64 prealloc_window_bytes = 0u);

    // Attribute operations on this dataset
    [[nodiscard]] Result<Array<String>> list_attributes(IndexField idx_field = IndexField::Name,
                                                        IterOrder order = IterOrder::Increasing,
                                                        Allocator* alloc = nullptr) const;
    [[nodiscard]] bool has_attribute(StringRef attr_name) const noexcept;
    [[nodiscard]] Result<Attribute> open_attribute(StringRef attr_name, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Attribute> create_attribute(StringRef attr_name, const Datatype& type, const Dataspace& space,
                                                     const AttributeCreateProps& acpl = {},
                                                     Allocator* alloc = nullptr);
    [[nodiscard]] Error delete_attribute(StringRef attr_name);

    void close() noexcept {
        m_state.reset();
        m_addr = kUndefAddr;
    }

private:
    friend class Group;
    friend class File;
    friend class DatasetStreamWriter;

    Dataset(Arc<detail::FileState> state, Addr obj_addr, DatasetAccessProps dapl) noexcept
        : m_state(keel::move(state)), m_addr(obj_addr), m_dapl(keel::move(dapl)) {}

    Arc<detail::FileState> m_state;
    Addr m_addr = kUndefAddr;
    DatasetAccessProps m_dapl;
};

// Move-only RAII handle to a named/committed Datatype object in an HDF5 file.
class CommittedDatatype {
public:
    CommittedDatatype() noexcept = default;
    CommittedDatatype(CommittedDatatype&&) noexcept = default;
    CommittedDatatype& operator=(CommittedDatatype&&) noexcept = default;
    CommittedDatatype(const CommittedDatatype&) = delete;
    CommittedDatatype& operator=(const CommittedDatatype&) = delete;
    ~CommittedDatatype() noexcept = default;

    [[nodiscard]] bool is_valid() const noexcept { return static_cast<bool>(m_state) && m_addr != kUndefAddr; }
    [[nodiscard]] explicit operator bool() const noexcept { return is_valid(); }
    [[nodiscard]] Addr addr() const noexcept { return m_addr; }

    [[nodiscard]] Result<Datatype> datatype(Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<ObjectInfo> object_info() const;

    [[nodiscard]] Result<Array<String>> list_attributes(IndexField idx_field = IndexField::Name,
                                                        IterOrder order = IterOrder::Increasing,
                                                        Allocator* alloc = nullptr) const;
    [[nodiscard]] bool has_attribute(StringRef attr_name) const noexcept;
    [[nodiscard]] Result<Attribute> open_attribute(StringRef attr_name, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Attribute> create_attribute(StringRef attr_name, const Datatype& type, const Dataspace& space,
                                                     const AttributeCreateProps& acpl = {},
                                                     Allocator* alloc = nullptr);
    [[nodiscard]] Error delete_attribute(StringRef attr_name);

    void close() noexcept {
        m_state.reset();
        m_addr = kUndefAddr;
    }

private:
    friend class Group;
    friend class File;
    friend class DatasetStreamWriter;

    CommittedDatatype(Arc<detail::FileState> state, Addr obj_addr) noexcept
        : m_state(keel::move(state)), m_addr(obj_addr) {}

    Arc<detail::FileState> m_state;
    Addr m_addr = kUndefAddr;
};

// Move-only RAII handle to an HDF5 Group (root group or subgroup).
class Group {
public:
    Group() noexcept = default;
    Group(Group&&) noexcept = default;
    Group& operator=(Group&&) noexcept = default;
    Group(const Group&) = delete;
    Group& operator=(const Group&) = delete;
    ~Group() noexcept = default;

    [[nodiscard]] bool is_valid() const noexcept { return static_cast<bool>(m_state) && m_addr != kUndefAddr; }
    [[nodiscard]] explicit operator bool() const noexcept { return is_valid(); }
    [[nodiscard]] Addr addr() const noexcept { return m_addr; }

    [[nodiscard]] Result<GroupInfo> info() const;
    [[nodiscard]] Result<ObjectInfo> object_info() const;

    // Link & child discovery
    [[nodiscard]] Result<Array<LinkInfo>> list_links(IndexField idx_field = IndexField::Name,
                                                     IterOrder order = IterOrder::Increasing,
                                                     Allocator* alloc = nullptr) const;
    [[nodiscard]] bool exists(StringRef rel_path, const LinkAccessProps& lapl = {}) const noexcept;
    [[nodiscard]] Result<LinkInfo> link_info(StringRef link_name, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<ObjectInfo> child_object_info(StringRef rel_path, const LinkAccessProps& lapl = {}) const;

    // Opening & creating child objects (accepts single names or slash-separated paths relative to this group)
    [[nodiscard]] Result<Group> open_group(StringRef path, const LinkAccessProps& lapl = {}) const;
    [[nodiscard]] Result<Group> create_group(StringRef path, const LinkCreateProps& lcpl = {},
                                             const GroupCreateProps& gcpl = {});

    [[nodiscard]] Result<Dataset> open_dataset(StringRef path, const DatasetAccessProps& dapl = {},
                                               const LinkAccessProps& lapl = {}) const;
    [[nodiscard]] Result<Dataset> create_dataset(StringRef path, const Datatype& type, const Dataspace& space,
                                                 const LinkCreateProps& lcpl = {},
                                                 const DatasetCreateProps& dcpl = {},
                                                 const DatasetAccessProps& dapl = {});
    [[nodiscard]] Result<DatasetStreamWriter> create_stream_dataset(StringRef path, const Datatype& type,
                                                                    const StreamDatasetSpec& spec,
                                                                    const LinkCreateProps& lcpl = {});

    [[nodiscard]] Result<CommittedDatatype> open_datatype(StringRef path, const LinkAccessProps& lapl = {}) const;
    [[nodiscard]] Result<CommittedDatatype> commit_datatype(StringRef path, const Datatype& type,
                                                            const LinkCreateProps& lcpl = {});

    // Link creation, moving, and deletion
    [[nodiscard]] Error create_hard_link(StringRef new_link_path, const Group& target_base, StringRef target_path,
                                         const LinkCreateProps& lcpl = {}, const LinkAccessProps& lapl = {});
    [[nodiscard]] Error create_soft_link(StringRef link_path, StringRef target_path, const LinkCreateProps& lcpl = {});
    [[nodiscard]] Error create_external_link(StringRef link_path, StringRef ext_filename, StringRef ext_obj_path,
                                             const LinkCreateProps& lcpl = {});
    [[nodiscard]] Error move_link(StringRef src_path, const Group& dst_base, StringRef dst_path,
                                  const LinkCreateProps& lcpl = {}, const LinkAccessProps& lapl = {});
    [[nodiscard]] Error delete_link(StringRef link_path, const LinkAccessProps& lapl = {});

    // Attribute operations on this group
    [[nodiscard]] Result<Array<String>> list_attributes(IndexField idx_field = IndexField::Name,
                                                        IterOrder order = IterOrder::Increasing,
                                                        Allocator* alloc = nullptr) const;
    [[nodiscard]] bool has_attribute(StringRef attr_name) const noexcept;
    [[nodiscard]] Result<Attribute> open_attribute(StringRef attr_name, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<Attribute> create_attribute(StringRef attr_name, const Datatype& type, const Dataspace& space,
                                                     const AttributeCreateProps& acpl = {},
                                                     Allocator* alloc = nullptr);
    [[nodiscard]] Error delete_attribute(StringRef attr_name);

    void close() noexcept {
        m_state.reset();
        m_addr = kUndefAddr;
    }

private:
    friend class File;

    Group(Arc<detail::FileState> state, Addr obj_addr) noexcept : m_state(keel::move(state)), m_addr(obj_addr) {}

    Arc<detail::FileState> m_state;
    Addr m_addr = kUndefAddr;
};

// Move-only RAII handle to an open HDF5 container (disk file, `ByteReader`, or `ReadWriteStore`).
class File {
public:
    File() noexcept = default;
    File(File&&) noexcept = default;
    File& operator=(File&&) noexcept = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    ~File() noexcept;

    // Format detection (searches offset 0, 512, 1024, 2048, ... for the 8-byte HDF5 signature; returns userblock offset).
    [[nodiscard]] static Optional<u64> detect_signature(const ByteReader& reader) noexcept;
    [[nodiscard]] static Optional<u64> detect_signature(ByteRef bytes) noexcept;
    [[nodiscard]] static bool is_hdf5(const ByteReader& reader) noexcept {
        return detect_signature(reader).has_value();
    }
    [[nodiscard]] static bool is_hdf5(ByteRef bytes) noexcept { return detect_signature(bytes).has_value(); }

    // Open existing HDF5 files / streams
    [[nodiscard]] static Result<File> open(StringRef path, OpenMode mode = OpenMode::ReadOnly,
                                           const FileAccessProps& fapl = {}, Allocator* alloc = nullptr);
    [[nodiscard]] static Result<File> open_reader(const ByteReader& reader, const FileAccessProps& fapl = {},
                                                  Allocator* alloc = nullptr);
    [[nodiscard]] static Result<File> open_owned_reader(UniquePtr<ByteReader> reader, const FileAccessProps& fapl = {},
                                                        Allocator* alloc = nullptr);
    [[nodiscard]] static Result<File> open_bytes(ByteRef bytes, const FileAccessProps& fapl = {},
                                                 Allocator* alloc = nullptr);
    [[nodiscard]] static Result<File> open_store(UniquePtr<ReadWriteStore> store, OpenMode mode = OpenMode::ReadOnly,
                                                 const FileAccessProps& fapl = {}, Allocator* alloc = nullptr);

    // Create new HDF5 files / in-memory stores
    [[nodiscard]] static Result<File> create(StringRef path, CreateMode mode = CreateMode::Truncate,
                                             const FileCreateProps& fcpl = {}, const FileAccessProps& fapl = {},
                                             Allocator* alloc = nullptr);
    [[nodiscard]] static Result<File> create_in_store(UniquePtr<ReadWriteStore> store, const FileCreateProps& fcpl = {},
                                                      const FileAccessProps& fapl = {}, Allocator* alloc = nullptr);

    [[nodiscard]] bool is_open() const noexcept { return static_cast<bool>(m_state); }
    [[nodiscard]] explicit operator bool() const noexcept { return is_open(); }
    [[nodiscard]] bool is_writable() const noexcept;

    [[nodiscard]] FileInfo info() const noexcept;
    [[nodiscard]] Result<Array<u8>> read_userblock(Allocator* alloc = nullptr) const;
    [[nodiscard]] Error write_userblock(ByteRef userblock_bytes);

    [[nodiscard]] Group root() const noexcept;
    [[nodiscard]] Result<Group> open_group(StringRef path, const LinkAccessProps& lapl = {}) const;
    [[nodiscard]] Result<Group> create_group(StringRef path, const LinkCreateProps& lcpl = {},
                                             const GroupCreateProps& gcpl = {});
    [[nodiscard]] Result<Dataset> open_dataset(StringRef path, const DatasetAccessProps& dapl = {},
                                               const LinkAccessProps& lapl = {}) const;
    [[nodiscard]] Result<Dataset> create_dataset(StringRef path, const Datatype& type, const Dataspace& space,
                                                 const LinkCreateProps& lcpl = {},
                                                 const DatasetCreateProps& dcpl = {},
                                                 const DatasetAccessProps& dapl = {});
    [[nodiscard]] Result<DatasetStreamWriter> create_stream_dataset(StringRef path, const Datatype& type,
                                                                    const StreamDatasetSpec& spec,
                                                                    const LinkCreateProps& lcpl = {});
    [[nodiscard]] Result<CommittedDatatype> open_datatype(StringRef path, const LinkAccessProps& lapl = {}) const;

    // Reference creation & dereferencing (`H5R.create`, `H5R.dereference`, `H5R.get_region`, `H5R.get_name`, MAT v7.3 `/#refs#`)
    [[nodiscard]] Result<ObjectRef> create_object_ref(StringRef path, const LinkAccessProps& lapl = {}) const;
    [[nodiscard]] Result<RegionRef> create_region_ref(StringRef dataset_path, const Dataspace& selection_space,
                                                      const LinkAccessProps& lapl = {});
    [[nodiscard]] Result<ObjectInfo> deref_info(ObjectRef ref) const;
    [[nodiscard]] Result<Group> deref_group(ObjectRef ref) const;
    [[nodiscard]] Result<Dataset> deref_dataset(ObjectRef ref, const DatasetAccessProps& dapl = {}) const;
    [[nodiscard]] Result<CommittedDatatype> deref_datatype(ObjectRef ref) const;
    [[nodiscard]] Result<ResolvedRegionRef> deref_region(RegionRef ref, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<String> get_object_name(Addr obj_addr, Allocator* alloc = nullptr) const;
    [[nodiscard]] Result<String> get_object_comment(Addr obj_addr, Allocator* alloc = nullptr) const;
    [[nodiscard]] Error set_object_comment(Addr obj_addr, StringRef comment);

    // Per-file diagnostic error log (thread-safe/instance-scoped for `H5E`)
    [[nodiscard]] ArrayRef<ErrorEntry> error_stack() const noexcept KEEL_LIFETIMEBOUND;
    void clear_error_stack() noexcept;

    [[nodiscard]] Error flush();
    [[nodiscard]] Error close();

private:
    explicit File(Arc<detail::FileState> state) noexcept : m_state(keel::move(state)) {}

    Arc<detail::FileState> m_state;
};

// Zero-allocation, O(1) deterministic streaming writer for open-ended HDF5 datasets of any rank and fixed-size
// `Datatype` (scalars, multi-channel signals, Compound records, N-D tensors, images) backed by a disk-resident
// Layout v4 Extensible Array (`EAHD`/`EAIB`/`EASB`/`EADB`).
// Multiple `DatasetStreamWriter` instances may be open simultaneously on different datasets of the same `File`.
class DatasetStreamWriter {
public:
    DatasetStreamWriter() noexcept = default;
    DatasetStreamWriter(DatasetStreamWriter&& other) noexcept;
    DatasetStreamWriter& operator=(DatasetStreamWriter&& other) noexcept;
    DatasetStreamWriter(const DatasetStreamWriter&) = delete;
    DatasetStreamWriter& operator=(const DatasetStreamWriter&) = delete;
    ~DatasetStreamWriter() noexcept;

    [[nodiscard]] bool is_open() const noexcept;
    [[nodiscard]] explicit operator bool() const noexcept { return is_open(); }

    [[nodiscard]] Addr dataset_addr() const noexcept;
    [[nodiscard]] const Datatype& datatype() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u64> slice_dims() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] ArrayRef<u64> chunk_dims() const noexcept KEEL_LIFETIMEBOUND;
    [[nodiscard]] u64 records_per_chunk() const noexcept;
    [[nodiscard]] usize record_byte_size() const noexcept;
    [[nodiscard]] u64 records_written() const noexcept;
    [[nodiscard]] u64 published_records() const noexcept;
    [[nodiscard]] u64 chunks_written() const noexcept;
    [[nodiscard]] Result<Dataset> dataset() const;

    // Appends `record_count` slices already encoded in on-disk dataset `Datatype`
    // (`raw_records.size() == record_count * record_byte_size()`).
    // Performs 0 heap allocations in steady state (and 0 memory copies when `records_per_chunk == 1`, untiled, and unfiltered).
    [[nodiscard]] Error append_raw(ByteRef raw_records, u64 record_count = 1u);

    // Appends `record_count` slices converting from `mem_type` to on-disk dataset `Datatype` if needed (0 steady-state allocations).
    [[nodiscard]] Error append(const Datatype& mem_type, ByteRef records, u64 record_count = 1u);

    // Typed convenience wrapper for contiguous scalar/slice buffers (`u8`, `u16`, `i32`, `f32`, `f64`, `u64`, ...).
    template <Hdf5Scalar T>
    [[nodiscard]] Error append_elements(ArrayRef<T> elems, u64 record_count = 1u) {
        const ByteRef raw(reinterpret_cast<const u8*>(elems.data()), elems.size() * sizeof(T));
        const Datatype mtype = Datatype::of<T>();
        return append(mtype, raw, record_count);
    }

    // Publishes all appended records in crash-atomic SWMR bottom-up order:
    // `chunk data -> EADB/EASB/EAIB/EAHD -> OHDR Dataspace dims[0] -> Superblock eoa` (without calling OS fsync).
    [[nodiscard]] Error checkpoint();

    // Performs `checkpoint()` followed by `ReadWriteStore::flush()` (OS file flush).
    [[nodiscard]] Error flush();

    // Finalizes the stream (flushing any partial tail chunk-row, `ExtensibleArray`, `OHDR`, and `Superblock`) and detaches.
    [[nodiscard]] Error close();

private:
    friend class Group;
    friend class Dataset;
    friend class File;

    explicit DatasetStreamWriter(UniquePtr<detail::DatasetStreamState> impl) noexcept;

    UniquePtr<detail::DatasetStreamState> m_impl;
};

} // namespace keel::hdf5
