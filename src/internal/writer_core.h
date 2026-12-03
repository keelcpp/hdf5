#pragma once

#include "internal/btree_v1.h"
#include "internal/file_state.h"
#include "internal/object_header.h"
#include "keel/function_ref.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

struct RawOhMessage {
    u16 type = 0u;
    u8 flags = 0u; // bit 0 = constant, bit 1 = shared
    Array<u8> payload;

    RawOhMessage() noexcept = default;
    explicit RawOhMessage(Allocator* alloc) noexcept : payload(alloc) {}
    RawOhMessage(u16 t, u8 f, Array<u8> p) noexcept : type(t), flags(f), payload(keel::move(p)) {}
};

// ============================================================================
// Object Header Message Encoders
// ============================================================================

[[nodiscard]] Result<Array<u8>> encode_dataspace_message(const Dataspace& ds, const Superblock& sb, bool use_v2,
                                                         Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<u8>> encode_link_message(const LinkInfo& li, const Superblock& sb,
                                                    Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<u8>> encode_layout_message(const LayoutMessage& lm, const Superblock& sb, u32 disk_elem_sz,
                                                      Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<u8>> encode_filter_pipeline_message(const FilterPipeline& fp, bool use_v2,
                                                               Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<u8>> encode_fill_value_message(FillTime fill_time, AllocTime alloc_time,
                                                          bool has_explicit_fill, ByteRef fill_bytes, bool use_v3,
                                                          Allocator* alloc = nullptr);

[[nodiscard]] Array<u8> encode_group_info_message(u16 max_compact, u16 min_dense, Allocator* alloc = nullptr);

[[nodiscard]] Array<u8> encode_link_info_message(bool track_order, bool index_order, i64 max_corder,
                                                 const Superblock& sb, Allocator* alloc = nullptr);

[[nodiscard]] Array<u8> encode_symbol_table_message(Addr btree_addr, Addr lheap_addr, u8 sizeof_addr,
                                                    Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<u8>> encode_attribute_message(StringRef name, CharEncoding name_enc, const Datatype& dt,
                                                         const Dataspace& ds, ByteRef raw_data, const Superblock& sb,
                                                         bool use_v3, Allocator* alloc = nullptr);

// Serializes an active `Dataspace` selection (`H5S_SEL_NONE/POINTS/HYPERSLABS/ALL`) for `RegionRef` & `VDS`.
[[nodiscard]] Result<Array<u8>> encode_serialized_selection(const Dataspace& space, bool always_include_header,
                                                            Allocator* alloc = nullptr);

// ============================================================================
// Object Header Creation & In-Place Continuation Patching (v1 & v2)
// ============================================================================

[[nodiscard]] Result<Addr> create_object_header(FileState& st, ArrayRef<RawOhMessage> messages, bool use_v2,
                                                usize slack_bytes = 128u);

// Mutates an existing Object Header (v1 or v2) in-place WITHOUT changing `ohdr_addr`!
// Messages for which `should_remove(msg_type, payload)` returns true are zeroed into NIL messages;
// `messages_to_add` reuse NIL slots or spill into a new `OCHK` / v1 continuation block (evicting trailing chunk-0
// messages if chunk-0 has zero slack left).
[[nodiscard]] Error modify_object_header(FileState& st, Addr ohdr_addr,
                                         FunctionRef<bool(u16 msg_type, ByteRef payload)> should_remove,
                                         ArrayRef<RawOhMessage> messages_to_add);

// ============================================================================
// Group Symbol Table & Chunk Index Writers
// ============================================================================

// Writes a complete sorted v1 Symbol Table (`LocalHeap` + `SNOD`s + multi-level `TREE` type 0) returning `(btree, heap)`.
[[nodiscard]] Result<Pair<Addr, Addr>> write_symbol_table_structures(FileState& st, ArrayRef<LinkInfo> links);

// Writes a multi-level v1 Chunk B-tree (`TREE` type 1, Layout v3) over `chunks` returning the root `TREE` address.
[[nodiscard]] Result<Addr> write_btree_v1_chunk_index(FileState& st, usize rank, u32 disk_elem_bytes,
                                                      ArrayRef<u64> chunk_dims, ArrayRef<ChunkRecord> chunks);

// Writes a Layout v4 Fixed Array (`FAHD` + `FADB`) over `chunks` returning the `FAHD` address.
[[nodiscard]] Result<Addr> write_fixed_array_chunk_index(FileState& st, ArrayRef<u64> dset_dims,
                                                         ArrayRef<u64> chunk_dims, u64 uncomp_chunk_bytes,
                                                         bool is_filtered, ArrayRef<ChunkRecord> chunks);

// Writes a Layout v4 Extensible Array (`EAHD` + `EAIB` + `EASB` + `EADB`) over `chunks` returning `EAHD` address.
[[nodiscard]] Result<Addr> write_extensible_array_chunk_index(FileState& st, ArrayRef<u64> fixed_max_dims,
                                                              ArrayRef<u64> chunk_dims, u64 uncomp_chunk_bytes,
                                                              bool is_filtered, ArrayRef<ChunkRecord> chunks);

// Writes a multi-level Layout v4 B-tree v2 (`BTHD` + `BTIN`/`BTLF` type 10 or 11) returning the `BTHD` address.
[[nodiscard]] Result<Addr> write_btree_v2_chunk_index(FileState& st, ArrayRef<u64> chunk_dims, u64 uncomp_chunk_bytes,
                                                      bool is_filtered, ArrayRef<ChunkRecord> chunks);

// Writes selected elements from `in_buf` (`mem_space`, `mem_type`) into `oh_addr` (`file_space`), allocating storage
// or updating/compressing touched chunks in-place.
[[nodiscard]] Error write_dataset_selection(FileState& st, Addr dset_addr, const Datatype& mem_type,
                                            const Dataspace& mem_space, const Dataspace& file_space, ByteRef in_buf);

//Encodes VLen strings / VLen sequences into Global Heap (`GCOL`) descriptors ready for dataset/attribute storage.
[[nodiscard]] Result<Array<u8>> encode_vlen_strings_to_gcol(FileState& st, ArrayRef<StringRef> strings,
                                                            const Datatype& vlen_str_dt, Allocator* alloc = nullptr);

[[nodiscard]] Result<Array<u8>> encode_vlen_sequences_to_gcol(FileState& st, ArrayRef<ByteRef> sequences,
                                                              usize base_elem_disk_bytes, Allocator* alloc = nullptr);

// Shared object-attribute mutators used by `Group`, `Dataset`, and `CommittedDatatype`.
[[nodiscard]] Result<Pair<Datatype, Dataspace>> create_object_attribute(FileState& st, Addr obj_addr,
                                                                        StringRef attr_name, const Datatype& type,
                                                                        const Dataspace& space,
                                                                        const AttributeCreateProps& acpl,
                                                                        Allocator* alloc = nullptr);

[[nodiscard]] Error write_object_attribute_raw(FileState& st, Addr obj_addr, StringRef attr_name, ByteRef raw_bytes);

[[nodiscard]] Error delete_object_attribute(FileState& st, Addr obj_addr, StringRef attr_name);

} // namespace keel::hdf5::detail
