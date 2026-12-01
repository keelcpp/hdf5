#pragma once

#include "keel/array.h"
#include "keel/hdf5/dataspace.h"
#include "keel/hdf5/datatype.h"
#include "keel/hdf5/filter.h"
#include "keel/hdf5/property.h"
#include "keel/hdf5/types.h"
#include "keel/string.h"

namespace keel::hdf5 {

// Object reference payload (`H5R_OBJECT1` 8-byte object header address).
struct ObjectRef {
    Addr obj_addr = kUndefAddr;

    [[nodiscard]] constexpr bool is_null() const noexcept { return obj_addr == kUndefAddr || obj_addr == 0u; }
    [[nodiscard]] constexpr bool operator==(const ObjectRef&) const noexcept = default;
};

// Dataset region reference (`H5R_DATASET_REGION1` stored via Global Heap on disk).
struct RegionRef {
    Addr heap_addr = kUndefAddr;
    u32 heap_index = 0u;

    [[nodiscard]] constexpr bool is_null() const noexcept { return heap_addr == kUndefAddr || heap_addr == 0u; }
    [[nodiscard]] constexpr bool operator==(const RegionRef&) const noexcept = default;
};

// Decoded Dataset Region Reference target (target dataset address + selected Dataspace).
struct ResolvedRegionRef {
    Addr dataset_addr = kUndefAddr;
    Dataspace space;

    ResolvedRegionRef() noexcept = default;
    explicit ResolvedRegionRef(Allocator* alloc) noexcept : space(alloc) {}
};

// Runtime descriptor for Variable-Length (`TypeClass::VarLen`) sequence elements when reading/writing raw buffers.
struct VLenElement {
    usize length = 0u;        // Number of base elements (or byte length for VLen strings)
    const u8* data = nullptr; // Pointer to contiguous elements in memory

    [[nodiscard]] ByteRef as_bytes(usize elem_byte_size = 1u) const noexcept {
        return ByteRef(data, length * elem_byte_size);
    }
};

struct FileInfo {
    u8 superblock_version = 2u;
    u8 sizeof_addr = 8u;
    u8 sizeof_size = 8u;
    u64 userblock_size = 0u;
    Addr base_addr = 0u;
    Addr eoa = 0u;
    Addr root_group_addr = kUndefAddr;
    u64 file_byte_size = 0u;
};

struct LinkInfo {
    String name;
    LinkType type = LinkType::Hard;
    CharEncoding name_encoding = CharEncoding::Utf8;
    bool creation_order_valid = false;
    i64 creation_order = 0;
    Addr target_addr = kUndefAddr; // Valid when type == LinkType::Hard
    String soft_target;            // Valid when type == LinkType::Soft
    String ext_file;               // Valid when type == LinkType::External
    String ext_object_path;        // Valid when type == LinkType::External

    LinkInfo() noexcept = default;
    explicit LinkInfo(Allocator* alloc) noexcept
        : name(alloc), soft_target(alloc), ext_file(alloc), ext_object_path(alloc) {}
    [[nodiscard]] LinkInfo clone(Allocator* alloc = nullptr) const;
};

struct ObjectInfo {
    Addr addr = kUndefAddr;
    ObjectType type = ObjectType::Unknown;
    u32 ref_count = 1u;
    u64 num_attrs = 0u;
    u8 ohdr_version = 2u;
    u64 ohdr_total_bytes = 0u;
    u64 atime = 0u;
    u64 mtime = 0u;
    u64 ctime = 0u;
    u64 btime = 0u;
};

struct GroupInfo {
    u64 num_links = 0u;
    i64 max_creation_order = 0;
    bool mounted = false;
    bool dense_storage = false;
};

struct DatasetInfo {
    LayoutClass layout = LayoutClass::Contiguous;
    ChunkIndexType chunk_index_type = ChunkIndexType::BTreeV1;
    SmallArray<u64, 4> chunk_dims;
    Addr data_addr = kUndefAddr; // Contiguous file offset (or kUndefAddr if unallocated / chunked / compact)
    u64 allocated_bytes = 0u;
    FilterPipeline filters;
    Array<u8> fill_value;
    String string_fill_value;
    bool has_fill_value = false;
    bool has_string_fill_value = false;
    FillTime fill_time = FillTime::IfSet;
    AllocTime alloc_time = AllocTime::Default;
    Array<ExternalSegment> external_segments;
    Array<VirtualMapping> virtual_mappings;

    DatasetInfo() noexcept = default;
    explicit DatasetInfo(Allocator* alloc) noexcept
        : chunk_dims(alloc), filters(alloc), fill_value(alloc), string_fill_value(alloc), external_segments(alloc),
          virtual_mappings(alloc) {}
};

struct AttributeInfo {
    String name;
    CharEncoding name_encoding = CharEncoding::Utf8;
    bool creation_order_valid = false;
    i64 creation_order = 0;
    u64 data_size_bytes = 0u;

    AttributeInfo() noexcept = default;
    explicit AttributeInfo(Allocator* alloc) noexcept : name(alloc) {}
};

} // namespace keel::hdf5
