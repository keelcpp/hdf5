#pragma once

#include "keel/array.h"
#include "keel/hdf5/dataspace.h"
#include "keel/hdf5/filter.h"
#include "keel/hdf5/types.h"
#include "keel/small_array.h"
#include "keel/string.h"

namespace keel::hdf5 {

struct FileCreateProps {
    u64 userblock_size = 0u; // 0 or power-of-two >= 512 (e.g., 512 for MAT v7.3)
    u8 sizeof_addr = 8u;     // 4 or 8
    u8 sizeof_size = 8u;     // 4 or 8
    u16 sym_leaf_k = 4u;     // Symbol table leaf node 1/2 rank
    u16 istore_k = 32u;      // Indexed storage (chunk B-tree v1) 1/2 rank
    u16 group_btree_k = 16u; // Group B-tree v1 1/2 rank
    u8 superblock_version_override = 0xFFu; // 0xFF = auto from FileAccessProps::libver_low
};

struct FileAccessProps {
    LibVer libver_low = LibVer::V18;
    LibVer libver_high = LibVer::Latest;
    u64 alignment_threshold = 1u;
    u64 alignment_value = 1u;
    usize meta_block_size = 2048u;
    usize chunk_cache_slots = kDefaultChunkCacheSlots;
    usize chunk_cache_bytes = kDefaultChunkCacheBytes;
    usize max_decompress_bytes = kDefaultMaxDecompressBytes;
    usize max_nesting_depth = kDefaultMaxNestingDepth;
    usize max_chunks = kDefaultMaxChunks;
    const FilterRegistry* filter_registry = nullptr;
};

struct GroupCreateProps {
    bool track_link_creation_order = false;
    bool index_link_creation_order = false;
    u16 max_compact_links = 8u;
    u16 min_dense_links = 6u;
    u16 est_num_entries = 4u;
    u16 est_name_len = 8u;
    bool track_attr_creation_order = false;
    bool index_attr_creation_order = false;
    u16 max_compact_attrs = 8u;
    u16 min_dense_attrs = 6u;
};

struct LinkCreateProps {
    bool create_intermediate_groups = false;
    CharEncoding char_encoding = CharEncoding::Utf8;
};

struct LinkAccessProps {
    usize max_soft_link_traversals = kDefaultMaxSoftLinkDepth;
    String external_link_prefix;

    LinkAccessProps() noexcept = default;
    explicit LinkAccessProps(Allocator* alloc) noexcept : external_link_prefix(alloc) {}
    [[nodiscard]] LinkAccessProps clone(Allocator* alloc = nullptr) const;
};

struct VirtualMapping {
    Dataspace vspace;
    String src_file_name; // "." for current file
    String src_dset_name;
    Dataspace src_space;

    VirtualMapping() noexcept = default;
    explicit VirtualMapping(Allocator* alloc) noexcept
        : vspace(alloc), src_file_name(alloc), src_dset_name(alloc), src_space(alloc) {}
    [[nodiscard]] VirtualMapping clone(Allocator* alloc = nullptr) const;
};

struct ExternalSegment {
    String file_name;
    u64 offset = 0u;
    u64 byte_size = kUnlimitedDim;

    ExternalSegment() noexcept = default;
    explicit ExternalSegment(Allocator* alloc) noexcept : file_name(alloc) {}
    [[nodiscard]] ExternalSegment clone(Allocator* alloc = nullptr) const;
};

struct DatasetCreateProps {
    LayoutClass layout = LayoutClass::Contiguous;
    SmallArray<u64, 4> chunk_dims;
    FilterPipeline filters;
    Array<u8> fill_value; // Encoded in dataset's file Datatype; empty => default zero fill
    String string_fill_value; // Scalar string fill value when dataset Datatype is VLen string
    bool has_explicit_fill_value = false;
    bool has_string_fill_value = false;
    FillTime fill_time = FillTime::IfSet;
    AllocTime alloc_time = AllocTime::Default;
    bool track_attr_creation_order = false;
    bool index_attr_creation_order = false;
    u16 max_compact_attrs = 8u;
    u16 min_dense_attrs = 6u;
    Array<ExternalSegment> external_segments;
    Array<VirtualMapping> virtual_mappings;

    DatasetCreateProps() noexcept = default;
    explicit DatasetCreateProps(Allocator* alloc) noexcept
        : chunk_dims(alloc), filters(alloc), fill_value(alloc), string_fill_value(alloc), external_segments(alloc),
          virtual_mappings(alloc) {}

    [[nodiscard]] DatasetCreateProps clone(Allocator* alloc = nullptr) const;
    void set_chunk(ArrayRef<u64> dims);
    void set_fill_value_bytes(ByteRef raw_val);
    void set_fill_value_string(StringRef str_val);
};

struct DatasetAccessProps {
    usize chunk_cache_slots = kDefaultChunkCacheSlots;
    usize chunk_cache_bytes = kDefaultChunkCacheBytes;
    String virtual_prefix;
    String external_prefix;

    DatasetAccessProps() noexcept = default;
    explicit DatasetAccessProps(Allocator* alloc) noexcept : virtual_prefix(alloc), external_prefix(alloc) {}
    [[nodiscard]] DatasetAccessProps clone(Allocator* alloc = nullptr) const;
};

struct DatasetTransferProps {
    usize max_temp_buffer_bytes = 16ULL * 1024ULL * 1024ULL;
};

struct AttributeCreateProps {
    CharEncoding char_encoding = CharEncoding::Utf8;
};

} // namespace keel::hdf5
