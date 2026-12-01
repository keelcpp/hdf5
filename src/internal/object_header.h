#pragma once

#include "internal/superblock.h"
#include "keel/array.h"
#include "keel/hdf5/dataspace.h"
#include "keel/hdf5/datatype.h"
#include "keel/hdf5/filter.h"
#include "keel/hdf5/metadata.h"
#include "keel/hdf5/property.h"
#include "keel/io.h"
#include "keel/optional.h"
#include "keel/result.h"

namespace keel::hdf5::detail {

namespace MsgType {
inline constexpr u16 kNil = 0x0000u;
inline constexpr u16 kDataspace = 0x0001u;
inline constexpr u16 kLinkInfo = 0x0002u;
inline constexpr u16 kDatatype = 0x0003u;
inline constexpr u16 kFillValueOld = 0x0004u;
inline constexpr u16 kFillValue = 0x0005u;
inline constexpr u16 kLink = 0x0006u;
inline constexpr u16 kExternalFiles = 0x0007u;
inline constexpr u16 kDataLayout = 0x0008u;
inline constexpr u16 kGroupInfo = 0x000Au;
inline constexpr u16 kFilterPipeline = 0x000Bu;
inline constexpr u16 kAttribute = 0x000Cu;
inline constexpr u16 kObjectComment = 0x000Du;
inline constexpr u16 kModTimeOld = 0x000Eu;
inline constexpr u16 kSharedMsgTable = 0x000Fu;
inline constexpr u16 kContinuation = 0x0010u;
inline constexpr u16 kSymbolTable = 0x0011u;
inline constexpr u16 kModTime = 0x0012u;
inline constexpr u16 kBTreeKValues = 0x0013u;
inline constexpr u16 kDriverInfo = 0x0014u;
inline constexpr u16 kAttributeInfo = 0x0015u;
inline constexpr u16 kRefCount = 0x0016u;
inline constexpr u16 kFreeSpaceInfo = 0x0017u;
} // namespace MsgType

struct LinkInfoMessage {
    bool track_creation_order = false;
    bool index_creation_order = false;
    i64 max_creation_index = 0;
    Addr fractal_heap_addr = kUndefAddr;
    Addr name_btree_v2_addr = kUndefAddr;
    Addr order_btree_v2_addr = kUndefAddr;
};

struct AttributeInfoMessage {
    bool track_creation_order = false;
    bool index_creation_order = false;
    u16 max_creation_index = 0u;
    Addr fractal_heap_addr = kUndefAddr;
    Addr name_btree_v2_addr = kUndefAddr;
    Addr order_btree_v2_addr = kUndefAddr;
};

struct SymbolTableMessage {
    Addr btree_addr = kUndefAddr;
    Addr local_heap_addr = kUndefAddr;
};

struct LayoutMessage {
    u8 version = 3u;
    LayoutClass layout_class = LayoutClass::Contiguous;

    // Contiguous
    Addr data_addr = kUndefAddr;
    u64 data_size = 0u;

    // Compact
    Array<u8> compact_data;

    // Chunked (v1/v2/v3 & v4)
    u8 chunk_flags = 0u;
    ChunkIndexType chunk_index_type = ChunkIndexType::BTreeV1;
    SmallArray<u64, 4> chunk_dims; // Exact dataset-rank chunk dimensions (without trailing dtype size!)
    Addr chunk_index_addr = kUndefAddr;

    // Layout v4 SingleChunk extra fields (when filtered)
    u64 single_chunk_filtered_size = 0u;
    u32 single_chunk_filter_mask = 0u;

    // Layout v4 Indexing parameters
    u8 fa_client_id = 0u;
    u8 fa_page_bits = 0u;
    u8 ea_max_nelmts_bits = 0u;
    u8 ea_idx_blk_elmts = 0u;
    u8 ea_data_blk_min_elmts = 0u;
    u8 ea_sup_blk_min_data_ptrs = 0u;
    u8 ea_max_data_blk_page_bits = 0u;
    u32 bt2_node_size = 0u;
    u8 bt2_split_percent = 0u;
    u8 bt2_merge_percent = 0u;

    // Layout v4 Virtual Dataset (`VDS`) Global Heap pointer
    Addr vds_heap_addr = kUndefAddr;
    u32 vds_heap_index = 0u;

    LayoutMessage() noexcept = default;
    explicit LayoutMessage(Allocator* alloc) noexcept : compact_data(alloc), chunk_dims(alloc) {}
};

struct DecodedAttribute {
    String name;
    CharEncoding name_encoding = CharEncoding::Ascii;
    bool creation_order_valid = false;
    i64 creation_order = 0;
    Datatype datatype;
    Dataspace dataspace;
    Array<u8> raw_data;

    DecodedAttribute() noexcept = default;
    explicit DecodedAttribute(Allocator* alloc) noexcept
        : name(alloc), datatype(alloc), dataspace(alloc), raw_data(alloc) {}
};

struct ParsedObjectHeader {
    Addr addr = kUndefAddr;
    u8 version = 1u;
    u8 flags = 0u;
    u32 ref_count = 1u;
    u64 total_header_bytes = 0u;
    u64 atime = 0u;
    u64 mtime = 0u;
    u64 ctime = 0u;
    u64 btime = 0u;

    bool has_dataspace = false;
    Dataspace dataspace;

    bool has_datatype = false;
    Datatype datatype;

    bool has_layout = false;
    LayoutMessage layout;

    bool has_filters = false;
    FilterPipeline filters;

    bool has_fill_value = false;
    bool fill_value_defined = false;
    FillTime fill_time = FillTime::IfSet;
    AllocTime alloc_time = AllocTime::Default;
    Array<u8> fill_value;

    bool has_symbol_table = false;
    SymbolTableMessage symbol_table{};

    bool has_link_info = false;
    LinkInfoMessage link_info{};

    bool has_group_info = false;
    u16 max_compact_links = 8u;
    u16 min_dense_links = 6u;

    bool has_attr_info = false;
    AttributeInfoMessage attr_info{};

    Array<LinkInfo> compact_links;
    Array<DecodedAttribute> compact_attrs;
    Array<ExternalSegment> external_segments;
    String comment;

    explicit ParsedObjectHeader(Allocator* alloc) noexcept
        : dataspace(alloc), datatype(alloc), layout(alloc), filters(alloc), fill_value(alloc),
          compact_links(alloc), compact_attrs(alloc), external_segments(alloc), comment(alloc) {}

    [[nodiscard]] ObjectType classify() const noexcept {
        if (has_symbol_table || has_link_info || !compact_links.empty() || has_group_info) {
            return ObjectType::Group;
        }
        if (has_dataspace || has_layout) {
            return ObjectType::Dataset;
        }
        if (has_datatype) {
            return ObjectType::CommittedDatatype;
        }
        return ObjectType::Unknown;
    }
};

// Decodes an individual Dataspace message (`0x0001`, v1 or v2).
[[nodiscard]] Result<Dataspace> decode_dataspace_message(ByteRef payload, const Superblock& sb,
                                                         Allocator* alloc = nullptr);

// Decodes an individual Link message (`0x0006`, v1).
[[nodiscard]] Result<LinkInfo> decode_link_message(ByteRef payload, const Superblock& sb, Allocator* alloc = nullptr);

// Decodes an individual Attribute message (`0x000C`, v1..v3).
[[nodiscard]] Result<DecodedAttribute> decode_attribute_message(const ByteReader& reader, const Superblock& sb,
                                                                ByteRef payload, usize depth, usize max_depth,
                                                                Allocator* alloc = nullptr);

// Reads and parses an Object Header (v1 or v2) and all its continuation blocks (`0x0010` / `OCHK`).
[[nodiscard]] Result<ParsedObjectHeader> read_object_header(const ByteReader& reader, const Superblock& sb,
                                                            Addr ohdr_addr, usize max_depth,
                                                            Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
