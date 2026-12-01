#pragma once

#include "internal/superblock.h"
#include "keel/array.h"
#include "keel/hash_map.h"
#include "keel/hdf5/filter.h"
#include "keel/hdf5/property.h"
#include "keel/hdf5/types.h"
#include "keel/io.h"
#include "keel/result.h"
#include "keel/string.h"

namespace keel::hdf5::detail {

// ============================================================================
// Local Heap (`HEAP`, used by v1 Symbol Table groups for link names)
// ============================================================================

struct LocalHeap {
    Addr header_addr = kUndefAddr;
    u64 data_segment_size = 0u;
    u64 free_list_head_offset = 0u;
    Addr data_segment_addr = kUndefAddr;
    Array<u8> data;

    LocalHeap() noexcept = default;
    explicit LocalHeap(Allocator* alloc) noexcept : data(alloc) {}

    [[nodiscard]] Result<StringRef> get_string(u64 offset) const noexcept KEEL_LIFETIMEBOUND;
};

[[nodiscard]] Result<LocalHeap> read_local_heap(const ByteReader& reader, const Superblock& sb, Addr heap_addr,
                                                usize max_bytes, Allocator* alloc = nullptr);

// ============================================================================
// Global Heap (`GCOL`, used for Variable-Length strings/sequences & RegionRefs)
// ============================================================================

struct GlobalHeapObject {
    u16 index = 0u;
    u16 ref_count = 0u;
    Array<u8> data;

    GlobalHeapObject() noexcept = default;
    explicit GlobalHeapObject(Allocator* alloc) noexcept : data(alloc) {}
};

struct GlobalHeapCollection {
    Addr collection_addr = kUndefAddr;
    u64 collection_size = 0u;
    Array<GlobalHeapObject> objects;

    GlobalHeapCollection() noexcept = default;
    explicit GlobalHeapCollection(Allocator* alloc) noexcept : objects(alloc) {}

    [[nodiscard]] Optional<ByteRef> find_object(u16 obj_index) const noexcept KEEL_LIFETIMEBOUND;
};

[[nodiscard]] Result<GlobalHeapCollection> read_global_heap_collection(const ByteReader& reader, const Superblock& sb,
                                                                       Addr col_addr, usize max_bytes,
                                                                       Allocator* alloc = nullptr);

// ============================================================================
// Fractal Heap (`FRHP` / `FHDB` / `FHIB` — Dense Links, Dense Attrs, SOHM)
// ============================================================================

struct FractalHeap {
    Addr header_addr = kUndefAddr;
    u16 heap_id_len = 0u;
    u16 io_filter_len = 0u;
    u8 flags = 0u;
    u32 max_managed_obj_size = 0u;
    u64 next_huge_id = 0u;
    Addr huge_btree_v2_addr = kUndefAddr;
    u64 managed_space_total = 0u;
    u64 managed_objs_count = 0u;
    u64 huge_objs_size = 0u;
    u64 huge_objs_count = 0u;
    u64 tiny_objs_size = 0u;
    u64 tiny_objs_count = 0u;

    u16 table_width = 4u;
    u64 starting_block_size = 512u;
    u64 max_direct_block_size = 65536u;
    u16 max_heap_size_bits = 32u;
    u16 starting_root_iblock_rows = 1u;
    Addr root_block_addr = kUndefAddr;
    u16 curr_root_iblock_rows = 0u;

    u64 root_filtered_size = 0u;
    u32 root_filter_mask = 0u;
    FilterPipeline io_filters;

    // Cache of decoded direct blocks keyed by heap-space block start offset
    mutable HashMap<u64, Array<u8>> dblock_cache;

    explicit FractalHeap(Allocator* alloc) noexcept
        : io_filters(alloc), dblock_cache(alloc) {}

    [[nodiscard]] u8 heap_offset_bytes() const noexcept {
        return as<u8>((max_heap_size_bits + 7u) / 8u);
    }

    // Extracts raw object bytes referenced by a `heap_id_len`-byte Fractal Heap ID (Managed, Tiny, or Huge).
    [[nodiscard]] Result<Array<u8>> read_object(const ByteReader& reader, const Superblock& sb, ByteRef heap_id,
                                                const FileAccessProps& fapl, Allocator* alloc = nullptr) const;
};

[[nodiscard]] Result<FractalHeap> read_fractal_heap(const ByteReader& reader, const Superblock& sb, Addr frhp_addr,
                                                    Allocator* alloc = nullptr);

} // namespace keel::hdf5::detail
