#pragma once

#include "internal/binary_io.h"
#include "internal/heaps.h"
#include "internal/object_header.h"
#include "internal/superblock.h"
#include "keel/array.h"
#include "keel/hash_map.h"
#include "keel/hdf5/metadata.h"
#include "keel/hdf5/property.h"
#include "keel/hdf5/storage.h"
#include "keel/smart_ptr.h"

namespace keel::hdf5::detail {

struct FileState {
    Allocator* alloc = nullptr;
    OpenMode mode = OpenMode::ReadOnly;
    FileAccessProps fapl{};
    Superblock sb{};

    // Backing store variants:
    // 1. Owned ReadWriteStore (`m_owned_store`)
    // 2. Owned ByteReader (`m_owned_reader`) + `m_readonly_adapter`
    // 3. Borrowed `const ByteReader*` + `m_readonly_adapter`
    UniquePtr<ReadWriteStore> owned_store;
    UniquePtr<ByteReader> owned_reader;
    ReadOnlyStore readonly_adapter;
    ReadWriteStore* store = nullptr;

    // Lazily populated Global Heap collection cache (`GCOL` address -> parsed objects)
    mutable HashMap<Addr, GlobalHeapCollection> gcol_cache;

    // Mutable write-engine state
    Addr active_gcol_addr = kUndefAddr;
    bool superblock_dirty = false;

    Array<ErrorEntry> errors;

    explicit FileState(Allocator* a) noexcept
        : alloc(resolve_alloc(a)), gcol_cache(resolve_alloc(a)), errors(resolve_alloc(a)) {}

    ~FileState() noexcept {
        if (can_write()) {
            (void)flush_superblock();
            (void)store->flush();
        }
    }

    [[nodiscard]] const ByteReader& reader() const noexcept { return *store; }
    [[nodiscard]] bool can_write() const noexcept { return store && store->is_writable() && mode == OpenMode::ReadWrite; }

    // Allocates `byte_size` bytes in logical HDF5 address space (at `sb.eoa`, honoring alignment properties).
    [[nodiscard]] Result<Addr> alloc_space(u64 byte_size, bool align_block = true);

    // Allocates and writes a Global Heap (`GCOL`) object, returning `(collection_addr, object_index)`.
    [[nodiscard]] Result<Pair<Addr, u16>> alloc_gcol_object(ByteRef payload);

    // Rewrites the Superblock at `sb.signature_offset` if `superblock_dirty` is set.
    [[nodiscard]] Error flush_superblock();

    [[nodiscard]] Result<const GlobalHeapCollection*> get_gcol(Addr col_addr) const;

    // Group & Link helpers (Symbol Table + Compact Links + M2 Dense Links)
    [[nodiscard]] Result<Array<LinkInfo>> list_links_at(Addr group_addr, IndexField idx_field, IterOrder order,
                                                        Allocator* out_alloc) const;
    [[nodiscard]] Result<Optional<LinkInfo>> find_link_at(Addr group_addr, StringRef name, Allocator* out_alloc) const;

    // Resolves `path` starting from `base_group_addr` (or root if `path` starts with '/'), following Soft Links.
    [[nodiscard]] Result<Addr> resolve_object_addr(Addr base_group_addr, StringRef path,
                                                   const LinkAccessProps& lapl) const;

    // Attribute helpers (Compact Attributes + M2 Dense Attributes)
    [[nodiscard]] Result<Array<DecodedAttribute>> read_all_attributes(Addr obj_addr, IndexField idx_field,
                                                                      IterOrder order, Allocator* out_alloc) const;
    [[nodiscard]] Result<Optional<DecodedAttribute>> find_attribute(Addr obj_addr, StringRef attr_name,
                                                                    Allocator* out_alloc) const;

    // Decodes `count` VLen descriptors (`[u32 seq_len][sizeof_addr gcol_addr][u32 obj_idx]`) from `raw_vlen_bytes`.
    [[nodiscard]] Result<Array<String>> decode_vlen_strings(ByteRef raw_vlen_bytes, usize count,
                                                            Allocator* out_alloc) const;
    [[nodiscard]] Result<Array<Array<u8>>> decode_vlen_sequences(ByteRef raw_vlen_bytes, usize count,
                                                                 usize base_elem_disk_bytes,
                                                                 Allocator* out_alloc) const;
};

// Decodes `count` fixed-length strings (handling NullTerm, NullPad, SpacePad) from `raw_bytes`.
[[nodiscard]] Array<String> decode_fixed_strings(ByteRef raw_bytes, usize count, const Datatype& dt,
                                                 Allocator* out_alloc);

} // namespace keel::hdf5::detail
