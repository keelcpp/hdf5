#include "keel/hdf5/file.h"

#include "internal/binary_io.h"
#include "internal/btree_v1.h"
#include "internal/btree_v2.h"
#include "internal/checksum.h"
#include "internal/file_state.h"
#include "internal/writer_core.h"
#include "keel/algo.h"
#include "keel/arena.h"

namespace keel::hdf5 {

namespace detail {

Array<String> decode_fixed_strings(ByteRef raw_bytes, usize count, const Datatype& dt, Allocator* out_alloc) {
    Allocator* a = resolve_alloc(out_alloc);
    Array<String> out(a);
    out.reserve(count);
    const usize stride = as<usize>(dt.byte_size);
    for (usize i = 0u; i < count; ++i) {
        if ((i + 1u) * stride > raw_bytes.size()) break;
        const u8* p = raw_bytes.data() + i * stride;
        usize len = stride;
        if (dt.str.pad == StringPad::SpacePad) {
            while (len > 0u && p[len - 1u] == as<u8>(' ')) {
                --len;
            }
        } else {
            usize nul = 0u;
            while (nul < len && p[nul] != 0u) {
                ++nul;
            }
            len = nul;
        }
        out.push_back(String::from(StringRef(reinterpret_cast<const char*>(p), len), a));
    }
    return out;
}

Result<const GlobalHeapCollection*> FileState::get_gcol(Addr col_addr) const {
    if (const auto* existing = gcol_cache.get(col_addr)) {
        return existing;
    }
    KEEL_TRY_ASSIGN(GlobalHeapCollection col,
                    read_global_heap_collection(reader(), sb, col_addr, fapl.max_decompress_bytes, alloc));
    gcol_cache.put(col_addr, keel::move(col));
    return gcol_cache.get(col_addr);
}

Result<Array<String>> FileState::decode_vlen_strings(ByteRef raw_vlen_bytes, usize count, Allocator* out_alloc) const {
    Allocator* a = resolve_alloc(out_alloc);
    Array<String> out(a);
    out.reserve(count);

    const usize rec_sz = 4u + as<usize>(sb.sizeof_addr) + 4u;
    if (raw_vlen_bytes.size() < count * rec_sz) {
        return Error{ErrorCode::EndOfFile, 0};
    }

    BinaryCursor cur(raw_vlen_bytes);
    for (usize i = 0u; i < count; ++i) {
        KEEL_TRY_ASSIGN(const u32 seq_len, cur.read_le32());
        KEEL_TRY_ASSIGN(const Addr col_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(const u32 obj_idx, cur.read_le32());

        if (seq_len == 0u || col_addr == kUndefAddr || col_addr == 0u || obj_idx == 0u) {
            out.push_back(String(a));
            continue;
        }
        KEEL_TRY_ASSIGN(const GlobalHeapCollection* col, get_gcol(col_addr));
        const auto obj_bytes = col->find_object(as<u16>(obj_idx));
        if (!obj_bytes.has_value()) {
            return Error{ErrorCode::InvalidData, 0};
        }
        usize take = min(as<usize>(seq_len), obj_bytes->size());
        while (take > 0u && (*obj_bytes)[take - 1u] == 0u) {
            // Strip optional trailing NUL if writer included it in seq_len
            --take;
        }
        out.push_back(String::from(StringRef(reinterpret_cast<const char*>(obj_bytes->data()), take), a));
    }
    return out;
}

Result<Array<Array<u8>>> FileState::decode_vlen_sequences(ByteRef raw_vlen_bytes, usize count,
                                                          usize base_elem_disk_bytes, Allocator* out_alloc) const {
    Allocator* a = resolve_alloc(out_alloc);
    Array<Array<u8>> out(a);
    out.reserve(count);

    const usize rec_sz = 4u + as<usize>(sb.sizeof_addr) + 4u;
    if (raw_vlen_bytes.size() < count * rec_sz) {
        return Error{ErrorCode::EndOfFile, 0};
    }

    BinaryCursor cur(raw_vlen_bytes);
    for (usize i = 0u; i < count; ++i) {
        KEEL_TRY_ASSIGN(const u32 seq_len, cur.read_le32());
        KEEL_TRY_ASSIGN(const Addr col_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(const u32 obj_idx, cur.read_le32());

        Array<u8> seq(a);
        if (seq_len == 0u || col_addr == kUndefAddr || col_addr == 0u || obj_idx == 0u) {
            out.push_back(keel::move(seq));
            continue;
        }
        KEEL_TRY_ASSIGN(const GlobalHeapCollection* col, get_gcol(col_addr));
        const auto obj_bytes = col->find_object(as<u16>(obj_idx));
        if (!obj_bytes.has_value()) return Error{ErrorCode::InvalidData, 0};

        usize want_bytes = 0u;
        if (!mul_usize(as<usize>(seq_len), base_elem_disk_bytes, want_bytes) || want_bytes > obj_bytes->size()) {
            return Error{ErrorCode::InvalidData, 0};
        }
        seq.resize(want_bytes);
        if (want_bytes > 0u) mem_copy(seq.data(), obj_bytes->data(), want_bytes);
        out.push_back(keel::move(seq));
    }
    return out;
}

namespace {

void sort_links(MutArrayRef<LinkInfo> links, IndexField idx_field, IterOrder order) {
    if (order == IterOrder::Native || links.size() <= 1u) return;
    sort(links, [&](const LinkInfo& a, const LinkInfo& b) noexcept {
        if (idx_field == IndexField::CreationOrder && a.creation_order_valid && b.creation_order_valid) {
            return (order == IterOrder::Decreasing) ? (a.creation_order > b.creation_order)
                                                    : (a.creation_order < b.creation_order);
        }
        const bool lt = a.name.as_ref() < b.name.as_ref();
        return (order == IterOrder::Decreasing) ? (b.name.as_ref() < a.name.as_ref()) : lt;
    });
}

void sort_attrs(MutArrayRef<DecodedAttribute> attrs, IndexField idx_field, IterOrder order) {
    if (order == IterOrder::Native || attrs.size() <= 1u) return;
    sort(attrs, [&](const DecodedAttribute& a, const DecodedAttribute& b) noexcept {
        if (idx_field == IndexField::CreationOrder && a.creation_order_valid && b.creation_order_valid) {
            return (order == IterOrder::Decreasing) ? (a.creation_order > b.creation_order)
                                                    : (a.creation_order < b.creation_order);
        }
        const bool lt = a.name.as_ref() < b.name.as_ref();
        return (order == IterOrder::Decreasing) ? (b.name.as_ref() < a.name.as_ref()) : lt;
    });
}

} // namespace

Result<Array<LinkInfo>> FileState::list_links_at(Addr group_addr, IndexField idx_field, IterOrder order,
                                                 Allocator* out_alloc) const {
    Allocator* a = resolve_alloc(out_alloc);
    ArenaTemp scratch = get_scratch(a);

    // Fast path for Superblock v0/v1 root group with cached B-tree + Local Heap addresses
    if (group_addr == sb.root_group_ohdr_addr && sb.root_btree_addr != kUndefAddr &&
        sb.root_local_heap_addr != kUndefAddr) {
        KEEL_TRY_ASSIGN(LocalHeap lh,
                        read_local_heap(reader(), sb, sb.root_local_heap_addr, fapl.max_decompress_bytes,
                                        scratch.allocator()));
        KEEL_TRY_ASSIGN(Array<LinkInfo> links,
                        read_symbol_table_links(reader(), sb, sb.root_btree_addr, lh, fapl.max_nesting_depth, a));
        sort_links(links.as_mut_ref(), idx_field, order);
        return links;
    }

    KEEL_TRY_ASSIGN(ParsedObjectHeader oh,
                    read_object_header(reader(), sb, group_addr, fapl.max_nesting_depth, scratch.allocator()));
    if (oh.has_symbol_table) {
        KEEL_TRY_ASSIGN(LocalHeap lh,
                        read_local_heap(reader(), sb, oh.symbol_table.local_heap_addr, fapl.max_decompress_bytes,
                                        scratch.allocator()));
        KEEL_TRY_ASSIGN(Array<LinkInfo> links,
                        read_symbol_table_links(reader(), sb, oh.symbol_table.btree_addr, lh, fapl.max_nesting_depth,
                                                a));
        sort_links(links.as_mut_ref(), idx_field, order);
        return links;
    }

    if (oh.has_link_info && oh.link_info.fractal_heap_addr != kUndefAddr) {
        KEEL_TRY_ASSIGN(FractalHeap fh, read_fractal_heap(reader(), sb, oh.link_info.fractal_heap_addr, alloc));
        const Addr bt2_addr = (idx_field == IndexField::CreationOrder &&
                               oh.link_info.order_btree_v2_addr != kUndefAddr)
                                  ? oh.link_info.order_btree_v2_addr
                                  : oh.link_info.name_btree_v2_addr;
        if (bt2_addr == kUndefAddr) return Array<LinkInfo>(a);
        KEEL_TRY_ASSIGN(const BTreeV2Header bth, read_btree_v2_header(reader(), sb, bt2_addr));

        const usize id_off = (bth.type == 6u) ? 8u : 4u; // Type 5: [u32 hash][id], Type 6: [u64 corder][id]
        if (as<usize>(bth.record_size) < id_off + as<usize>(fh.heap_id_len)) {
            return Error{ErrorCode::InvalidData, 0};
        }

        Array<LinkInfo> out(a);
        KEEL_TRY(iterate_btree_v2(
            reader(), sb, bth, fapl.max_nesting_depth,
            [&](ByteRef rec) -> Result<bool> {
                const ByteRef hid(rec.data() + id_off, fh.heap_id_len);
                KEEL_TRY_ASSIGN(Array<u8> lmsg, fh.read_object(reader(), sb, hid, fapl, alloc));
                KEEL_TRY_ASSIGN(LinkInfo li, decode_link_message(lmsg.as_ref(), sb, a));
                out.push_back(keel::move(li));
                return true;
            },
            scratch.allocator()));
        sort_links(out.as_mut_ref(), idx_field, order);
        return out;
    }

    Array<LinkInfo> out(a);
    out.reserve(oh.compact_links.size());
    for (usize i = 0u; i < oh.compact_links.size(); ++i) {
        out.push_back(oh.compact_links[i].clone(a));
    }
    sort_links(out.as_mut_ref(), idx_field, order);
    return out;
}

Result<Optional<LinkInfo>> FileState::find_link_at(Addr group_addr, StringRef name, Allocator* out_alloc) const {
    Allocator* a = resolve_alloc(out_alloc);
    ArenaTemp scratch = get_scratch(a);

    if (group_addr == sb.root_group_ohdr_addr && sb.root_btree_addr != kUndefAddr &&
        sb.root_local_heap_addr != kUndefAddr) {
        KEEL_TRY_ASSIGN(LocalHeap lh,
                        read_local_heap(reader(), sb, sb.root_local_heap_addr, fapl.max_decompress_bytes,
                                        scratch.allocator()));
        return find_symbol_table_link(reader(), sb, sb.root_btree_addr, lh, name, fapl.max_nesting_depth, a);
    }

    KEEL_TRY_ASSIGN(ParsedObjectHeader oh,
                    read_object_header(reader(), sb, group_addr, fapl.max_nesting_depth, scratch.allocator()));
    if (oh.has_symbol_table) {
        KEEL_TRY_ASSIGN(LocalHeap lh,
                        read_local_heap(reader(), sb, oh.symbol_table.local_heap_addr, fapl.max_decompress_bytes,
                                        scratch.allocator()));
        return find_symbol_table_link(reader(), sb, oh.symbol_table.btree_addr, lh, name, fapl.max_nesting_depth, a);
    }

    if (oh.has_link_info && oh.link_info.fractal_heap_addr != kUndefAddr) {
        if (oh.link_info.name_btree_v2_addr == kUndefAddr) return Optional<LinkInfo>{};
        KEEL_TRY_ASSIGN(FractalHeap fh, read_fractal_heap(reader(), sb, oh.link_info.fractal_heap_addr, alloc));
        KEEL_TRY_ASSIGN(const BTreeV2Header bth, read_btree_v2_header(reader(), sb, oh.link_info.name_btree_v2_addr));
        if (bth.type != 5u || as<usize>(bth.record_size) < 4u + as<usize>(fh.heap_id_len)) {
            return Error{ErrorCode::InvalidData, 0};
        }

        const u32 target_hash = lookup3_checksum(ByteRef(reinterpret_cast<const u8*>(name.data()), name.size()));
        Optional<LinkInfo> result{};
        KEEL_TRY(search_btree_v2(
            reader(), sb, bth, fapl.max_nesting_depth,
            [&](ByteRef rec) noexcept -> i32 {
                const u32 rhash = read_le32(rec.data());
                return (target_hash < rhash) ? -1 : ((target_hash > rhash) ? 1 : 0);
            },
            [&](ByteRef rec) -> Result<bool> {
                const ByteRef hid(rec.data() + 4u, fh.heap_id_len);
                KEEL_TRY_ASSIGN(Array<u8> lmsg, fh.read_object(reader(), sb, hid, fapl, alloc));
                KEEL_TRY_ASSIGN(LinkInfo li, decode_link_message(lmsg.as_ref(), sb, a));
                if (li.name.as_ref() == name) {
                    result = keel::move(li);
                    return false;
                }
                return true;
            },
            scratch.allocator()));
        return result;
    }

    for (usize i = 0u; i < oh.compact_links.size(); ++i) {
        if (oh.compact_links[i].name.as_ref() == name) {
            return Optional<LinkInfo>(oh.compact_links[i].clone(a));
        }
    }
    return Optional<LinkInfo>{};
}

namespace {

Result<Addr> resolve_path_recursive(const FileState& st, Addr base_addr, StringRef path, const LinkAccessProps& lapl,
                                    usize soft_hops) {
    if (soft_hops > lapl.max_soft_link_traversals) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    if (path.empty() || path == ".") return base_addr;
    if (path == "/") return st.sb.root_group_ohdr_addr;

    ArenaTemp scratch = get_scratch(st.alloc);
    SmallArray<Addr, 16> stack(scratch.allocator());
    Addr cur = (!path.empty() && path[0] == '/') ? st.sb.root_group_ohdr_addr : base_addr;
    stack.push_back(cur);

    usize pos = 0u;
    while (pos < path.size()) {
        while (pos < path.size() && path[pos] == '/') ++pos;
        if (pos >= path.size()) break;
        usize end = pos;
        while (end < path.size() && path[end] != '/') ++end;
        const StringRef seg = path.substr(pos, end - pos);
        pos = end;

        if (seg == ".") continue;
        if (seg == "..") {
            if (stack.size() > 1u) stack.pop_back();
            cur = stack.back();
            continue;
        }

        KEEL_TRY_ASSIGN(auto found, st.find_link_at(cur, seg, scratch.allocator()));
        if (!found.has_value()) {
            return Error{ErrorCode::NotFound, 0};
        }
        const LinkInfo& li = *found;
        if (li.type == LinkType::Hard) {
            cur = li.target_addr;
            stack.push_back(cur);
        } else if (li.type == LinkType::Soft) {
            KEEL_TRY_ASSIGN(cur, resolve_path_recursive(st, cur, li.soft_target.as_ref(), lapl, soft_hops + 1u));
            stack.push_back(cur);
        } else {
            return Error{ErrorCode::NotSupported, 0};
        }
    }
    return cur;
}

} // namespace

Result<Addr> FileState::resolve_object_addr(Addr base_group_addr, StringRef path, const LinkAccessProps& lapl) const {
    return resolve_path_recursive(*this, base_group_addr, path, lapl, 0u);
}

Result<Array<DecodedAttribute>> FileState::read_all_attributes(Addr obj_addr, IndexField idx_field, IterOrder order,
                                                               Allocator* out_alloc) const {
    Allocator* a = resolve_alloc(out_alloc);
    KEEL_TRY_ASSIGN(ParsedObjectHeader oh, read_object_header(reader(), sb, obj_addr, fapl.max_nesting_depth, a));
    if (oh.has_attr_info && oh.attr_info.fractal_heap_addr != kUndefAddr) {
        ArenaTemp scratch = get_scratch(a);
        KEEL_TRY_ASSIGN(FractalHeap fh, read_fractal_heap(reader(), sb, oh.attr_info.fractal_heap_addr, alloc));
        const Addr bt2_addr = (idx_field == IndexField::CreationOrder &&
                               oh.attr_info.order_btree_v2_addr != kUndefAddr)
                                  ? oh.attr_info.order_btree_v2_addr
                                  : oh.attr_info.name_btree_v2_addr;
        if (bt2_addr == kUndefAddr) return Array<DecodedAttribute>(a);
        KEEL_TRY_ASSIGN(const BTreeV2Header bth, read_btree_v2_header(reader(), sb, bt2_addr));
        if ((bth.type != 8u && bth.type != 9u) ||
            as<usize>(bth.record_size) < as<usize>(fh.heap_id_len) + 5u) {
            return Error{ErrorCode::InvalidData, 0};
        }

        Array<DecodedAttribute> out(a);
        KEEL_TRY(iterate_btree_v2(
            reader(), sb, bth, fapl.max_nesting_depth,
            [&](ByteRef rec) -> Result<bool> {
                const ByteRef hid(rec.data(), fh.heap_id_len);
                const u8 msg_flags = rec[fh.heap_id_len];
                const u32 corder = read_le32(rec.data() + fh.heap_id_len + 1u);
                KEEL_TRY_ASSIGN(Array<u8> amsg, fh.read_object(reader(), sb, hid, fapl, alloc));
                if ((msg_flags & 0x02u) != 0u) {
                    // Shared attribute message
                    return Error{ErrorCode::NotSupported, 0};
                }
                KEEL_TRY_ASSIGN(DecodedAttribute da,
                                decode_attribute_message(reader(), sb, amsg.as_ref(), 0u, fapl.max_nesting_depth, a));
                if (oh.attr_info.track_creation_order) {
                    da.creation_order_valid = true;
                    da.creation_order = as<i64>(corder);
                }
                out.push_back(keel::move(da));
                return true;
            },
            scratch.allocator()));
        sort_attrs(out.as_mut_ref(), idx_field, order);
        return out;
    }
    sort_attrs(oh.compact_attrs.as_mut_ref(), idx_field, order);
    return keel::move(oh.compact_attrs);
}

Result<Optional<DecodedAttribute>> FileState::find_attribute(Addr obj_addr, StringRef attr_name,
                                                             Allocator* out_alloc) const {
    Allocator* a = resolve_alloc(out_alloc);
    KEEL_TRY_ASSIGN(Array<DecodedAttribute> attrs,
                    read_all_attributes(obj_addr, IndexField::Name, IterOrder::Native, a));
    for (usize i = 0u; i < attrs.size(); ++i) {
        if (attrs[i].name.as_ref() == attr_name) {
            return Optional<DecodedAttribute>(keel::move(attrs[i]));
        }
    }
    return Optional<DecodedAttribute>{};
}

} // namespace detail

// ============================================================================
// File Implementation
// ============================================================================

File::~File() noexcept { keel::discard(close()); }

Optional<u64> File::detect_signature(const ByteReader& reader) noexcept {
    const u64 file_sz = reader.size();
    if (file_sz < 8u) return kNullOpt;

    u8 sig[8];
    u64 offset = 0u;
    for (u32 step = 0u; step < 54u; ++step) {
        if (offset + 8u > file_sz) break;
        if (reader.read_exact(offset, MutByteRef(sig, 8u)).is_ok() && mem_eq(sig, kSignature.data(), 8u)) {
            return offset;
        }
        offset = (offset == 0u) ? 512u : (offset << 1u);
    }
    return kNullOpt;
}

Optional<u64> File::detect_signature(ByteRef bytes) noexcept {
    MemoryReader mr(bytes);
    return detect_signature(mr);
}

Result<File> File::open_store(UniquePtr<ReadWriteStore> store, OpenMode mode, const FileAccessProps& fapl,
                              Allocator* alloc) {
    if (!store) return Error{ErrorCode::InvalidArgument, 0};
    if (mode == OpenMode::ReadWrite && !store->is_writable()) {
        return Error{ErrorCode::PermissionDenied, 0};
    }
    Allocator* a = detail::resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(detail::Superblock sb, detail::read_superblock(*store));

    Arc<detail::FileState> st = make_arc_in<detail::FileState>(a, a);
    st->mode = mode;
    st->fapl = fapl;
    st->active_prealloc_window = fapl.prealloc_window_bytes;
    st->sb = sb;
    st->store = store.get();
    st->owned_store = keel::move(store);
    return File(keel::move(st));
}

Result<File> File::open(StringRef path, OpenMode mode, const FileAccessProps& fapl, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(FileStore fs, FileStore::open(path, mode));
    UniquePtr<ReadWriteStore> ptr = make_unique_in<FileStore>(a, keel::move(fs));
    return open_store(keel::move(ptr), mode, fapl, a);
}

Result<File> File::open_reader(const ByteReader& reader, const FileAccessProps& fapl, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(detail::Superblock sb, detail::read_superblock(reader));

    Arc<detail::FileState> st = make_arc_in<detail::FileState>(a, a);
    st->mode = OpenMode::ReadOnly;
    st->fapl = fapl;
    st->sb = sb;
    st->readonly_adapter = ReadOnlyStore(&reader);
    st->store = &st->readonly_adapter;
    return File(keel::move(st));
}

Result<File> File::open_owned_reader(UniquePtr<ByteReader> reader, const FileAccessProps& fapl, Allocator* alloc) {
    if (!reader) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(detail::Superblock sb, detail::read_superblock(*reader));

    Arc<detail::FileState> st = make_arc_in<detail::FileState>(a, a);
    st->mode = OpenMode::ReadOnly;
    st->fapl = fapl;
    st->sb = sb;
    st->owned_reader = keel::move(reader);
    st->readonly_adapter = ReadOnlyStore(st->owned_reader.get());
    st->store = &st->readonly_adapter;
    return File(keel::move(st));
}

Result<File> File::open_bytes(ByteRef bytes, const FileAccessProps& fapl, Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    Array<u8> copy(a);
    copy.resize(bytes.size());
    if (!bytes.empty()) mem_copy(copy.data(), bytes.data(), bytes.size());
    UniquePtr<ReadWriteStore> ms = make_unique_in<MemoryStore>(a, keel::move(copy));
    return open_store(keel::move(ms), OpenMode::ReadOnly, fapl, a);
}

Result<File> File::create_in_store(UniquePtr<ReadWriteStore> store, const FileCreateProps& fcpl,
                                   const FileAccessProps& fapl, Allocator* alloc) {
    if (!store) return Error{ErrorCode::InvalidArgument, 0};
    if (!store->is_writable()) return Error{ErrorCode::PermissionDenied, 0};
    if (fcpl.sizeof_addr != 4u && fcpl.sizeof_addr != 8u) return Error{ErrorCode::InvalidArgument, 0};
    if (fcpl.sizeof_size != 4u && fcpl.sizeof_size != 8u) return Error{ErrorCode::InvalidArgument, 0};
    if (fcpl.userblock_size != 0u &&
        (fcpl.userblock_size < 512u || (fcpl.userblock_size & (fcpl.userblock_size - 1u)) != 0u)) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    u8 sb_ver = fcpl.superblock_version_override;
    if (sb_ver == 0xFFu) {
        if (fapl.libver_low == LibVer::Earliest) {
            const bool custom_k =
                (fcpl.sym_leaf_k != 4u || fcpl.group_btree_k != 16u || fcpl.istore_k != 32u);
            sb_ver = custom_k ? 1u : 0u;
        } else if (fapl.libver_low == LibVer::V18) {
            sb_ver = 2u;
        } else {
            sb_ver = 3u;
        }
    } else if (sb_ver > 3u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    Allocator* a = detail::resolve_alloc(alloc);
    Arc<detail::FileState> st = make_arc_in<detail::FileState>(a, a);
    st->mode = OpenMode::ReadWrite;
    st->fapl = fapl;
    st->active_prealloc_window = fapl.prealloc_window_bytes;
    st->store = store.get();
    st->owned_store = keel::move(store);

    detail::Superblock& sb = st->sb;
    sb.signature_offset = fcpl.userblock_size;
    sb.base_addr = fcpl.userblock_size;
    sb.version = sb_ver;
    sb.sizeof_addr = fcpl.sizeof_addr;
    sb.sizeof_size = fcpl.sizeof_size;
    sb.consistency_flags = 0u;
    sb.group_leaf_k = (fcpl.sym_leaf_k == 0u) ? 4u : fcpl.sym_leaf_k;
    sb.group_internal_k = (fcpl.group_btree_k == 0u) ? 16u : fcpl.group_btree_k;
    sb.indexed_storage_k = (fcpl.istore_k == 0u) ? 32u : fcpl.istore_k;

    const u64 sa = sb.sizeof_addr;
    const u64 ss = sb.sizeof_size;
    u64 sb_bytes_len = 0u;
    if (sb_ver == 0u) {
        sb_bytes_len = 24u + 4u * sa + ss + sa + 24u;
    } else if (sb_ver == 1u) {
        sb_bytes_len = 28u + 4u * sa + ss + sa + 24u;
    } else {
        sb_bytes_len = 12u + 4u * sa + 4u;
    }

    sb.eoa = sb.base_addr + sb_bytes_len;
    KEEL_TRY(st->store->truncate(sb.eoa));

    ArenaTemp scratch = get_scratch(a);
    if (sb_ver <= 1u) {
        const ArrayRef<LinkInfo> empty_links{};
        KEEL_TRY_ASSIGN(const auto sym_addrs, detail::write_symbol_table_structures(*st, empty_links));
        Array<u8> st_msg = detail::encode_symbol_table_message(sym_addrs.first, sym_addrs.second, sb.sizeof_addr,
                                                               scratch.allocator());
        const detail::RawOhMessage msg(detail::MsgType::kSymbolTable, 0u, keel::move(st_msg));
        KEEL_TRY_ASSIGN(sb.root_group_ohdr_addr,
                        detail::create_object_header(*st, ArrayRef<detail::RawOhMessage>(&msg, 1u), false, 128u));
        sb.root_btree_addr = sym_addrs.first;
        sb.root_local_heap_addr = sym_addrs.second;
    } else {
        Array<detail::RawOhMessage> msgs(scratch.allocator());
        msgs.push_back(detail::RawOhMessage(
            detail::MsgType::kLinkInfo, 0u,
            detail::encode_link_info_message(false, false, 0, sb, scratch.allocator())));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kGroupInfo, 0u,
                                            detail::encode_group_info_message(8u, 6u, scratch.allocator())));
        KEEL_TRY_ASSIGN(sb.root_group_ohdr_addr, detail::create_object_header(*st, msgs.as_ref(), true, 160u));
    }

    st->superblock_dirty = true;
    KEEL_TRY(st->flush_superblock());
    return File(keel::move(st));
}

Result<File> File::create(StringRef path, CreateMode mode, const FileCreateProps& fcpl, const FileAccessProps& fapl,
                          Allocator* alloc) {
    Allocator* a = detail::resolve_alloc(alloc);
    KEEL_TRY_ASSIGN(FileStore fs, FileStore::create(path, mode));
    UniquePtr<ReadWriteStore> ptr = make_unique_in<FileStore>(a, keel::move(fs));
    return create_in_store(keel::move(ptr), fcpl, fapl, a);
}

bool File::is_writable() const noexcept { return m_state && m_state->mode == OpenMode::ReadWrite; }

FileInfo File::info() const noexcept {
    FileInfo fi{};
    if (!m_state) return fi;
    fi.superblock_version = m_state->sb.version;
    fi.sizeof_addr = m_state->sb.sizeof_addr;
    fi.sizeof_size = m_state->sb.sizeof_size;
    fi.userblock_size = m_state->sb.signature_offset;
    fi.base_addr = m_state->sb.base_addr;
    fi.eoa = m_state->sb.eoa;
    fi.root_group_addr = m_state->sb.root_group_ohdr_addr;
    fi.file_byte_size = m_state->store ? m_state->store->size() : 0u;
    return fi;
}

Result<Array<u8>> File::read_userblock(Allocator* alloc) const {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    Array<u8> ub(a);
    const u64 ub_sz = m_state->sb.signature_offset;
    if (ub_sz == 0u) return ub;
    ub.resize(as<usize>(ub_sz));
    KEEL_TRY(m_state->reader().read_exact(0u, ub.as_mut_ref()));
    return ub;
}

Error File::write_userblock(ByteRef userblock_bytes) {
    if (!m_state || !is_writable()) return Error{ErrorCode::PermissionDenied, 0};
    if (as<u64>(userblock_bytes.size()) > m_state->sb.signature_offset) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    return m_state->store->write_at(0u, userblock_bytes);
}

Group File::root() const noexcept {
    if (!m_state) return Group{};
    return Group(m_state.clone(), m_state->sb.root_group_ohdr_addr);
}

Result<Group> File::open_group(StringRef path, const LinkAccessProps& lapl) const {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    return root().open_group(path, lapl);
}

Result<Group> File::create_group(StringRef path, const LinkCreateProps& lcpl, const GroupCreateProps& gcpl) {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    return root().create_group(path, lcpl, gcpl);
}

Result<Dataset> File::open_dataset(StringRef path, const DatasetAccessProps& dapl, const LinkAccessProps& lapl) const {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    return root().open_dataset(path, dapl, lapl);
}

Result<Dataset> File::create_dataset(StringRef path, const Datatype& type, const Dataspace& space,
                                     const LinkCreateProps& lcpl, const DatasetCreateProps& dcpl,
                                     const DatasetAccessProps& dapl) {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    return root().create_dataset(path, type, space, lcpl, dcpl, dapl);
}

Result<DatasetStreamWriter> File::create_stream_dataset(StringRef path, const Datatype& type,
                                                        const StreamDatasetSpec& spec, const LinkCreateProps& lcpl) {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    return root().create_stream_dataset(path, type, spec, lcpl);
}

Result<CommittedDatatype> File::open_datatype(StringRef path, const LinkAccessProps& lapl) const {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    return root().open_datatype(path, lapl);
}

Result<String> File::get_object_comment(Addr obj_addr, Allocator* alloc) const {
    if (!m_state || obj_addr == kUndefAddr) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, obj_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    return oh.comment.clone(a);
}

Error File::set_object_comment(Addr obj_addr, StringRef comment) {
    if (!m_state || obj_addr == kUndefAddr) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    Array<detail::RawOhMessage> adds(scratch.allocator());
    if (!comment.empty()) {
        Array<u8> payload(scratch.allocator());
        payload.resize(comment.size() + 1u, 0u);
        mem_copy(payload.data(), comment.data(), comment.size());
        adds.push_back(detail::RawOhMessage(detail::MsgType::kObjectComment, 0u, keel::move(payload)));
    }
    return detail::modify_object_header(
        *m_state, obj_addr, [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kObjectComment; },
        adds.as_ref());
}

Error File::flush() {
    if (!m_state) return Error::ok();
    if (!is_writable()) return Error::ok();
    KEEL_TRY(m_state->checkpoint_active_streams());
    KEEL_TRY(m_state->flush_superblock());
    return m_state->store->flush();
}

Error File::close() {
    Error err = Error::ok();
    if (m_state && is_writable()) {
        err = flush();
        if (err.is_ok() && m_state->active_streams.empty() && m_state->preallocated_until > m_state->sb.eoa) {
            keel::discard(m_state->store->truncate(m_state->sb.eoa));
            m_state->preallocated_until = m_state->sb.eoa;
        }
    }
    m_state.reset();
    return err;
}

ArrayRef<ErrorEntry> File::error_stack() const noexcept {
    if (!m_state) return {};
    return m_state->errors.as_ref();
}

void File::clear_error_stack() noexcept {
    if (m_state) m_state->errors.clear();
}

} // namespace keel::hdf5
