#include "keel/hdf5/file.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/ext_array_writer.h"
#include "internal/file_state.h"
#include "internal/filter_pipeline.h"
#include "internal/type_codec.h"
#include "internal/writer_core.h"
#include "keel/arena.h"

namespace keel::hdf5 {

namespace {

[[nodiscard]] bool space_has_unlimited(const Dataspace& sp) noexcept {
    const auto md = sp.max_dims();
    for (usize d = 0u; d < md.size(); ++d) {
        if (md[d] == kUnlimitedDim) return true;
    }
    return false;
}

[[nodiscard]] bool link_msg_has_name(ByteRef payload, const detail::Superblock& sb, StringRef target_name,
                                     Allocator* scratch_alloc) noexcept {
    auto res = detail::decode_link_message(payload, sb, scratch_alloc);
    return res.is_ok() && res.value().name.as_ref() == target_name;
}

Result<Addr> create_empty_group_ohdr(detail::FileState& st, const GroupCreateProps& gcpl) {
    ArenaTemp scratch = get_scratch(st.alloc);
    const bool use_symtab =
        (st.fapl.libver_low == LibVer::Earliest && st.sb.version <= 1u && !gcpl.track_link_creation_order);
    if (use_symtab) {
        const ArrayRef<LinkInfo> none{};
        KEEL_TRY_ASSIGN(const auto sym, detail::write_symbol_table_structures(st, none));
        Array<u8> st_msg =
            detail::encode_symbol_table_message(sym.first, sym.second, st.sb.sizeof_addr, scratch.allocator());
        const detail::RawOhMessage msg(detail::MsgType::kSymbolTable, 0u, keel::move(st_msg));
        return detail::create_object_header(st, ArrayRef<detail::RawOhMessage>(&msg, 1u), false, 128u);
    }

    Array<detail::RawOhMessage> msgs(scratch.allocator());
    msgs.push_back(detail::RawOhMessage(
        detail::MsgType::kLinkInfo, 0u,
        detail::encode_link_info_message(gcpl.track_link_creation_order, gcpl.index_link_creation_order, 0, st.sb,
                                         scratch.allocator())));
    msgs.push_back(detail::RawOhMessage(
        detail::MsgType::kGroupInfo, 0u,
        detail::encode_group_info_message(gcpl.max_compact_links, gcpl.min_dense_links, scratch.allocator())));
    return detail::create_object_header(st, msgs.as_ref(), true, 160u);
}

Error put_group_link(detail::FileState& st, Addr group_addr, LinkInfo new_link, bool allow_overwrite) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (new_link.name.empty()) return Error{ErrorCode::InvalidArgument, 0};

    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(st.reader(), st.sb, group_addr, st.fapl.max_nesting_depth, st.alloc));
    KEEL_TRY_ASSIGN(Array<LinkInfo> links,
                    st.list_links_at(group_addr, IndexField::CreationOrder, IterOrder::Increasing, st.alloc));

    usize existing_idx = Limits<usize>::kMax;
    for (usize i = 0u; i < links.size(); ++i) {
        if (links[i].name.as_ref() == new_link.name.as_ref()) {
            existing_idx = i;
            break;
        }
    }
    if (existing_idx != Limits<usize>::kMax && !allow_overwrite) {
        return Error{ErrorCode::AlreadyExists, 0};
    }

    if (oh.has_symbol_table || (group_addr == st.sb.root_group_ohdr_addr && st.sb.version <= 1u)) {
        if (existing_idx != Limits<usize>::kMax) {
            links[existing_idx] = keel::move(new_link);
        } else {
            links.push_back(keel::move(new_link));
        }
        KEEL_TRY_ASSIGN(const auto sym, detail::write_symbol_table_structures(st, links.as_ref()));
        Array<u8> st_msg = detail::encode_symbol_table_message(sym.first, sym.second, st.sb.sizeof_addr, st.alloc);
        const detail::RawOhMessage msg(detail::MsgType::kSymbolTable, 0u, keel::move(st_msg));
        KEEL_TRY(detail::modify_object_header(
            st, group_addr, [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kSymbolTable; },
            ArrayRef<detail::RawOhMessage>(&msg, 1u)));
        if (group_addr == st.sb.root_group_ohdr_addr && st.sb.version <= 1u) {
            st.sb.root_btree_addr = sym.first;
            st.sb.root_local_heap_addr = sym.second;
            st.superblock_dirty = true;
        }
        return Error::ok();
    }

    i64 next_corder = oh.has_link_info ? oh.link_info.max_creation_index : 0;
    if (oh.has_link_info && oh.link_info.track_creation_order) {
        new_link.creation_order_valid = true;
        new_link.creation_order = next_corder;
        ++next_corder;
    }

    if (oh.has_link_info && oh.link_info.fractal_heap_addr != kUndefAddr) {
        if (existing_idx != Limits<usize>::kMax) {
            links[existing_idx] = keel::move(new_link);
        } else {
            links.push_back(keel::move(new_link));
        }
        Array<detail::RawOhMessage> to_add(st.alloc);
        to_add.push_back(detail::RawOhMessage(
            detail::MsgType::kLinkInfo, 0u,
            detail::encode_link_info_message(oh.link_info.track_creation_order, oh.link_info.index_creation_order,
                                             next_corder, st.sb, st.alloc)));
        for (usize i = 0u; i < links.size(); ++i) {
            KEEL_TRY_ASSIGN(Array<u8> lm, detail::encode_link_message(links[i], st.sb, st.alloc));
            to_add.push_back(detail::RawOhMessage(detail::MsgType::kLink, 0u, keel::move(lm)));
        }
        return detail::modify_object_header(
            st, group_addr,
            [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kLink || mt == detail::MsgType::kLinkInfo; },
            to_add.as_ref());
    }

    const String target_name = new_link.name.clone(st.alloc);
    Array<detail::RawOhMessage> to_add(st.alloc);
    if (oh.has_link_info && oh.link_info.track_creation_order) {
        to_add.push_back(detail::RawOhMessage(
            detail::MsgType::kLinkInfo, 0u,
            detail::encode_link_info_message(true, oh.link_info.index_creation_order, next_corder, st.sb, st.alloc)));
    }
    KEEL_TRY_ASSIGN(Array<u8> lm_bytes, detail::encode_link_message(new_link, st.sb, st.alloc));
    to_add.push_back(detail::RawOhMessage(detail::MsgType::kLink, 0u, keel::move(lm_bytes)));

    return detail::modify_object_header(
        st, group_addr,
        [&](u16 mt, ByteRef mp) noexcept {
            if (oh.has_link_info && oh.link_info.track_creation_order && mt == detail::MsgType::kLinkInfo) {
                return true;
            }
            if (existing_idx != Limits<usize>::kMax && mt == detail::MsgType::kLink) {
                return link_msg_has_name(mp, st.sb, target_name.as_ref(), st.alloc);
            }
            return false;
        },
        to_add.as_ref());
}

Result<LinkInfo> remove_group_link(detail::FileState& st, Addr group_addr, StringRef link_name, Allocator* out_alloc) {
    if (!st.can_write()) return Error{ErrorCode::PermissionDenied, 0};
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(st.reader(), st.sb, group_addr, st.fapl.max_nesting_depth, st.alloc));
    KEEL_TRY_ASSIGN(Array<LinkInfo> links,
                    st.list_links_at(group_addr, IndexField::CreationOrder, IterOrder::Increasing, st.alloc));

    usize found_idx = Limits<usize>::kMax;
    for (usize i = 0u; i < links.size(); ++i) {
        if (links[i].name.as_ref() == link_name) {
            found_idx = i;
            break;
        }
    }
    if (found_idx == Limits<usize>::kMax) return Error{ErrorCode::NotFound, 0};
    LinkInfo removed = links[found_idx].clone(out_alloc);

    if (oh.has_symbol_table || (group_addr == st.sb.root_group_ohdr_addr && st.sb.version <= 1u)) {
        Array<LinkInfo> kept(st.alloc);
        for (usize i = 0u; i < links.size(); ++i) {
            if (i != found_idx) kept.push_back(keel::move(links[i]));
        }
        KEEL_TRY_ASSIGN(const auto sym, detail::write_symbol_table_structures(st, kept.as_ref()));
        Array<u8> st_msg = detail::encode_symbol_table_message(sym.first, sym.second, st.sb.sizeof_addr, st.alloc);
        const detail::RawOhMessage msg(detail::MsgType::kSymbolTable, 0u, keel::move(st_msg));
        KEEL_TRY(detail::modify_object_header(
            st, group_addr, [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kSymbolTable; },
            ArrayRef<detail::RawOhMessage>(&msg, 1u)));
        if (group_addr == st.sb.root_group_ohdr_addr && st.sb.version <= 1u) {
            st.sb.root_btree_addr = sym.first;
            st.sb.root_local_heap_addr = sym.second;
            st.superblock_dirty = true;
        }
        return removed;
    }

    if (oh.has_link_info && oh.link_info.fractal_heap_addr != kUndefAddr) {
        Array<detail::RawOhMessage> to_add(st.alloc);
        to_add.push_back(detail::RawOhMessage(
            detail::MsgType::kLinkInfo, 0u,
            detail::encode_link_info_message(oh.link_info.track_creation_order, oh.link_info.index_creation_order,
                                             oh.link_info.max_creation_index, st.sb, st.alloc)));
        for (usize i = 0u; i < links.size(); ++i) {
            if (i == found_idx) continue;
            KEEL_TRY_ASSIGN(Array<u8> lm, detail::encode_link_message(links[i], st.sb, st.alloc));
            to_add.push_back(detail::RawOhMessage(detail::MsgType::kLink, 0u, keel::move(lm)));
        }
        KEEL_TRY(detail::modify_object_header(
            st, group_addr,
            [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kLink || mt == detail::MsgType::kLinkInfo; },
            to_add.as_ref()));
        return removed;
    }

    const ArrayRef<detail::RawOhMessage> none{};
    KEEL_TRY(detail::modify_object_header(
        st, group_addr,
        [&](u16 mt, ByteRef mp) noexcept {
            if (mt != detail::MsgType::kLink) return false;
            return link_msg_has_name(mp, st.sb, link_name, st.alloc);
        },
        none));
    return removed;
}

Error adjust_object_refcount(detail::FileState& st, Addr target_addr, i32 delta) {
    if (target_addr == kUndefAddr || delta == 0) return Error::ok();
    ArenaTemp scratch = get_scratch(st.alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(st.reader(), st.sb, target_addr, st.fapl.max_nesting_depth,
                                               scratch.allocator()));
    const i64 updated = max(i64{1}, as<i64>(oh.ref_count) + as<i64>(delta));
    const u32 new_rc = saturate<u32>(updated);

    if (oh.version == 1u) {
        KEEL_TRY_ASSIGN(const u64 foff, st.sb.to_file_offset(target_addr));
        u8 rc_bytes[4];
        write_le32(rc_bytes, new_rc);
        return st.store->write_at(foff + 4u, ByteRef(rc_bytes, 4u));
    }

    Array<detail::RawOhMessage> to_add(scratch.allocator());
    if (new_rc > 1u) {
        detail::BinaryBuilder bb(scratch.allocator());
        bb.write_u8(0u);
        bb.write_le32(new_rc);
        to_add.push_back(detail::RawOhMessage(detail::MsgType::kRefCount, 0u, bb.take()));
    }
    return detail::modify_object_header(
        st, target_addr, [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kRefCount; }, to_add.as_ref());
}

Result<Pair<Addr, StringRef>> resolve_parent_and_leaf(detail::FileState& st, Addr base_group, StringRef path,
                                                      const LinkCreateProps& lcpl, const LinkAccessProps& lapl) {
    usize end = path.size();
    while (end > 0u && path[end - 1u] == '/') --end;
    const StringRef trimmed = path.substr(0u, end);
    if (trimmed.empty() || trimmed == "." || trimmed == "..") {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    Addr cur = (trimmed[0] == '/') ? st.sb.root_group_ohdr_addr : base_group;
    usize pos = 0u;
    while (pos < trimmed.size() && trimmed[pos] == '/') ++pos;
    if (pos >= trimmed.size()) return Error{ErrorCode::InvalidArgument, 0};

    ArenaTemp scratch = get_scratch(st.alloc);
    while (true) {
        usize seg_end = pos;
        while (seg_end < trimmed.size() && trimmed[seg_end] != '/') ++seg_end;
        const StringRef seg = trimmed.substr(pos, seg_end - pos);

        usize next_pos = seg_end;
        while (next_pos < trimmed.size() && trimmed[next_pos] == '/') ++next_pos;
        if (next_pos >= trimmed.size()) {
            if (seg.empty() || seg == "." || seg == "..") return Error{ErrorCode::InvalidArgument, 0};
            return make_pair(cur, seg);
        }

        if (seg != ".") {
            auto found_res = st.find_link_at(cur, seg, scratch.allocator());
            if (!found_res.is_ok()) return found_res.error();
            if (found_res.value().has_value()) {
                KEEL_TRY_ASSIGN(cur, st.resolve_object_addr(cur, seg, lapl));
                KEEL_TRY_ASSIGN(detail::ParsedObjectHeader poh,
                                detail::read_object_header(st.reader(), st.sb, cur, st.fapl.max_nesting_depth,
                                                           scratch.allocator()));
                if (cur != st.sb.root_group_ohdr_addr && poh.classify() != ObjectType::Group) {
                    return Error{ErrorCode::InvalidData, 0};
                }
            } else {
                if (!lcpl.create_intermediate_groups) return Error{ErrorCode::NotFound, 0};
                const GroupCreateProps default_gcpl{};
                KEEL_TRY_ASSIGN(const Addr inter_grp, create_empty_group_ohdr(st, default_gcpl));
                LinkInfo li(scratch.allocator());
                li.name = String::from(seg, scratch.allocator());
                li.type = LinkType::Hard;
                li.name_encoding = lcpl.char_encoding;
                li.target_addr = inter_grp;
                KEEL_TRY(put_group_link(st, cur, keel::move(li), false));
                cur = inter_grp;
            }
        }
        pos = next_pos;
    }
}

Result<Array<u8>> encode_external_files_message(detail::FileState& st, ArrayRef<ExternalSegment> segs,
                                                Allocator* alloc) {
    ArenaTemp scratch = get_scratch(st.alloc);
    detail::BinaryBuilder heap_seg(scratch.allocator());
    heap_seg.write_zeros(8u); // offset 0 = ""
    SmallArray<u64, 8> name_offs(scratch.allocator());
    name_offs.resize(segs.size());
    for (usize i = 0u; i < segs.size(); ++i) {
        name_offs[i] = as<u64>(heap_seg.size());
        heap_seg.write_str(segs[i].file_name.as_ref());
        heap_seg.write_u8(0u);
        heap_seg.pad_to_multiple(8u);
    }
    const usize free_off = heap_seg.size();
    const usize free_sz = max(usize{32u}, as<usize>(st.sb.sizeof_size) * 2u);
    heap_seg.write_len(1u, st.sb.sizeof_size);
    heap_seg.write_len(as<u64>(free_sz), st.sb.sizeof_size);
    heap_seg.write_zeros(free_sz - as<usize>(st.sb.sizeof_size) * 2u);

    KEEL_TRY_ASSIGN(const Addr seg_addr, st.alloc_space(as<u64>(heap_seg.size())));
    KEEL_TRY_ASSIGN(const u64 seg_foff, st.sb.to_file_offset(seg_addr));
    KEEL_TRY(st.store->write_at(seg_foff, heap_seg.bytes()));

    detail::BinaryBuilder lheap(scratch.allocator());
    lheap.write_str("HEAP");
    lheap.write_u8(0u);
    lheap.write_zeros(3u);
    lheap.write_len(as<u64>(heap_seg.size()), st.sb.sizeof_size);
    lheap.write_len(as<u64>(free_off), st.sb.sizeof_size);
    lheap.write_addr(seg_addr, st.sb.sizeof_addr);
    KEEL_TRY_ASSIGN(const Addr lh_addr, st.alloc_space(as<u64>(lheap.size())));
    KEEL_TRY_ASSIGN(const u64 lh_foff, st.sb.to_file_offset(lh_addr));
    KEEL_TRY(st.store->write_at(lh_foff, lheap.bytes()));

    detail::BinaryBuilder efl(alloc);
    const u16 nslots = as<u16>(max(usize{4u}, (segs.size() + 3u) & ~usize{3u}));
    efl.write_u8(1u);
    efl.write_zeros(3u);
    efl.write_le16(nslots);
    efl.write_le16(as<u16>(segs.size()));
    efl.write_addr(lh_addr, st.sb.sizeof_addr);
    for (usize i = 0u; i < segs.size(); ++i) {
        efl.write_len(name_offs[i], st.sb.sizeof_size);
        efl.write_len(segs[i].offset, st.sb.sizeof_size);
        efl.write_len(segs[i].byte_size, st.sb.sizeof_size);
    }
    for (usize i = segs.size(); i < nslots; ++i) {
        efl.write_zeros(as<usize>(st.sb.sizeof_size) * 3u);
    }
    return efl.take();
}

} // namespace

Result<GroupInfo> Group::info() const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(Array<LinkInfo> links,
                    m_state->list_links_at(m_addr, IndexField::Name, IterOrder::Native, scratch.allocator()));
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    GroupInfo gi{};
    gi.num_links = as<u64>(links.size());
    gi.max_creation_order = oh.has_link_info ? oh.link_info.max_creation_index : 0;
    gi.dense_storage = oh.has_link_info && (oh.link_info.fractal_heap_addr != kUndefAddr);
    return gi;
}

Result<ObjectInfo> Group::object_info() const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<detail::DecodedAttribute> attrs,
                    m_state->read_all_attributes(m_addr, IndexField::Name, IterOrder::Native, scratch.allocator()));
    ObjectInfo oi{};
    oi.addr = m_addr;
    oi.type = ObjectType::Group;
    oi.ref_count = oh.ref_count;
    oi.num_attrs = as<u64>(attrs.size());
    oi.ohdr_version = oh.version;
    oi.atime = oh.atime;
    oi.mtime = oh.mtime;
    oi.ctime = oh.ctime;
    oi.btime = oh.btime;
    return oi;
}

Result<Array<LinkInfo>> Group::list_links(IndexField idx_field, IterOrder order, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    return m_state->list_links_at(m_addr, idx_field, order, alloc ? alloc : m_state->alloc);
}

bool Group::exists(StringRef rel_path, const LinkAccessProps& lapl) const noexcept {
    if (!is_valid()) return false;
    return m_state->resolve_object_addr(m_addr, rel_path, lapl).is_ok();
}

Result<LinkInfo> Group::link_info(StringRef link_name, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    const LinkCreateProps lcpl{};
    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, link_name, lcpl, lapl));
    KEEL_TRY_ASSIGN(auto found, m_state->find_link_at(pl.first, pl.second, alloc ? alloc : m_state->alloc));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};
    return keel::move(*found);
}

Result<ObjectInfo> Group::child_object_info(StringRef rel_path, const LinkAccessProps& lapl) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY_ASSIGN(const Addr target, m_state->resolve_object_addr(m_addr, rel_path, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, target,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<detail::DecodedAttribute> attrs,
                    m_state->read_all_attributes(target, IndexField::Name, IterOrder::Native, scratch.allocator()));
    ObjectInfo oi{};
    oi.addr = target;
    oi.type = (target == m_state->sb.root_group_ohdr_addr) ? ObjectType::Group : oh.classify();
    oi.ref_count = oh.ref_count;
    oi.num_attrs = as<u64>(attrs.size());
    oi.ohdr_version = oh.version;
    oi.atime = oh.atime;
    oi.mtime = oh.mtime;
    oi.ctime = oh.ctime;
    oi.btime = oh.btime;
    return oi;
}

Result<Group> Group::open_group(StringRef path, const LinkAccessProps& lapl) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY_ASSIGN(const Addr target, m_state->resolve_object_addr(m_addr, path, lapl));
    if (target != m_state->sb.root_group_ohdr_addr) {
        ArenaTemp scratch = get_scratch(m_state->alloc);
        KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                        detail::read_object_header(m_state->reader(), m_state->sb, target,
                                                   m_state->fapl.max_nesting_depth, scratch.allocator()));
        if (oh.classify() != ObjectType::Group) return Error{ErrorCode::InvalidData, 0};
    }
    return Group(m_state.clone(), target);
}

Result<Dataset> Group::open_dataset(StringRef path, const DatasetAccessProps& dapl,
                                    const LinkAccessProps& lapl) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY_ASSIGN(const Addr target, m_state->resolve_object_addr(m_addr, path, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, target,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (oh.classify() != ObjectType::Dataset) return Error{ErrorCode::InvalidData, 0};
    return Dataset(m_state.clone(), target, dapl.clone(m_state->alloc));
}

Result<CommittedDatatype> Group::open_datatype(StringRef path, const LinkAccessProps& lapl) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY_ASSIGN(const Addr target, m_state->resolve_object_addr(m_addr, path, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, target,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (oh.classify() != ObjectType::CommittedDatatype) return Error{ErrorCode::InvalidData, 0};
    return CommittedDatatype(m_state.clone(), target);
}

Result<Array<String>> Group::list_attributes(IndexField idx_field, IterOrder order, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(Array<detail::DecodedAttribute> attrs,
                    m_state->read_all_attributes(m_addr, idx_field, order, scratch.allocator()));
    Array<String> names(a);
    names.reserve(attrs.size());
    for (usize i = 0u; i < attrs.size(); ++i) names.push_back(attrs[i].name.clone(a));
    return names;
}

bool Group::has_attribute(StringRef attr_name) const noexcept {
    if (!is_valid()) return false;
    ArenaTemp scratch = get_scratch(m_state->alloc);
    const auto res = m_state->find_attribute(m_addr, attr_name, scratch.allocator());
    return res.is_ok() && res.value().has_value();
}

Result<Attribute> Group::open_attribute(StringRef attr_name, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_addr, attr_name, a));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};
    return Attribute(m_state.clone(), m_addr, keel::move(found->name), keel::move(found->datatype),
                     keel::move(found->dataspace));
}

Result<Attribute> Group::create_attribute(StringRef attr_name, const Datatype& type, const Dataspace& space,
                                          const AttributeCreateProps& acpl, Allocator* alloc) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto meta, detail::create_object_attribute(*m_state, m_addr, attr_name, type, space, acpl, a));
    return Attribute(m_state.clone(), m_addr, String::from(attr_name, a), keel::move(meta.first),
                     keel::move(meta.second));
}

Error Group::delete_attribute(StringRef attr_name) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    return detail::delete_object_attribute(*m_state, m_addr, attr_name);
}

Result<Group> Group::create_group(StringRef path, const LinkCreateProps& lcpl, const GroupCreateProps& gcpl) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, path, lcpl, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(const auto existing, m_state->find_link_at(pl.first, pl.second, scratch.allocator()));
    if (existing.has_value()) return Error{ErrorCode::AlreadyExists, 0};

    KEEL_TRY_ASSIGN(const Addr grp_addr, create_empty_group_ohdr(*m_state, gcpl));
    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::Hard;
    li.name_encoding = lcpl.char_encoding;
    li.target_addr = grp_addr;
    KEEL_TRY(put_group_link(*m_state, pl.first, keel::move(li), false));
    return Group(m_state.clone(), grp_addr);
}

Result<CommittedDatatype> Group::commit_datatype(StringRef path, const Datatype& type, const LinkCreateProps& lcpl) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, path, lcpl, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(const auto existing, m_state->find_link_at(pl.first, pl.second, scratch.allocator()));
    if (existing.has_value()) return Error{ErrorCode::AlreadyExists, 0};

    const bool use_v2 = (m_state->sb.version >= 2u) || (m_state->fapl.libver_low >= LibVer::V18);
    KEEL_TRY_ASSIGN(Array<u8> dt_bytes,
                    detail::encode_datatype(type, m_state->sb.sizeof_addr, use_v2, scratch.allocator()));
    const detail::RawOhMessage msg(detail::MsgType::kDatatype, 0x01u, keel::move(dt_bytes));
    KEEL_TRY_ASSIGN(const Addr dt_addr,
                    detail::create_object_header(*m_state, ArrayRef<detail::RawOhMessage>(&msg, 1u), use_v2, 96u));

    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::Hard;
    li.name_encoding = lcpl.char_encoding;
    li.target_addr = dt_addr;
    KEEL_TRY(put_group_link(*m_state, pl.first, keel::move(li), false));
    return CommittedDatatype(m_state.clone(), dt_addr);
}

Result<Dataset> Group::create_dataset(StringRef path, const Datatype& type, const Dataspace& space,
                                      const LinkCreateProps& lcpl, const DatasetCreateProps& dcpl,
                                      const DatasetAccessProps& dapl) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, path, lcpl, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(const auto existing, m_state->find_link_at(pl.first, pl.second, scratch.allocator()));
    if (existing.has_value()) return Error{ErrorCode::AlreadyExists, 0};

    const u32 disk_elem_sz = detail::on_disk_type_size(type, m_state->sb.sizeof_addr);
    const bool use_v2 = (m_state->sb.version >= 2u) || (m_state->fapl.libver_low >= LibVer::V18) ||
                        (dcpl.layout == LayoutClass::Virtual);
    const bool use_v4_layout = (dcpl.layout == LayoutClass::Virtual) ||
                               (m_state->sb.version >= 3u && m_state->fapl.libver_low >= LibVer::V110);

    // Prepare fill value in on-disk representation
    const bool has_explicit_fill = dcpl.has_explicit_fill_value || (type.is_vlen_string() && dcpl.has_string_fill_value);
    Array<u8> disk_fill(scratch.allocator());
    if (type.is_vlen_string() && dcpl.has_string_fill_value) {
        const StringRef sr = dcpl.string_fill_value.as_ref();
        KEEL_TRY_ASSIGN(disk_fill, detail::encode_vlen_strings_to_gcol(*m_state, ArrayRef<StringRef>(&sr, 1u), type,
                                                                       scratch.allocator()));
    } else if (dcpl.has_explicit_fill_value) {
        disk_fill.resize(disk_elem_sz, 0u);
        if (!dcpl.fill_value.empty()) {
            const usize copy_n = min(dcpl.fill_value.size(), as<usize>(disk_elem_sz));
            mem_copy(disk_fill.data(), dcpl.fill_value.data(), copy_n);
        }
    }

    FilterPipeline fp = dcpl.filters.clone(scratch.allocator());
    if (!fp.empty()) {
        if (dcpl.layout != LayoutClass::Chunked) return Error{ErrorCode::InvalidArgument, 0};
        KEEL_TRY(detail::populate_local_filter_params(fp, type, dcpl.chunk_dims.as_ref(), disk_fill.as_ref(),
                                                      has_explicit_fill));
    }

    detail::LayoutMessage lm(scratch.allocator());
    lm.layout_class = dcpl.layout;
    lm.version = use_v4_layout ? 4u : 3u;

    if (dcpl.layout == LayoutClass::Compact) {
        if (space_has_unlimited(space)) return Error{ErrorCode::InvalidArgument, 0};
        const auto numel = space.extent_numel();
        if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
        u64 tot_b = 0u;
        if (!detail::mul_u64(*numel, as<u64>(disk_elem_sz), tot_b) || tot_b > 0xFFFFu) {
            return Error{ErrorCode::OutOfRange, 0};
        }
        lm.version = 3u;
        lm.compact_data.resize(as<usize>(tot_b), 0u);
        if (has_explicit_fill && disk_elem_sz > 0u) {
            for (usize i = 0u; i < as<usize>(*numel); ++i) {
                mem_copy(lm.compact_data.data() + i * disk_elem_sz, disk_fill.data(), disk_elem_sz);
            }
        }
    } else if (dcpl.layout == LayoutClass::Contiguous) {
        if (space_has_unlimited(space)) return Error{ErrorCode::InvalidArgument, 0};
        const auto numel = space.extent_numel();
        if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
        u64 tot_b = 0u;
        if (!detail::mul_u64(*numel, as<u64>(disk_elem_sz), tot_b)) return Error{ErrorCode::Overflow, 0};
        lm.version = 3u;
        lm.data_size = tot_b;
        if (!dcpl.external_segments.empty()) {
            lm.data_addr = kUndefAddr;
        } else if (dcpl.alloc_time == AllocTime::Early && tot_b > 0u) {
            KEEL_TRY_ASSIGN(lm.data_addr, m_state->alloc_space(tot_b));
            KEEL_TRY_ASSIGN(const u64 foff, m_state->sb.to_file_offset(lm.data_addr));
            bool zero_fill = !has_explicit_fill;
            if (has_explicit_fill) {
                zero_fill = true;
                for (usize i = 0u; i < disk_fill.size(); ++i) {
                    if (disk_fill[i] != 0u) {
                        zero_fill = false;
                        break;
                    }
                }
            }
            if (zero_fill) {
                KEEL_TRY(m_state->store->truncate(foff + tot_b));
            } else if (disk_elem_sz > 0u) {
                const usize target_batch = max(usize{1u}, usize{262144u} / as<usize>(disk_elem_sz));
                const usize batch = min(as<usize>(*numel), target_batch);
                Array<u8> fblk(scratch.allocator());
                fblk.resize(batch * disk_elem_sz);
                for (usize i = 0u; i < batch; ++i) {
                    mem_copy(fblk.data() + i * disk_elem_sz, disk_fill.data(), disk_elem_sz);
                }
                u64 rem = *numel;
                u64 cur_off = foff;
                while (rem > 0u) {
                    const usize take = as<usize>(min(rem, as<u64>(batch)));
                    KEEL_TRY(m_state->store->write_at(cur_off, ByteRef(fblk.data(), take * disk_elem_sz)));
                    cur_off += as<u64>(take * disk_elem_sz);
                    rem -= take;
                }
            }
        } else {
            lm.data_addr = kUndefAddr;
        }
    } else if (dcpl.layout == LayoutClass::Chunked) {
        const usize rank = space.rank();
        if (rank == 0u || dcpl.chunk_dims.size() != rank) return Error{ErrorCode::InvalidArgument, 0};
        for (usize d = 0u; d < rank; ++d) {
            if (dcpl.chunk_dims[d] == 0u) return Error{ErrorCode::InvalidArgument, 0};
        }
        lm.chunk_dims = dcpl.chunk_dims.clone(scratch.allocator());
        lm.chunk_index_addr = kUndefAddr;
        if (use_v4_layout) {
            bool fixed_max = !space_has_unlimited(space);
            bool single_chunk = fixed_max;
            bool dim0_extensible = (space.max_dims()[0] == kUnlimitedDim);
            for (usize d = 0u; d < rank; ++d) {
                if (space.max_dims()[d] != space.dims()[d]) fixed_max = false;
                if (dcpl.chunk_dims[d] < space.max_dims()[d]) single_chunk = false;
                if (d > 0u && (space.max_dims()[d] == kUnlimitedDim || space.max_dims()[d] != space.dims()[d] ||
                               space.max_dims()[d] == 0u)) {
                    dim0_extensible = false;
                }
            }
            if (single_chunk) {
                lm.chunk_index_type = ChunkIndexType::SingleChunk;
                lm.chunk_flags = fp.empty() ? 0u : 0x02u;
            } else if (fixed_max) {
                lm.chunk_index_type = ChunkIndexType::FixedArray;
                lm.fa_page_bits = 10u;
            } else if (dim0_extensible) {
                lm.chunk_index_type = ChunkIndexType::ExtensibleArray;
                lm.ea_max_nelmts_bits = (m_state->sb.sizeof_size >= 8u) ? 48u : 32u;
                lm.ea_idx_blk_elmts = 4u;
                lm.ea_data_blk_min_elmts = 16u;
                lm.ea_sup_blk_min_data_ptrs = 4u;
                lm.ea_max_data_blk_page_bits = 10u;
            } else {
                lm.chunk_index_type = ChunkIndexType::BTreeV2;
                lm.bt2_node_size = 2048u;
                lm.bt2_split_percent = 100u;
                lm.bt2_merge_percent = 40u;
            }
        } else {
            lm.version = 3u;
            lm.chunk_index_type = ChunkIndexType::BTreeV1;
        }
    } else if (dcpl.layout == LayoutClass::Virtual) {
        lm.version = 4u;
        if (dcpl.virtual_mappings.empty()) {
            lm.vds_heap_addr = kUndefAddr;
            lm.vds_heap_index = 0u;
        } else {
            detail::BinaryBuilder vbb(scratch.allocator());
            vbb.write_u8(0u); // VDS version 0
            vbb.write_len(as<u64>(dcpl.virtual_mappings.size()), m_state->sb.sizeof_size);
            for (usize m = 0u; m < dcpl.virtual_mappings.size(); ++m) {
                const VirtualMapping& vm = dcpl.virtual_mappings[m];
                const StringRef fn = vm.src_file_name.empty() ? StringRef(".") : vm.src_file_name.as_ref();
                vbb.write_str(fn);
                vbb.write_u8(0u);
                vbb.write_str(vm.src_dset_name.as_ref());
                vbb.write_u8(0u);
                KEEL_TRY_ASSIGN(Array<u8> src_sel,
                                detail::encode_serialized_selection(vm.src_space, true, scratch.allocator()));
                KEEL_TRY_ASSIGN(Array<u8> dst_sel,
                                detail::encode_serialized_selection(vm.vspace, true, scratch.allocator()));
                vbb.write_bytes(src_sel.as_ref());
                vbb.write_bytes(dst_sel.as_ref());
            }
            vbb.write_le32(detail::lookup3_checksum(vbb.bytes()));
            KEEL_TRY_ASSIGN(const auto gobj, m_state->alloc_gcol_object(vbb.bytes()));
            lm.vds_heap_addr = gobj.first;
            lm.vds_heap_index = as<u32>(gobj.second);
        }
    } else {
        return Error{ErrorCode::NotSupported, 0};
    }

    Array<detail::RawOhMessage> msgs(scratch.allocator());
    {
        KEEL_TRY_ASSIGN(Array<u8> ds_b,
                        detail::encode_dataspace_message(space, m_state->sb, use_v2, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kDataspace, 0u, keel::move(ds_b)));
    }
    {
        KEEL_TRY_ASSIGN(Array<u8> dt_b,
                        detail::encode_datatype(type, m_state->sb.sizeof_addr, use_v2, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kDatatype, 0x01u, keel::move(dt_b)));
    }
    {
        const AllocTime eff_alloc =
            (dcpl.alloc_time == AllocTime::Default)
                ? ((dcpl.layout == LayoutClass::Compact) ? AllocTime::Early
                                                         : ((dcpl.layout == LayoutClass::Chunked) ? AllocTime::Incr
                                                                                                  : AllocTime::Late))
                : dcpl.alloc_time;
        KEEL_TRY_ASSIGN(Array<u8> fv_b,
                        detail::encode_fill_value_message(dcpl.fill_time, eff_alloc, has_explicit_fill,
                                                          disk_fill.as_ref(), use_v2, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kFillValue, 0x01u, keel::move(fv_b)));
    }
    if (!fp.empty()) {
        KEEL_TRY_ASSIGN(Array<u8> fp_b, detail::encode_filter_pipeline_message(fp, use_v2, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kFilterPipeline, 0x01u, keel::move(fp_b)));
    }
    if (!dcpl.external_segments.empty()) {
        KEEL_TRY_ASSIGN(Array<u8> efl_b,
                        encode_external_files_message(*m_state, dcpl.external_segments.as_ref(), scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kExternalFiles, 0x01u, keel::move(efl_b)));
    }
    {
        KEEL_TRY_ASSIGN(Array<u8> lm_b,
                        detail::encode_layout_message(lm, m_state->sb, disk_elem_sz, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kDataLayout, 0u, keel::move(lm_b)));
    }

    KEEL_TRY_ASSIGN(const Addr dset_addr, detail::create_object_header(*m_state, msgs.as_ref(), use_v2, 160u));

    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::Hard;
    li.name_encoding = lcpl.char_encoding;
    li.target_addr = dset_addr;
    KEEL_TRY(put_group_link(*m_state, pl.first, keel::move(li), false));
    return Dataset(m_state.clone(), dset_addr, dapl.clone(m_state->alloc));
}

namespace {

[[nodiscard]] bool dtype_has_vlen_or_ref_impl(const Datatype& dt) noexcept {
    if (dt.is_vlen_string() || dt.kind == TypeClass::VarLen || dt.kind == TypeClass::Reference) return true;
    if (dt.kind == TypeClass::Array && dt.base_type) return dtype_has_vlen_or_ref_impl(*dt.base_type);
    if (dt.kind == TypeClass::Compound) {
        for (usize i = 0u; i < dt.members.size(); ++i) {
            if (dt.members[i].type && dtype_has_vlen_or_ref_impl(*dt.members[i].type)) return true;
        }
    }
    return false;
}

} // namespace

Result<DatasetStreamWriter> Group::create_stream_dataset(StringRef path, const Datatype& type,
                                                         const StreamDatasetSpec& spec, const LinkCreateProps& lcpl) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (dtype_has_vlen_or_ref_impl(type) || type.byte_size == 0u) {
        return Error{ErrorCode::NotSupported, 0};
    }
    if (m_state->fapl.libver_high < LibVer::V110 ||
        (m_state->sb.version < 2u && m_state->fapl.libver_low == LibVer::Earliest)) {
        return Error{ErrorCode::NotSupported, 0};
    }

    const usize rank = 1u + spec.slice_dims.size();
    if (rank > kMaxRank) return Error{ErrorCode::InvalidArgument, 0};
    if (!spec.chunk_dims.empty() && spec.chunk_dims.size() != rank) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = get_scratch(m_state->alloc);

    SmallArray<u64, 4> init_dims(scratch.allocator());
    SmallArray<u64, 4> max_dims(scratch.allocator());
    SmallArray<u64, 4> chunk_dims(scratch.allocator());
    init_dims.resize(rank);
    max_dims.resize(rank);
    chunk_dims.resize(rank);

    const u64 c0 = spec.chunk_dims.empty() ? spec.records_per_chunk : spec.chunk_dims[0];
    if (c0 == 0u || c0 == kUnlimitedDim) return Error{ErrorCode::InvalidArgument, 0};

    init_dims[0] = 0u;
    max_dims[0] = kUnlimitedDim;
    chunk_dims[0] = c0;

    u64 chunk_numel = c0;
    for (usize d = 0u; d < spec.slice_dims.size(); ++d) {
        const u64 sd = spec.slice_dims[d];
        const u64 cd = spec.chunk_dims.empty() ? sd : spec.chunk_dims[d + 1u];
        if (sd == 0u || sd == kUnlimitedDim || cd == 0u || cd == kUnlimitedDim) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
        init_dims[d + 1u] = sd;
        max_dims[d + 1u] = sd;
        chunk_dims[d + 1u] = cd;
        if (!detail::mul_u64(chunk_numel, cd, chunk_numel)) return Error{ErrorCode::Overflow, 0};
    }

    const u32 disk_elem_sz = detail::on_disk_type_size(type, m_state->sb.sizeof_addr);
    u64 uncomp_chunk_bytes = 0u;
    if (!detail::mul_u64(chunk_numel, as<u64>(disk_elem_sz), uncomp_chunk_bytes) ||
        uncomp_chunk_bytes > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::Overflow, 0};
    }

    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, path, lcpl, lapl));
    KEEL_TRY_ASSIGN(const auto existing, m_state->find_link_at(pl.first, pl.second, scratch.allocator()));
    if (existing.has_value()) return Error{ErrorCode::AlreadyExists, 0};

    KEEL_TRY_ASSIGN(Dataspace space,
                    Dataspace::simple(init_dims.as_ref(), max_dims.as_ref(), scratch.allocator()));

    Array<u8> disk_fill(scratch.allocator());
    if (spec.has_explicit_fill_value) {
        disk_fill.resize(disk_elem_sz, 0u);
        if (!spec.fill_value.empty()) {
            const usize copy_n = min(spec.fill_value.size(), as<usize>(disk_elem_sz));
            mem_copy(disk_fill.data(), spec.fill_value.data(), copy_n);
        }
    }

    FilterPipeline fp = spec.filters.clone(scratch.allocator());
    if (!fp.empty()) {
        KEEL_TRY(detail::populate_local_filter_params(fp, type, chunk_dims.as_ref(), disk_fill.as_ref(),
                                                      spec.has_explicit_fill_value));
    }

    detail::LayoutMessage lm(scratch.allocator());
    lm.version = 4u;
    lm.layout_class = LayoutClass::Chunked;
    lm.chunk_dims = chunk_dims.clone(scratch.allocator());
    lm.chunk_index_type = ChunkIndexType::ExtensibleArray;
    lm.chunk_index_addr = kUndefAddr;

    // Allocate `EAHD` immediately so `OHDR` `DataLayout` holds the permanent `EAHD` address from frame 0!
    {
        detail::ExtArrayIncrementalWriter ea_init(scratch.allocator());
        KEEL_TRY(ea_init.open_or_create(*m_state, lm, uncomp_chunk_bytes, !fp.empty()));
        KEEL_TRY(ea_init.flush(*m_state));
    }

    Array<detail::RawOhMessage> msgs(scratch.allocator());
    {
        KEEL_TRY_ASSIGN(Array<u8> ds_b,
                        detail::encode_dataspace_message(space, m_state->sb, true, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kDataspace, 0u, keel::move(ds_b)));
    }
    {
        KEEL_TRY_ASSIGN(Array<u8> dt_b,
                        detail::encode_datatype(type, m_state->sb.sizeof_addr, true, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kDatatype, 0x01u, keel::move(dt_b)));
    }
    {
        KEEL_TRY_ASSIGN(Array<u8> fv_b,
                        detail::encode_fill_value_message(FillTime::IfSet, AllocTime::Incr,
                                                          spec.has_explicit_fill_value, disk_fill.as_ref(), true,
                                                          scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kFillValue, 0x01u, keel::move(fv_b)));
    }
    if (!fp.empty()) {
        KEEL_TRY_ASSIGN(Array<u8> fp_b, detail::encode_filter_pipeline_message(fp, true, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kFilterPipeline, 0x01u, keel::move(fp_b)));
    }
    {
        KEEL_TRY_ASSIGN(Array<u8> lm_b,
                        detail::encode_layout_message(lm, m_state->sb, disk_elem_sz, scratch.allocator()));
        msgs.push_back(detail::RawOhMessage(detail::MsgType::kDataLayout, 0u, keel::move(lm_b)));
    }

    KEEL_TRY_ASSIGN(const Addr dset_addr, detail::create_object_header(*m_state, msgs.as_ref(), true, 160u));

    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::Hard;
    li.name_encoding = lcpl.char_encoding;
    li.target_addr = dset_addr;
    KEEL_TRY(put_group_link(*m_state, pl.first, keel::move(li), false));

    Dataset ds(m_state.clone(), dset_addr, DatasetAccessProps(m_state->alloc));
    return ds.open_stream_writer(spec.checkpoint_every_chunks, spec.prealloc_window_bytes);
}

Error Group::create_hard_link(StringRef new_link_path, const Group& target_base, StringRef target_path,
                              const LinkCreateProps& lcpl, const LinkAccessProps& lapl) {
    if (!is_valid() || !target_base.is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (m_state.get() != target_base.m_state.get()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    KEEL_TRY_ASSIGN(const Addr target_addr, m_state->resolve_object_addr(target_base.m_addr, target_path, lapl));
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, new_link_path, lcpl, lapl));

    ArenaTemp scratch = get_scratch(m_state->alloc);
    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::Hard;
    li.name_encoding = lcpl.char_encoding;
    li.target_addr = target_addr;
    KEEL_TRY(put_group_link(*m_state, pl.first, keel::move(li), false));
    return adjust_object_refcount(*m_state, target_addr, 1);
}

Error Group::create_soft_link(StringRef link_path, StringRef target_path, const LinkCreateProps& lcpl) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, link_path, lcpl, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::Soft;
    li.name_encoding = lcpl.char_encoding;
    li.soft_target = String::from(target_path, scratch.allocator());
    return put_group_link(*m_state, pl.first, keel::move(li), false);
}

Error Group::create_external_link(StringRef link_path, StringRef ext_filename, StringRef ext_obj_path,
                                  const LinkCreateProps& lcpl) {
    if (!is_valid() || ext_filename.empty() || ext_obj_path.empty()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (m_state->sb.version <= 1u && m_state->fapl.libver_low == LibVer::Earliest) {
        // Symbol table v1 groups only encode Hard & Soft links; external links require Link messages (V18+)
        return Error{ErrorCode::NotSupported, 0};
    }

    const LinkAccessProps lapl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, link_path, lcpl, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    LinkInfo li(scratch.allocator());
    li.name = String::from(pl.second, scratch.allocator());
    li.type = LinkType::External;
    li.name_encoding = lcpl.char_encoding;
    li.ext_file = String::from(ext_filename, scratch.allocator());
    li.ext_object_path = String::from(ext_obj_path, scratch.allocator());
    return put_group_link(*m_state, pl.first, keel::move(li), false);
}

Error Group::move_link(StringRef src_path, const Group& dst_base, StringRef dst_path, const LinkCreateProps& lcpl,
                       const LinkAccessProps& lapl) {
    if (!is_valid() || !dst_base.is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (m_state.get() != dst_base.m_state.get()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const LinkCreateProps no_inter_lcpl{};
    KEEL_TRY_ASSIGN(const auto src_pl, resolve_parent_and_leaf(*m_state, m_addr, src_path, no_inter_lcpl, lapl));
    KEEL_TRY_ASSIGN(const auto dst_pl, resolve_parent_and_leaf(*m_state, dst_base.m_addr, dst_path, lcpl, lapl));
    if (src_pl.first == dst_pl.first && src_pl.second == dst_pl.second) return Error::ok();

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(const auto dst_ex, m_state->find_link_at(dst_pl.first, dst_pl.second, scratch.allocator()));
    if (dst_ex.has_value()) return Error{ErrorCode::AlreadyExists, 0};

    KEEL_TRY_ASSIGN(LinkInfo moved, remove_group_link(*m_state, src_pl.first, src_pl.second, scratch.allocator()));
    moved.name = String::from(dst_pl.second, scratch.allocator());
    moved.name_encoding = lcpl.char_encoding;
    return put_group_link(*m_state, dst_pl.first, keel::move(moved), false);
}

Error Group::delete_link(StringRef link_path, const LinkAccessProps& lapl) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    const LinkCreateProps no_inter_lcpl{};
    KEEL_TRY_ASSIGN(const auto pl, resolve_parent_and_leaf(*m_state, m_addr, link_path, no_inter_lcpl, lapl));
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(const LinkInfo removed, remove_group_link(*m_state, pl.first, pl.second, scratch.allocator()));
    if (removed.type == LinkType::Hard && removed.target_addr != kUndefAddr) {
        KEEL_TRY(adjust_object_refcount(*m_state, removed.target_addr, -1));
    }
    return Error::ok();
}

} // namespace keel::hdf5
