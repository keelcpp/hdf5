#include "keel/hdf5/file.h"

#include "internal/binary_io.h"
#include "internal/file_state.h"
#include "internal/selection_iter.h"
#include "internal/writer_core.h"
#include "keel/arena.h"

namespace keel::hdf5 {

Result<ObjectRef> File::create_object_ref(StringRef path, const LinkAccessProps& lapl) const {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY_ASSIGN(const Addr addr, m_state->resolve_object_addr(m_state->sb.root_group_ohdr_addr, path, lapl));
    return ObjectRef{addr};
}

Result<RegionRef> File::create_region_ref(StringRef dataset_path, const Dataspace& selection_space,
                                          const LinkAccessProps& lapl) {
    if (!m_state) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (!selection_space.selection_valid()) return Error{ErrorCode::OutOfRange, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(const Addr dset_addr,
                    m_state->resolve_object_addr(m_state->sb.root_group_ohdr_addr, dataset_path, lapl));
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, dset_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (oh.classify() != ObjectType::Dataset) return Error{ErrorCode::InvalidData, 0};

    KEEL_TRY_ASSIGN(Array<u8> sel_bytes,
                    detail::encode_serialized_selection(selection_space, true, scratch.allocator()));
    detail::BinaryBuilder bb(scratch.allocator());
    bb.reserve(as<usize>(m_state->sb.sizeof_addr) + sel_bytes.size());
    bb.write_addr(dset_addr, m_state->sb.sizeof_addr);
    bb.write_bytes(sel_bytes.as_ref());

    KEEL_TRY_ASSIGN(const auto gobj, m_state->alloc_gcol_object(bb.bytes()));
    return RegionRef{gobj.first, as<u32>(gobj.second)};
}

Result<ObjectInfo> File::deref_info(ObjectRef ref) const {
    if (!m_state || ref.is_null()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, ref.obj_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<detail::DecodedAttribute> attrs,
                    m_state->read_all_attributes(ref.obj_addr, IndexField::Name, IterOrder::Native,
                                                 scratch.allocator()));
    ObjectInfo oi{};
    oi.addr = ref.obj_addr;
    oi.type = (ref.obj_addr == m_state->sb.root_group_ohdr_addr) ? ObjectType::Group : oh.classify();
    oi.ref_count = oh.ref_count;
    oi.num_attrs = as<u64>(attrs.size());
    oi.ohdr_version = oh.version;
    oi.atime = oh.atime;
    oi.mtime = oh.mtime;
    oi.ctime = oh.ctime;
    oi.btime = oh.btime;
    return oi;
}

Result<Group> File::deref_group(ObjectRef ref) const {
    if (!m_state || ref.is_null()) return Error{ErrorCode::InvalidArgument, 0};
    if (ref.obj_addr != m_state->sb.root_group_ohdr_addr) {
        ArenaTemp scratch = get_scratch(m_state->alloc);
        KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                        detail::read_object_header(m_state->reader(), m_state->sb, ref.obj_addr,
                                                   m_state->fapl.max_nesting_depth, scratch.allocator()));
        if (oh.classify() != ObjectType::Group) return Error{ErrorCode::InvalidData, 0};
    }
    return Group(m_state.clone(), ref.obj_addr);
}

Result<Dataset> File::deref_dataset(ObjectRef ref, const DatasetAccessProps& dapl) const {
    if (!m_state || ref.is_null()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, ref.obj_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (oh.classify() != ObjectType::Dataset) return Error{ErrorCode::InvalidData, 0};
    return Dataset(m_state.clone(), ref.obj_addr, dapl.clone(m_state->alloc));
}

Result<CommittedDatatype> File::deref_datatype(ObjectRef ref) const {
    if (!m_state || ref.is_null()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, ref.obj_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (oh.classify() != ObjectType::CommittedDatatype) return Error{ErrorCode::InvalidData, 0};
    return CommittedDatatype(m_state.clone(), ref.obj_addr);
}

Result<ResolvedRegionRef> File::deref_region(RegionRef ref, Allocator* alloc) const {
    if (!m_state || ref.is_null()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);

    KEEL_TRY_ASSIGN(const detail::GlobalHeapCollection* col, m_state->get_gcol(ref.heap_addr));
    const auto obj_bytes = col->find_object(as<u16>(ref.heap_index));
    if (!obj_bytes.has_value() || obj_bytes->size() < as<usize>(m_state->sb.sizeof_addr) + 12u) {
        return Error{ErrorCode::InvalidData, 0};
    }

    detail::BinaryCursor cur(*obj_bytes);
    KEEL_TRY_ASSIGN(const Addr dset_addr, cur.read_addr(m_state->sb.sizeof_addr));
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, dset_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};

    ResolvedRegionRef out(a);
    out.dataset_addr = dset_addr;
    out.space = oh.dataspace.clone(a);

    KEEL_TRY(detail::decode_serialized_selection(cur, out.space, scratch.allocator()));
    return out;
}

namespace {

bool find_addr_path_dfs(const detail::FileState& st, Addr cur_group, Addr target_addr, usize depth,
                        SmallArray<Addr, 32>& visited, String& out_path) {
    if (cur_group == target_addr) {
        if (out_path.empty()) out_path.push_back('/');
        return true;
    }
    if (depth > st.fapl.max_nesting_depth) return false;
    for (usize i = 0u; i < visited.size(); ++i) {
        if (visited[i] == cur_group) return false;
    }
    visited.push_back(cur_group);

    ArenaTemp scratch = get_scratch(st.alloc);
    auto links_res = st.list_links_at(cur_group, IndexField::Name, IterOrder::Increasing, scratch.allocator());
    if (!links_res.is_ok()) {
        visited.pop_back();
        return false;
    }
    const auto& links = links_res.value();
    for (usize i = 0u; i < links.size(); ++i) {
        if (links[i].type != LinkType::Hard || links[i].target_addr == kUndefAddr) continue;
        const usize saved_len = out_path.size();
        out_path.push_back('/');
        out_path.append(links[i].name.as_ref());
        if (links[i].target_addr == target_addr) {
            visited.pop_back();
            return true;
        }
        auto oh_res = detail::read_object_header(st.reader(), st.sb, links[i].target_addr, st.fapl.max_nesting_depth,
                                                 scratch.allocator());
        if (oh_res.is_ok() && oh_res.value().classify() == ObjectType::Group) {
            if (find_addr_path_dfs(st, links[i].target_addr, target_addr, depth + 1u, visited, out_path)) {
                visited.pop_back();
                return true;
            }
        }
        out_path.resize(saved_len);
    }
    visited.pop_back();
    return false;
}

} // namespace

Result<String> File::get_object_name(Addr obj_addr, Allocator* alloc) const {
    if (!m_state || obj_addr == kUndefAddr) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    String path(a);
    ArenaTemp scratch = get_scratch(a);
    SmallArray<Addr, 32> visited(scratch.allocator());
    if (!find_addr_path_dfs(*m_state, m_state->sb.root_group_ohdr_addr, obj_addr, 0u, visited, path)) {
        return Error{ErrorCode::NotFound, 0};
    }
    return path;
}

} // namespace keel::hdf5
