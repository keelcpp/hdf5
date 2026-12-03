#include "keel/hdf5/property.h"

#include "internal/binary_io.h"
#include "keel/hdf5/metadata.h"

namespace keel::hdf5 {

FilterSpec FilterSpec::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    FilterSpec out(a);
    out.id = id;
    out.flags = flags;
    out.name = name.clone(a);
    out.cd_values = cd_values.clone(a);
    return out;
}

FilterPipeline FilterPipeline::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    FilterPipeline out(a);
    out.filters.reserve(filters.size());
    for (usize i = 0u; i < filters.size(); ++i) {
        out.filters.push_back(filters[i].clone(a));
    }
    return out;
}

void FilterPipeline::add_deflate(u32 level) {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = FilterId::kDeflate;
    f.flags = FilterFlags::kOptional;
    f.name = String::from("deflate", a);
    f.cd_values.push_back((level > 9u) ? 9u : level);
    filters.push_back(keel::move(f));
}

void FilterPipeline::add_shuffle(u32 element_bytes) {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = FilterId::kShuffle;
    f.flags = FilterFlags::kOptional;
    f.name = String::from("shuffle", a);
    if (element_bytes > 0u) {
        f.cd_values.push_back(element_bytes);
    }
    filters.push_back(keel::move(f));
}

void FilterPipeline::add_fletcher32() {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = FilterId::kFletcher32;
    f.flags = FilterFlags::kMandatory;
    f.name = String::from("fletcher32", a);
    filters.push_back(keel::move(f));
}

void FilterPipeline::add_nbit() {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = FilterId::kNBit;
    f.flags = FilterFlags::kOptional;
    f.name = String::from("nbit", a);
    filters.push_back(keel::move(f));
}

void FilterPipeline::add_scaleoffset(ScaleOffsetType scale_type, i32 scale_factor) {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = FilterId::kScaleOffset;
    f.flags = FilterFlags::kOptional;
    f.name = String::from("scaleoffset", a);
    f.cd_values.push_back(to_underlying(scale_type));
    f.cd_values.push_back(bit_cast<u32>(scale_factor));
    filters.push_back(keel::move(f));
}

void FilterPipeline::add_lz4(u32 block_size) {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = FilterId::kLz4;
    f.flags = FilterFlags::kOptional;
    f.name = String::from("lz4", a);
    f.cd_values.push_back((block_size == 0u) ? (1u << 30u) : block_size);
    filters.push_back(keel::move(f));
}

void FilterPipeline::add_custom(u16 id, u16 flags, StringRef name, ArrayRef<u32> cd_values) {
    Allocator* a = filters.allocator();
    FilterSpec f(a);
    f.id = id;
    f.flags = flags;
    f.name = String::from(name, a);
    f.cd_values.reserve(cd_values.size());
    for (usize i = 0u; i < cd_values.size(); ++i) {
        f.cd_values.push_back(cd_values[i]);
    }
    filters.push_back(keel::move(f));
}

Error FilterRegistry::register_filter(u16 id, StringRef name, CustomFilterFn fn) {
    if (id < 256u || !fn) return Error{ErrorCode::InvalidArgument, 0};
    for (usize i = 0u; i < m_entries.size(); ++i) {
        if (m_entries[i].id == id) {
            m_entries[i].name = String::from(name, m_entries.allocator());
            m_entries[i].fn = keel::move(fn);
            return Error::ok();
        }
    }
    Entry e(m_entries.allocator());
    e.id = id;
    e.name = String::from(name, m_entries.allocator());
    e.fn = keel::move(fn);
    m_entries.push_back(keel::move(e));
    return Error::ok();
}

bool FilterRegistry::unregister_filter(u16 id) noexcept {
    for (usize i = 0u; i < m_entries.size(); ++i) {
        if (m_entries[i].id == id) {
            m_entries.remove_at(i);
            return true;
        }
    }
    return false;
}

bool FilterRegistry::is_available(u16 id) const noexcept {
    if (is_builtin_filter_available(id)) return true;
    for (usize i = 0u; i < m_entries.size(); ++i) {
        if (m_entries[i].id == id) return true;
    }
    return false;
}

LinkAccessProps LinkAccessProps::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    LinkAccessProps out(a);
    out.max_soft_link_traversals = max_soft_link_traversals;
    out.external_link_prefix = external_link_prefix.clone(a);
    return out;
}

VirtualMapping VirtualMapping::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    VirtualMapping out(a);
    out.vspace = vspace.clone(a);
    out.src_file_name = src_file_name.clone(a);
    out.src_dset_name = src_dset_name.clone(a);
    out.src_space = src_space.clone(a);
    return out;
}

ExternalSegment ExternalSegment::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    ExternalSegment out(a);
    out.file_name = file_name.clone(a);
    out.offset = offset;
    out.byte_size = byte_size;
    return out;
}

DatasetCreateProps DatasetCreateProps::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    DatasetCreateProps out(a);
    out.layout = layout;
    out.chunk_dims = chunk_dims.clone(a);
    out.filters = filters.clone(a);
    out.fill_value = fill_value.clone(a);
    out.string_fill_value = string_fill_value.clone(a);
    out.has_explicit_fill_value = has_explicit_fill_value;
    out.has_string_fill_value = has_string_fill_value;
    out.fill_time = fill_time;
    out.alloc_time = alloc_time;
    out.track_attr_creation_order = track_attr_creation_order;
    out.index_attr_creation_order = index_attr_creation_order;
    out.max_compact_attrs = max_compact_attrs;
    out.min_dense_attrs = min_dense_attrs;
    out.external_segments.reserve(external_segments.size());
    for (usize i = 0u; i < external_segments.size(); ++i) {
        out.external_segments.push_back(external_segments[i].clone(a));
    }
    out.virtual_mappings.reserve(virtual_mappings.size());
    for (usize i = 0u; i < virtual_mappings.size(); ++i) {
        out.virtual_mappings.push_back(virtual_mappings[i].clone(a));
    }
    return out;
}

void DatasetCreateProps::set_chunk(ArrayRef<u64> dims) {
    layout = LayoutClass::Chunked;
    chunk_dims.resize(dims.size());
    for (usize i = 0u; i < dims.size(); ++i) {
        chunk_dims[i] = dims[i];
    }
}

void DatasetCreateProps::set_fill_value_bytes(ByteRef raw_val) {
    has_explicit_fill_value = true;
    has_string_fill_value = false;
    fill_value.resize(raw_val.size());
    if (!raw_val.empty()) {
        mem_copy(fill_value.data(), raw_val.data(), raw_val.size());
    }
}

void DatasetCreateProps::set_fill_value_string(StringRef str_val) {
    has_explicit_fill_value = true;
    has_string_fill_value = true;
    string_fill_value = String::from(str_val, string_fill_value.allocator());
}

DatasetAccessProps DatasetAccessProps::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    DatasetAccessProps out(a);
    out.chunk_cache_slots = chunk_cache_slots;
    out.chunk_cache_bytes = chunk_cache_bytes;
    out.virtual_prefix = virtual_prefix.clone(a);
    out.external_prefix = external_prefix.clone(a);
    return out;
}

LinkInfo LinkInfo::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    LinkInfo out(a);
    out.name = name.clone(a);
    out.type = type;
    out.name_encoding = name_encoding;
    out.creation_order_valid = creation_order_valid;
    out.creation_order = creation_order;
    out.target_addr = target_addr;
    out.soft_target = soft_target.clone(a);
    out.ext_file = ext_file.clone(a);
    out.ext_object_path = ext_object_path.clone(a);
    return out;
}

StreamDatasetSpec StreamDatasetSpec::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    StreamDatasetSpec out(a);
    out.slice_dims = slice_dims.clone(a);
    out.chunk_dims = chunk_dims.clone(a);
    out.records_per_chunk = records_per_chunk;
    out.filters = filters.clone(a);
    out.fill_value = fill_value.clone(a);
    out.has_explicit_fill_value = has_explicit_fill_value;
    out.prealloc_window_bytes = prealloc_window_bytes;
    out.checkpoint_every_chunks = checkpoint_every_chunks;
    return out;
}

void StreamDatasetSpec::set_slice_dims(ArrayRef<u64> dims) {
    slice_dims.resize(dims.size());
    for (usize i = 0u; i < dims.size(); ++i) {
        slice_dims[i] = dims[i];
    }
}

void StreamDatasetSpec::set_chunk_dims(ArrayRef<u64> dims) {
    chunk_dims.resize(dims.size());
    for (usize i = 0u; i < dims.size(); ++i) {
        chunk_dims[i] = dims[i];
    }
    if (!dims.empty()) {
        records_per_chunk = dims[0];
    }
}

void StreamDatasetSpec::set_fill_value_bytes(ByteRef raw_val) {
    has_explicit_fill_value = true;
    fill_value.resize(raw_val.size());
    if (!raw_val.empty()) {
        mem_copy(fill_value.data(), raw_val.data(), raw_val.size());
    }
}

} // namespace keel::hdf5
