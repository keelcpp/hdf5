#include "keel/hdf5/file.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "internal/chunk_index.h"
#include "internal/ext_array_writer.h"
#include "internal/file_state.h"
#include "internal/filter_pipeline.h"
#include "internal/selection_iter.h"
#include "internal/type_codec.h"
#include "internal/writer_core.h"
#include "keel/arena.h"
#include "keel/fs.h"

namespace keel::hdf5 {

Result<Datatype> Dataset::datatype(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype) return Error{ErrorCode::InvalidData, 0};
    return oh.datatype.clone(a);
}

Result<Dataspace> Dataset::dataspace(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};
    return oh.dataspace.clone(a);
}

Result<DatasetInfo> Dataset::info(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_layout) return Error{ErrorCode::InvalidData, 0};

    DatasetInfo di(a);
    di.layout = oh.layout.layout_class;
    di.chunk_index_type = oh.layout.chunk_index_type;
    di.chunk_dims = oh.layout.chunk_dims.clone(a);
    di.data_addr = oh.layout.data_addr;
    di.allocated_bytes = (oh.layout.layout_class == LayoutClass::Compact)
                             ? as<u64>(oh.layout.compact_data.size())
                             : oh.layout.data_size;
    if (oh.layout.layout_class == LayoutClass::Chunked && oh.layout.chunk_index_addr != kUndefAddr &&
        oh.has_dataspace && oh.has_datatype) {
        const u32 disk_elem_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
        const SmallArray<u64, 4> empty_box;
        if (auto chunks_res = detail::query_chunk_index(m_state->reader(), m_state->sb, oh.layout, oh.dataspace.dims(),
                                                        disk_elem_sz, oh.has_filters && !oh.filters.empty(),
                                                        empty_box.as_ref(), empty_box.as_ref(), m_state->fapl,
                                                        scratch.allocator());
            chunks_res.is_ok()) {
            u64 sum_bytes = 0u;
            for (usize i = 0u; i < chunks_res->size(); ++i) sum_bytes += (*chunks_res)[i].nbytes;
            di.allocated_bytes = sum_bytes;
        }
    }
    di.filters = oh.filters.clone(a);
    di.fill_value = oh.fill_value.clone(a);
    di.has_fill_value = oh.has_fill_value && oh.fill_value_defined;
    if (di.has_fill_value && oh.has_datatype && oh.datatype.is_vlen_string()) {
        const u32 disk_elem_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
        if (oh.fill_value.size() == as<usize>(disk_elem_sz)) {
            if (auto fv_str = m_state->decode_vlen_strings(oh.fill_value.as_ref(), 1u, a);
                fv_str.is_ok() && !fv_str->empty()) {
                di.string_fill_value = keel::move((*fv_str)[0]);
                di.has_string_fill_value = true;
            }
        }
    }
    di.fill_time = oh.fill_time;
    di.alloc_time = oh.alloc_time;
    di.external_segments.reserve(oh.external_segments.size());
    for (usize i = 0u; i < oh.external_segments.size(); ++i) {
        di.external_segments.push_back(oh.external_segments[i].clone(a));
    }
    if (oh.layout.layout_class == LayoutClass::Virtual && oh.layout.vds_heap_addr != kUndefAddr &&
        oh.layout.vds_heap_index != 0u) {
        if (auto col_res = m_state->get_gcol(oh.layout.vds_heap_addr); col_res.is_ok()) {
            const auto vbytes = (*col_res)->find_object(as<u16>(oh.layout.vds_heap_index));
            if (vbytes.has_value() && vbytes->size() >= 5u + m_state->sb.sizeof_size) {
                const usize csum_off = vbytes->size() - 4u;
                detail::BinaryCursor vcur(ByteRef(vbytes->data(), csum_off));
                if (const auto vver = vcur.read_u8(); vver.is_ok() && *vver == 0u) {
                    if (const auto nentries = vcur.read_len(m_state->sb.sizeof_size); nentries.is_ok()) {
                        auto read_cstr = [&](StringRef& out_s) -> Error {
                            const ByteRef all = vcur.full_bytes();
                            const usize st_pos = vcur.pos();
                            usize end_pos = st_pos;
                            while (end_pos < all.size() && all[end_pos] != 0u) ++end_pos;
                            if (end_pos >= all.size()) return Error{ErrorCode::InvalidData, 0};
                            out_s = StringRef(reinterpret_cast<const char*>(all.data() + st_pos), end_pos - st_pos);
                            return vcur.skip(end_pos - st_pos + 1u);
                        };
                        for (u64 e = 0u; e < *nentries; ++e) {
                            StringRef src_fn{};
                            StringRef src_dset{};
                            if (read_cstr(src_fn).is_err() || read_cstr(src_dset).is_err()) break;
                            Dataspace src_sel(a);
                            if (detail::decode_serialized_selection(vcur, src_sel, a).is_err()) break;
                            Dataspace virt_sel = oh.dataspace.clone(a);
                            if (detail::decode_serialized_selection(vcur, virt_sel, a).is_err()) break;
                            VirtualMapping vm(a);
                            vm.vspace = keel::move(virt_sel);
                            vm.src_file_name = String::from(src_fn, a);
                            vm.src_dset_name = String::from(src_dset, a);
                            vm.src_space = keel::move(src_sel);
                            di.virtual_mappings.push_back(keel::move(vm));
                        }
                    }
                }
            }
        }
    }
    return di;
}

Result<ObjectInfo> Dataset::object_info() const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<detail::DecodedAttribute> attrs,
                    m_state->read_all_attributes(m_addr, IndexField::Name, IterOrder::Native, scratch.allocator()));
    ObjectInfo oi{};
    oi.addr = m_addr;
    oi.type = ObjectType::Dataset;
    oi.ref_count = oh.ref_count;
    oi.num_attrs = as<u64>(attrs.size());
    oi.ohdr_version = oh.version;
    oi.atime = oh.atime;
    oi.mtime = oh.mtime;
    oi.ctime = oh.ctime;
    oi.btime = oh.btime;
    return oi;
}

Error Dataset::read(const Datatype& mem_type, const Dataspace& mem_space, const Dataspace& file_space,
                    MutByteRef out_buf, const DatasetTransferProps& dxpl) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));

    // Virtual Dataset (`LayoutClass::Virtual`) handling: assemble full virtual buffer from mapped source datasets,
    // then scatter `file_space` -> `mem_space` through an in-memory contiguous view!
    if (oh.has_layout && oh.layout.layout_class == LayoutClass::Virtual) {
        const auto vtot = oh.dataspace.extent_numel();
        if (!vtot.has_value()) return Error{ErrorCode::Overflow, 0};
        const usize elem_sz = as<usize>(mem_type.byte_size);
        usize vbuf_bytes = 0u;
        if (!detail::mul_usize(as<usize>(*vtot), elem_sz, vbuf_bytes)) return Error{ErrorCode::Overflow, 0};

        // Initialize virtual buffer with converted FillValue
        Array<u8> vbuf(scratch.allocator());
        vbuf.resize(vbuf_bytes, 0u);
        if (oh.has_fill_value && !oh.fill_value.empty()) {
            Array<u8> conv_fill(scratch.allocator());
            conv_fill.resize(elem_sz, 0u);
            KEEL_TRY(convert_elements(oh.datatype, oh.fill_value.as_ref(), mem_type, conv_fill.as_mut_ref(), 1u));
            for (usize i = 0u; i < as<usize>(*vtot); ++i) {
                mem_copy(vbuf.data() + i * elem_sz, conv_fill.data(), elem_sz);
            }
        }

        if (oh.layout.vds_heap_addr != kUndefAddr && oh.layout.vds_heap_index != 0u) {
            KEEL_TRY_ASSIGN(const detail::GlobalHeapCollection* col, m_state->get_gcol(oh.layout.vds_heap_addr));
            const auto vbytes = col->find_object(as<u16>(oh.layout.vds_heap_index));
            if (!vbytes.has_value() || vbytes->size() < 5u + m_state->sb.sizeof_size) {
                return Error{ErrorCode::InvalidData, 0};
            }
            const usize csum_off = vbytes->size() - 4u;
            if (detail::lookup3_checksum(ByteRef(vbytes->data(), csum_off)) != read_le32(vbytes->data() + csum_off)) {
                return Error{ErrorCode::VerificationFailed, 0};
            }

            detail::BinaryCursor vcur(ByteRef(vbytes->data(), csum_off));
            KEEL_TRY_ASSIGN(const u8 vver, vcur.read_u8());
            if (vver != 0u) return Error{ErrorCode::NotSupported, 0};
            KEEL_TRY_ASSIGN(const u64 nentries, vcur.read_len(m_state->sb.sizeof_size));

            auto read_cstr = [&](StringRef& out_s) -> Error {
                const ByteRef all = vcur.full_bytes();
                const usize st_pos = vcur.pos();
                usize end_pos = st_pos;
                while (end_pos < all.size() && all[end_pos] != 0u) ++end_pos;
                if (end_pos >= all.size()) return Error{ErrorCode::InvalidData, 0};
                out_s = StringRef(reinterpret_cast<const char*>(all.data() + st_pos), end_pos - st_pos);
                return vcur.skip(end_pos - st_pos + 1u);
            };

            for (u64 e = 0u; e < nentries; ++e) {
                StringRef src_fn{};
                StringRef src_dset_path{};
                KEEL_TRY(read_cstr(src_fn));
                KEEL_TRY(read_cstr(src_dset_path));

                Dataspace src_sel(scratch.allocator());
                KEEL_TRY(detail::decode_serialized_selection(vcur, src_sel, scratch.allocator()));

                Dataspace virt_sel = oh.dataspace.clone(scratch.allocator());
                KEEL_TRY(detail::decode_serialized_selection(vcur, virt_sel, scratch.allocator()));

                // Open source dataset (in same file when `src_fn == "."`, otherwise external HDF5 file)
                Dataset src_ds;
                File ext_file;
                if (src_fn == ".") {
                    const LinkAccessProps default_lapl{};
                    auto addr_res =
                        m_state->resolve_object_addr(m_state->sb.root_group_ohdr_addr, src_dset_path, default_lapl);
                    if (!addr_res.is_ok()) continue;
                    src_ds = Dataset(m_state.clone(), *addr_res, DatasetAccessProps(scratch.allocator()));
                } else {
                    PathBuf fpath(scratch.allocator());
                    if (!m_dapl.virtual_prefix.empty()) {
                        path_join_into(m_dapl.virtual_prefix.as_ref(), src_fn, fpath);
                    } else {
                        fpath.assign(src_fn);
                    }
                    if (!fs_is_file(fpath.as_ref())) continue;
                    auto ef = File::open(fpath.as_ref(), OpenMode::ReadOnly, m_state->fapl, scratch.allocator());
                    if (!ef.is_ok()) continue;
                    ext_file = keel::move(ef.value());
                    auto sres = ext_file.open_dataset(src_dset_path);
                    if (!sres.is_ok()) continue;
                    src_ds = keel::move(sres.value());
                }

                // Reconcile `src_sel` actual dataset extent when `src_sel` decoded `H5S_SEL_ALL` on scalar/unknown rank
                KEEL_TRY_ASSIGN(Dataspace real_src_sp, src_ds.dataspace(scratch.allocator()));
                if (src_sel.selection().kind() == SelectionKind::All) {
                    src_sel = keel::move(real_src_sp);
                } else if (src_sel.space_class() == SpaceClass::Simple && real_src_sp.rank() == src_sel.rank()) {
                    Selection saved = src_sel.selection().clone(scratch.allocator());
                    src_sel = keel::move(real_src_sp);
                    src_sel.selection_mut() = keel::move(saved);
                }

                KEEL_TRY(src_ds.read(mem_type, virt_sel, src_sel, vbuf.as_mut_ref(), dxpl));
            }
        }

        // Now treat `vbuf` as a synthetic in-memory contiguous dataset for the requested `(file_space -> mem_space)`!
        detail::ParsedObjectHeader synth(scratch.allocator());
        synth.has_datatype = true;
        synth.datatype = mem_type.clone(scratch.allocator());
        synth.has_dataspace = true;
        synth.dataspace = oh.dataspace.clone(scratch.allocator());
        synth.has_layout = true;
        synth.layout.layout_class = LayoutClass::Contiguous;
        synth.layout.data_addr = 0u;
        synth.layout.data_size = as<u64>(vbuf.size());
        detail::Superblock synth_sb{};
        MemoryReader vreader(vbuf.as_ref());
        return detail::read_dataset_selection(vreader, synth_sb, synth, mem_type, mem_space, file_space, out_buf,
                                              m_state->fapl, m_dapl, m_state->alloc);
    }

    return detail::read_dataset_selection(m_state->reader(), m_state->sb, oh, mem_type, mem_space, file_space, out_buf,
                                          m_state->fapl, m_dapl, m_state->alloc);
}

Result<Array<u8>> Dataset::read_all_raw(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || !oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};
    return read_all(oh.datatype, a);
}

Result<Array<u8>> Dataset::read_all(const Datatype& mem_type, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || !oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};

    const auto numel = oh.dataspace.extent_numel();
    if (!numel.has_value()) return Error{ErrorCode::Overflow, 0};
    usize total_bytes = 0u;
    if (*numel > as<u64>(Limits<usize>::kMax) ||
        !detail::mul_usize(as<usize>(*numel), as<usize>(mem_type.byte_size), total_bytes)) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    Array<u8> out(a);
    out.resize(total_bytes);
    if (*numel == 0u) return out;

    KEEL_TRY(read(mem_type, oh.dataspace, oh.dataspace, out.as_mut_ref()));
    return out;
}

Result<Array<String>> Dataset::read_strings(const Dataspace& file_space, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || !oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};

    const auto sel_n = file_space.selected_numel();
    if (!sel_n.has_value()) return Error{ErrorCode::Overflow, 0};
    if (*sel_n == 0u) return Array<String>(a);

    const u64 cnt64 = *sel_n;
    KEEL_TRY_ASSIGN(Dataspace flat_mem, Dataspace::simple(ArrayRef<u64>(&cnt64, 1u), {}, scratch.allocator()));

    if (oh.datatype.is_fixed_string()) {
        Array<u8> raw(scratch.allocator());
        raw.resize(as<usize>(cnt64) * as<usize>(oh.datatype.byte_size));
        KEEL_TRY(detail::read_dataset_selection(m_state->reader(), m_state->sb, oh, oh.datatype, flat_mem, file_space,
                                                raw.as_mut_ref(), m_state->fapl, m_dapl, scratch.allocator()));
        return detail::decode_fixed_strings(raw.as_ref(), as<usize>(cnt64), oh.datatype, a);
    }

    if (oh.datatype.is_vlen_string()) {
        const u32 disk_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
        Datatype disk_proxy = Datatype::opaque(disk_sz, {}, scratch.allocator());
        oh.datatype = disk_proxy.clone(scratch.allocator());
        Array<u8> raw_vlen(scratch.allocator());
        raw_vlen.resize(as<usize>(cnt64) * as<usize>(disk_sz));
        KEEL_TRY(detail::read_dataset_selection(m_state->reader(), m_state->sb, oh, disk_proxy, flat_mem, file_space,
                                                raw_vlen.as_mut_ref(), m_state->fapl, m_dapl, scratch.allocator()));
        return m_state->decode_vlen_strings(raw_vlen.as_ref(), as<usize>(cnt64), a);
    }

    return Error{ErrorCode::InvalidData, 0};
}

Result<Array<String>> Dataset::read_all_strings(Allocator* alloc) const {
    KEEL_TRY_ASSIGN(Dataspace ds, dataspace(alloc));
    return read_strings(ds, alloc);
}

Result<Array<Array<u8>>> Dataset::read_vlen_sequences(const Dataspace& file_space, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || oh.datatype.kind != TypeClass::VarLen || !oh.datatype.base_type) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const auto sel_n = file_space.selected_numel();
    if (!sel_n.has_value()) return Error{ErrorCode::Overflow, 0};
    if (*sel_n == 0u) return Array<Array<u8>>(a);

    const u64 cnt64 = *sel_n;
    KEEL_TRY_ASSIGN(Dataspace flat_mem, Dataspace::simple(ArrayRef<u64>(&cnt64, 1u), {}, scratch.allocator()));
    const u32 disk_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
    const usize base_disk_sz = as<usize>(detail::on_disk_type_size(*oh.datatype.base_type, m_state->sb.sizeof_addr));

    Datatype disk_proxy = Datatype::opaque(disk_sz, {}, scratch.allocator());
    oh.datatype = disk_proxy.clone(scratch.allocator());

    Array<u8> raw_vlen(scratch.allocator());
    raw_vlen.resize(as<usize>(cnt64) * as<usize>(disk_sz));
    KEEL_TRY(detail::read_dataset_selection(m_state->reader(), m_state->sb, oh, disk_proxy, flat_mem, file_space,
                                            raw_vlen.as_mut_ref(), m_state->fapl, m_dapl, scratch.allocator()));
    return m_state->decode_vlen_sequences(raw_vlen.as_ref(), as<usize>(cnt64), base_disk_sz, a);
}

Result<Array<String>> Dataset::list_attributes(IndexField idx_field, IterOrder order, Allocator* alloc) const {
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

bool Dataset::has_attribute(StringRef attr_name) const noexcept {
    if (!is_valid()) return false;
    ArenaTemp scratch = get_scratch(m_state->alloc);
    const auto res = m_state->find_attribute(m_addr, attr_name, scratch.allocator());
    return res.is_ok() && res.value().has_value();
}

Result<Attribute> Dataset::open_attribute(StringRef attr_name, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_addr, attr_name, a));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};
    return Attribute(m_state.clone(), m_addr, keel::move(found->name), keel::move(found->datatype),
                     keel::move(found->dataspace));
}

Result<Attribute> Dataset::create_attribute(StringRef attr_name, const Datatype& type, const Dataspace& space,
                                            const AttributeCreateProps& acpl, Allocator* alloc) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto meta, detail::create_object_attribute(*m_state, m_addr, attr_name, type, space, acpl, a));
    return Attribute(m_state.clone(), m_addr, String::from(attr_name, a), keel::move(meta.first),
                     keel::move(meta.second));
}

Error Dataset::delete_attribute(StringRef attr_name) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    return detail::delete_object_attribute(*m_state, m_addr, attr_name);
}

Error Dataset::write(const Datatype& mem_type, const Dataspace& mem_space, const Dataspace& file_space, ByteRef in_buf,
                     const DatasetTransferProps& dxpl) {
    (void)dxpl;
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    return detail::write_dataset_selection(*m_state, m_addr, mem_type, mem_space, file_space, in_buf);
}

Error Dataset::write_all(const Datatype& mem_type, ByteRef mem_bytes) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};
    return write(mem_type, oh.dataspace, oh.dataspace, mem_bytes);
}

Error Dataset::write_all_raw(ByteRef raw_bytes) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || !oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};
    return write(oh.datatype, oh.dataspace, oh.dataspace, raw_bytes);
}

Error Dataset::write_strings(const Dataspace& file_space, ArrayRef<StringRef> strings) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || !oh.has_dataspace) return Error{ErrorCode::InvalidData, 0};

    const auto sel_n = file_space.selected_numel();
    if (!sel_n.has_value()) return Error{ErrorCode::Overflow, 0};
    if (strings.size() != as<usize>(*sel_n)) return Error{ErrorCode::InvalidArgument, 0};
    if (strings.empty()) return Error::ok();

    const u64 cnt64 = *sel_n;
    KEEL_TRY_ASSIGN(Dataspace flat_mem, Dataspace::simple(ArrayRef<u64>(&cnt64, 1u), {}, scratch.allocator()));

    if (oh.datatype.is_vlen_string()) {
        KEEL_TRY_ASSIGN(Array<u8> raw_gcol,
                        detail::encode_vlen_strings_to_gcol(*m_state, strings, oh.datatype, scratch.allocator()));
        const u32 disk_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
        Datatype disk_proxy = Datatype::opaque(disk_sz, {}, scratch.allocator());
        return detail::write_dataset_selection(*m_state, m_addr, disk_proxy, flat_mem, file_space, raw_gcol.as_ref());
    }

    if (oh.datatype.is_fixed_string()) {
        const usize stride = as<usize>(oh.datatype.byte_size);
        const u8 pad_b = (oh.datatype.str.pad == StringPad::SpacePad) ? as<u8>(' ') : 0u;
        Array<u8> raw(scratch.allocator());
        raw.resize(strings.size() * stride, pad_b);
        for (usize i = 0u; i < strings.size(); ++i) {
            const StringRef s = strings[i];
            const usize copy_n = min(s.size(), stride);
            if (copy_n > 0u) mem_copy(raw.data() + i * stride, s.data(), copy_n);
            if (oh.datatype.str.pad == StringPad::NullTerm && stride > 0u && s.size() >= stride) {
                raw[i * stride + stride - 1u] = 0u;
            }
        }
        return detail::write_dataset_selection(*m_state, m_addr, oh.datatype, flat_mem, file_space, raw.as_ref());
    }

    return Error{ErrorCode::InvalidData, 0};
}

Error Dataset::write_vlen_sequences(const Dataspace& file_space, ArrayRef<ByteRef> sequences) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype || oh.datatype.kind != TypeClass::VarLen || !oh.datatype.base_type) {
        return Error{ErrorCode::InvalidData, 0};
    }

    const auto sel_n = file_space.selected_numel();
    if (!sel_n.has_value()) return Error{ErrorCode::Overflow, 0};
    if (sequences.size() != as<usize>(*sel_n)) return Error{ErrorCode::InvalidArgument, 0};
    if (sequences.empty()) return Error::ok();

    const u64 cnt64 = *sel_n;
    KEEL_TRY_ASSIGN(Dataspace flat_mem, Dataspace::simple(ArrayRef<u64>(&cnt64, 1u), {}, scratch.allocator()));

    const usize base_disk_sz = as<usize>(detail::on_disk_type_size(*oh.datatype.base_type, m_state->sb.sizeof_addr));
    KEEL_TRY_ASSIGN(Array<u8> raw_gcol,
                    detail::encode_vlen_sequences_to_gcol(*m_state, sequences, base_disk_sz, scratch.allocator()));
    const u32 disk_sz = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
    Datatype disk_proxy = Datatype::opaque(disk_sz, {}, scratch.allocator());
    return detail::write_dataset_selection(*m_state, m_addr, disk_proxy, flat_mem, file_space, raw_gcol.as_ref());
}

Error Dataset::set_extent(ArrayRef<u64> new_dims) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (m_state->has_active_stream(m_addr)) return Error{ErrorCode::InvalidArgument, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_dataspace || !oh.has_datatype || !oh.has_layout) return Error{ErrorCode::InvalidData, 0};
    if (oh.dataspace.space_class() != SpaceClass::Simple || new_dims.size() != oh.dataspace.rank()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const auto old_dims = oh.dataspace.dims();
    const auto max_dims = oh.dataspace.max_dims();
    bool changed = false;
    bool shrank = false;
    for (usize d = 0u; d < new_dims.size(); ++d) {
        if (max_dims[d] != kUnlimitedDim && new_dims[d] > max_dims[d]) {
            return Error{ErrorCode::OutOfRange, 0};
        }
        if (new_dims[d] != old_dims[d]) changed = true;
        if (new_dims[d] < old_dims[d]) shrank = true;
    }
    if (!changed) return Error::ok();
    if (oh.layout.layout_class != LayoutClass::Chunked) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    KEEL_TRY_ASSIGN(Dataspace new_ds, Dataspace::simple(new_dims, max_dims, scratch.allocator()));
    const bool use_v2 = (oh.version >= 2u);
    KEEL_TRY_ASSIGN(Array<u8> ds_bytes,
                    detail::encode_dataspace_message(new_ds, m_state->sb, use_v2, scratch.allocator()));

    const bool need_reindex =
        shrank || (oh.layout.chunk_index_addr != kUndefAddr && oh.layout.chunk_index_type == ChunkIndexType::FixedArray);

    if (!need_reindex || oh.layout.chunk_index_addr == kUndefAddr) {
        const detail::RawOhMessage msg(detail::MsgType::kDataspace, 0u, keel::move(ds_bytes));
        return detail::modify_object_header(
            *m_state, m_addr, [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kDataspace; },
            ArrayRef<detail::RawOhMessage>(&msg, 1u));
    }

    // Prune out-of-range chunks (and clear out-of-bounds tail elements inside boundary chunks to fill_value!)
    const usize rank = new_dims.size();
    const auto cdims = oh.layout.chunk_dims.as_ref();
    const u32 disk_elem_sz32 = detail::on_disk_type_size(oh.datatype, m_state->sb.sizeof_addr);
    const usize disk_elem_sz = as<usize>(disk_elem_sz32);

    u64 chunk_numel = 1u;
    for (usize d = 0u; d < rank; ++d) {
        if (!detail::mul_u64(chunk_numel, cdims[d], chunk_numel)) return Error{ErrorCode::Overflow, 0};
    }
    const usize uncomp_chunk_bytes = as<usize>(chunk_numel) * disk_elem_sz;

    Array<u8> disk_fill(scratch.allocator());
    disk_fill.resize(disk_elem_sz, 0u);
    if (oh.has_fill_value && oh.fill_value.size() == disk_elem_sz) {
        mem_copy(disk_fill.data(), oh.fill_value.data(), disk_elem_sz);
    }

    const SmallArray<u64, 4> empty_box;
    KEEL_TRY_ASSIGN(Array<detail::ChunkRecord> old_chunks,
                    detail::query_chunk_index(m_state->reader(), m_state->sb, oh.layout, old_dims, disk_elem_sz32,
                                              oh.has_filters, empty_box.as_ref(), empty_box.as_ref(), m_state->fapl,
                                              scratch.allocator()));

    Array<detail::ChunkRecord> kept_chunks(scratch.allocator());
    for (usize ci = 0u; ci < old_chunks.size(); ++ci) {
        detail::ChunkRecord& cr = old_chunks[ci];
        bool outside = false;
        bool straddles_shrunk_edge = false;
        for (usize d = 0u; d < rank; ++d) {
            if (cr.elem_offset[d] >= new_dims[d]) {
                outside = true;
                break;
            }
            if (new_dims[d] < old_dims[d] && cr.elem_offset[d] + cdims[d] > new_dims[d]) {
                straddles_shrunk_edge = true;
            }
        }
        if (outside) continue;

        if (straddles_shrunk_edge) {
            KEEL_TRY_ASSIGN(const u64 old_foff, m_state->sb.to_file_offset(cr.chunk_addr));
            Array<u8> raw_c(scratch.allocator());
            raw_c.resize(as<usize>(cr.nbytes));
            KEEL_TRY(m_state->reader().read_exact(old_foff, raw_c.as_mut_ref()));
            KEEL_TRY_ASSIGN(Array<u8> uncomp_c,
                            detail::apply_filters_decode(oh.filters, cr.filter_mask, raw_c.as_ref(),
                                                         uncomp_chunk_bytes, m_state->fapl, scratch.allocator()));
            for (u64 e = 0u; e < chunk_numel; ++e) {
                u64 rem = e;
                bool elem_oob = false;
                for (usize rev = rank; rev > 0u; --rev) {
                    const usize d = rev - 1u;
                    const u64 in_c = rem % cdims[d];
                    rem /= cdims[d];
                    if (cr.elem_offset[d] + in_c >= new_dims[d]) elem_oob = true;
                }
                if (elem_oob) {
                    mem_copy(uncomp_c.data() + as<usize>(e) * disk_elem_sz, disk_fill.data(), disk_elem_sz);
                }
            }
            u32 fmask = 0u;
            Array<u8> reenc(scratch.allocator());
            if (oh.has_filters && !oh.filters.empty()) {
                KEEL_TRY_ASSIGN(reenc,
                                detail::apply_filters_encode(oh.filters, uncomp_c.as_ref(), fmask, m_state->fapl,
                                                             scratch.allocator()));
            } else {
                reenc = keel::move(uncomp_c);
            }
            if (as<u64>(reenc.size()) <= cr.nbytes) {
                KEEL_TRY(m_state->store->write_at(old_foff, reenc.as_ref()));
            } else {
                KEEL_TRY_ASSIGN(cr.chunk_addr, m_state->alloc_space(as<u64>(reenc.size())));
                KEEL_TRY_ASSIGN(const u64 nfoff, m_state->sb.to_file_offset(cr.chunk_addr));
                KEEL_TRY(m_state->store->write_at(nfoff, reenc.as_ref()));
            }
            cr.nbytes = as<u64>(reenc.size());
            cr.filter_mask = fmask;
        }

        kept_chunks.push_back(keel::move(cr));
    }

    const bool is_filt = oh.has_filters && !oh.filters.empty();
    if (oh.layout.version == 4u) {
        if (oh.layout.chunk_index_type == ChunkIndexType::ExtensibleArray) {
            KEEL_TRY_ASSIGN(oh.layout.chunk_index_addr,
                            detail::write_extensible_array_chunk_index(*m_state, max_dims, cdims,
                                                                       as<u64>(uncomp_chunk_bytes), is_filt,
                                                                       kept_chunks.as_ref()));
        } else {
            oh.layout.chunk_index_type = ChunkIndexType::BTreeV2;
            oh.layout.bt2_node_size = 2048u;
            oh.layout.bt2_split_percent = 100u;
            oh.layout.bt2_merge_percent = 40u;
            KEEL_TRY_ASSIGN(oh.layout.chunk_index_addr,
                            detail::write_btree_v2_chunk_index(*m_state, cdims, as<u64>(uncomp_chunk_bytes), is_filt,
                                                               kept_chunks.as_ref()));
        }
    } else {
        oh.layout.version = 3u;
        oh.layout.chunk_index_type = ChunkIndexType::BTreeV1;
        KEEL_TRY_ASSIGN(oh.layout.chunk_index_addr,
                        detail::write_btree_v1_chunk_index(*m_state, rank, disk_elem_sz32, cdims,
                                                           kept_chunks.as_ref()));
    }

    KEEL_TRY_ASSIGN(Array<u8> lm_bytes,
                    detail::encode_layout_message(oh.layout, m_state->sb, disk_elem_sz32, scratch.allocator()));

    Array<detail::RawOhMessage> updates(scratch.allocator());
    updates.push_back(detail::RawOhMessage(detail::MsgType::kDataspace, 0u, keel::move(ds_bytes)));
    updates.push_back(detail::RawOhMessage(detail::MsgType::kDataLayout, 0u, keel::move(lm_bytes)));
    return detail::modify_object_header(
        *m_state, m_addr,
        [](u16 mt, ByteRef) noexcept { return mt == detail::MsgType::kDataspace || mt == detail::MsgType::kDataLayout; },
        updates.as_ref());
}

Error Dataset::append_raw(ByteRef frames_bytes, u64 frame_count) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    KEEL_TRY_ASSIGN(Datatype dt, datatype(m_state->alloc));
    return append(dt, frames_bytes, frame_count);
}

Error Dataset::append(const Datatype& mem_type, ByteRef frames_bytes, u64 frame_count) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_state->can_write()) return Error{ErrorCode::PermissionDenied, 0};
    if (m_state->has_active_stream(m_addr)) return Error{ErrorCode::InvalidArgument, 0};
    if (frame_count == 0u) return frames_bytes.empty() ? Error::ok() : Error{ErrorCode::InvalidArgument, 0};

    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(Dataspace old_sp, dataspace(scratch.allocator()));
    if (old_sp.space_class() != SpaceClass::Simple || old_sp.rank() == 0u) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const usize rank = old_sp.rank();
    const auto old_dims = old_sp.dims();
    SmallArray<u64, 4> new_dims(scratch.allocator());
    SmallArray<u64, 4> start(scratch.allocator());
    SmallArray<u64, 4> count(scratch.allocator());
    new_dims.resize(rank);
    start.resize(rank, 0u);
    count.resize(rank);

    if (!detail::add_u64(old_dims[0], frame_count, new_dims[0])) {
        return Error{ErrorCode::Overflow, 0};
    }
    start[0] = old_dims[0];
    count[0] = frame_count;
    for (usize d = 1u; d < rank; ++d) {
        if (old_dims[d] == 0u) return Error{ErrorCode::InvalidArgument, 0};
        new_dims[d] = old_dims[d];
        count[d] = old_dims[d];
    }

    KEEL_TRY(set_extent(new_dims.as_ref()));
    KEEL_TRY_ASSIGN(Dataspace file_sp, dataspace(scratch.allocator()));
    KEEL_TRY(file_sp.select_hyperslab(SelectOp::Set, start.as_ref(), {}, count.as_ref(), {}));
    KEEL_TRY_ASSIGN(Dataspace mem_sp, Dataspace::simple(count.as_ref(), {}, scratch.allocator()));
    return write(mem_type, mem_sp, file_sp, frames_bytes);
}

// ============================================================================
// CommittedDatatype Read Methods
// ============================================================================

Result<Datatype> CommittedDatatype::datatype(Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    ArenaTemp scratch = get_scratch(a);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    if (!oh.has_datatype) return Error{ErrorCode::InvalidData, 0};
    return oh.datatype.clone(a);
}

Result<ObjectInfo> CommittedDatatype::object_info() const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    ArenaTemp scratch = get_scratch(m_state->alloc);
    KEEL_TRY_ASSIGN(detail::ParsedObjectHeader oh,
                    detail::read_object_header(m_state->reader(), m_state->sb, m_addr,
                                               m_state->fapl.max_nesting_depth, scratch.allocator()));
    KEEL_TRY_ASSIGN(Array<detail::DecodedAttribute> attrs,
                    m_state->read_all_attributes(m_addr, IndexField::Name, IterOrder::Native, scratch.allocator()));
    ObjectInfo oi{};
    oi.addr = m_addr;
    oi.type = ObjectType::CommittedDatatype;
    oi.ref_count = oh.ref_count;
    oi.num_attrs = as<u64>(attrs.size());
    oi.ohdr_version = oh.version;
    oi.atime = oh.atime;
    oi.mtime = oh.mtime;
    oi.ctime = oh.ctime;
    oi.btime = oh.btime;
    return oi;
}

Result<Array<String>> CommittedDatatype::list_attributes(IndexField idx_field, IterOrder order,
                                                         Allocator* alloc) const {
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

bool CommittedDatatype::has_attribute(StringRef attr_name) const noexcept {
    if (!is_valid()) return false;
    ArenaTemp scratch = get_scratch(m_state->alloc);
    const auto res = m_state->find_attribute(m_addr, attr_name, scratch.allocator());
    return res.is_ok() && res.value().has_value();
}

Result<Attribute> CommittedDatatype::open_attribute(StringRef attr_name, Allocator* alloc) const {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto found, m_state->find_attribute(m_addr, attr_name, a));
    if (!found.has_value()) return Error{ErrorCode::NotFound, 0};
    return Attribute(m_state.clone(), m_addr, keel::move(found->name), keel::move(found->datatype),
                     keel::move(found->dataspace));
}

Result<Attribute> CommittedDatatype::create_attribute(StringRef attr_name, const Datatype& type, const Dataspace& space,
                                                      const AttributeCreateProps& acpl, Allocator* alloc) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_state->alloc);
    KEEL_TRY_ASSIGN(auto meta, detail::create_object_attribute(*m_state, m_addr, attr_name, type, space, acpl, a));
    return Attribute(m_state.clone(), m_addr, String::from(attr_name, a), keel::move(meta.first),
                     keel::move(meta.second));
}

Error CommittedDatatype::delete_attribute(StringRef attr_name) {
    if (!is_valid()) return Error{ErrorCode::InvalidArgument, 0};
    return detail::delete_object_attribute(*m_state, m_addr, attr_name);
}

} // namespace keel::hdf5
