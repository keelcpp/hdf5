#include "keel/format.h"
#include "keel/fs.h"
#include "keel/hdf5.h"
#include "keel/math.h"

namespace {

keel::i32 g_failures = 0;

void check_impl(bool cond, const char* expr, keel::i32 line) {
    if (!cond) {
        keel::println("FAIL [test_hdf5_write.cpp:{}]: {}", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

keel::String make_indexed_name(keel::StringRef prefix, keel::u32 idx) {
    keel::String s = keel::String::from(prefix);
    s.push_back(keel::as<char>(48u + ((idx / 10u) % 10u)));
    s.push_back(keel::as<char>(48u + (idx % 10u)));
    return s;
}

void test_in_memory_roundtrip_and_continuation_spill() {
    using namespace keel::hdf5;

    auto ms = keel::make_unique<MemoryStore>();
    MemoryStore* raw_ms = ms.get();

    FileCreateProps fcpl{};
    FileAccessProps fapl{};
    fapl.libver_low = LibVer::V18;
    fapl.libver_high = LibVer::Latest;

    auto fc = File::create_in_store(keel::move(ms), fcpl, fapl);
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());

    GroupCreateProps gcpl{};
    gcpl.track_link_creation_order = true;
    gcpl.index_link_creation_order = true;
    auto grp_res = f.create_group("/spilled_group", {}, gcpl);
    CHECK(grp_res.is_ok());
    Group grp = keel::move(grp_res.value());

    // Add 20 attributes to force `OCHK` continuation block creation and repacking
    for (keel::u32 i = 0u; i < 20u; ++i) {
        keel::String aname = make_indexed_name("attribute_with_long_name_", i);
        auto attr_res = grp.create_attribute(aname.as_ref(), Datatype::int32(), Dataspace::scalar());
        CHECK(attr_res.is_ok());
        const keel::i32 val = keel::as<keel::i32>(i * 10u + 3u);
        CHECK(attr_res->write_from(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(&val), 4u))
                  .is_ok());
    }

    // Overwrite attribute 7 and delete attribute 3
    {
        auto a7 = grp.open_attribute("attribute_with_long_name_07");
        CHECK(a7.is_ok());
        const keel::i32 v7 = 7777;
        CHECK(a7->write_from(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(&v7), 4u)).is_ok());
        CHECK(grp.delete_attribute("attribute_with_long_name_03").is_ok());
    }

    // Add 18 child scalar datasets to test creation-order tracking + OCHK spill on links
    for (keel::u32 i = 0u; i < 18u; ++i) {
        keel::String dname = make_indexed_name("child_dataset_", i);
        DatasetCreateProps dcpl{};
        dcpl.layout = LayoutClass::Compact;
        auto ds_res = grp.create_dataset(dname.as_ref(), Datatype::float64(), Dataspace::scalar(), {}, dcpl);
        CHECK(ds_res.is_ok());
        const keel::f64 dv = keel::as<keel::f64>(i) * 1.5;
        CHECK(ds_res->write_all(Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8*>(&dv), 8u)).is_ok());
    }

    CHECK(f.flush().is_ok());
    const keel::ByteRef mem_bytes = raw_ms->bytes();
    CHECK(File::is_hdf5(mem_bytes));

    // Re-open from raw memory bytes and verify every attribute & link creation order!
    auto ro_res = File::open_bytes(mem_bytes);
    CHECK(ro_res.is_ok());
    File ro = keel::move(ro_res.value());
    auto rgrp = ro.open_group("/spilled_group");
    CHECK(rgrp.is_ok());

    auto anames = rgrp->list_attributes();
    CHECK(anames.is_ok() && anames->size() == 19u);
    CHECK(!rgrp->has_attribute("attribute_with_long_name_03"));
    auto ra7 = rgrp->open_attribute("attribute_with_long_name_07");
    CHECK(ra7.is_ok());
    keel::i32 got7 = 0;
    CHECK(ra7->read_into(Datatype::int32(), keel::MutByteRef(reinterpret_cast<keel::u8*>(&got7), 4u)).is_ok());
    CHECK(got7 == 7777);

    auto links_dec = rgrp->list_links(IndexField::CreationOrder, IterOrder::Decreasing);
    CHECK(links_dec.is_ok() && links_dec->size() == 18u);
    if (links_dec.is_ok() && links_dec->size() == 18u) {
        CHECK((*links_dec)[0].name.as_ref() == "child_dataset_17");
        CHECK((*links_dec)[17].name.as_ref() == "child_dataset_00");
    }
}

void test_earliest_v0_and_userblock(keel::StringRef out_dir) {
    using namespace keel::hdf5;

    const keel::PathBuf path = keel::path_join_buf(out_dir, "keel_earliest_ub.h5");
    FileCreateProps fcpl{};
    fcpl.userblock_size = 512u;
    FileAccessProps fapl{};
    fapl.libver_low = LibVer::Earliest;
    fapl.libver_high = LibVer::V18;

    auto fc = File::create(path.as_ref(), CreateMode::Truncate, fcpl, fapl);
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());
    CHECK(f.info().superblock_version == 0u);
    CHECK(f.info().userblock_size == 512u);

    const keel::StringRef hdr = "MATLAB 7.3 MAT-file, Platform: GLNXA64, Created by keel::hdf5";
    CHECK(f.write_userblock(keel::ByteRef(reinterpret_cast<const keel::u8*>(hdr.data()), hdr.size())).is_ok());

    // Intermediate groups + multi-SNOD symbol table (>12 entries)
    LinkCreateProps lcpl{};
    lcpl.create_intermediate_groups = true;
    auto sub = f.create_group("/grp/nested/many", lcpl);
    CHECK(sub.is_ok());
    for (keel::u32 i = 0u; i < 20u; ++i) {
        keel::String nm = make_indexed_name("sym_", i);
        auto d = sub->create_dataset(nm.as_ref(), Datatype::int32(), Dataspace::scalar());
        CHECK(d.is_ok());
        const keel::i32 v = keel::as<keel::i32>(100u + i);
        CHECK(d->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(&v), 4u)).is_ok());
    }

    // 2D Contiguous dataset `/grp/mat` (3x4 f64 = 1..12)
    const keel::u64 dims2[2] = {3u, 4u};
    auto sp2 = Dataspace::simple(keel::ArrayRef<const keel::u64>(dims2, 2u));
    CHECK(sp2.is_ok());
    auto dmat = f.create_dataset("/grp/mat", Datatype::float64(), *sp2, lcpl);
    CHECK(dmat.is_ok());
    keel::f64 mat_vals[12];
    for (keel::usize i = 0u; i < 12u; ++i) mat_vals[i] = keel::as<keel::f64>(i + 1u) * 0.5;
    CHECK(dmat->write_all(Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8*>(mat_vals), sizeof(mat_vals)))
              .is_ok());

    // String attribute on `/grp/mat` (`MATLAB_class = "double"`)
    auto cls_attr = dmat->create_attribute("MATLAB_class", Datatype::fixed_string(6u, CharEncoding::Ascii, StringPad::NullPad),
                                           Dataspace::scalar());
    CHECK(cls_attr.is_ok());
    const keel::StringRef cls_str = "double";
    CHECK(cls_attr->write_strings(keel::ArrayRef<const keel::StringRef>(&cls_str, 1u)).is_ok());

    // Chunked Layout v3 (`BTreeV1`) with Shuffle + Deflate + Fletcher32
    const keel::u64 cdims_dset[2] = {6u, 8u};
    const keel::u64 chunk2[2] = {3u, 4u};
    auto sp_c = Dataspace::simple(keel::ArrayRef<const keel::u64>(cdims_dset, 2u));
    CHECK(sp_c.is_ok());
    DatasetCreateProps dcpl_c{};
    dcpl_c.set_chunk(keel::ArrayRef<const keel::u64>(chunk2, 2u));
    dcpl_c.filters.add_shuffle();
    dcpl_c.filters.add_deflate(6u);
    dcpl_c.filters.add_fletcher32();
    auto dc = f.create_dataset("/chunked_v3", Datatype::int32(), *sp_c, {}, dcpl_c);
    CHECK(dc.is_ok());
    keel::i32 cvals[48];
    for (keel::usize i = 0u; i < 48u; ++i) cvals[i] = keel::as<keel::i32>(i * 3u - 10u);
    CHECK(dc->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(cvals), sizeof(cvals))).is_ok());

    // N-Bit & ScaleOffset integer chunked datasets
    {
        DatasetCreateProps dcpl_nb{};
        dcpl_nb.set_chunk(keel::ArrayRef<const keel::u64>(chunk2, 2u));
        dcpl_nb.filters.add_nbit();
        Datatype u12 = Datatype::uint16();
        u12.fixed.bit_precision = 12u;
        u12.fixed.bit_offset = 0u;
        auto dnb = f.create_dataset("/nbit_u12", u12, *sp_c, {}, dcpl_nb);
        CHECK(dnb.is_ok());
        keel::u16 nb_vals[48];
        for (keel::usize i = 0u; i < 48u; ++i) nb_vals[i] = keel::as<keel::u16>((i * 73u) & 0x0FFFu);
        CHECK(dnb->write_all(Datatype::uint16(), keel::ByteRef(reinterpret_cast<const keel::u8*>(nb_vals), sizeof(nb_vals)))
                  .is_ok());

        DatasetCreateProps dcpl_so{};
        dcpl_so.set_chunk(keel::ArrayRef<const keel::u64>(chunk2, 2u));
        dcpl_so.filters.add_scaleoffset(ScaleOffsetType::Int, 0);
        auto dso = f.create_dataset("/scaleoffset_i32", Datatype::int32(), *sp_c, {}, dcpl_so);
        CHECK(dso.is_ok());
        CHECK(dso->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(cvals), sizeof(cvals)))
                  .is_ok());
    }

    // Compound `{real, imag}` dataset (MAT v7.3 complex layout!)
    {
        Datatype cplx_dt = Datatype::compound_empty(16u);
        CHECK(cplx_dt.compound_insert("real", 0u, Datatype::float64()).is_ok());
        CHECK(cplx_dt.compound_insert("imag", 8u, Datatype::float64()).is_ok());

        const keel::u64 len4 = 4u;
        auto sp4 = Dataspace::simple(keel::ArrayRef<const keel::u64>(&len4, 1u));
        auto dcplx = f.create_dataset("/complex_vec", cplx_dt, *sp4);
        CHECK(dcplx.is_ok());
        const keel::f64 z[8] = {1.0, -1.0, 2.5, 3.5, 0.0, 4.0, -7.25, 8.125};
        CHECK(dcplx->write_all(cplx_dt, keel::ByteRef(reinterpret_cast<const keel::u8*>(z), sizeof(z))).is_ok());
    }

    // VLen UTF-8 strings dataset
    {
        const keel::u64 len3 = 3u;
        auto sp3 = Dataspace::simple(keel::ArrayRef<const keel::u64>(&len3, 1u));
        auto dstr = f.create_dataset("/vlen_strings", Datatype::vlen_string(CharEncoding::Utf8), *sp3);
        CHECK(dstr.is_ok());
        const keel::StringRef strs[3] = {"hello world", "", "привет HDF5"};
        CHECK(dstr->write_strings(*sp3, keel::ArrayRef<const keel::StringRef>(strs, 3u)).is_ok());
    }

    // ObjectRef & RegionRef datasets + Hard & Soft links
    {
        auto oref = f.create_object_ref("/grp/mat");
        CHECK(oref.is_ok());
        auto doref = f.create_dataset("/obj_ref", Datatype::object_ref(), Dataspace::scalar());
        CHECK(doref.is_ok());
        CHECK(doref->write_all(Datatype::object_ref(),
                               keel::ByteRef(reinterpret_cast<const keel::u8*>(&oref.value()), sizeof(ObjectRef)))
                  .is_ok());

        Dataspace reg_sp = sp2->clone();
        const keel::u64 st[2] = {1u, 1u};
        const keel::u64 cn[2] = {2u, 2u};
        CHECK(reg_sp.select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(st, 2u), {},
                                      keel::ArrayRef<const keel::u64>(cn, 2u), {})
                  .is_ok());
        auto rref = f.create_region_ref("/grp/mat", reg_sp);
        CHECK(rref.is_ok());
        auto drref = f.create_dataset("/reg_ref", Datatype::region_ref(), Dataspace::scalar());
        CHECK(drref.is_ok());
        CHECK(drref->write_all(Datatype::region_ref(),
                               keel::ByteRef(reinterpret_cast<const keel::u8*>(&rref.value()), sizeof(RegionRef)))
                  .is_ok());

        CHECK(f.root().create_hard_link("hard_mat", f.root(), "/grp/mat").is_ok());
        CHECK(f.root().create_soft_link("soft_mat", "/grp/mat").is_ok());
    }

    CHECK(f.close().is_ok());

    // Re-open and verify
    auto ro = File::open(path.as_ref());
    CHECK(ro.is_ok());
    auto ub = ro->read_userblock();
    CHECK(ub.is_ok() && ub->size() == 512u && keel::mem_eq(ub->data(), hdr.data(), hdr.size()));

    auto hm = ro->open_dataset("/hard_mat");
    CHECK(hm.is_ok());
    auto oi = hm->object_info();
    CHECK(oi.is_ok() && oi->ref_count == 2u);

    auto sm = ro->open_dataset("/soft_mat");
    CHECK(sm.is_ok());
    auto sm_b = sm->read_all(Datatype::float64());
    CHECK(sm_b.is_ok() && sm_b->size() == sizeof(mat_vals));
    CHECK(keel::mem_eq(sm_b->data(), mat_vals, sizeof(mat_vals)));

    auto rstr = ro->open_dataset("/vlen_strings");
    CHECK(rstr.is_ok());
    auto got_s = rstr->read_all_strings();
    CHECK(got_s.is_ok() && got_s->size() == 3u);
    if (got_s.is_ok() && got_s->size() == 3u) {
        CHECK((*got_s)[0].as_ref() == "hello world");
        CHECK((*got_s)[1].empty());
        CHECK((*got_s)[2].as_ref() == "привет HDF5");
    }
}

void test_v3_layout_v4_set_extent_rmw_and_vds(keel::StringRef out_dir) {
    using namespace keel::hdf5;

    const keel::PathBuf path = keel::path_join_buf(out_dir, "keel_v3_full.h5");
    FileCreateProps fcpl{};
    FileAccessProps fapl{};
    fapl.libver_low = LibVer::Latest;
    fapl.libver_high = LibVer::Latest;

    auto fc = File::create(path.as_ref(), CreateMode::Truncate, fcpl, fapl);
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());
    CHECK(f.info().superblock_version == 3u);

    // 1. Unlimited 2D dataset with FillValue = -99.0, Shuffle + Deflate + Fletcher32, partial RMW & shrink/grow!
    const keel::u64 init_dims[2] = {4u, 6u};
    const keel::u64 max_dims[2] = {kUnlimitedDim, kUnlimitedDim};
    const keel::u64 chunk_dims[2] = {3u, 4u};
    auto sp_unl = Dataspace::simple(keel::ArrayRef<const keel::u64>(init_dims, 2u),
                                    keel::ArrayRef<const keel::u64>(max_dims, 2u));
    CHECK(sp_unl.is_ok());

    DatasetCreateProps dcpl{};
    dcpl.set_chunk(keel::ArrayRef<const keel::u64>(chunk_dims, 2u));
    const keel::f64 fill_v = -99.0;
    dcpl.set_fill_value_bytes(keel::ByteRef(reinterpret_cast<const keel::u8*>(&fill_v), 8u));
    dcpl.filters.add_shuffle();
    dcpl.filters.add_deflate(5u);
    dcpl.filters.add_fletcher32();

    auto dunl = f.create_dataset("/resizable", Datatype::float64(), *sp_unl, {}, dcpl);
    CHECK(dunl.is_ok());

    keel::f64 init_data[24];
    for (keel::usize i = 0u; i < 24u; ++i) init_data[i] = keel::as<keel::f64>(i + 1u);
    CHECK(dunl->write_all(Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8*>(init_data), sizeof(init_data)))
              .is_ok());

    // Grow to 8x7 via `set_extent`, write a 2x2 patch at `[5..6, 4..5]` = `{501, 502, 601, 602}`
    const keel::u64 grown_dims[2] = {8u, 7u};
    CHECK(dunl->set_extent(keel::ArrayRef<const keel::u64>(grown_dims, 2u)).is_ok());
    {
        auto fsp = dunl->dataspace();
        CHECK(fsp.is_ok());
        const keel::u64 st[2] = {5u, 4u};
        const keel::u64 cn[2] = {2u, 2u};
        CHECK(fsp->select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(st, 2u), {},
                                    keel::ArrayRef<const keel::u64>(cn, 2u), {})
                  .is_ok());
        auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(cn, 2u));
        const keel::f64 patch[4] = {501.0, 502.0, 601.0, 602.0};
        CHECK(dunl->write(Datatype::float64(), *msp, *fsp,
                          keel::ByteRef(reinterpret_cast<const keel::u8*>(patch), sizeof(patch)))
                  .is_ok());
    }

    // Shrink to 6x6 (dropping row 6..7 and col 6), then re-grow to 7x7!
    // Row 5, col 4 (`501.0`) must survive; row 5, col 5 (`502.0`) survives; row 6 (`601, 602`) MUST reset to `-99.0`!
    const keel::u64 shrunk_dims[2] = {6u, 6u};
    CHECK(dunl->set_extent(keel::ArrayRef<const keel::u64>(shrunk_dims, 2u)).is_ok());
    const keel::u64 final_dims[2] = {7u, 7u};
    CHECK(dunl->set_extent(keel::ArrayRef<const keel::u64>(final_dims, 2u)).is_ok());

    // 2. Layout v4 FixedArray (`FAHD` + `FADB` filtered)
    {
        const keel::u64 fa_dims[2] = {9u, 10u};
        const keel::u64 fa_chunk[2] = {4u, 4u};
        auto sp_fa = Dataspace::simple(keel::ArrayRef<const keel::u64>(fa_dims, 2u));
        DatasetCreateProps dcpl_fa{};
        dcpl_fa.set_chunk(keel::ArrayRef<const keel::u64>(fa_chunk, 2u));
        dcpl_fa.filters.add_deflate(4u);
        auto dfa = f.create_dataset("/fixed_array_v4", Datatype::int32(), *sp_fa, {}, dcpl_fa);
        CHECK(dfa.is_ok());
        keel::i32 fa_vals[90];
        for (keel::usize i = 0u; i < 90u; ++i) fa_vals[i] = keel::as<keel::i32>(1000u + i);
        CHECK(dfa->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(fa_vals), sizeof(fa_vals)))
                  .is_ok());
    }

    // 3. Layout v4 SingleChunk filtered
    {
        const keel::u64 sc_dims[2] = {4u, 5u};
        auto sp_sc = Dataspace::simple(keel::ArrayRef<const keel::u64>(sc_dims, 2u));
        DatasetCreateProps dcpl_sc{};
        dcpl_sc.set_chunk(keel::ArrayRef<const keel::u64>(sc_dims, 2u));
        dcpl_sc.filters.add_deflate(6u);
        auto dsc = f.create_dataset("/single_chunk_v4", Datatype::float32(), *sp_sc, {}, dcpl_sc);
        CHECK(dsc.is_ok());
        keel::f32 sc_vals[20];
        for (keel::usize i = 0u; i < 20u; ++i) sc_vals[i] = keel::as<keel::f32>(i) * 2.0f + 1.0f;
        CHECK(dsc->write_all(Datatype::float32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(sc_vals), sizeof(sc_vals)))
                  .is_ok());
    }

    // 4. Virtual Dataset (`VDS`) combining `/vds_src0` (2x4) and `/vds_src1` (2x4) into `/vds_merged` (4x4)
    {
        const keel::u64 sdims[2] = {2u, 4u};
        auto s_sp = Dataspace::simple(keel::ArrayRef<const keel::u64>(sdims, 2u));
        auto s0 = f.create_dataset("/vds_src0", Datatype::int32(), *s_sp);
        auto s1 = f.create_dataset("/vds_src1", Datatype::int32(), *s_sp);
        CHECK(s0.is_ok() && s1.is_ok());
        const keel::i32 v0[8] = {10, 11, 12, 13, 20, 21, 22, 23};
        const keel::i32 v1[8] = {30, 31, 32, 33, 40, 41, 42, 43};
        CHECK(s0->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(v0), sizeof(v0))).is_ok());
        CHECK(s1->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(v1), sizeof(v1))).is_ok());

        const keel::u64 vdims[2] = {4u, 4u};
        auto v_sp = Dataspace::simple(keel::ArrayRef<const keel::u64>(vdims, 2u));

        VirtualMapping m0;
        m0.src_file_name = keel::String::from(".");
        m0.src_dset_name = keel::String::from("/vds_src0");
        m0.src_space = s_sp->clone();
        m0.vspace = v_sp->clone();
        const keel::u64 st0[2] = {0u, 0u};
        CHECK(m0.vspace.select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(st0, 2u), {},
                                         keel::ArrayRef<const keel::u64>(sdims, 2u), {})
                  .is_ok());

        VirtualMapping m1;
        m1.src_file_name = keel::String::from(".");
        m1.src_dset_name = keel::String::from("/vds_src1");
        m1.src_space = s_sp->clone();
        m1.vspace = v_sp->clone();
        const keel::u64 st1[2] = {2u, 0u};
        CHECK(m1.vspace.select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(st1, 2u), {},
                                         keel::ArrayRef<const keel::u64>(sdims, 2u), {})
                  .is_ok());

        DatasetCreateProps dcpl_vds{};
        dcpl_vds.layout = LayoutClass::Virtual;
        dcpl_vds.virtual_mappings.push_back(keel::move(m0));
        dcpl_vds.virtual_mappings.push_back(keel::move(m1));
        auto dvds = f.create_dataset("/vds_merged", Datatype::int32(), *v_sp, {}, dcpl_vds);
        CHECK(dvds.is_ok());
    }

    // 5. Committed Datatype, VLen numeric sequence, move_link & delete_link
    {
        auto cdt = f.root().commit_datatype("my_f16_type", Datatype::float16());
        CHECK(cdt.is_ok());
        CHECK(f.root().move_link("my_f16_type", f.root(), "committed_f16").is_ok());

        auto temp_ds = f.create_dataset("/to_be_deleted", Datatype::uint8(), Dataspace::scalar());
        CHECK(temp_ds.is_ok());
        CHECK(f.root().delete_link("to_be_deleted").is_ok());
        CHECK(!f.root().exists("to_be_deleted"));

        const keel::u64 vlen_n = 3u;
        auto sp_vl = Dataspace::simple(keel::ArrayRef<const keel::u64>(&vlen_n, 1u));
        Datatype vl_dt = Datatype::vlen_sequence(Datatype::int32());
        auto dvl = f.create_dataset("/vlen_i32", vl_dt, *sp_vl);
        CHECK(dvl.is_ok());
        const keel::i32 s_a[2] = {11, 22};
        const keel::i32 s_c[4] = {100, 200, 300, 400};
        const keel::ByteRef seqs[3] = {
            keel::ByteRef(reinterpret_cast<const keel::u8*>(s_a), sizeof(s_a)),
            keel::ByteRef{},
            keel::ByteRef(reinterpret_cast<const keel::u8*>(s_c), sizeof(s_c)),
        };
        CHECK(dvl->write_vlen_sequences(*sp_vl, keel::ArrayRef<const keel::ByteRef>(seqs, 3u)).is_ok());
    }

    CHECK(f.close().is_ok());

    // Re-open and verify `/resizable` and `/vds_merged` and `/vlen_i32`!
    auto ro = File::open(path.as_ref());
    CHECK(ro.is_ok());

    auto runl = ro->open_dataset("/resizable");
    CHECK(runl.is_ok());
    auto rb = runl->read_all(Datatype::float64());
    CHECK(rb.is_ok() && rb->size() == 49u * sizeof(keel::f64));
    if (rb.is_ok() && rb->size() == 49u * sizeof(keel::f64)) {
        const auto* rv = reinterpret_cast<const keel::f64*>(rb->data());
        // Row 0..3, Col 0..5 = 1..24; Col 6 = -99.0
        CHECK(rv[0 * 7u + 0u] == 1.0);
        CHECK(rv[3 * 7u + 5u] == 24.0);
        CHECK(rv[0 * 7u + 6u] == -99.0);
        // Row 5, Col 4..5 = 501, 502; Row 6, Col 4..5 = -99.0 (pruned on shrink!)
        CHECK(rv[5 * 7u + 4u] == 501.0);
        CHECK(rv[5 * 7u + 5u] == 502.0);
        CHECK(rv[6 * 7u + 4u] == -99.0);
        CHECK(rv[6 * 7u + 5u] == -99.0);
    }

    auto rvds = ro->open_dataset("/vds_merged");
    CHECK(rvds.is_ok());
    auto vb = rvds->read_all(Datatype::int32());
    CHECK(vb.is_ok() && vb->size() == 16u * sizeof(keel::i32));
    if (vb.is_ok() && vb->size() == 16u * sizeof(keel::i32)) {
        const auto* vv = reinterpret_cast<const keel::i32*>(vb->data());
        CHECK(vv[0] == 10 && vv[3] == 13 && vv[8] == 30 && vv[15] == 43);
    }

    auto rvl = ro->open_dataset("/vlen_i32");
    CHECK(rvl.is_ok());
    auto rvl_sp = rvl->dataspace();
    auto got_vl = rvl->read_vlen_sequences(*rvl_sp);
    CHECK(got_vl.is_ok() && got_vl->size() == 3u);
    if (got_vl.is_ok() && got_vl->size() == 3u) {
        CHECK((*got_vl)[0].size() == 8u);
        CHECK((*got_vl)[1].empty());
        CHECK((*got_vl)[2].size() == 16u);
    }
}

void test_modify_matlab_file_in_place(keel::StringRef m2_dir, keel::StringRef out_dir) {
    using namespace keel::hdf5;

    const keel::PathBuf src_path = keel::path_join_buf(m2_dir, "latest.h5");
    if (!keel::fs_is_file(src_path.as_ref())) {
        return;
    }
    const keel::PathBuf dst_path = keel::path_join_buf(out_dir, "matlab_modified_by_keel.h5");
    {
        auto in_fs = FileStore::open(src_path.as_ref(), OpenMode::ReadOnly);
        CHECK(in_fs.is_ok());
        keel::Array<keel::u8> buf;
        buf.resize(keel::as<keel::usize>(in_fs->size()));
        CHECK(in_fs->read_exact(0u, buf.as_mut_ref()).is_ok());
        auto out_fs = FileStore::create(dst_path.as_ref(), CreateMode::Truncate);
        CHECK(out_fs.is_ok());
        CHECK(out_fs->write_at(0u, buf.as_ref()).is_ok());
        CHECK(out_fs->flush().is_ok());
    }

    {
        auto f_res = File::open(dst_path.as_ref(), OpenMode::ReadWrite);
        CHECK(f_res.is_ok());
        File f = keel::move(f_res.value());

        // 1. Modify MATLAB's `/v4_btree2` (originally 7x9 int64 = 1..63): extend to 9x9 and write row 8 = 9001..9009!
        auto ds = f.open_dataset("/v4_btree2");
        CHECK(ds.is_ok());
        const keel::u64 new_dims[2] = {9u, 9u};
        CHECK(ds->set_extent(keel::ArrayRef<const keel::u64>(new_dims, 2u)).is_ok());

        auto fsp = ds->dataspace();
        CHECK(fsp.is_ok());
        const keel::u64 st[2] = {8u, 0u};
        const keel::u64 cn[2] = {1u, 9u};
        CHECK(fsp->select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(st, 2u), {},
                                    keel::ArrayRef<const keel::u64>(cn, 2u), {})
                  .is_ok());
        auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(cn, 2u));
        keel::i64 row8[9];
        for (keel::usize j = 0u; j < 9u; ++j) row8[j] = keel::as<keel::i64>(9001u + j);
        CHECK(ds->write(Datatype::int64(), *msp, *fsp,
                        keel::ByteRef(reinterpret_cast<const keel::u8*>(row8), sizeof(row8)))
                  .is_ok());

        // 2. Modify MATLAB's dense-attribute group `/dense_grp`: add `keel_note` and delete `attr_02`!
        auto dg = f.open_group("/dense_grp");
        CHECK(dg.is_ok());
        CHECK(dg->delete_attribute("attr_02").is_ok());
        auto na = dg->create_attribute("keel_note", Datatype::vlen_string(CharEncoding::Utf8), Dataspace::scalar());
        CHECK(na.is_ok());
        const keel::StringRef msg = "patched in-place by keel::hdf5";
        CHECK(na->write_strings(keel::ArrayRef<const keel::StringRef>(&msg, 1u)).is_ok());

        // 3. Add a brand new dataset `/added_by_keel` to MATLAB's root group!
        const keel::u64 kdims[2] = {2u, 3u};
        auto ksp = Dataspace::simple(keel::ArrayRef<const keel::u64>(kdims, 2u));
        auto kds = f.create_dataset("/added_by_keel", Datatype::float64(), *ksp);
        CHECK(kds.is_ok());
        const keel::f64 kvals[6] = {10.5, 20.5, 30.5, 40.5, 50.5, 60.5};
        CHECK(kds->write_all(Datatype::float64(), keel::ByteRef(reinterpret_cast<const keel::u8*>(kvals), sizeof(kvals)))
                  .is_ok());

        CHECK(f.close().is_ok());
    }

    // Re-read in `keel::hdf5`
    auto ro = File::open(dst_path.as_ref());
    CHECK(ro.is_ok());
    auto ds = ro->open_dataset("/v4_btree2");
    CHECK(ds.is_ok());
    auto b = ds->read_all(Datatype::int64());
    CHECK(b.is_ok() && b->size() == 81u * sizeof(keel::i64));
    if (b.is_ok() && b->size() == 81u * sizeof(keel::i64)) {
        const auto* v = reinterpret_cast<const keel::i64*>(b->data());
        CHECK(v[0] == 1 && v[62] == 63);
        CHECK(v[8 * 9u + 0u] == 9001 && v[8 * 9u + 8u] == 9009);
    }
}

void test_simd_shuffle_deflate_and_lz4_roundtrips() {
    using namespace keel::hdf5;

    auto ms = keel::make_unique<MemoryStore>();
    auto fc = File::create_in_store(keel::move(ms));
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());

    // Odd element count 259 (> 16 * 16 = 256) exercises full Highway SIMD loops + scalar tail for 2B, 4B, and 8B!
    const keel::u64 n = 259u;
    const keel::u64 cdim = 131u; // Also exercises odd non-power-of-two chunk sizes (131 > 64 & > 16)!
    auto sp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&n, 1u));
    CHECK(sp.is_ok());

    DatasetCreateProps dcpl_u16{};
    dcpl_u16.set_chunk(keel::ArrayRef<const keel::u64>(&cdim, 1u));
    dcpl_u16.filters.add_shuffle();
    dcpl_u16.filters.add_deflate(6u);
    dcpl_u16.filters.add_fletcher32();

    keel::Array<keel::u16> u16_in;
    u16_in.resize(keel::as<keel::usize>(n));
    for (keel::usize i = 0u; i < u16_in.size(); ++i) {
        u16_in[i] = keel::as<keel::u16>((i * 257u + 19u) & 0xFFFFu);
    }
    auto ds_u16 = f.create_dataset("/simd_u16", Datatype::uint16(), *sp, {}, dcpl_u16);
    CHECK(ds_u16.is_ok());
    CHECK(ds_u16->write_all(Datatype::uint16(),
                            keel::ByteRef(reinterpret_cast<const keel::u8*>(u16_in.data()), u16_in.size() * 2u))
              .is_ok());

    DatasetCreateProps dcpl_i32{};
    dcpl_i32.set_chunk(keel::ArrayRef<const keel::u64>(&cdim, 1u));
    dcpl_i32.filters.add_shuffle();
    dcpl_i32.filters.add_deflate(5u);

    keel::Array<keel::i32> i32_in;
    i32_in.resize(keel::as<keel::usize>(n));
    for (keel::usize i = 0u; i < i32_in.size(); ++i) {
        i32_in[i] = keel::as<keel::i32>(i * 0x01020304u ^ 0x5A3C96E1u);
    }
    auto ds_i32 = f.create_dataset("/simd_i32", Datatype::int32(), *sp, {}, dcpl_i32);
    CHECK(ds_i32.is_ok());
    CHECK(ds_i32->write_all(Datatype::int32(),
                            keel::ByteRef(reinterpret_cast<const keel::u8*>(i32_in.data()), i32_in.size() * 4u))
              .is_ok());

    DatasetCreateProps dcpl_f64{};
    dcpl_f64.set_chunk(keel::ArrayRef<const keel::u64>(&cdim, 1u));
    dcpl_f64.filters.add_shuffle();
    dcpl_f64.filters.add_deflate(6u);
    dcpl_f64.filters.add_fletcher32();

    DatasetCreateProps dcpl_lz4{};
    dcpl_lz4.set_chunk(keel::ArrayRef<const keel::u64>(&cdim, 1u));
    dcpl_lz4.filters.add_shuffle();
    dcpl_lz4.filters.add_lz4();

    keel::Array<keel::f64> f64_in;
    f64_in.resize(keel::as<keel::usize>(n));
    for (keel::usize i = 0u; i < f64_in.size(); ++i) {
        f64_in[i] = keel::as<keel::f64>(i) * 0.125 - 42.375;
    }
    auto ds_f64 = f.create_dataset("/simd_f64", Datatype::float64(), *sp, {}, dcpl_f64);
    CHECK(ds_f64.is_ok());
    CHECK(ds_f64->write_all(Datatype::float64(),
                            keel::ByteRef(reinterpret_cast<const keel::u8*>(f64_in.data()), f64_in.size() * 8u))
              .is_ok());

    auto ds_lz4 = f.create_dataset("/simd_lz4_f64", Datatype::float64(), *sp, {}, dcpl_lz4);
    CHECK(ds_lz4.is_ok());
    CHECK(ds_lz4->write_all(Datatype::float64(),
                            keel::ByteRef(reinterpret_cast<const keel::u8*>(f64_in.data()), f64_in.size() * 8u))
              .is_ok());

    auto u16_out = ds_u16->read_all(Datatype::uint16());
    CHECK(u16_out.is_ok() && u16_out->size() == u16_in.size() * 2u);
    CHECK(keel::mem_eq(u16_out->data(), u16_in.data(), u16_in.size() * 2u));

    auto i32_out = ds_i32->read_all(Datatype::int32());
    CHECK(i32_out.is_ok() && i32_out->size() == i32_in.size() * 4u);
    CHECK(keel::mem_eq(i32_out->data(), i32_in.data(), i32_in.size() * 4u));

    auto f64_out = ds_f64->read_all(Datatype::float64());
    CHECK(f64_out.is_ok() && f64_out->size() == f64_in.size() * 8u);
    CHECK(keel::mem_eq(f64_out->data(), f64_in.data(), f64_in.size() * 8u));

    auto lz4_out = ds_lz4->read_all(Datatype::float64());
    CHECK(lz4_out.is_ok() && lz4_out->size() == f64_in.size() * 8u);
    CHECK(keel::mem_eq(lz4_out->data(), f64_in.data(), f64_in.size() * 8u));
}

} // namespace

int main(int argc, char** argv) {
    keel::StringRef out_dir = "/tmp";
    keel::StringRef m2_dir = "/home/user/.gemini/antigravity/brain/b0908fe7-149b-439a-9125-e8f0caa8454e/scratch/m2_corpus";
    if (argc > 1 && argv[1] != nullptr) {
        out_dir = keel::StringRef(argv[1]);
    }
    if (argc > 2 && argv[2] != nullptr) {
        m2_dir = keel::StringRef(argv[2]);
    }
    (void)keel::fs_create_dirs(out_dir);

    test_in_memory_roundtrip_and_continuation_spill();
    test_earliest_v0_and_userblock(out_dir);
    test_v3_layout_v4_set_extent_rmw_and_vds(out_dir);
    test_modify_matlab_file_in_place(m2_dir, out_dir);
    test_simd_shuffle_deflate_and_lz4_roundtrips();

    if (g_failures != 0) {
        keel::println("test_hdf5_write FAILED with {} error(s).", g_failures);
        return 1;
    }
    keel::println("test_hdf5_write PASSED.");
    return 0;
}
