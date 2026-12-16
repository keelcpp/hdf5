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

struct CountingAllocCtx {
    keel::Allocator* upstream = nullptr;
    keel::u64 alloc_calls = 0u;
    keel::u64 realloc_calls = 0u;

    static void* do_alloc(void* ctx, keel::usize sz, keel::usize al) noexcept {
        auto* self = static_cast<CountingAllocCtx*>(ctx);
        ++self->alloc_calls;
        return self->upstream->alloc(self->upstream->ctx, sz, al);
    }

    static void* do_realloc(void* ctx, void* p, keel::usize old_sz, keel::usize new_sz, keel::usize al) noexcept {
        auto* self = static_cast<CountingAllocCtx*>(ctx);
        ++self->realloc_calls;
        return self->upstream->realloc(self->upstream->ctx, p, old_sz, new_sz, al);
    }

    static void do_free(void* ctx, void* p, keel::usize sz, keel::usize al) noexcept {
        auto* self = static_cast<CountingAllocCtx*>(ctx);
        self->upstream->free(self->upstream->ctx, p, sz, al);
    }

    [[nodiscard]] keel::Allocator make_allocator() noexcept {
        keel::Allocator a{};
        a.alloc = &do_alloc;
        a.realloc = &do_realloc;
        a.free = &do_free;
        a.ctx = this;
        return a;
    }
};

void test_stream_writer_zero_alloc_hot_loop() {
    using namespace keel::hdf5;

    // Warm thread-local scratch arena once before counting heap allocations
    {
        keel::ArenaTemp warm = keel::get_scratch();
        keel::unused(warm);
    }

    CountingAllocCtx actx{keel::default_allocator(), 0u, 0u};
    keel::Allocator counting_alloc = actx.make_allocator();

    keel::Array<keel::u8> pre_backing(&counting_alloc);
    pre_backing.reserve(24ULL * 1024ULL * 1024ULL);
    auto ms = keel::make_unique_in<MemoryStore>(&counting_alloc, keel::move(pre_backing));

    FileCreateProps fcpl{};
    FileAccessProps fapl{};

    auto fc = File::create_in_store(keel::move(ms), fcpl, fapl, &counting_alloc);
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());

    const keel::u64 sdims[2] = {64u, 64u};
    StreamDatasetSpec spec_raw(&counting_alloc);
    spec_raw.set_slice_dims(keel::ArrayRef<const keel::u64>(sdims, 2u));
    spec_raw.records_per_chunk = 1u;
    spec_raw.checkpoint_every_chunks = 64u;

    StreamDatasetSpec spec_lz4(&counting_alloc);
    spec_lz4.set_slice_dims(keel::ArrayRef<const keel::u64>(sdims, 2u));
    spec_lz4.records_per_chunk = 1u;
    spec_lz4.filters.add_shuffle();
    spec_lz4.filters.add_lz4();
    spec_lz4.filters.add_fletcher32();
    spec_lz4.checkpoint_every_chunks = 64u;

    auto w_raw = f.create_stream_dataset("/raw_stream", Datatype::uint16(), spec_raw);
    auto w_lz4 = f.create_stream_dataset("/lz4_stream", Datatype::uint16(), spec_lz4);
    CHECK(w_raw.is_ok());
    CHECK(w_lz4.is_ok());

    keel::Array<keel::u16> frame_buf;
    frame_buf.resize(64u * 64u);
    for (keel::usize i = 0u; i < frame_buf.size(); ++i) {
        frame_buf[i] = keel::as<keel::u16>((i * 17u + 3u) & 0x0FFFu);
    }
    const keel::ByteRef frame_bytes(reinterpret_cast<const keel::u8*>(frame_buf.data()), frame_buf.size() * 2u);

    // Reset allocation counters right before the 300-frame hot loop (crosses EAIB -> inline EADB -> EASB EADB + checkpoints!)
    actx.alloc_calls = 0u;
    actx.realloc_calls = 0u;

    for (keel::u32 k = 0u; k < 300u; ++k) {
        frame_buf[0] = keel::as<keel::u16>(k);
        CHECK(w_raw->append_raw(frame_bytes, 1u).is_ok());
        CHECK(w_lz4->append_raw(frame_bytes, 1u).is_ok());
    }
    CHECK(w_raw->checkpoint().is_ok());
    CHECK(w_lz4->checkpoint().is_ok());

    // Strict zero-heap-allocation guarantee across all 300 frames + EASB/EADB allocations + checkpoints!
    CHECK(actx.alloc_calls == 0u);
    CHECK(actx.realloc_calls == 0u);

    CHECK(w_raw->close().is_ok());
    CHECK(w_lz4->close().is_ok());
    CHECK(f.close().is_ok());
}

void test_extensible_array_50k_chunks_paged_tiers() {
    using namespace keel::hdf5;

    // 50,000 chunks crosses EAIB (0..3), inline unpaged EADB (4..195), EASB unpaged EADB (196..46,787),
    // AND multi-page EADB tiers (> 46,788, with 1024-entry pages + MSB page-init bitmaps inside EASB)!
    keel::Array<keel::u8> backing;
    backing.reserve(2ULL * 1024ULL * 1024ULL);
    auto ms = keel::make_unique<MemoryStore>(keel::move(backing));
    MemoryStore* raw_ms = ms.get();

    auto fc = File::create_in_store(keel::move(ms));
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());

    StreamDatasetSpec spec{};
    spec.records_per_chunk = 1u;
    auto sw = f.create_stream_dataset("/paged_50k", Datatype::uint32(), spec);
    CHECK(sw.is_ok());

    constexpr keel::u64 kTotal = 50000u;
    for (keel::u64 i = 0u; i < kTotal; ++i) {
        const keel::u32 v = keel::as<keel::u32>(i * 2654435761ULL ^ 0xA5A55A5Au);
        CHECK(sw->append_elements(keel::ArrayRef<const keel::u32>(&v, 1u), 1u).is_ok());
    }
    CHECK(sw->records_written() == kTotal);
    CHECK(sw->close().is_ok());
    CHECK(f.flush().is_ok());

    // Read back all 50,000 chunks and verify every element + hyperslab across the paged EADB boundary (46,788)
    {
        auto ro = File::open_bytes(raw_ms->bytes());
        CHECK(ro.is_ok());
        auto ds = ro->open_dataset("/paged_50k");
        CHECK(ds.is_ok());
        auto info = ds->info();
        CHECK(info.is_ok() && info->chunk_index_type == ChunkIndexType::ExtensibleArray);

        auto all = ds->read_all(Datatype::uint32());
        CHECK(all.is_ok() && all->size() == kTotal * 4u);
        if (all.is_ok() && all->size() == kTotal * 4u) {
            const auto* vals = reinterpret_cast<const keel::u32*>(all->data());
            bool all_match = true;
            for (keel::u64 i = 0u; i < kTotal; ++i) {
                const keel::u32 exp = keel::as<keel::u32>(i * 2654435761ULL ^ 0xA5A55A5Au);
                if (vals[i] != exp) {
                    all_match = false;
                    break;
                }
            }
            CHECK(all_match);
        }

        auto fsp = ds->dataspace();
        CHECK(fsp.is_ok());
        const keel::u64 start = 46780u;
        const keel::u64 count = 1200u;
        CHECK(fsp->select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(&start, 1u), {},
                                    keel::ArrayRef<const keel::u64>(&count, 1u), {})
                  .is_ok());
        auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&count, 1u));
        keel::Array<keel::u32> sub;
        sub.resize(keel::as<keel::usize>(count));
        CHECK(ds->read(Datatype::uint32(), *msp, *fsp,
                       keel::MutByteRef(reinterpret_cast<keel::u8*>(sub.data()), sub.size() * 4u))
                  .is_ok());
        bool slice_ok = true;
        for (keel::u64 k = 0u; k < count; ++k) {
            const keel::u32 exp = keel::as<keel::u32>((start + k) * 2654435761ULL ^ 0xA5A55A5Au);
            if (sub[keel::as<keel::usize>(k)] != exp) {
                slice_ok = false;
                break;
            }
        }
        CHECK(slice_ok);
    }

    // Also test O(1) random single-chunk overwrite via `Dataset::write` and shrink via `Dataset::set_extent`
    {
        auto ds_rw = f.open_dataset("/paged_50k");
        CHECK(ds_rw.is_ok());
        auto fsp = ds_rw->dataspace();
        const keel::u64 pos = 48500u;
        const keel::u64 one = 1u;
        CHECK(fsp->select_hyperslab(SelectOp::Set, keel::ArrayRef<const keel::u64>(&pos, 1u), {},
                                    keel::ArrayRef<const keel::u64>(&one, 1u), {})
                  .is_ok());
        auto msp = Dataspace::simple(keel::ArrayRef<const keel::u64>(&one, 1u));
        const keel::u32 patched = 0xDEADBEEFu;
        CHECK(ds_rw->write(Datatype::uint32(), *msp, *fsp,
                           keel::ByteRef(reinterpret_cast<const keel::u8*>(&patched), 4u))
                  .is_ok());

        const keel::u64 shrunk = 49000u;
        CHECK(ds_rw->set_extent(keel::ArrayRef<const keel::u64>(&shrunk, 1u)).is_ok());
        CHECK(f.close().is_ok());

        auto ro2 = File::open_bytes(raw_ms->bytes());
        CHECK(ro2.is_ok());
        auto ds2 = ro2->open_dataset("/paged_50k");
        CHECK(ds2.is_ok());
        auto sp2 = ds2->dataspace();
        CHECK(sp2.is_ok() && sp2->dims()[0] == shrunk);
        auto b2 = ds2->read_all(Datatype::uint32());
        CHECK(b2.is_ok() && b2->size() == shrunk * 4u);
        if (b2.is_ok() && b2->size() == shrunk * 4u) {
            const auto* vals = reinterpret_cast<const keel::u32*>(b2->data());
            CHECK(vals[48500] == 0xDEADBEEFu);
            CHECK(vals[48499] == keel::as<keel::u32>(48499ULL * 2654435761ULL ^ 0xA5A55A5Au));
        }
    }
}

void test_multistream_crash_checkpoint_and_resume(keel::StringRef out_dir) {
    using namespace keel::hdf5;

    const keel::PathBuf path = keel::path_join_buf(out_dir, "keel_multistream_capture.h5");
    const keel::PathBuf crash_path = keel::path_join_buf(out_dir, "keel_multistream_crash_snap.h5");

    constexpr keel::usize kH = 48u;
    constexpr keel::usize kW = 64u;
    constexpr keel::usize kPix = kH * kW;

    {
        FileCreateProps fcpl{};
        FileAccessProps fapl{};
        fapl.prealloc_window_bytes = 2ULL * 1024ULL * 1024ULL;
        auto fc = File::create(path.as_ref(), CreateMode::Truncate, fcpl, fapl);
        CHECK(fc.is_ok());
        File f = keel::move(fc.value());

        LinkCreateProps lcpl{};
        lcpl.create_intermediate_groups = true;

        const keel::u64 sdims[2] = {kH, kW};
        StreamDatasetSpec img_spec{};
        img_spec.set_slice_dims(keel::ArrayRef<const keel::u64>(sdims, 2u));
        img_spec.records_per_chunk = 1u;
        img_spec.filters.add_shuffle();
        img_spec.filters.add_lz4();

        StreamDatasetSpec ts_spec{};
        ts_spec.records_per_chunk = 8u; // Deliberately multi-record chunk to test partial-chunk checkpoint & resume!
        const keel::u64 ts_fill = 0xFFFFFFFFFFFFFFFFULL;
        ts_spec.set_fill_value_bytes(keel::ByteRef(reinterpret_cast<const keel::u8*>(&ts_fill), 8u));

        auto w_img = f.create_stream_dataset("/cam0/frames", Datatype::uint16(), img_spec, lcpl);
        auto w_ts = f.create_stream_dataset("/cam0/timestamps_ns", Datatype::uint64(), ts_spec, lcpl);
        CHECK(w_img.is_ok());
        CHECK(w_ts.is_ok());

        // Duplicate concurrent stream writer or stateless `Dataset::write` on an active stream MUST be rejected!
        auto ds_img_dup = f.open_dataset("/cam0/frames");
        CHECK(ds_img_dup.is_ok());
        CHECK(ds_img_dup->open_stream_writer().is_err());
        const keel::u64 bad_ext[3] = {5u, kH, kW};
        CHECK(ds_img_dup->set_extent(keel::ArrayRef<const keel::u64>(bad_ext, 3u)).is_err());

        keel::Array<keel::u16> img;
        img.resize(kPix);

        // Write 10 frames (timestamps has 1 full chunk of 8 + 2 frames in partial tail!) and call `f.flush()`
        for (keel::u64 n = 0u; n < 10u; ++n) {
            for (keel::usize p = 0u; p < kPix; ++p) {
                img[p] = keel::as<keel::u16>((n * 1000u + p) & 0xFFFFu);
            }
            const keel::u64 ts = 1000000000ULL + n * 10000000ULL;
            CHECK(w_img->append_elements<keel::u16>(img.as_ref(), 1u).is_ok());
            CHECK(w_ts->append_elements<keel::u64>(keel::ArrayRef<const keel::u64>(&ts, 1u), 1u).is_ok());
        }

        CHECK(f.flush().is_ok());
        CHECK(w_img->published_records() == 10u);
        CHECK(w_ts->published_records() == 10u);

        // Copy raw file bytes on disk RIGHT NOW while writers are still open (simulating abrupt power loss / kill -9!)
        auto raw_disk = keel::fs_read_file(path.as_ref());
        CHECK(raw_disk.is_ok());
        CHECK(keel::fs_write_file(crash_path.as_ref(), raw_disk->as_ref()).is_ok());

        // Attach metadata attribute mid-stream (exercises `ohdr_mutation_epoch` resynchronization!)
        auto ds_handle = w_img->dataset();
        CHECK(ds_handle.is_ok());
        auto exp_attr = ds_handle->create_attribute("exposure_us", Datatype::uint32(), Dataspace::scalar());
        CHECK(exp_attr.is_ok());
        const keel::u32 exp_us = 2500u;
        CHECK(exp_attr->write_from(Datatype::uint32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(&exp_us), 4u))
                  .is_ok());

        // Write 5 more frames (total 15: timestamps is still partial chunk 7/8!) and close cleanly
        for (keel::u64 n = 10u; n < 15u; ++n) {
            for (keel::usize p = 0u; p < kPix; ++p) {
                img[p] = keel::as<keel::u16>((n * 1000u + p) & 0xFFFFu);
            }
            const keel::u64 ts = 1000000000ULL + n * 10000000ULL;
            CHECK(w_img->append_elements<keel::u16>(img.as_ref(), 1u).is_ok());
            CHECK(w_ts->append_elements<keel::u64>(keel::ArrayRef<const keel::u64>(&ts, 1u), 1u).is_ok());
        }
        CHECK(w_img->close().is_ok());
        CHECK(w_ts->close().is_ok());
        CHECK(f.close().is_ok());
    }

    // 1. Verify simulated crash snapshot has all 10 frames and 10 timestamps intact!
    {
        auto fc_snap = File::open(crash_path.as_ref());
        CHECK(fc_snap.is_ok());
        auto d_img = fc_snap->open_dataset("/cam0/frames");
        auto d_ts = fc_snap->open_dataset("/cam0/timestamps_ns");
        CHECK(d_img.is_ok() && d_ts.is_ok());
        CHECK(d_img->dataspace()->dims()[0] == 10u);
        CHECK(d_ts->dataspace()->dims()[0] == 10u);

        auto ts_b = d_ts->read_all(Datatype::uint64());
        CHECK(ts_b.is_ok() && ts_b->size() == 10u * 8u);
        if (ts_b.is_ok() && ts_b->size() == 10u * 8u) {
            const auto* tv = reinterpret_cast<const keel::u64*>(ts_b->data());
            for (keel::u64 n = 0u; n < 10u; ++n) {
                CHECK(tv[n] == 1000000000ULL + n * 10000000ULL);
            }
        }
    }

    // 2. Reopen in ReadWrite mode, resume BOTH streams (including partial 7/8 timestamp chunk!) to 21 frames + `Dataset::append` to 23!
    {
        auto rw = File::open(path.as_ref(), OpenMode::ReadWrite);
        CHECK(rw.is_ok());
        auto d_img = rw->open_dataset("/cam0/frames");
        auto d_ts = rw->open_dataset("/cam0/timestamps_ns");
        CHECK(d_img.is_ok() && d_ts.is_ok());

        auto w_img = d_img->open_stream_writer();
        auto w_ts = d_ts->open_stream_writer();
        CHECK(w_img.is_ok() && w_ts.is_ok());
        CHECK(w_img->records_written() == 15u);
        CHECK(w_ts->records_written() == 15u);

        keel::Array<keel::u16> img;
        img.resize(kPix);
        for (keel::u64 n = 15u; n < 21u; ++n) {
            for (keel::usize p = 0u; p < kPix; ++p) {
                img[p] = keel::as<keel::u16>((n * 1000u + p) & 0xFFFFu);
            }
            const keel::u64 ts = 1000000000ULL + n * 10000000ULL;
            CHECK(w_img->append_elements<keel::u16>(img.as_ref(), 1u).is_ok());
            CHECK(w_ts->append_elements<keel::u64>(keel::ArrayRef<const keel::u64>(&ts, 1u), 1u).is_ok());
        }
        CHECK(w_img->close().is_ok());
        CHECK(w_ts->close().is_ok());

        // Also test convenience `Dataset::append` for 2 extra frames (21..22 -> total 23)
        keel::Array<keel::u16> two_imgs;
        two_imgs.resize(2u * kPix);
        keel::u64 two_ts[2] = {1000000000ULL + 21ULL * 10000000ULL, 1000000000ULL + 22ULL * 10000000ULL};
        for (keel::u64 k = 0u; k < 2u; ++k) {
            for (keel::usize p = 0u; p < kPix; ++p) {
                two_imgs[keel::as<keel::usize>(k) * kPix + p] =
                    keel::as<keel::u16>(((21u + k) * 1000u + p) & 0xFFFFu);
            }
        }
        CHECK(d_img->append(Datatype::uint16(),
                            keel::ByteRef(reinterpret_cast<const keel::u8*>(two_imgs.data()), two_imgs.size() * 2u), 2u)
                  .is_ok());
        CHECK(d_ts->append(Datatype::uint64(), keel::ByteRef(reinterpret_cast<const keel::u8*>(two_ts), sizeof(two_ts)),
                           2u)
                  .is_ok());
        CHECK(rw->close().is_ok());
    }

    // 3. Final readback verification of all 23 frames, 23 timestamps, and mid-stream attribute!
    {
        auto ro = File::open(path.as_ref());
        CHECK(ro.is_ok());
        auto d_img = ro->open_dataset("/cam0/frames");
        auto d_ts = ro->open_dataset("/cam0/timestamps_ns");
        CHECK(d_img.is_ok() && d_ts.is_ok());
        CHECK(d_img->dataspace()->dims()[0] == 23u);
        CHECK(d_ts->dataspace()->dims()[0] == 23u);

        auto attr = d_img->open_attribute("exposure_us");
        CHECK(attr.is_ok());
        keel::u32 exp_got = 0u;
        CHECK(attr->read_into(Datatype::uint32(), keel::MutByteRef(reinterpret_cast<keel::u8*>(&exp_got), 4u)).is_ok());
        CHECK(exp_got == 2500u);

        auto img_b = d_img->read_all(Datatype::uint16());
        auto ts_b = d_ts->read_all(Datatype::uint64());
        CHECK(img_b.is_ok() && img_b->size() == 23u * kPix * 2u);
        CHECK(ts_b.is_ok() && ts_b->size() == 23u * 8u);
        if (img_b.is_ok() && ts_b.is_ok()) {
            const auto* iv = reinterpret_cast<const keel::u16*>(img_b->data());
            const auto* tv = reinterpret_cast<const keel::u64*>(ts_b->data());
            bool ok = true;
            for (keel::u64 n = 0u; n < 23u; ++n) {
                if (tv[n] != 1000000000ULL + n * 10000000ULL) ok = false;
                for (keel::usize p = 0u; p < kPix; ++p) {
                    if (iv[keel::as<keel::usize>(n) * kPix + p] != keel::as<keel::u16>((n * 1000u + p) & 0xFFFFu)) {
                        ok = false;
                        break;
                    }
                }
            }
            CHECK(ok);
        }
    }
}

void test_stream_writer_general_nd_tiled_and_compound() {
    using namespace keel::hdf5;

    auto ms = keel::make_unique<MemoryStore>();
    MemoryStore* raw_ms = ms.get();
    auto fc = File::create_in_store(keel::move(ms));
    CHECK(fc.is_ok());
    File f = keel::move(fc.value());

    // 1. Compound telemetry records `{u64 seq; f64 value; i32 code; u32 pad}` (24 bytes)
    struct TelemetryRec {
        keel::u64 seq = 0u;
        keel::f64 value = 0.0;
        keel::i32 code = 0;
        keel::u32 flags = 0u;
    };
    static_assert(sizeof(TelemetryRec) == 24u);

    Datatype cdt = Datatype::compound_empty(sizeof(TelemetryRec));
    CHECK(cdt.compound_insert("seq", 0u, Datatype::uint64()).is_ok());
    CHECK(cdt.compound_insert("value", 8u, Datatype::float64()).is_ok());
    CHECK(cdt.compound_insert("code", 16u, Datatype::int32()).is_ok());
    CHECK(cdt.compound_insert("flags", 20u, Datatype::uint32()).is_ok());

    StreamDatasetSpec c_spec{};
    c_spec.records_per_chunk = 5u;
    c_spec.filters.add_deflate(5u);

    // 2. Arbitrary 3D tensor `{0, 25, 30}` with non-divisible tiled `chunk_dims = {3, 8, 11}` (4x3 = 12 tiles per slab!)
    const keel::u64 sdims[2] = {25u, 30u};
    const keel::u64 cdims[3] = {3u, 8u, 11u};
    StreamDatasetSpec t_spec{};
    t_spec.set_slice_dims(keel::ArrayRef<const keel::u64>(sdims, 2u));
    t_spec.set_chunk_dims(keel::ArrayRef<const keel::u64>(cdims, 3u));
    const keel::f32 fill_f = -7.5f;
    t_spec.set_fill_value_bytes(keel::ByteRef(reinterpret_cast<const keel::u8*>(&fill_f), sizeof(fill_f)));
    t_spec.filters.add_shuffle();
    t_spec.filters.add_lz4();

    {
        auto w_c = f.create_stream_dataset("/telemetry", cdt, c_spec);
        auto w_t = f.create_stream_dataset("/tiled_tensor", Datatype::float32(), t_spec);
        CHECK(w_c.is_ok() && w_t.is_ok());
        CHECK(w_t->chunk_dims().size() == 3u && w_t->chunk_dims()[1] == 8u && w_t->chunk_dims()[2] == 11u);

        keel::Array<keel::f32> slice;
        slice.resize(25u * 30u);

        // Append 5 records (`5 % 3 == 2` -> 1 full tiled slab + 2 records in partial tail slab!) and checkpoint + close
        for (keel::u64 r = 0u; r < 5u; ++r) {
            TelemetryRec tr{100u + r, keel::as<keel::f64>(r) * 1.25 - 3.0, keel::as<keel::i32>(-10 + keel::as<keel::i32>(r)),
                            keel::as<keel::u32>(0xA0u + r)};
            CHECK(w_c->append_raw(keel::ByteRef(reinterpret_cast<const keel::u8*>(&tr), sizeof(tr)), 1u).is_ok());

            for (keel::usize i = 0u; i < 25u; ++i) {
                for (keel::usize j = 0u; j < 30u; ++j) {
                    slice[i * 30u + j] = keel::as<keel::f32>(r * 1000u + i * 31u + j);
                }
            }
            CHECK(w_t->append_elements<keel::f32>(slice.as_ref(), 1u).is_ok());
        }
        CHECK(w_t->checkpoint().is_ok());
        CHECK(w_t->chunks_written() == 2u * 12u); // 2 slabs * (ceil(25/8)=4 * ceil(30/11)=3) = 24 tile chunks!
        CHECK(w_c->close().is_ok());
        CHECK(w_t->close().is_ok());
    }

    // Reopen `Dataset::open_stream_writer()` on the partial 5-record tiled tensor and append 6 more records (total 11)!
    {
        auto ds_c = f.open_dataset("/telemetry");
        auto ds_t = f.open_dataset("/tiled_tensor");
        CHECK(ds_c.is_ok() && ds_t.is_ok());

        auto w_c = ds_c->open_stream_writer();
        auto w_t = ds_t->open_stream_writer();
        CHECK(w_c.is_ok() && w_t.is_ok());
        CHECK(w_c->records_written() == 5u);
        CHECK(w_t->records_written() == 5u);

        keel::Array<keel::f32> slice;
        slice.resize(25u * 30u);
        for (keel::u64 r = 5u; r < 11u; ++r) {
            TelemetryRec tr{100u + r, keel::as<keel::f64>(r) * 1.25 - 3.0, keel::as<keel::i32>(-10 + keel::as<keel::i32>(r)),
                            keel::as<keel::u32>(0xA0u + r)};
            CHECK(w_c->append(cdt, keel::ByteRef(reinterpret_cast<const keel::u8*>(&tr), sizeof(tr)), 1u).is_ok());

            for (keel::usize i = 0u; i < 25u; ++i) {
                for (keel::usize j = 0u; j < 30u; ++j) {
                    slice[i * 30u + j] = keel::as<keel::f32>(r * 1000u + i * 31u + j);
                }
            }
            CHECK(w_t->append_elements<keel::f32>(slice.as_ref(), 1u).is_ok());
        }
        CHECK(w_c->close().is_ok());
        CHECK(w_t->close().is_ok());
        CHECK(f.flush().is_ok());
    }

    // Read back both datasets and verify every single record and element!
    auto ro = File::open_bytes(raw_ms->bytes());
    CHECK(f.close().is_ok());
    CHECK(ro.is_ok());
    auto dc = ro->open_dataset("/telemetry");
    auto dt = ro->open_dataset("/tiled_tensor");
    CHECK(dc.is_ok() && dt.is_ok());

    auto cb = dc->read_all(cdt);
    CHECK(cb.is_ok() && cb->size() == 11u * sizeof(TelemetryRec));
    if (cb.is_ok() && cb->size() == 11u * sizeof(TelemetryRec)) {
        const auto* recs = reinterpret_cast<const TelemetryRec*>(cb->data());
        for (keel::u64 r = 0u; r < 11u; ++r) {
            CHECK(recs[r].seq == 100u + r);
            CHECK(recs[r].value == keel::as<keel::f64>(r) * 1.25 - 3.0);
            CHECK(recs[r].code == keel::as<keel::i32>(-10 + keel::as<keel::i32>(r)));
            CHECK(recs[r].flags == keel::as<keel::u32>(0xA0u + r));
        }
    }

    auto tb = dt->read_all(Datatype::float32());
    CHECK(tb.is_ok() && tb->size() == 11u * 25u * 30u * sizeof(keel::f32));
    if (tb.is_ok() && tb->size() == 11u * 25u * 30u * sizeof(keel::f32)) {
        const auto* tv = reinterpret_cast<const keel::f32*>(tb->data());
        bool tensor_ok = true;
        for (keel::u64 r = 0u; r < 11u; ++r) {
            for (keel::usize i = 0u; i < 25u; ++i) {
                for (keel::usize j = 0u; j < 30u; ++j) {
                    const keel::f32 exp = keel::as<keel::f32>(r * 1000u + i * 31u + j);
                    if (tv[keel::as<keel::usize>(r) * 750u + i * 30u + j] != exp) {
                        tensor_ok = false;
                        break;
                    }
                }
            }
        }
        CHECK(tensor_ok);
    }
}

class RefArrayStore final : public keel::hdf5::ReadWriteStore {
public:
    explicit RefArrayStore(keel::Array<keel::u8>& out) noexcept : m_out(&out) {}

    [[nodiscard]] keel::u64 size() const noexcept override { return keel::as<keel::u64>(m_out->size()); }

    [[nodiscard]] keel::Result<keel::usize> read_at(keel::u64 offset, keel::MutByteRef dst) const noexcept override {
        if (dst.empty() || offset >= size()) return keel::usize{0};
        const keel::usize off = keel::as<keel::usize>(offset);
        const keel::usize avail = m_out->size() - off;
        const keel::usize n = (dst.size() < avail) ? dst.size() : avail;
        keel::mem_copy(dst.data(), m_out->data() + off, n);
        return n;
    }

    [[nodiscard]] bool is_writable() const noexcept override { return true; }

    [[nodiscard]] keel::Error write_at(keel::u64 offset, keel::ByteRef src) noexcept override {
        if (src.empty()) return keel::Error::ok();
        const keel::usize end_pos = keel::as<keel::usize>(offset) + src.size();
        if (end_pos > m_out->size()) m_out->resize(end_pos, 0u);
        keel::mem_copy(m_out->data() + keel::as<keel::usize>(offset), src.data(), src.size());
        return keel::Error::ok();
    }

    [[nodiscard]] keel::Error truncate(keel::u64 new_size) noexcept override {
        m_out->resize(keel::as<keel::usize>(new_size), 0u);
        return keel::Error::ok();
    }

    [[nodiscard]] keel::Error flush() noexcept override { return keel::Error::ok(); }

private:
    keel::Array<keel::u8>* m_out = nullptr;
};

void test_inline_small_ptr_store_and_reader() {
    using namespace keel::hdf5;

    keel::Array<keel::u8> encoded;
    {
        auto store = keel::SmallPtr<ReadWriteStore>::make<RefArrayStore>(encoded);
        CHECK(store.is_inline());
        auto fc = File::create_in_store(keel::move(store));
        CHECK(fc.is_ok());
        File f = keel::move(fc.value());

        const keel::u64 dims[1] = {4u};
        auto sp = Dataspace::simple(keel::ArrayRef<const keel::u64>(dims, 1u));
        CHECK(sp.is_ok());
        auto ds = f.create_dataset("/vec", Datatype::int32(), *sp);
        CHECK(ds.is_ok());
        const keel::i32 vals[4] = {10, 20, 30, 40};
        CHECK(ds->write_all(Datatype::int32(), keel::ByteRef(reinterpret_cast<const keel::u8*>(vals), sizeof(vals)))
                  .is_ok());
        CHECK(f.close().is_ok());
    }
    CHECK(!encoded.empty());

    // Open via inline FixedPtr<MemoryReader> implicitly converted to SmallPtr<ByteReader>
    auto ro = File::open_owned_reader(keel::make_fixed_ptr<keel::MemoryReader>(encoded.as_ref()));
    CHECK(ro.is_ok());
    auto ds_ro = ro->open_dataset("/vec");
    CHECK(ds_ro.is_ok());
    auto bytes = ds_ro->read_all(Datatype::int32());
    CHECK(bytes.is_ok() && bytes->size() == 16u);
    if (bytes.is_ok() && bytes->size() == 16u) {
        const auto* got = reinterpret_cast<const keel::i32*>(bytes->data());
        CHECK(got[0] == 10 && got[1] == 20 && got[2] == 30 && got[3] == 40);
    }
}

} // namespace

int main(int argc, char** argv) {
    auto sys_tmp = keel::fs_temp_dir();
    keel::PathBuf default_out = sys_tmp.is_ok() ? keel::path_join_buf(sys_tmp->as_ref(), "keel_hdf5_test_out")
                                                : keel::PathBuf::from("/tmp");
    keel::StringRef out_dir = default_out.as_ref();
    keel::StringRef m2_dir = "/home/user/.gemini/antigravity/brain/b0908fe7-149b-439a-9125-e8f0caa8454e/scratch/m2_corpus";
    if (argc > 1 && argv[1] != nullptr) {
        out_dir = keel::StringRef(argv[1]);
    }
    if (argc > 2 && argv[2] != nullptr) {
        m2_dir = keel::StringRef(argv[2]);
    }
    keel::discard(keel::fs_create_dirs(out_dir));

    test_in_memory_roundtrip_and_continuation_spill();
    test_earliest_v0_and_userblock(out_dir);
    test_v3_layout_v4_set_extent_rmw_and_vds(out_dir);
    test_modify_matlab_file_in_place(m2_dir, out_dir);
    test_simd_shuffle_deflate_and_lz4_roundtrips();
    test_stream_writer_zero_alloc_hot_loop();
    test_extensible_array_50k_chunks_paged_tiers();
    test_multistream_crash_checkpoint_and_resume(out_dir);
    test_stream_writer_general_nd_tiled_and_compound();
    test_inline_small_ptr_store_and_reader();

    if (g_failures != 0) {
        keel::println("test_hdf5_write FAILED with {} error(s).", g_failures);
        return 1;
    }
    keel::println("test_hdf5_write PASSED.");
    return 0;
}
