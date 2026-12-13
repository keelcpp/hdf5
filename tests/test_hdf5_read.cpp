#include "keel/hdf5.h"

#include "internal/filter_pipeline.h"
#include "internal/type_codec.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/math.h"

namespace {

keel::i32 g_failures = 0;

#define CHECK(cond)                                                                                \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            keel::eprintln("FAIL [{}:{}]: {}", __FILE__, __LINE__, #cond);                         \
            ++g_failures;                                                                          \
        }                                                                                          \
    } while (0)

// Non-contiguous streaming ByteReader that counts read calls and bytes (verifies zero full-file slurps).
class CountingByteReader final : public keel::ByteReader {
public:
    explicit CountingByteReader(keel::ByteRef bytes) noexcept : m_bytes(bytes) {}

    [[nodiscard]] keel::u64 size() const noexcept override { return keel::as<keel::u64>(m_bytes.size()); }

    [[nodiscard]] keel::Result<keel::usize> read_at(keel::u64 offset, keel::MutByteRef buf) const noexcept override {
        ++m_calls;
        if (buf.empty() || offset >= keel::as<keel::u64>(m_bytes.size())) return keel::usize{0u};
        const keel::usize off = keel::as<keel::usize>(offset);
        const keel::usize avail = m_bytes.size() - off;
        const keel::usize n = (buf.size() < avail) ? buf.size() : avail;
        keel::mem_copy(buf.data(), m_bytes.data() + off, n);
        m_bytes_read += n;
        return n;
    }

    [[nodiscard]] keel::usize calls() const noexcept { return m_calls; }
    [[nodiscard]] keel::usize bytes_read() const noexcept { return m_bytes_read; }
    void reset_counters() noexcept {
        m_calls = 0u;
        m_bytes_read = 0u;
    }

private:
    keel::ByteRef m_bytes{};
    mutable keel::usize m_calls = 0u;
    mutable keel::usize m_bytes_read = 0u;
};

void test_filter_pipeline_roundtrips() {
    using namespace keel::hdf5;

    // 1. Shuffle + Deflate + Fletcher32 + LZ4 round-trip
    {
        FilterPipeline pl;
        pl.add_shuffle(8u);
        pl.add_deflate(6u);
        pl.add_fletcher32();

        keel::Array<keel::f64> vals;
        vals.resize(128u);
        for (keel::usize i = 0u; i < vals.size(); ++i) vals[i] = keel::as<keel::f64>(i) * 0.25 - 10.0;
        const keel::ByteRef src_b(reinterpret_cast<const keel::u8*>(vals.data()), vals.size() * sizeof(keel::f64));

        FileAccessProps fapl{};
        keel::u32 fmask = 0u;
        auto enc = detail::apply_filters_encode(pl, src_b, fmask, fapl);
        CHECK(enc.is_ok());
        if (enc.is_ok()) {
            CHECK(enc->size() < src_b.size());
            auto dec = detail::apply_filters_decode(pl, fmask, enc->as_ref(), src_b.size(), fapl);
            CHECK(dec.is_ok() && dec->size() == src_b.size() && keel::mem_eq(dec->data(), src_b.data(), src_b.size()));

            // Flip 1 bit -> Fletcher32 verification must catch corruption!
            (*enc)[enc->size() / 2u] ^= 0x01u;
            auto bad = detail::apply_filters_decode(pl, fmask, enc->as_ref(), src_b.size(), fapl);
            CHECK(bad.is_err());
        }

        FilterPipeline lz_pl;
        lz_pl.add_lz4(256u);
        auto lz_enc = detail::apply_filters_encode(lz_pl, src_b, fmask, fapl);
        CHECK(lz_enc.is_ok());
        if (lz_enc.is_ok()) {
            auto lz_dec = detail::apply_filters_decode(lz_pl, fmask, lz_enc->as_ref(), src_b.size(), fapl);
            CHECK(lz_dec.is_ok() && keel::mem_eq(lz_dec->data(), src_b.data(), src_b.size()));
        }
    }

    // 2. N-Bit & ScaleOffset (Int + Float D-Scale) round-trips
    {
        Datatype u12 = Datatype::uint16();
        u12.fixed.bit_precision = 12u;
        u12.fixed.bit_offset = 4u;
        const keel::u64 cdim = 4u;

        FilterPipeline nb_pl;
        nb_pl.add_nbit();
        CHECK(detail::populate_local_filter_params(nb_pl, u12, keel::ArrayRef<keel::u64>(&cdim, 1u), {}, false)
                  .is_ok());
        const keel::u16 raw_u12[4] = {keel::as<keel::u16>(0u << 4u), keel::as<keel::u16>(1u << 4u),
                                      keel::as<keel::u16>(42u << 4u), keel::as<keel::u16>(2047u << 4u)};
        FileAccessProps fapl{};
        keel::u32 fmask = 0u;
        auto enc = detail::apply_filters_encode(
            nb_pl, keel::ByteRef(reinterpret_cast<const keel::u8*>(raw_u12), sizeof(raw_u12)), fmask, fapl);
        CHECK(enc.is_ok() && enc->size() == 7u);
        if (enc.is_ok()) {
            auto dec = detail::apply_filters_decode(nb_pl, fmask, enc->as_ref(), sizeof(raw_u12), fapl);
            CHECK(dec.is_ok() && keel::mem_eq(dec->data(), raw_u12, sizeof(raw_u12)));
        }

        FilterPipeline so_pl;
        so_pl.add_scaleoffset(ScaleOffsetType::FloatDScale, 2);
        CHECK(detail::populate_local_filter_params(so_pl, Datatype::float64(), keel::ArrayRef<keel::u64>(&cdim, 1u), {},
                                                   false)
                  .is_ok());
        const keel::f64 flts[4] = {1.01, 1.02, 1.05, 0.0};
        auto so_enc = detail::apply_filters_encode(
            so_pl, keel::ByteRef(reinterpret_cast<const keel::u8*>(flts), sizeof(flts)), fmask, fapl);
        CHECK(so_enc.is_ok() && so_enc->size() == 23u);
        if (so_enc.is_ok()) {
            auto so_dec = detail::apply_filters_decode(so_pl, fmask, so_enc->as_ref(), sizeof(flts), fapl);
            CHECK(so_dec.is_ok());
            if (so_dec.is_ok()) {
                const auto* out_f = reinterpret_cast<const keel::f64*>(so_dec->data());
                for (keel::usize i = 0u; i < 4u; ++i) {
                    CHECK(keel::abs(out_f[i] - flts[i]) < 1e-12);
                }
            }
        }
    }

    // 3. Custom registered filter
    {
        FilterRegistry reg;
        CHECK(reg.register_filter(32500u, "xor_test",
                                  [](bool /*reverse*/, keel::u16 /*flags*/, keel::ArrayRef<keel::u32> cd,
                                     keel::ByteRef in, keel::Allocator* alloc) -> keel::Result<keel::Array<keel::u8>> {
                                      const keel::u8 mask = cd.empty() ? 0x5Au : keel::as<keel::u8>(cd[0] & 0xFFu);
                                      keel::Array<keel::u8> out(alloc);
                                      out.resize(in.size());
                                      for (keel::usize i = 0u; i < in.size(); ++i) out[i] = in[i] ^ mask;
                                      return out;
                                  })
                  .is_ok());
        FilterPipeline cpl;
        const keel::u32 param = 0xA5u;
        cpl.add_custom(32500u, FilterFlags::kMandatory, "xor_test", keel::ArrayRef<keel::u32>(&param, 1u));
        FileAccessProps fapl{};
        fapl.filter_registry = &reg;
        static constexpr keel::u8 kData[5] = {1u, 2u, 3u, 4u, 5u};
        keel::u32 fmask = 0u;
        auto enc = detail::apply_filters_encode(cpl, keel::ByteRef(kData, 5u), fmask, fapl);
        CHECK(enc.is_ok() && (*enc)[0] == (1u ^ 0xA5u));
        auto dec = detail::apply_filters_decode(cpl, fmask, enc->as_ref(), 5u, fapl);
        CHECK(dec.is_ok() && keel::mem_eq(dec->data(), kData, 5u));
    }
}

void test_datatype_codec_all_classes() {
    using namespace keel::hdf5;

    // Encode & decode v1 and v3 across Compound, Enum, Array, VarLen, Opaque, Reference
    Datatype cdt = Datatype::compound_empty(24u);
    const keel::u64 adim[2] = {2u, 2u};
    CHECK(cdt.compound_insert("arr", 0u, Datatype::array_type(Datatype::float32(), keel::ArrayRef<keel::u64>(adim, 2u)))
              .is_ok());
    CHECK(cdt.compound_insert("id", 16u, Datatype::int64(Endian::Big)).is_ok());

    for (bool use_v3 : {false, true}) {
        auto enc = detail::encode_datatype(cdt, 8u, use_v3);
        CHECK(enc.is_ok());
        auto dec = detail::decode_datatype_bytes(enc->as_ref(), 8u);
        CHECK(dec.is_ok() && dec->equals(cdt));
    }

    Datatype edt = Datatype::enum_empty(Datatype::int16());
    keel::u8 v0[2] = {};
    keel::u8 v1[2] = {};
    keel::write_le16(v0, 10u);
    keel::write_le16(v1, 20u);
    CHECK(edt.enum_insert("RED", keel::ByteRef(v0, 2u)).is_ok());
    CHECK(edt.enum_insert("BLUE", keel::ByteRef(v1, 2u)).is_ok());
    for (bool use_v3 : {false, true}) {
        auto enc = detail::encode_datatype(edt, 8u, use_v3);
        CHECK(enc.is_ok());
        auto dec = detail::decode_datatype_bytes(enc->as_ref(), 8u);
        CHECK(dec.is_ok() && dec->equals(edt));
    }
}

void verify_matlab_m1_corpus(keel::StringRef dir) {
    using namespace keel::hdf5;

    const keel::PathBuf early_path = keel::path_join_buf(dir, "earliest.h5");
    const keel::PathBuf v18_path = keel::path_join_buf(dir, "v18.h5");
    const keel::PathBuf so_flt_path = keel::path_join_buf(dir, "so_flt.h5");

    if (!keel::fs_is_file(early_path.as_ref())) {
        keel::println("Skipping optional MATLAB corpus check (not found at {}).", early_path.as_ref());
        return;
    }

    // 1. Verify earliest.h5 via CountingByteReader + lifetime independence after File::close()!
    auto raw_early = keel::fs_read_file(early_path.as_ref());
    CHECK(raw_early.is_ok());
    CountingByteReader creader(raw_early->as_ref());

    auto f_res = File::open_reader(creader);
    CHECK(f_res.is_ok());
    File f = keel::move(f_res.value());
    CHECK(f.info().superblock_version == 0u);

    auto links = f.root().list_links();
    CHECK(links.is_ok() && links->size() == 2u);
    CHECK((*links)[0].name.as_ref() == "grp" && (*links)[1].name.as_ref() == "mat_f64");

    auto ds_mat_res = f.open_dataset("/mat_f64");
    CHECK(ds_mat_res.is_ok());
    Dataset ds_mat = keel::move(ds_mat_res.value());

    // Close File BEFORE reading `ds_mat` — verifies Arc<FileState> H5F/H5D lifetime semantics!
    CHECK(f.close().is_ok());

    auto mat_bytes = ds_mat.read_all(Datatype::float64());
    CHECK(mat_bytes.is_ok() && mat_bytes->size() == 12u * sizeof(keel::f64));
    const auto* mat_vals = reinterpret_cast<const keel::f64*>(mat_bytes->data());
    for (keel::usize i = 0u; i < 12u; ++i) {
        CHECK(mat_vals[i] == keel::as<keel::f64>(i + 1u));
    }

    // Attributes on mat_f64
    auto att_u = ds_mat.open_attribute("units");
    CHECK(att_u.is_ok());
    auto units_str = att_u->read_string_scalar();
    CHECK(units_str.is_ok() && units_str->as_ref() == "meters");

    auto att_s = ds_mat.open_attribute("scale");
    CHECK(att_s.is_ok());
    keel::i64 scale_v = 0;
    CHECK(att_s->read_into(Datatype::int64(), keel::MutByteRef(reinterpret_cast<keel::u8*>(&scale_v), 8u)).is_ok());
    CHECK(scale_v == -77);

    // Re-open to inspect `/grp` datasets
    auto f2_res = File::open_reader(creader);
    CHECK(f2_res.is_ok());
    File f2 = keel::move(f2_res.value());

    // Chunked + Shuffle + Deflate + Fletcher32 + FillValue (-999 on unallocated 3 chunks!)
    auto ds_chk = f2.open_dataset("/grp/chunked_i32");
    CHECK(ds_chk.is_ok());
    creader.reset_counters();
    // Hyperslab read of bottom-right unallocated [2x2] slice -> must read 0 chunk payload bytes (only OH + B-tree)!
    auto fspace = ds_chk->dataspace();
    CHECK(fspace.is_ok());
    const keel::u64 hs_s[2] = {4u, 6u};
    const keel::u64 hs_c[2] = {2u, 2u};
    CHECK(fspace->select_hyperslab(SelectOp::Set, keel::ArrayRef<keel::u64>(hs_s, 2u), {},
                                   keel::ArrayRef<keel::u64>(hs_c, 2u))
              .is_ok());
    auto mspace = Dataspace::simple(keel::ArrayRef<keel::u64>(hs_c, 2u));
    CHECK(mspace.is_ok());
    keel::i32 sub_out[4] = {};
    CHECK(ds_chk->read(Datatype::int32(), *mspace, *fspace,
                       keel::MutByteRef(reinterpret_cast<keel::u8*>(sub_out), sizeof(sub_out)))
              .is_ok());
    for (keel::usize i = 0u; i < 4u; ++i) CHECK(sub_out[i] == -999);
    CHECK(creader.bytes_read() < raw_early->size() / 4u);

    // Full read of chunked_i32 (top-left 3x4 = 101..112, rest = -999)
    auto full_chk = ds_chk->read_all(Datatype::int32());
    CHECK(full_chk.is_ok() && full_chk->size() == 48u * sizeof(keel::i32));
    const auto* chk_vals = reinterpret_cast<const keel::i32*>(full_chk->data());
    for (keel::usize r = 0u; r < 6u; ++r) {
        for (keel::usize c = 0u; c < 8u; ++c) {
            const keel::i32 expected = (r < 3u && c < 4u) ? keel::as<keel::i32>(101u + r * 4u + c) : -999;
            CHECK(chk_vals[r * 8u + c] == expected);
        }
    }

    // Compact BE u16 -> native u32 conversion
    auto ds_cmp = f2.open_dataset("/grp/compact_u16");
    CHECK(ds_cmp.is_ok());
    auto cmp_bytes = ds_cmp->read_all(Datatype::uint32());
    CHECK(cmp_bytes.is_ok() && cmp_bytes->size() == 5u * sizeof(keel::u32));
    const auto* cmp_vals = reinterpret_cast<const keel::u32*>(cmp_bytes->data());
    for (keel::usize i = 0u; i < 5u; ++i) CHECK(cmp_vals[i] == (i + 1u) * 10u);

    // VLen UTF-8 string dataset (Global Heap GCOL)
    auto ds_vl = f2.open_dataset("/grp/vlen_strs");
    CHECK(ds_vl.is_ok());
    auto vl_strs = ds_vl->read_all_strings();
    CHECK(vl_strs.is_ok() && vl_strs->size() == 3u);
    if (vl_strs.is_ok() && vl_strs->size() == 3u) {
        CHECK((*vl_strs)[0].as_ref() == "alpha");
        CHECK((*vl_strs)[1].empty());
        CHECK((*vl_strs)[2].as_ref() == "привет");
    }

    // 2. Verify v18.h5 (Superblock v2, OH v2, Compound, ScaleOffset Int, N-Bit u12)
    if (keel::fs_is_file(v18_path.as_ref())) {
        auto fv_res = File::open(v18_path.as_ref());
        CHECK(fv_res.is_ok());
        File fv = keel::move(fv_res.value());
        CHECK(fv.info().superblock_version == 2u);

        // Compound {re, im}
        auto ds_cplx = fv.open_dataset("/cplx");
        CHECK(ds_cplx.is_ok());
        auto cplx_raw = ds_cplx->read_all_raw();
        CHECK(cplx_raw.is_ok() && cplx_raw->size() == 48u);
        const auto* cd = reinterpret_cast<const keel::f64*>(cplx_raw->data());
        CHECK(cd[0] == 1.5 && cd[1] == 0.5 && cd[2] == -2.5 && cd[3] == 4.0 && cd[4] == 3.25 && cd[5] == -1.0);

        // ScaleOffset Int
        auto ds_so = fv.open_dataset("/so_i32");
        CHECK(ds_so.is_ok());
        auto so_bytes = ds_so->read_all(Datatype::int32());
        CHECK(so_bytes.is_ok() && so_bytes->size() == 8u * sizeof(keel::i32));
        const keel::i32 expected_so[8] = {1000, 1001, 1002, 1005, -10, -9, -8, 0};
        CHECK(keel::mem_eq(so_bytes->data(), expected_so, sizeof(expected_so)));

        // N-Bit u12 at bit_offset=4 -> decoded through `Datatype::uint32()` (shifts right by bit_offset=4 automatically!)
        auto ds_nb = fv.open_dataset("/nbit_u12");
        CHECK(ds_nb.is_ok());
        auto nb_bytes = ds_nb->read_all(Datatype::uint32());
        CHECK(nb_bytes.is_ok() && nb_bytes->size() == 8u * sizeof(keel::u32));
        const keel::u32 expected_nb[8] = {0u, 1u, 42u, 2047u, 4095u, 123u, 999u, 7u};
        CHECK(keel::mem_eq(nb_bytes->data(), expected_nb, sizeof(expected_nb)));
    }

    // 3. Verify so_flt.h5 (ScaleOffset Float D-Scale)
    if (keel::fs_is_file(so_flt_path.as_ref())) {
        auto ff_res = File::open(so_flt_path.as_ref());
        CHECK(ff_res.is_ok());
        auto ds_d = ff_res->open_dataset("/d");
        CHECK(ds_d.is_ok());
        auto fb = ds_d->read_all(Datatype::float64());
        CHECK(fb.is_ok() && fb->size() == 4u * sizeof(keel::f64));
        const auto* fv = reinterpret_cast<const keel::f64*>(fb->data());
        CHECK(keel::abs(fv[0] - 1.01) < 1e-12 && keel::abs(fv[1] - 1.02) < 1e-12 &&
              keel::abs(fv[2] - 1.05) < 1e-12 && fv[3] == 0.0);
    }
}

void verify_matlab_m2_corpus_and_fuzz(keel::StringRef dir) {
    using namespace keel::hdf5;

    const keel::PathBuf lat_path = keel::path_join_buf(dir, "latest.h5");
    const keel::PathBuf deep_path = keel::path_join_buf(dir, "deep_v4.h5");
    const keel::PathBuf refs_path = keel::path_join_buf(dir, "refs_v18.h5");
    const keel::PathBuf vds_path = keel::path_join_buf(dir, "vds.h5");

    if (!keel::fs_is_file(lat_path.as_ref())) {
        keel::println("Skipping optional M2 MATLAB corpus check (not found at {}).", lat_path.as_ref());
        return;
    }

    // 1. Verify latest.h5 (Superblock v3, Dense Group type 5/6, Dense Attrs type 8, SingleChunk, FA, EA, BTreeV2, SoftLink)
    {
        auto f_res = File::open(lat_path.as_ref());
        CHECK(f_res.is_ok());
        File f = keel::move(f_res.value());
        CHECK(f.info().superblock_version == 3u);

        // Dense group (15 children, both name & creation-order indexed)
        auto dg = f.open_group("/dense_grp");
        CHECK(dg.is_ok());
        auto ginfo = dg->info();
        CHECK(ginfo.is_ok() && ginfo->num_links == 15u && ginfo->dense_storage);

        auto links_by_order = dg->list_links(IndexField::CreationOrder, IterOrder::Decreasing);
        CHECK(links_by_order.is_ok() && links_by_order->size() == 15u);
        if (links_by_order.is_ok() && links_by_order->size() == 15u) {
            CHECK((*links_by_order)[0].name.as_ref() == "item_15");
            CHECK((*links_by_order)[14].name.as_ref() == "item_01");
        }

        // O(log N) lookup via Soft Link `/soft_to_05` -> `/dense_grp/item_05` == 500
        auto ds5 = f.open_dataset("/soft_to_05");
        CHECK(ds5.is_ok());
        auto v5_bytes = ds5->read_all(Datatype::int32());
        CHECK(v5_bytes.is_ok() && *reinterpret_cast<const keel::i32*>(v5_bytes->data()) == 500);

        // Dense attributes on `/dense_grp` (12 f64 attributes)
        auto attr_names = dg->list_attributes();
        CHECK(attr_names.is_ok() && attr_names->size() == 12u);
        auto a11 = dg->open_attribute("attr_11");
        CHECK(a11.is_ok());
        keel::f64 a11_val = 0.0;
        CHECK(a11->read_into(Datatype::float64(), keel::MutByteRef(reinterpret_cast<keel::u8*>(&a11_val), 8u)).is_ok());
        CHECK(keel::abs(a11_val - 16.5) < 1e-12);

        // Layout v4 SingleChunk filtered (`v4_single_filt`, 4x5 = 1..20)
        auto ds_sc = f.open_dataset("/v4_single_filt");
        CHECK(ds_sc.is_ok());
        auto sc_b = ds_sc->read_all(Datatype::float64());
        CHECK(sc_b.is_ok() && sc_b->size() == 20u * sizeof(keel::f64));
        const auto* sc_v = reinterpret_cast<const keel::f64*>(sc_b->data());
        for (keel::usize i = 0u; i < 20u; ++i) CHECK(sc_v[i] == keel::as<keel::f64>(i + 1u));

        // Layout v4 Fixed Array (`v4_fixed_arr`, 8x10 = 1..80)
        auto ds_fa = f.open_dataset("/v4_fixed_arr");
        CHECK(ds_fa.is_ok());
        auto fa_b = ds_fa->read_all(Datatype::int32());
        CHECK(fa_b.is_ok() && fa_b->size() == 80u * sizeof(keel::i32));
        const auto* fa_v = reinterpret_cast<const keel::i32*>(fa_b->data());
        for (keel::usize i = 0u; i < 80u; ++i) CHECK(fa_v[i] == keel::as<keel::i32>(i + 1u));

        // Layout v4 Extensible Array (`v4_ext_arr`, 10x6 = 1..60)
        auto ds_ea = f.open_dataset("/v4_ext_arr");
        CHECK(ds_ea.is_ok());
        auto ea_b = ds_ea->read_all(Datatype::float32());
        CHECK(ea_b.is_ok() && ea_b->size() == 60u * sizeof(keel::f32));
        const auto* ea_v = reinterpret_cast<const keel::f32*>(ea_b->data());
        for (keel::usize i = 0u; i < 60u; ++i) CHECK(ea_v[i] == keel::as<keel::f32>(i + 1u));

        // Layout v4 B-tree v2 type 11 (`v4_btree2`, 7x9 = 1..63)
        auto ds_bt = f.open_dataset("/v4_btree2");
        CHECK(ds_bt.is_ok());
        auto bt_b = ds_bt->read_all(Datatype::int64());
        CHECK(bt_b.is_ok() && bt_b->size() == 63u * sizeof(keel::i64));
        const auto* bt_v = reinterpret_cast<const keel::i64*>(bt_b->data());
        for (keel::usize i = 0u; i < 63u; ++i) CHECK(bt_v[i] == keel::as<keel::i64>(i + 1u));
    }

    // 2. Verify deep_v4.h5 (Multi-level FHIB + BTIN, Multi-superblock EASB 300, Paged FADB 1200, Multi-level BT2 400)
    if (keel::fs_is_file(deep_path.as_ref())) {
        auto fd_res = File::open(deep_path.as_ref());
        CHECK(fd_res.is_ok());
        File fd = keel::move(fd_res.value());

        auto bg = fd.open_group("/big_grp");
        CHECK(bg.is_ok());
        auto bg_links = bg->list_links();
        CHECK(bg_links.is_ok() && bg_links->size() == 120u);

        // Probe specific link through multi-level BTIN -> BTLF and FHIB -> FHDB!
        auto d97 = bg->open_dataset("child_long_link_name_for_splitting_btree_and_fheap_0097");
        CHECK(d97.is_ok());
        auto d97_b = d97->read_all(Datatype::int32());
        CHECK(d97_b.is_ok() && *reinterpret_cast<const keel::i32*>(d97_b->data()) == 97);

        // Multi-superblock Extensible Array (`ea_300` -> 1..300 across inline + direct EADB + EASB!)
        auto dea = fd.open_dataset("/ea_300");
        CHECK(dea.is_ok());
        auto dea_b = dea->read_all(Datatype::int32());
        CHECK(dea_b.is_ok() && dea_b->size() == 300u * sizeof(keel::i32));
        const auto* dea_v = reinterpret_cast<const keel::i32*>(dea_b->data());
        for (keel::usize i = 0u; i < 300u; ++i) CHECK(dea_v[i] == keel::as<keel::i32>(i + 1u));

        // Paged Fixed Array (`fa_paged_1200` -> 1001..2200 across 2 pages!)
        auto dfa = fd.open_dataset("/fa_paged_1200");
        CHECK(dfa.is_ok());
        auto dfa_b = dfa->read_all(Datatype::int32());
        CHECK(dfa_b.is_ok() && dfa_b->size() == 1200u * sizeof(keel::i32));
        const auto* dfa_v = reinterpret_cast<const keel::i32*>(dfa_b->data());
        for (keel::usize i = 0u; i < 1200u; ++i) CHECK(dfa_v[i] == keel::as<keel::i32>(1001u + i));

        // Multi-level B-tree v2 type 10 (`bt2_400`, 20x20)
        auto dbt = fd.open_dataset("/bt2_400");
        CHECK(dbt.is_ok());
        auto dbt_b = dbt->read_all(Datatype::int32());
        CHECK(dbt_b.is_ok() && dbt_b->size() == 400u * sizeof(keel::i32));
        const auto* dbt_v = reinterpret_cast<const keel::i32*>(dbt_b->data());
        for (keel::usize i = 0u; i < 400u; ++i) CHECK(dbt_v[i] == keel::as<keel::i32>(i + 1u));
    }

    // 3. Verify ObjectRef & RegionRef dereferencing on refs_v18.h5!
    if (keel::fs_is_file(refs_path.as_ref())) {
        auto fr_res = File::open(refs_path.as_ref());
        CHECK(fr_res.is_ok());
        File fr = keel::move(fr_res.value());

        auto d_or = fr.open_dataset("/obj_ref");
        CHECK(d_or.is_ok());
        auto or_bytes = d_or->read_all(Datatype::object_ref());
        CHECK(or_bytes.is_ok() && or_bytes->size() == 8u);
        ObjectRef oref{keel::read_le64(or_bytes->data())};
        auto name_res = fr.get_object_name(oref.obj_addr);
        CHECK(name_res.is_ok() && name_res->as_ref() == "/target");

        auto d_rr = fr.open_dataset("/reg_ref");
        CHECK(d_rr.is_ok());
        auto rr_bytes = d_rr->read_all(Datatype::region_ref());
        CHECK(rr_bytes.is_ok() && rr_bytes->size() == 12u);
        RegionRef rref{keel::read_le64(rr_bytes->data()), keel::read_le32(rr_bytes->data() + 8u)};
        auto resolved = fr.deref_region(rref);
        CHECK(resolved.is_ok() && *resolved->space.selected_numel() == 4u);

        // Read the dereferenced 2x2 region ([1..2, 2..3] of 4x5 matrix 1..20 -> [8, 9; 13, 14]!)
        auto d_tgt = fr.deref_dataset(ObjectRef{resolved->dataset_addr});
        CHECK(d_tgt.is_ok());
        const keel::u64 m4 = 4u;
        auto msp = Dataspace::simple(keel::ArrayRef<keel::u64>(&m4, 1u));
        keel::f64 reg_vals[4] = {};
        CHECK(d_tgt->read(Datatype::float64(), *msp, resolved->space,
                          keel::MutByteRef(reinterpret_cast<keel::u8*>(reg_vals), sizeof(reg_vals)))
                  .is_ok());
        CHECK(reg_vals[0] == 8.0 && reg_vals[1] == 9.0 && reg_vals[2] == 13.0 && reg_vals[3] == 14.0);
    }

    // 3b. Verify Virtual Dataset (`vds.h5`: `/virt` assembled from `/src1` and `/src2`!)
    if (keel::fs_is_file(vds_path.as_ref())) {
        auto fvds = File::open(vds_path.as_ref());
        CHECK(fvds.is_ok());
        auto dvirt = fvds->open_dataset("/virt");
        CHECK(dvirt.is_ok());
        auto vb = dvirt->read_all(Datatype::int32());
        CHECK(vb.is_ok() && vb->size() == 8u * sizeof(keel::i32));
        const auto* vv = reinterpret_cast<const keel::i32*>(vb->data());
        for (keel::usize i = 0u; i < 8u; ++i) CHECK(vv[i] == keel::as<keel::i32>((i + 1u) * 10u));
    }

    // 4. Adversarial truncation & random byte-corruption fuzzing across latest.h5 (must NEVER crash or UB!)
    auto orig = keel::fs_read_file(lat_path.as_ref());
    CHECK(orig.is_ok());
    if (orig.is_ok()) {
        // Truncations at 25 points
        for (keel::usize step = 0u; step < 25u; ++step) {
            const keel::usize trunc_len = (orig->size() * step) / 25u;
            const keel::ByteRef slice(orig->data(), trunc_len);
            auto fz = File::open_bytes(slice);
            if (fz.is_ok()) {
                keel::discard(fz->root().list_links());
            }
        }
        // Single-byte corruptions across 60 offsets
        keel::u64 rng = 0x9E3779B97F4A7C15ULL;
        for (keel::usize trial = 0u; trial < 60u; ++trial) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            keel::Array<keel::u8> mutated = orig->clone();
            const keel::usize pos = keel::as<keel::usize>((rng >> 16u) % mutated.size());
            mutated[pos] ^= keel::as<keel::u8>(0xA5u + (trial & 0x3Fu));
            auto fz = File::open_bytes(mutated.as_ref());
            if (fz.is_ok()) {
                auto lnks = fz->root().list_links();
                if (lnks.is_ok()) {
                    for (keel::usize i = 0u; i < lnks->size(); ++i) {
                        auto ds = fz->open_dataset((*lnks)[i].name.as_ref());
                        if (ds.is_ok()) keel::discard(ds->read_all_raw());
                    }
                }
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    test_filter_pipeline_roundtrips();
    test_datatype_codec_all_classes();

    const keel::StringRef default_m1 =
        "/home/user/.gemini/antigravity/brain/b0908fe7-149b-439a-9125-e8f0caa8454e/scratch/m1_corpus";
    const keel::StringRef default_m2 =
        "/home/user/.gemini/antigravity/brain/b0908fe7-149b-439a-9125-e8f0caa8454e/scratch/m2_corpus";
    verify_matlab_m1_corpus((argc >= 2) ? keel::StringRef(argv[1]) : default_m1);
    verify_matlab_m2_corpus_and_fuzz((argc >= 3) ? keel::StringRef(argv[2]) : default_m2);

    if (g_failures == 0) {
        keel::println("All keel::hdf5 M1 read & codec tests passed.");
        return 0;
    }
    keel::eprintln("{} test failure(s).", g_failures);
    return 1;
}
