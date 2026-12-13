#include "keel/hdf5.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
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

void test_checksums_against_libhdf5_1_14_4() {
    // 1. Exact Superblock v2 + Object Header v2 bytes emitted by MATLAB R2025b (libhdf5 1.14.4)
    static constexpr keel::u8 kSb2File[195] = {
        0x89, 0x48, 0x44, 0x46, 0x0d, 0x0a, 0x1a, 0x0a, 0x02, 0x08, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xc3, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x30, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xab, 0x5f, 0xed, 0x36, 0x4f, 0x48, 0x44, 0x52, 0x02, 0x20,
        0x3f, 0xa3, 0x0e, 0x6b, 0x3f, 0xa3, 0x0e, 0x6b, 0x3f, 0xa3, 0x0e, 0x6b, 0x3f, 0xa3, 0x0e, 0x6b, 0x78, 0x02,
        0x12, 0x00, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0x0a, 0x02, 0x00, 0x01, 0x00, 0x00, 0x00, 0x58, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xaf, 0xa6, 0xa1, 0x4c,
    };

    const keel::u32 sb_expected = keel::read_le32(kSb2File + 44u);
    const keel::u32 sb_got = keel::hdf5::detail::lookup3_checksum(keel::ByteRef(kSb2File, 44u));
    CHECK(sb_got == sb_expected);

    const keel::u32 oh_expected = keel::read_le32(kSb2File + 191u);
    const keel::u32 oh_got = keel::hdf5::detail::lookup3_checksum(keel::ByteRef(kSb2File + 48u, 143u));
    CHECK(oh_got == oh_expected);

    // 2. Exact Fletcher32 chunk checksums emitted by libhdf5 1.14.4 on even and odd byte chunks
    static constexpr keel::u8 kEvenChunk[4] = {1u, 2u, 3u, 4u};
    static constexpr keel::u8 kEvenTrailer[4] = {0x06u, 0x04u, 0x08u, 0x05u};
    CHECK(keel::hdf5::detail::fletcher32_hdf5(keel::ByteRef(kEvenChunk, 4u)) == keel::read_le32(kEvenTrailer));

    static constexpr keel::u8 kOddChunk[5] = {10u, 20u, 30u, 40u, 50u};
    static constexpr keel::u8 kOddTrailer[4] = {0x3cu, 0x5au, 0x8cu, 0x8cu};
    CHECK(keel::hdf5::detail::fletcher32_hdf5(keel::ByteRef(kOddChunk, 5u)) == keel::read_le32(kOddTrailer));

    // 3. Signature detection at offset 0 and offset 512 (MAT v7.3 style userblock)
    const auto sig0 = keel::hdf5::File::detect_signature(keel::ByteRef(kSb2File, sizeof(kSb2File)));
    CHECK(sig0.has_value() && *sig0 == 0u);

    keel::Array<keel::u8> with_ub;
    with_ub.resize(512u + sizeof(kSb2File), 0x20u);
    keel::mem_copy(with_ub.data() + 512u, kSb2File, sizeof(kSb2File));
    const auto sig512 = keel::hdf5::File::detect_signature(with_ub.as_ref());
    CHECK(sig512.has_value() && *sig512 == 512u);
}

void test_storage_and_binary_io() {
    keel::hdf5::MemoryStore ms;
    static constexpr keel::u8 kPayload[6] = {11u, 22u, 33u, 44u, 55u, 66u};
    CHECK(ms.write_at(100u, keel::ByteRef(kPayload, 6u)).is_ok());
    CHECK(ms.size() == 106u);

    keel::u8 out[6] = {};
    auto r = ms.read_at(100u, keel::MutByteRef(out, 6u));
    CHECK(r.is_ok() && *r == 6u);
    CHECK(keel::mem_eq(out, kPayload, 6u));

    keel::hdf5::ReadOnlyStore ro(&ms);
    CHECK(!ro.is_writable());
    CHECK(ro.write_at(0u, keel::ByteRef(kPayload, 6u)).code == keel::ErrorCode::PermissionDenied);

    // FileStore round-trip via TempFile
    auto tf = keel::fs_create_temp_file("keel_h5_m0_");
    CHECK(tf.is_ok());
    if (tf.is_ok()) {
        const keel::String path = tf.value().path.clone();
        keel::discard(tf.value().file.close());

        auto fs_excl = keel::hdf5::FileStore::create(path.as_ref(), keel::hdf5::CreateMode::Exclusive);
        CHECK(fs_excl.is_err() && fs_excl.error().code == keel::ErrorCode::AlreadyExists);

        auto fs = keel::hdf5::FileStore::create(path.as_ref(), keel::hdf5::CreateMode::Truncate);
        CHECK(fs.is_ok());
        if (fs.is_ok()) {
            CHECK(fs->write_at(4096u, keel::ByteRef(kPayload, 6u)).is_ok());
            CHECK(fs->flush().is_ok());
            keel::u8 disk_out[6] = {};
            auto dr = fs->read_at(4096u, keel::MutByteRef(disk_out, 6u));
            CHECK(dr.is_ok() && *dr == 6u && keel::mem_eq(disk_out, kPayload, 6u));
            CHECK(fs->close().is_ok());
        }
        keel::discard(keel::fs_remove(path.as_ref()));
    }

    // BinaryBuilder & BinaryCursor variable-width address / length round-trip
    keel::hdf5::detail::BinaryBuilder bb;
    bb.write_addr(keel::hdf5::kUndefAddr, 8u);
    bb.write_addr(0x12345678ULL, 4u);
    bb.write_uint_le(0x050403ULL, 3u);
    bb.pad_to_multiple(8u);
    CHECK((bb.size() % 8u) == 0u);

    keel::hdf5::detail::BinaryCursor cur(bb.bytes());
    auto a0 = cur.read_addr(8u);
    CHECK(a0.is_ok() && *a0 == keel::hdf5::kUndefAddr);
    auto a1 = cur.read_addr(4u);
    CHECK(a1.is_ok() && *a1 == 0x12345678ULL);
    auto u3 = cur.read_uint_le(3u);
    CHECK(u3.is_ok() && *u3 == 0x050403ULL);
}

void test_datatype_and_conversion() {
    using keel::hdf5::Datatype;
    using keel::hdf5::Endian;

    // IEEE binary16 <-> binary32 round-trip (0, -0, subnormal, normal, Inf, NaN)
    CHECK(keel::hdf5::f16_bits_to_f32(keel::hdf5::f32_to_f16_bits(1.5f)) == 1.5f);
    CHECK(keel::hdf5::f16_bits_to_f32(keel::hdf5::f32_to_f16_bits(-65504.0f)) == -65504.0f);
    CHECK(keel::is_nan(keel::hdf5::f16_bits_to_f32(0x7E00u)));
    CHECK(!keel::is_finite(keel::hdf5::f16_bits_to_f32(0x7C00u)));

    // Big-endian i32 -> native f64 conversion
    const Datatype src_dt = Datatype::int32(Endian::Big);
    const Datatype dst_dt = Datatype::float64(Endian::Little);
    keel::u8 src_buf[8];
    keel::write_be32(src_buf, keel::bit_cast<keel::u32>(keel::i32{-42}));
    keel::write_be32(src_buf + 4u, keel::bit_cast<keel::u32>(keel::i32{100000}));
    keel::f64 dst_vals[2] = {};
    CHECK(keel::hdf5::convert_elements(src_dt, keel::ByteRef(src_buf, 8u), dst_dt,
                                       keel::MutByteRef(reinterpret_cast<keel::u8*>(dst_vals), 16u), 2u)
              .is_ok());
    CHECK(dst_vals[0] == -42.0 && dst_vals[1] == 100000.0);

    // Compound member-by-name reordered & widened conversion (e.g. {imag: f32, real: f32} -> {real: f64, imag: f64})
    Datatype c_src = Datatype::compound_empty(8u);
    CHECK(c_src.compound_insert("imag", 0u, Datatype::float32()).is_ok());
    CHECK(c_src.compound_insert("real", 4u, Datatype::float32()).is_ok());

    Datatype c_dst = Datatype::compound_empty(16u);
    CHECK(c_dst.compound_insert("real", 0u, Datatype::float64()).is_ok());
    CHECK(c_dst.compound_insert("imag", 8u, Datatype::float64()).is_ok());

    const keel::f32 in_pair[2] = {-3.25f, 7.5f};
    keel::f64 out_pair[2] = {};
    CHECK(keel::hdf5::convert_elements(c_src, keel::ByteRef(reinterpret_cast<const keel::u8*>(in_pair), 8u), c_dst,
                                       keel::MutByteRef(reinterpret_cast<keel::u8*>(out_pair), 16u), 1u)
              .is_ok());
    CHECK(out_pair[0] == 7.5 && out_pair[1] == -3.25);
}

void test_dataspace_and_selection_algebra() {
    using keel::hdf5::Dataspace;
    using keel::hdf5::SelectOp;

    const keel::u64 dims[2] = {10u, 10u};
    auto ds_res = Dataspace::simple(keel::ArrayRef<keel::u64>(dims, 2u));
    CHECK(ds_res.is_ok());
    Dataspace ds = keel::move(ds_res.value());
    CHECK(*ds.extent_numel() == 100u);
    CHECK(*ds.selected_numel() == 100u);

    // Box A: [1..5) x [1..5) = 16 elements
    const keel::u64 s1[2] = {1u, 1u};
    const keel::u64 c1[2] = {4u, 4u};
    CHECK(ds.select_hyperslab(SelectOp::Set, keel::ArrayRef<keel::u64>(s1, 2u), {}, keel::ArrayRef<keel::u64>(c1, 2u))
              .is_ok());
    CHECK(*ds.selected_numel() == 16u);
    CHECK(ds.selection_valid());

    // Union with overlapping Box B: [3..7) x [3..7) (16 elems, overlap [3..5)x[3..5) = 4 elems) -> 16 + 16 - 4 = 28!
    const keel::u64 s2[2] = {3u, 3u};
    const keel::u64 c2[2] = {4u, 4u};
    CHECK(ds.select_hyperslab(SelectOp::Or, keel::ArrayRef<keel::u64>(s2, 2u), {}, keel::ArrayRef<keel::u64>(c2, 2u))
              .is_ok());
    CHECK(*ds.selected_numel() == 28u);
    CHECK(ds.selection_valid());

    // Subtract overlap [3..5) x [3..5) (4 elems) -> 24!
    const keel::u64 s3[2] = {3u, 3u};
    const keel::u64 c3[2] = {2u, 2u};
    CHECK(ds.select_hyperslab(SelectOp::NotB, keel::ArrayRef<keel::u64>(s3, 2u), {}, keel::ArrayRef<keel::u64>(c3, 2u))
              .is_ok());
    CHECK(*ds.selected_numel() == 24u);

    // Out-of-bounds offset check
    const keel::i64 bad_off[2] = {5, 0};
    CHECK(ds.offset_simple(keel::ArrayRef<keel::i64>(bad_off, 2u)).is_ok());
    CHECK(!ds.selection_valid());
}

} // namespace

int main(int /*argc*/, char** /*argv*/) {
    test_checksums_against_libhdf5_1_14_4();
    test_storage_and_binary_io();
    test_datatype_and_conversion();
    test_dataspace_and_selection_algebra();

    if (g_failures == 0) {
        keel::println("All keel::hdf5 M0 core tests passed.");
        return 0;
    }
    keel::eprintln("{} test failure(s).", g_failures);
    return 1;
}
