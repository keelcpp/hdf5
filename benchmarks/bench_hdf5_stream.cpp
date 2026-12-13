#include "keel/algo.h"
#include "keel/format.h"
#include "keel/fs.h"
#include "keel/hdf5.h"
#include "keel/time.h"

namespace {

void run_stream_case(keel::StringRef label, keel::StringRef file_path, keel::u64 frame_count, bool use_shuffle_lz4) {
    using namespace keel::hdf5;

    constexpr keel::usize kH = 1024u;
    constexpr keel::usize kW = 1024u;
    constexpr keel::usize kPixels = kH * kW;
    constexpr keel::usize kFrameBytes = kPixels * sizeof(keel::u16); // 2 MiB/frame

    // Realistic synthetic 12-bit scientific CMOS gradient + sensor noise pattern
    keel::Array<keel::u16> frame;
    frame.resize(kPixels);
    for (keel::usize r = 0u; r < kH; ++r) {
        for (keel::usize c = 0u; c < kW; ++c) {
            const keel::u32 grad = keel::as<keel::u32>((r * 3u + c * 2u) & 0x0FFFu);
            const keel::u32 ripple = keel::as<keel::u32>(((r ^ c) * 5u) & 0x001Fu);
            frame[r * kW + c] = keel::as<keel::u16>((grad + ripple) & 0x0FFFu);
        }
    }

    keel::Array<keel::u64> lat_ns;
    lat_ns.resize(keel::as<keel::usize>(frame_count));

    FileCreateProps fcpl{};
    FileAccessProps fapl{};
    fapl.prealloc_window_bytes = 256ULL * 1024ULL * 1024ULL; // 256 MiB rolling preallocation

    auto fc = File::create(file_path, CreateMode::Truncate, fcpl, fapl);
    if (fc.is_err()) {
        keel::println("Failed to create benchmark file: {}", file_path);
        return;
    }
    File f = keel::move(fc.value());

    const keel::u64 sdims[2] = {kH, kW};
    StreamDatasetSpec img_spec{};
    img_spec.set_slice_dims(keel::ArrayRef<const keel::u64>(sdims, 2u));
    img_spec.records_per_chunk = 1u;
    img_spec.checkpoint_every_chunks = 100u; // Crash-atomic SWMR checkpoint every 1 second @ 100 fps
    if (use_shuffle_lz4) {
        img_spec.filters.add_shuffle();
        img_spec.filters.add_lz4();
    }

    StreamDatasetSpec ts_spec{};
    ts_spec.records_per_chunk = 100u;
    ts_spec.checkpoint_every_chunks = 1u;

    auto w_img = f.create_stream_dataset("/frames", Datatype::uint16(), img_spec);
    auto w_ts = f.create_stream_dataset("/timestamps_ns", Datatype::uint64(), ts_spec);
    if (w_img.is_err() || w_ts.is_err()) {
        keel::println("Failed to create stream datasets");
        return;
    }

    const keel::ByteRef frame_ref(reinterpret_cast<const keel::u8*>(frame.data()), kFrameBytes);
    const keel::u64 t_total_start = keel::monotonic_ns();

    for (keel::u64 n = 0u; n < frame_count; ++n) {
        frame[keel::as<keel::usize>(n & 1023u)] = keel::as<keel::u16>(n & 0x0FFFu);
        const keel::u64 ts = 1700000000000000000ULL + n * 10000000ULL;

        const keel::u64 t0 = keel::monotonic_ns();
        keel::discard(w_img->append_raw(frame_ref, 1u));
        keel::discard(w_ts->append_elements<keel::u64>(keel::ArrayRef<const keel::u64>(&ts, 1u), 1u));
        const keel::u64 t1 = keel::monotonic_ns();
        lat_ns[keel::as<keel::usize>(n)] = t1 - t0;
    }

    keel::discard(w_img->close());
    keel::discard(w_ts->close());
    const keel::u64 file_bytes = f.info().eoa;
    keel::discard(f.close());
    const keel::u64 t_total_end = keel::monotonic_ns();

    keel::sort(lat_ns.as_mut_ref());
    const keel::f64 elapsed_s = keel::as<keel::f64>(t_total_end - t_total_start) * 1e-9;
    const keel::f64 total_raw_mib =
        keel::as<keel::f64>(frame_count * kFrameBytes) / (1024.0 * 1024.0);
    const keel::f64 disk_mib = keel::as<keel::f64>(file_bytes) / (1024.0 * 1024.0);
    const keel::f64 fps = keel::as<keel::f64>(frame_count) / elapsed_s;
    const keel::f64 mib_per_s = total_raw_mib / elapsed_s;

    const keel::usize n_sz = lat_ns.size();
    const keel::f64 p50_ms = keel::as<keel::f64>(lat_ns[n_sz / 2u]) * 1e-6;
    const keel::f64 p99_ms = keel::as<keel::f64>(lat_ns[(n_sz * 99u) / 100u]) * 1e-6;
    const keel::f64 max_ms = keel::as<keel::f64>(lat_ns[n_sz - 1u]) * 1e-6;

    keel::println(
        "[{}] {} frames (1024x1024x16b = {:.1f} MiB -> {:.1f} MiB on disk): {:.1f} fps ({:.1f} MiB/s) | frame latency p50={:.3f} ms, p99={:.3f} ms, max={:.3f} ms",
        label, frame_count, total_raw_mib, disk_mib, fps, mib_per_s, p50_ms, p99_ms, max_ms);

    keel::discard(keel::fs_remove(file_path));
}

} // namespace

int main(int argc, char** argv) {
    keel::u64 nframes = 300u; // 300 frames = 600 MiB (3 seconds @ 100 fps)
    if (argc > 1 && argv[1] != nullptr) {
        keel::u64 parsed = 0u;
        const keel::StringRef s(argv[1]);
        for (keel::usize i = 0u; i < s.size(); ++i) {
            if (s[i] >= '0' && s[i] <= '9') parsed = parsed * 10u + keel::as<keel::u64>(s[i] - '0');
        }
        if (parsed > 0u) nframes = parsed;
    }

    auto td = keel::fs_temp_dir();
    const keel::PathBuf dir = td.is_ok() ? keel::path_join_buf(td->as_ref(), "keel_hdf5_bench")
                                         : keel::PathBuf::from(".");
    keel::discard(keel::fs_create_dirs(dir.as_ref()));

    const keel::PathBuf p_raw = keel::path_join_buf(dir.as_ref(), "stream_raw.h5");
    const keel::PathBuf p_lz4 = keel::path_join_buf(dir.as_ref(), "stream_shuffle_lz4.h5");

    run_stream_case("Uncompressed Raw", p_raw.as_ref(), nframes, false);
    run_stream_case("Shuffle + LZ4   ", p_lz4.as_ref(), nframes, true);

    keel::discard(keel::fs_remove_all(dir.as_ref()));
    return 0;
}
