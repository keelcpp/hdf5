#pragma once

#include "keel/array.h"
#include "keel/function.h"
#include "keel/hdf5/types.h"
#include "keel/result.h"
#include "keel/small_array.h"
#include "keel/string.h"

namespace keel::hdf5 {

namespace FilterId {
inline constexpr u16 kDeflate = 1u;
inline constexpr u16 kShuffle = 2u;
inline constexpr u16 kFletcher32 = 3u;
inline constexpr u16 kSzip = 4u;
inline constexpr u16 kNBit = 5u;
inline constexpr u16 kScaleOffset = 6u;
inline constexpr u16 kLz4 = 32004u;
} // namespace FilterId

namespace FilterFlags {
inline constexpr u16 kMandatory = 0x0000u;
inline constexpr u16 kOptional = 0x0001u;
} // namespace FilterFlags

enum class ScaleOffsetType : u32 {
    FloatDScale = 0u,
    FloatEScale = 1u,
    Int = 2u,
};

struct FilterSpec {
    u16 id = 0u;
    u16 flags = 0u;
    String name;
    SmallArray<u32, 8> cd_values;

    FilterSpec() noexcept = default;
    explicit FilterSpec(Allocator* alloc) noexcept : name(alloc), cd_values(alloc) {}

    [[nodiscard]] FilterSpec clone(Allocator* alloc = nullptr) const;
};

struct FilterPipeline {
    Array<FilterSpec> filters;

    FilterPipeline() noexcept = default;
    explicit FilterPipeline(Allocator* alloc) noexcept : filters(alloc) {}

    [[nodiscard]] FilterPipeline clone(Allocator* alloc = nullptr) const;
    [[nodiscard]] bool empty() const noexcept { return filters.empty(); }
    [[nodiscard]] usize size() const noexcept { return filters.size(); }

    void clear() noexcept { filters.clear(); }
    void add_deflate(u32 level = 6u);
    void add_shuffle(u32 element_bytes = 0u);
    void add_fletcher32();
    void add_nbit();
    void add_scaleoffset(ScaleOffsetType scale_type, i32 scale_factor);
    void add_lz4(u32 block_size = 0u);
    void add_custom(u16 id, u16 flags, StringRef name, ArrayRef<u32> cd_values);
};

// Pluggable filter callback signature (for user-registered HDF5 filters >= 256).
// `reverse == true` indicates decompression (read path); `reverse == false` indicates compression (write path).
using CustomFilterFn = Function<Result<Array<u8>>(bool reverse, u16 flags, ArrayRef<u32> cd_values, ByteRef input,
                                                  Allocator* alloc)>;

class FilterRegistry {
public:
    FilterRegistry() noexcept = default;
    explicit FilterRegistry(Allocator* alloc) noexcept : m_entries(alloc ? alloc : default_allocator()) {}

    [[nodiscard]] Error register_filter(u16 id, StringRef name, CustomFilterFn fn);
    [[nodiscard]] bool unregister_filter(u16 id) noexcept;
    [[nodiscard]] bool is_available(u16 id) const noexcept;

    struct Entry {
        u16 id = 0u;
        String name;
        CustomFilterFn fn;

        Entry() noexcept = default;
        explicit Entry(Allocator* alloc) noexcept : name(alloc), fn(alloc) {}
    };

    [[nodiscard]] ArrayRef<Entry> entries() const noexcept KEEL_LIFETIMEBOUND { return m_entries.as_ref(); }

private:
    Array<Entry> m_entries;
};

// Returns true if `id` is natively implemented by keel::hdf5 (Deflate, Shuffle, Fletcher32, NBit, ScaleOffset, LZ4).
[[nodiscard]] constexpr bool is_builtin_filter_available(u16 id) noexcept {
    return id == FilterId::kDeflate || id == FilterId::kShuffle || id == FilterId::kFletcher32 ||
           id == FilterId::kNBit || id == FilterId::kScaleOffset || id == FilterId::kLz4;
}

} // namespace keel::hdf5
