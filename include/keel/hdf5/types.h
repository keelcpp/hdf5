#pragma once

#include "keel/core.h"
#include "keel/error.h"
#include "keel/ref.h"
#include "keel/static_array.h"
#include "keel/string.h"

namespace keel::hdf5 {

using Addr = u64;

inline constexpr Addr kUndefAddr = Limits<u64>::kMax;
inline constexpr u64 kUnlimitedDim = Limits<u64>::kMax;
inline constexpr usize kMaxRank = 32u;

inline constexpr StaticArray<u8, 8> kSignature{0x89u, 0x48u, 0x44u, 0x46u, 0x0Du, 0x0Au, 0x1Au, 0x0Au};

// 0 = no artificial ceiling (bounded by file size, address space, and allocator).
// Callers reading untrusted external inputs may set explicit limits in `FileAccessProps`.
inline constexpr usize kDefaultMaxDecompressBytes = 0u;
inline constexpr usize kDefaultMaxNestingDepth = 128u;
inline constexpr usize kDefaultMaxSoftLinkDepth = 32u;
inline constexpr usize kDefaultMaxChunks = 0u;
inline constexpr usize kDefaultChunkCacheBytes = 0u;
inline constexpr usize kDefaultChunkCacheSlots = 521u;

enum class LibVer : u8 {
    Earliest = 0, // Superblock v0, OH v1, Symbol Table groups, v3 chunked B-tree v1
    V18 = 1,      // HDF5 1.8: Superblock v2, OH v2, Compact/Dense links & attrs
    V110 = 2,     // HDF5 1.10: Superblock v3, Layout v4 (Single/Implicit/FA/EA/BT2), VDS
    V112 = 3,     // HDF5 1.12
    V114 = 4,     // HDF5 1.14
    Latest = V114,
};

enum class OpenMode : u8 {
    ReadOnly = 0,
    ReadWrite = 1,
};

enum class CreateMode : u8 {
    Truncate = 0,  // H5F_ACC_TRUNC: overwrite existing file
    Exclusive = 1, // H5F_ACC_EXCL: fail with AlreadyExists if file exists
};

enum class Endian : u8 {
    Little = 0,
    Big = 1,
    Vax = 2,
};

[[nodiscard]] constexpr Endian native_endian() noexcept {
#if defined(__BYTE_ORDER__) && (__BYTE_ORDER__ == __ORDER_BIG_ENDIAN__)
    return Endian::Big;
#else
    return Endian::Little;
#endif
}

enum class CharEncoding : u8 {
    Ascii = 0,
    Utf8 = 1,
};

enum class StringPad : u8 {
    NullTerm = 0,
    NullPad = 1,
    SpacePad = 2,
};

enum class SpaceClass : u8 {
    Scalar = 0,
    Simple = 1,
    Null = 2,
};

enum class TypeClass : u8 {
    FixedPoint = 0,
    FloatingPoint = 1,
    Time = 2,
    String = 3,
    Bitfield = 4,
    Opaque = 5,
    Compound = 6,
    Reference = 7,
    Enum = 8,
    VarLen = 9,
    Array = 10,
};

enum class LayoutClass : u8 {
    Compact = 0,
    Contiguous = 1,
    Chunked = 2,
    Virtual = 3,
};

enum class ChunkIndexType : u8 {
    BTreeV1 = 0,        // Layout v3 standard 1.6/1.8 chunk B-tree
    SingleChunk = 1,    // Layout v4 idx_type 1
    Implicit = 2,       // Layout v4 idx_type 2
    FixedArray = 3,     // Layout v4 idx_type 3
    ExtensibleArray = 4,// Layout v4 idx_type 4
    BTreeV2 = 5,        // Layout v4 idx_type 5
};

enum class LinkType : u8 {
    Hard = 0,
    Soft = 1,
    External = 64,
};

enum class ObjectType : u8 {
    Unknown = 0,
    Group = 1,
    Dataset = 2,
    CommittedDatatype = 3,
};

enum class SelectOp : u8 {
    Set = 0,
    Or = 1,
    And = 2,
    Xor = 3,
    NotB = 4,
    NotA = 5,
    Append = 6,
    Prepend = 7,
};

enum class IndexField : u8 {
    Name = 0,
    CreationOrder = 1,
};

enum class IterOrder : u8 {
    Increasing = 0,
    Decreasing = 1,
    Native = 2,
};

enum class FillTime : u8 {
    Alloc = 0,
    Never = 1,
    IfSet = 2,
};

enum class AllocTime : u8 {
    Default = 0,
    Early = 1,
    Late = 2,
    Incr = 3,
};

enum class RefType : u8 {
    Object1 = 0,        // Classic 8-byte (sizeof_addr) H5R_OBJECT1 address
    DatasetRegion1 = 1, // Classic 12-byte Global Heap ID H5R_DATASET_REGION1
    Object2 = 2,        // HDF5 1.12+ H5R_OBJECT2
    DatasetRegion2 = 3, // HDF5 1.12+ H5R_DATASET_REGION2
    Attr = 4,           // HDF5 1.12+ H5R_ATTR
};

// Optional rich diagnostic entry for low-level H5E stack reporting without global state.
struct ErrorEntry {
    ErrorCode code = ErrorCode::Ok;
    u64 file_offset = kUndefAddr;
    SmallString<96> context;

    ErrorEntry() noexcept = default;
    explicit ErrorEntry(Allocator* alloc) noexcept : context(alloc) {}
};

} // namespace keel::hdf5
