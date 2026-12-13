#include "internal/superblock.h"

#include "internal/binary_io.h"
#include "internal/checksum.h"
#include "keel/hdf5/file.h"

namespace keel::hdf5::detail {

Result<Superblock> read_superblock(const ByteReader& reader) {
    const auto sig_off = File::detect_signature(reader);
    if (!sig_off.has_value()) {
        return Error{ErrorCode::InvalidData, 0};
    }

    u8 buf[192] = {};
    const u64 avail64 = reader.size() - *sig_off;
    const usize to_read = as<usize>(min(avail64, u64{sizeof(buf)}));
    if (to_read < 28u) {
        return Error{ErrorCode::EndOfFile, 0};
    }
    KEEL_TRY(reader.read_exact(*sig_off, MutByteRef(buf, to_read)));

    BinaryCursor cur(ByteRef(buf, to_read), 8u);
    KEEL_TRY_ASSIGN(const u8 ver, cur.read_u8());

    Superblock sb{};
    sb.signature_offset = *sig_off;
    sb.version = ver;

    if (ver == 0u || ver == 1u) {
        KEEL_TRY(cur.skip(3u)); // freespace_ver, root_group_ver, reserved
        KEEL_TRY(cur.skip(1u)); // shared_header_ver
        KEEL_TRY_ASSIGN(sb.sizeof_addr, cur.read_u8());
        KEEL_TRY_ASSIGN(sb.sizeof_size, cur.read_u8());
        KEEL_TRY(cur.skip(1u)); // reserved
        if (sb.sizeof_addr != 2u && sb.sizeof_addr != 4u && sb.sizeof_addr != 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }
        if (sb.sizeof_size != 2u && sb.sizeof_size != 4u && sb.sizeof_size != 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }

        KEEL_TRY_ASSIGN(sb.group_leaf_k, cur.read_le16());
        KEEL_TRY_ASSIGN(sb.group_internal_k, cur.read_le16());
        KEEL_TRY_ASSIGN(const u32 flags32, cur.read_le32());
        sb.consistency_flags = as<u8>(flags32 & 0xFFu);

        if (ver == 1u) {
            KEEL_TRY_ASSIGN(sb.indexed_storage_k, cur.read_le16());
            KEEL_TRY(cur.skip(2u)); // reserved
        }

        KEEL_TRY_ASSIGN(sb.base_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(sb.freespace_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(sb.eoa, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(sb.driver_info_addr, cur.read_addr(sb.sizeof_addr));

        // Root Group Symbol Table Entry:
        // [sizeof_size link_name_off][sizeof_addr ohdr_addr][u32 cache_type][4B reserved][16B scratchpad]
        KEEL_TRY(cur.skip(sb.sizeof_size)); // link_name_offset in root local heap (always 0)
        KEEL_TRY_ASSIGN(sb.root_group_ohdr_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(const u32 cache_type, cur.read_le32());
        KEEL_TRY(cur.skip(4u)); // reserved

        const usize scratch_pos = cur.pos();
        KEEL_TRY_ASSIGN(const ByteRef scratch, cur.read_bytes(16u));
        keel::unused(scratch_pos);
        if (cache_type == 1u && as<usize>(sb.sizeof_addr) * 2u <= 16u) {
            BinaryCursor sc(scratch);
            KEEL_TRY_ASSIGN(sb.root_btree_addr, sc.read_addr(sb.sizeof_addr));
            KEEL_TRY_ASSIGN(sb.root_local_heap_addr, sc.read_addr(sb.sizeof_addr));
        }

        if (sb.base_addr == kUndefAddr) sb.base_addr = *sig_off;
        if (sb.root_group_ohdr_addr == kUndefAddr) return Error{ErrorCode::InvalidData, 0};
        return sb;
    }

    if (ver == 2u || ver == 3u) {
        KEEL_TRY_ASSIGN(sb.sizeof_addr, cur.read_u8());
        KEEL_TRY_ASSIGN(sb.sizeof_size, cur.read_u8());
        KEEL_TRY_ASSIGN(sb.consistency_flags, cur.read_u8());
        if (sb.sizeof_addr != 2u && sb.sizeof_addr != 4u && sb.sizeof_addr != 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }
        if (sb.sizeof_size != 2u && sb.sizeof_size != 4u && sb.sizeof_size != 8u) {
            return Error{ErrorCode::InvalidData, 0};
        }

        KEEL_TRY_ASSIGN(sb.base_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(sb.super_ext_addr, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(sb.eoa, cur.read_addr(sb.sizeof_addr));
        KEEL_TRY_ASSIGN(sb.root_group_ohdr_addr, cur.read_addr(sb.sizeof_addr));

        const usize body_len = cur.pos();
        KEEL_TRY_ASSIGN(const u32 stored_csum, cur.read_le32());
        const u32 computed_csum = lookup3_checksum(ByteRef(buf, body_len));
        if (stored_csum != computed_csum) {
            return Error{ErrorCode::VerificationFailed, 0};
        }

        if (sb.base_addr == kUndefAddr) sb.base_addr = *sig_off;
        if (sb.root_group_ohdr_addr == kUndefAddr) return Error{ErrorCode::InvalidData, 0};
        return sb;
    }

    return Error{ErrorCode::NotSupported, 0};
}

Result<Array<u8>> encode_superblock(const Superblock& sb, Allocator* alloc) {
    if (sb.sizeof_addr != 4u && sb.sizeof_addr != 8u) return Error{ErrorCode::InvalidArgument, 0};
    if (sb.sizeof_size != 4u && sb.sizeof_size != 8u) return Error{ErrorCode::InvalidArgument, 0};
    if (sb.root_group_ohdr_addr == kUndefAddr) return Error{ErrorCode::InvalidArgument, 0};

    BinaryBuilder bb(alloc);
    bb.write_bytes(ByteRef(kSignature.data(), 8u));

    if (sb.version == 0u || sb.version == 1u) {
        bb.write_u8(sb.version);
        bb.write_u8(0u); // freespace version
        bb.write_u8(0u); // root group symbol table version
        bb.write_u8(0u); // reserved
        bb.write_u8(0u); // shared header message format version
        bb.write_u8(sb.sizeof_addr);
        bb.write_u8(sb.sizeof_size);
        bb.write_u8(0u); // reserved
        bb.write_le16(sb.group_leaf_k);
        bb.write_le16(sb.group_internal_k);
        bb.write_le32(as<u32>(sb.consistency_flags));
        if (sb.version == 1u) {
            bb.write_le16(sb.indexed_storage_k);
            bb.write_le16(0u);
        }
        bb.write_addr(sb.base_addr, sb.sizeof_addr);
        bb.write_addr(sb.freespace_addr, sb.sizeof_addr);
        bb.write_addr(sb.eoa, sb.sizeof_addr);
        bb.write_addr(sb.driver_info_addr, sb.sizeof_addr);

        // Root Group Symbol Table Entry
        bb.write_len(0u, sb.sizeof_size); // link name offset 0
        bb.write_addr(sb.root_group_ohdr_addr, sb.sizeof_addr);
        const bool has_cache = (sb.root_btree_addr != kUndefAddr && sb.root_local_heap_addr != kUndefAddr);
        bb.write_le32(has_cache ? 1u : 0u);
        bb.write_le32(0u); // reserved
        if (has_cache) {
            bb.write_addr(sb.root_btree_addr, sb.sizeof_addr);
            bb.write_addr(sb.root_local_heap_addr, sb.sizeof_addr);
            if (as<usize>(sb.sizeof_addr) * 2u < 16u) {
                bb.write_zeros(16u - as<usize>(sb.sizeof_addr) * 2u);
            }
        } else {
            bb.write_zeros(16u);
        }
        return bb.take();
    }

    if (sb.version == 2u || sb.version == 3u) {
        bb.write_u8(sb.version);
        bb.write_u8(sb.sizeof_addr);
        bb.write_u8(sb.sizeof_size);
        bb.write_u8(sb.consistency_flags);
        bb.write_addr(sb.base_addr, sb.sizeof_addr);
        bb.write_addr(sb.super_ext_addr, sb.sizeof_addr);
        bb.write_addr(sb.eoa, sb.sizeof_addr);
        bb.write_addr(sb.root_group_ohdr_addr, sb.sizeof_addr);
        const u32 csum = lookup3_checksum(bb.bytes());
        bb.write_le32(csum);
        return bb.take();
    }

    return Error{ErrorCode::NotSupported, 0};
}

} // namespace keel::hdf5::detail
