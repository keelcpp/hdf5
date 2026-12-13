#include "keel/hdf5/storage.h"

#include "internal/binary_io.h"
#include "keel/fs.h"

namespace keel::hdf5 {

// ============================================================================
// MemoryStore
// ============================================================================

Result<usize> MemoryStore::read_at(u64 offset, MutByteRef buf) const noexcept {
    if (buf.empty() || offset >= as<u64>(m_buf.size())) return usize{0u};
    const usize off = as<usize>(offset);
    const usize avail = m_buf.size() - off;
    const usize n = (buf.size() < avail) ? buf.size() : avail;
    mem_copy(buf.data(), m_buf.data() + off, n);
    return n;
}

Error MemoryStore::write_at(u64 offset, ByteRef data) noexcept {
    if (data.empty()) return Error::ok();
    u64 end_u64 = 0u;
    if (!detail::add_u64(offset, as<u64>(data.size()), end_u64)) {
        return Error{ErrorCode::Overflow, 0};
    }
    if (end_u64 > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    const usize end_pos = as<usize>(end_u64);
    if (end_pos > m_buf.size()) {
        m_buf.resize(end_pos, 0u);
    }
    mem_copy(m_buf.data() + as<usize>(offset), data.data(), data.size());
    return Error::ok();
}

Error MemoryStore::truncate(u64 new_size) noexcept {
    if (new_size > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    m_buf.resize(as<usize>(new_size), 0u);
    return Error::ok();
}

Error MemoryStore::preallocate(u64 total_bytes) noexcept {
    if (total_bytes > as<u64>(Limits<usize>::kMax)) {
        return Error{ErrorCode::OutOfRange, 0};
    }
    if (as<usize>(total_bytes) > m_buf.capacity()) {
        m_buf.reserve(as<usize>(total_bytes));
    }
    return Error::ok();
}

// ============================================================================
// FileStore
// ============================================================================

FileStore::FileStore(FileStore&& other) noexcept
    : m_file(keel::move(other.m_file)), m_size(other.m_size), m_writable(other.m_writable) {
    other.m_size = 0u;
    other.m_writable = false;
}

FileStore& FileStore::operator=(FileStore&& other) noexcept {
    if (this != &other) {
        keel::discard(m_file.close());
        m_file = keel::move(other.m_file);
        m_size = other.m_size;
        m_writable = other.m_writable;
        other.m_size = 0u;
        other.m_writable = false;
    }
    return *this;
}

Result<FileStore> FileStore::open(StringRef path, OpenMode mode) noexcept {
    if (!fs_is_file(path)) {
        return Error{ErrorCode::NotFound, 0};
    }
    const FileMode fm = (mode == OpenMode::ReadWrite) ? FileMode::ReadWrite : FileMode::Read;
    KEEL_TRY_ASSIGN(keel::File f, keel::File::open(path, fm));
    KEEL_TRY_ASSIGN(const i64 sz, f.size());
    if (sz < 0) {
        return Error{ErrorCode::IoError, 0};
    }
    return FileStore(keel::move(f), as<u64>(sz), mode == OpenMode::ReadWrite);
}

Result<FileStore> FileStore::create(StringRef path, CreateMode mode) noexcept {
    if (mode == CreateMode::Exclusive && fs_exists(path)) {
        return Error{ErrorCode::AlreadyExists, 0};
    }
    // Truncate or create empty file first, then open with ReadWrite so both pread and pwrite succeed.
    KEEL_TRY(fs_write_file(path, ByteRef{}));
    KEEL_TRY_ASSIGN(keel::File f, keel::File::open(path, FileMode::ReadWrite));
    return FileStore(keel::move(f), 0u, true);
}

Result<usize> FileStore::read_at(u64 offset, MutByteRef buf) const noexcept {
    if (!m_file.is_open()) return Error{ErrorCode::InvalidArgument, 0};
    if (buf.empty() || offset >= m_size) return usize{0u};

    usize total = 0u;
    while (total < buf.size()) {
        const u64 cur_off = offset + as<u64>(total);
        if (cur_off >= m_size) break;
        const u64 rem_file = m_size - cur_off;
        const usize chunk =
            (as<u64>(buf.size() - total) < rem_file) ? (buf.size() - total) : as<usize>(rem_file);
        KEEL_TRY_ASSIGN(const usize got, m_file.pread(cur_off, MutByteRef(buf.data() + total, chunk)));
        if (got == 0u) break;
        total += got;
    }
    return total;
}

Error FileStore::write_at(u64 offset, ByteRef data) noexcept {
    if (!m_writable || !m_file.is_open()) return Error{ErrorCode::PermissionDenied, 0};
    if (data.empty()) return Error::ok();

    u64 end_off = 0u;
    if (!detail::add_u64(offset, as<u64>(data.size()), end_off)) {
        return Error{ErrorCode::Overflow, 0};
    }

    usize total = 0u;
    while (total < data.size()) {
        const u64 cur_off = offset + as<u64>(total);
        KEEL_TRY_ASSIGN(const usize put,
                        m_file.pwrite(cur_off, ByteRef(data.data() + total, data.size() - total)));
        if (put == 0u) return Error{ErrorCode::IoError, 0};
        total += put;
    }
    if (end_off > m_size) {
        m_size = end_off;
    }
    return Error::ok();
}

Error FileStore::truncate(u64 new_size) noexcept {
    if (!m_writable || !m_file.is_open()) return Error{ErrorCode::PermissionDenied, 0};
    KEEL_TRY(m_file.resize(new_size));
    m_size = new_size;
    return Error::ok();
}

Error FileStore::preallocate(u64 total_bytes) noexcept {
    if (!m_writable || !m_file.is_open()) return Error{ErrorCode::PermissionDenied, 0};
    return m_file.preallocate(total_bytes);
}

Error FileStore::flush() noexcept {
    if (!m_file.is_open()) return Error{ErrorCode::InvalidArgument, 0};
    if (!m_writable) return Error::ok();
    return m_file.flush();
}

Error FileStore::close() noexcept {
    m_size = 0u;
    m_writable = false;
    return m_file.close();
}

} // namespace keel::hdf5
