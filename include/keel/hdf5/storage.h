#pragma once

#include "keel/array.h"
#include "keel/hdf5/types.h"
#include "keel/io.h"
#include "keel/result.h"

namespace keel::hdf5 {

// Random-access storage interface supporting >4 GiB offsets on all platforms.
// Read-only stores return ErrorCode::PermissionDenied on mutating operations.
class ReadWriteStore : public ByteReader {
public:
    ~ReadWriteStore() noexcept override = default;

    [[nodiscard]] virtual bool is_writable() const noexcept = 0;

    // Writes exactly `data.size()` bytes starting at `offset`, extending the backing store if needed.
    [[nodiscard]] virtual Error write_at(u64 offset, ByteRef data) noexcept = 0;

    // Resizes the store to `new_size` bytes (zero-filling on growth when backed by memory).
    [[nodiscard]] virtual Error truncate(u64 new_size) noexcept = 0;

    // Optional hint to reserve `total_bytes` of backing capacity ahead of sequential writes without changing `size()`.
    [[nodiscard]] virtual Error preallocate(u64 /*total_bytes*/) noexcept { return Error::ok(); }

    // Flushes any buffered writes to the underlying storage medium.
    [[nodiscard]] virtual Error flush() noexcept = 0;
};

// Non-owning read-only adapter over any `keel::ByteReader` (`FileReader`, `MemoryReader`, VFS reader).
class ReadOnlyStore final : public ReadWriteStore {
public:
    constexpr ReadOnlyStore() noexcept = default;
    constexpr explicit ReadOnlyStore(const ByteReader* reader) noexcept : m_reader(reader) {}

    [[nodiscard]] u64 size() const noexcept override { return m_reader ? m_reader->size() : 0u; }

    [[nodiscard]] Result<usize> read_at(u64 offset, MutByteRef buf) const noexcept override {
        if (!m_reader) return Error{ErrorCode::InvalidArgument, 0};
        return m_reader->read_at(offset, buf);
    }

    [[nodiscard]] ByteRef contiguous_view() const noexcept override {
        return m_reader ? m_reader->contiguous_view() : ByteRef{};
    }

    [[nodiscard]] bool is_writable() const noexcept override { return false; }

    [[nodiscard]] Error write_at(u64 /*offset*/, ByteRef /*data*/) noexcept override {
        return Error{ErrorCode::PermissionDenied, 0};
    }

    [[nodiscard]] Error truncate(u64 /*new_size*/) noexcept override {
        return Error{ErrorCode::PermissionDenied, 0};
    }

    [[nodiscard]] Error flush() noexcept override { return Error::ok(); }

private:
    const ByteReader* m_reader = nullptr;
};

// Growable in-memory `ReadWriteStore` backed by `keel::Array<u8>` (ideal for WASM, VFS, and unit tests).
class MemoryStore final : public ReadWriteStore {
public:
    explicit MemoryStore(Allocator* alloc = nullptr) noexcept : m_buf(alloc ? alloc : default_allocator()) {}
    explicit MemoryStore(Array<u8> initial) noexcept : m_buf(keel::move(initial)) {}

    MemoryStore(const MemoryStore&) = delete;
    MemoryStore& operator=(const MemoryStore&) = delete;
    MemoryStore(MemoryStore&&) noexcept = default;
    MemoryStore& operator=(MemoryStore&&) noexcept = default;
    ~MemoryStore() noexcept override = default;

    [[nodiscard]] u64 size() const noexcept override { return as<u64>(m_buf.size()); }
    [[nodiscard]] Result<usize> read_at(u64 offset, MutByteRef buf) const noexcept override;
    [[nodiscard]] ByteRef contiguous_view() const noexcept override { return m_buf.as_ref(); }

    [[nodiscard]] bool is_writable() const noexcept override { return true; }
    [[nodiscard]] Error write_at(u64 offset, ByteRef data) noexcept override;
    [[nodiscard]] Error truncate(u64 new_size) noexcept override;
    [[nodiscard]] Error preallocate(u64 total_bytes) noexcept override;
    [[nodiscard]] Error flush() noexcept override { return Error::ok(); }

    [[nodiscard]] ByteRef bytes() const noexcept KEEL_LIFETIMEBOUND { return m_buf.as_ref(); }
    [[nodiscard]] Array<u8> take_bytes() noexcept { return keel::move(m_buf); }

private:
    Array<u8> m_buf;
};

// OS-file-backed `ReadWriteStore` using positional `pread` / `pwrite` for multi-gigabyte HDF5 files.
class FileStore final : public ReadWriteStore {
public:
    FileStore() noexcept = default;
    FileStore(const FileStore&) = delete;
    FileStore& operator=(const FileStore&) = delete;
    FileStore(FileStore&& other) noexcept;
    FileStore& operator=(FileStore&& other) noexcept;
    ~FileStore() noexcept override = default;

    [[nodiscard]] static Result<FileStore> open(StringRef path, OpenMode mode) noexcept;
    [[nodiscard]] static Result<FileStore> create(StringRef path, CreateMode mode) noexcept;

    [[nodiscard]] bool is_open() const noexcept { return m_file.is_open(); }
    [[nodiscard]] u64 size() const noexcept override { return m_size; }
    [[nodiscard]] Result<usize> read_at(u64 offset, MutByteRef buf) const noexcept override;

    [[nodiscard]] bool is_writable() const noexcept override { return m_writable; }
    [[nodiscard]] Error write_at(u64 offset, ByteRef data) noexcept override;
    [[nodiscard]] Error truncate(u64 new_size) noexcept override;
    [[nodiscard]] Error preallocate(u64 total_bytes) noexcept override;
    [[nodiscard]] Error flush() noexcept override;
    [[nodiscard]] Error close() noexcept;

private:
    FileStore(File&& file, u64 initial_size, bool writable) noexcept
        : m_file(keel::move(file)), m_size(initial_size), m_writable(writable) {}

    File m_file;
    u64 m_size = 0u;
    bool m_writable = false;
};

} // namespace keel::hdf5
