#pragma once

#include "keel/array.h"
#include "keel/hdf5/types.h"
#include "keel/optional.h"
#include "keel/result.h"
#include "keel/small_array.h"

namespace keel::hdf5 {

enum class SelectionKind : u8 {
    All = 0,
    None = 1,
    RegularHyperslab = 2,
    IrregularHyperslab = 3,
    Points = 4,
};

struct Hyperslab {
    SmallArray<u64, 4> start;
    SmallArray<u64, 4> stride;
    SmallArray<u64, 4> count;
    SmallArray<u64, 4> block;

    Hyperslab() noexcept = default;
    explicit Hyperslab(Allocator* alloc) noexcept : start(alloc), stride(alloc), count(alloc), block(alloc) {}

    [[nodiscard]] Hyperslab clone(Allocator* alloc = nullptr) const;
};

// Axis-aligned inclusive-start, exclusive-end ND hyper-rectangle [lo[d], hi[d]).
struct HyperBox {
    SmallArray<u64, 4> lo;
    SmallArray<u64, 4> hi;

    HyperBox() noexcept = default;
    explicit HyperBox(Allocator* alloc) noexcept : lo(alloc), hi(alloc) {}

    [[nodiscard]] HyperBox clone(Allocator* alloc = nullptr) const;
    [[nodiscard]] u64 volume() const noexcept;
    [[nodiscard]] bool is_empty() const noexcept;
};

// ND Selection attached to a `Dataspace` (supports regular hyperslabs, boolean set algebra, and point lists).
class Selection {
public:
    Selection() noexcept = default;
    explicit Selection(Allocator* alloc) noexcept
        : m_alloc(alloc ? alloc : default_allocator()), m_regular(m_alloc), m_boxes(m_alloc), m_points(m_alloc),
          m_offset(m_alloc) {}

    Selection(Selection&&) noexcept = default;
    Selection& operator=(Selection&&) noexcept = default;
    Selection(const Selection&) = delete;
    Selection& operator=(const Selection&) = delete;
    ~Selection() noexcept = default;

    [[nodiscard]] Selection clone(Allocator* alloc = nullptr) const;

    [[nodiscard]] SelectionKind kind() const noexcept { return m_kind; }
    [[nodiscard]] const Hyperslab& regular_hyperslab() const noexcept KEEL_LIFETIMEBOUND { return m_regular; }
    [[nodiscard]] ArrayRef<HyperBox> irregular_boxes() const noexcept KEEL_LIFETIMEBOUND { return m_boxes.as_ref(); }
    [[nodiscard]] ArrayRef<u64> point_coords_flat() const noexcept KEEL_LIFETIMEBOUND { return m_points.as_ref(); }
    [[nodiscard]] ArrayRef<i64> offset() const noexcept KEEL_LIFETIMEBOUND { return m_offset.as_ref(); }

    void select_all() noexcept;
    void select_none() noexcept;

    [[nodiscard]] Error select_hyperslab(usize rank, SelectOp op, ArrayRef<u64> start, ArrayRef<u64> stride,
                                         ArrayRef<u64> count, ArrayRef<u64> block);
    [[nodiscard]] Error select_elements(usize rank, SelectOp op, ArrayRef<u64> coords_row_major);
    [[nodiscard]] Error set_offset(usize rank, ArrayRef<i64> offset);

private:
    friend class Dataspace;

    Allocator* m_alloc = nullptr;
    SelectionKind m_kind = SelectionKind::All;
    Hyperslab m_regular;
    Array<HyperBox> m_boxes; // Pairwise-disjoint boxes in row-major order when IrregularHyperslab
    Array<u64> m_points;     // Flattened [num_points * rank] coordinates when Points
    SmallArray<i64, 4> m_offset;
};

// HDF5 Dataspace (Null, Scalar, or Simple ND with optional unlimited max_dims) + active Selection.
class Dataspace {
public:
    Dataspace() noexcept = default;
    explicit Dataspace(Allocator* alloc) noexcept
        : m_alloc(alloc ? alloc : default_allocator()), m_dims(m_alloc), m_max_dims(m_alloc), m_selection(m_alloc) {}

    Dataspace(Dataspace&&) noexcept = default;
    Dataspace& operator=(Dataspace&&) noexcept = default;
    Dataspace(const Dataspace&) = delete;
    Dataspace& operator=(const Dataspace&) = delete;
    ~Dataspace() noexcept = default;

    [[nodiscard]] Dataspace clone(Allocator* alloc = nullptr) const;

    [[nodiscard]] static Dataspace scalar(Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Dataspace null_space(Allocator* alloc = nullptr) noexcept;
    [[nodiscard]] static Result<Dataspace> simple(ArrayRef<u64> dims, ArrayRef<u64> max_dims = {},
                                                  Allocator* alloc = nullptr);

    [[nodiscard]] SpaceClass space_class() const noexcept { return m_class; }
    [[nodiscard]] usize rank() const noexcept { return m_dims.size(); }
    [[nodiscard]] ArrayRef<u64> dims() const noexcept KEEL_LIFETIMEBOUND { return m_dims.as_ref(); }
    [[nodiscard]] ArrayRef<u64> max_dims() const noexcept KEEL_LIFETIMEBOUND { return m_max_dims.as_ref(); }

    // Total number of elements in the dataspace extent (1 for Scalar, 0 for Null, product(dims) for Simple).
    [[nodiscard]] Optional<u64> extent_numel() const noexcept;

    // Number of elements currently selected by `selection()`.
    [[nodiscard]] Optional<u64> selected_numel() const noexcept;

    // Bounding box [lo, hi_inclusive] of the current selection within `dims()`.
    [[nodiscard]] Result<Pair<SmallArray<u64, 4>, SmallArray<u64, 4>>> selection_bounds() const;

    // True if the active selection (+ offset) lies entirely within `dims()`.
    [[nodiscard]] bool selection_valid() const noexcept;

    [[nodiscard]] Error set_extent_simple(ArrayRef<u64> dims, ArrayRef<u64> max_dims = {});
    void set_extent_scalar() noexcept;
    void set_extent_null() noexcept;

    [[nodiscard]] const Selection& selection() const noexcept KEEL_LIFETIMEBOUND { return m_selection; }
    [[nodiscard]] Selection& selection_mut() noexcept KEEL_LIFETIMEBOUND { return m_selection; }

    void select_all() noexcept { m_selection.select_all(); }
    void select_none() noexcept { m_selection.select_none(); }

    [[nodiscard]] Error select_hyperslab(SelectOp op, ArrayRef<u64> start, ArrayRef<u64> stride, ArrayRef<u64> count,
                                         ArrayRef<u64> block = {}) {
        return m_selection.select_hyperslab(m_dims.size(), op, start, stride, count, block);
    }

    [[nodiscard]] Error select_elements(SelectOp op, ArrayRef<u64> coords_row_major) {
        return m_selection.select_elements(m_dims.size(), op, coords_row_major);
    }

    [[nodiscard]] Error offset_simple(ArrayRef<i64> offset) {
        return m_selection.set_offset(m_dims.size(), offset);
    }

private:
    Allocator* m_alloc = nullptr;
    SpaceClass m_class = SpaceClass::Scalar;
    SmallArray<u64, 4> m_dims;
    SmallArray<u64, 4> m_max_dims;
    Selection m_selection;
};

} // namespace keel::hdf5
