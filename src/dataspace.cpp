#include "keel/hdf5/dataspace.h"

#include "internal/binary_io.h"
#include "keel/arena.h"

namespace keel::hdf5 {

// ============================================================================
// Hyperslab & HyperBox Helpers
// ============================================================================

Hyperslab Hyperslab::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    Hyperslab out(a);
    out.start = start.clone(a);
    out.stride = stride.clone(a);
    out.count = count.clone(a);
    out.block = block.clone(a);
    return out;
}

HyperBox HyperBox::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc);
    HyperBox out(a);
    out.lo = lo.clone(a);
    out.hi = hi.clone(a);
    return out;
}

bool HyperBox::is_empty() const noexcept {
    if (lo.size() != hi.size()) return true;
    for (usize d = 0u; d < lo.size(); ++d) {
        if (lo[d] >= hi[d]) return true;
    }
    return false;
}

u64 HyperBox::volume() const noexcept {
    if (lo.empty()) return 1u;
    u64 prod = 1u;
    for (usize d = 0u; d < lo.size(); ++d) {
        if (lo[d] >= hi[d]) return 0u;
        u64 next = 0u;
        if (!detail::mul_u64(prod, hi[d] - lo[d], next)) return Limits<u64>::kMax;
        prod = next;
    }
    return prod;
}

namespace {

[[nodiscard]] bool boxes_intersect(const HyperBox& a, const HyperBox& b) noexcept {
    const usize r = a.lo.size();
    if (r != b.lo.size()) return false;
    for (usize d = 0u; d < r; ++d) {
        if (a.hi[d] <= b.lo[d] || b.hi[d] <= a.lo[d]) return false;
    }
    return true;
}

[[nodiscard]] HyperBox box_intersection(const HyperBox& a, const HyperBox& b, Allocator* alloc) {
    const usize r = a.lo.size();
    HyperBox out(alloc);
    out.lo.resize(r);
    out.hi.resize(r);
    for (usize d = 0u; d < r; ++d) {
        out.lo[d] = max(a.lo[d], b.lo[d]);
        out.hi[d] = min(a.hi[d], b.hi[d]);
    }
    return out;
}

// Appends `a \ b` as a set of pairwise-disjoint HyperBoxes into `out`.
void subtract_box(const HyperBox& a, const HyperBox& b, Array<HyperBox>& out, Allocator* alloc) {
    if (!boxes_intersect(a, b)) {
        out.push_back(a.clone(alloc));
        return;
    }
    HyperBox rem = a.clone(alloc);
    const usize r = a.lo.size();
    for (usize d = 0u; d < r; ++d) {
        if (rem.lo[d] < b.lo[d]) {
            HyperBox left = rem.clone(alloc);
            left.hi[d] = b.lo[d];
            out.push_back(keel::move(left));
            rem.lo[d] = b.lo[d];
        }
        if (rem.hi[d] > b.hi[d]) {
            HyperBox right = rem.clone(alloc);
            right.lo[d] = b.hi[d];
            out.push_back(keel::move(right));
            rem.hi[d] = b.hi[d];
        }
    }
}

// Computes `set_a \ set_b` preserving pairwise disjointness of `set_a`.
[[nodiscard]] Array<HyperBox> diff_box_sets(ArrayRef<HyperBox> set_a, ArrayRef<HyperBox> set_b, Allocator* alloc) {
    Array<HyperBox> cur(alloc);
    cur.reserve(set_a.size());
    for (usize i = 0u; i < set_a.size(); ++i) {
        if (!set_a[i].is_empty()) cur.push_back(set_a[i].clone(alloc));
    }
    for (usize j = 0u; j < set_b.size(); ++j) {
        if (set_b[j].is_empty()) continue;
        Array<HyperBox> next(alloc);
        for (usize i = 0u; i < cur.size(); ++i) {
            subtract_box(cur[i], set_b[j], next, alloc);
        }
        cur = keel::move(next);
    }
    return cur;
}

// Expands a `Hyperslab` into disjoint `HyperBox` blocks in row-major order.
[[nodiscard]] Result<Array<HyperBox>> expand_hyperslab_to_boxes(const Hyperslab& hs, Allocator* alloc) {
    const usize r = hs.start.size();
    Array<HyperBox> out(alloc);
    if (r == 0u) {
        HyperBox scalar_box(alloc);
        out.push_back(keel::move(scalar_box));
        return out;
    }

    u64 total_blocks = 1u;
    for (usize d = 0u; d < r; ++d) {
        if (hs.count[d] == 0u || hs.block[d] == 0u) {
            return out;
        }
        if (!detail::mul_u64(total_blocks, hs.count[d], total_blocks)) {
            return Error{ErrorCode::Overflow, 0};
        }
    }
    if (total_blocks > 4ULL * 1024ULL * 1024ULL) {
        return Error{ErrorCode::OutOfRange, 0};
    }

    // Coalesce dimensions where stride[d] == block[d] so contiguous spans become a single HyperBox!
    SmallArray<u64, 4> eff_count(alloc);
    SmallArray<u64, 4> eff_block(alloc);
    eff_count.resize(r);
    eff_block.resize(r);
    u64 coalesced_blocks = 1u;
    for (usize d = 0u; d < r; ++d) {
        if (hs.count[d] > 1u && hs.stride[d] == hs.block[d]) {
            eff_count[d] = 1u;
            if (!detail::mul_u64(hs.count[d], hs.block[d], eff_block[d])) {
                return Error{ErrorCode::Overflow, 0};
            }
        } else {
            eff_count[d] = hs.count[d];
            eff_block[d] = hs.block[d];
        }
        coalesced_blocks *= eff_count[d];
    }

    out.reserve(as<usize>(coalesced_blocks));
    SmallArray<u64, 4> idx(alloc);
    idx.resize(r, 0u);

    for (u64 b = 0u; b < coalesced_blocks; ++b) {
        HyperBox box(alloc);
        box.lo.resize(r);
        box.hi.resize(r);
        for (usize d = 0u; d < r; ++d) {
            u64 off = 0u;
            if (!detail::mul_u64(idx[d], hs.stride[d], off) || !detail::add_u64(hs.start[d], off, box.lo[d]) ||
                !detail::add_u64(box.lo[d], eff_block[d], box.hi[d])) {
                return Error{ErrorCode::Overflow, 0};
            }
        }
        out.push_back(keel::move(box));

        for (usize rev = r; rev > 0u; --rev) {
            const usize d = rev - 1u;
            ++idx[d];
            if (idx[d] < eff_count[d]) break;
            idx[d] = 0u;
        }
    }
    return out;
}

} // namespace

// ============================================================================
// Selection
// ============================================================================

Selection Selection::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_alloc);
    Selection out(a);
    out.m_kind = m_kind;
    out.m_regular = m_regular.clone(a);
    out.m_boxes.reserve(m_boxes.size());
    for (usize i = 0u; i < m_boxes.size(); ++i) {
        out.m_boxes.push_back(m_boxes[i].clone(a));
    }
    out.m_points = m_points.clone(a);
    out.m_offset = m_offset.clone(a);
    return out;
}

void Selection::select_all() noexcept {
    m_kind = SelectionKind::All;
    m_boxes.clear();
    m_points.clear();
    m_offset.clear();
}

void Selection::select_none() noexcept {
    m_kind = SelectionKind::None;
    m_boxes.clear();
    m_points.clear();
    m_offset.clear();
}

Error Selection::set_offset(usize rank, ArrayRef<i64> offset) {
    if (offset.empty()) {
        m_offset.clear();
        return Error::ok();
    }
    if (offset.size() != rank) return Error{ErrorCode::InvalidArgument, 0};
    m_offset.resize(rank);
    for (usize d = 0u; d < rank; ++d) {
        m_offset[d] = offset[d];
    }
    return Error::ok();
}

Error Selection::select_hyperslab(usize rank, SelectOp op, ArrayRef<u64> start, ArrayRef<u64> stride,
                                  ArrayRef<u64> count, ArrayRef<u64> block) {
    if (start.size() != rank || count.size() != rank) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!stride.empty() && stride.size() != rank) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!block.empty() && block.size() != rank) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    Allocator* a = detail::resolve_alloc(m_alloc);
    Hyperslab hs(a);
    hs.start.resize(rank);
    hs.stride.resize(rank);
    hs.count.resize(rank);
    hs.block.resize(rank);

    bool empty_hs = false;
    for (usize d = 0u; d < rank; ++d) {
        const u64 st = stride.empty() ? 1u : stride[d];
        const u64 bl = block.empty() ? 1u : block[d];
        if (st == 0u) return Error{ErrorCode::InvalidArgument, 0};
        // Non-overlapping regular hyperslab requirement when count > 1: stride >= block
        if (count[d] > 1u && st < bl) return Error{ErrorCode::InvalidArgument, 0};
        hs.start[d] = start[d];
        hs.stride[d] = st;
        hs.count[d] = count[d];
        hs.block[d] = bl;
        if (count[d] == 0u || bl == 0u) empty_hs = true;
    }

    if (op == SelectOp::Set) {
        m_boxes.clear();
        m_points.clear();
        if (empty_hs) {
            m_kind = SelectionKind::None;
            return Error::ok();
        }
        m_kind = SelectionKind::RegularHyperslab;
        m_regular = keel::move(hs);
        return Error::ok();
    }

    if (op != SelectOp::Or && op != SelectOp::And && op != SelectOp::Xor && op != SelectOp::NotB &&
        op != SelectOp::NotA) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    ArenaTemp scratch = get_scratch(a);
    Array<HyperBox> cur_boxes(scratch.allocator());
    if (m_kind == SelectionKind::RegularHyperslab) {
        KEEL_TRY_ASSIGN(cur_boxes, expand_hyperslab_to_boxes(m_regular, scratch.allocator()));
    } else if (m_kind == SelectionKind::IrregularHyperslab) {
        cur_boxes.reserve(m_boxes.size());
        for (usize i = 0u; i < m_boxes.size(); ++i) {
            cur_boxes.push_back(m_boxes[i].clone(scratch.allocator()));
        }
    } else if (m_kind == SelectionKind::None) {
        // Empty set
    } else {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    KEEL_TRY_ASSIGN(Array<HyperBox> rhs_boxes, expand_hyperslab_to_boxes(hs, scratch.allocator()));
    Array<HyperBox> res_boxes(a);

    switch (op) {
        case SelectOp::Or: {
            Array<HyperBox> added = diff_box_sets(rhs_boxes.as_ref(), cur_boxes.as_ref(), a);
            res_boxes.reserve(cur_boxes.size() + added.size());
            for (usize i = 0u; i < cur_boxes.size(); ++i) res_boxes.push_back(cur_boxes[i].clone(a));
            for (usize i = 0u; i < added.size(); ++i) res_boxes.push_back(keel::move(added[i]));
            break;
        }
        case SelectOp::And: {
            for (usize i = 0u; i < cur_boxes.size(); ++i) {
                for (usize j = 0u; j < rhs_boxes.size(); ++j) {
                    if (boxes_intersect(cur_boxes[i], rhs_boxes[j])) {
                        res_boxes.push_back(box_intersection(cur_boxes[i], rhs_boxes[j], a));
                    }
                }
            }
            break;
        }
        case SelectOp::NotB: {
            res_boxes = diff_box_sets(cur_boxes.as_ref(), rhs_boxes.as_ref(), a);
            break;
        }
        case SelectOp::NotA: {
            res_boxes = diff_box_sets(rhs_boxes.as_ref(), cur_boxes.as_ref(), a);
            break;
        }
        case SelectOp::Xor: {
            Array<HyperBox> a_minus_b = diff_box_sets(cur_boxes.as_ref(), rhs_boxes.as_ref(), a);
            Array<HyperBox> b_minus_a = diff_box_sets(rhs_boxes.as_ref(), cur_boxes.as_ref(), a);
            res_boxes.reserve(a_minus_b.size() + b_minus_a.size());
            for (usize i = 0u; i < a_minus_b.size(); ++i) res_boxes.push_back(keel::move(a_minus_b[i]));
            for (usize i = 0u; i < b_minus_a.size(); ++i) res_boxes.push_back(keel::move(b_minus_a[i]));
            break;
        }
        default:
            return Error{ErrorCode::InvalidArgument, 0};
    }

    m_points.clear();
    if (res_boxes.empty()) {
        m_boxes.clear();
        m_kind = SelectionKind::None;
    } else {
        m_boxes = keel::move(res_boxes);
        m_kind = SelectionKind::IrregularHyperslab;
    }
    return Error::ok();
}

Error Selection::select_elements(usize rank, SelectOp op, ArrayRef<u64> coords_row_major) {
    if (rank == 0u) return Error{ErrorCode::InvalidArgument, 0};
    if ((coords_row_major.size() % rank) != 0u) return Error{ErrorCode::InvalidArgument, 0};

    if (op == SelectOp::Set) {
        m_boxes.clear();
        if (coords_row_major.empty()) {
            m_points.clear();
            m_kind = SelectionKind::None;
            return Error::ok();
        }
        m_points.resize(coords_row_major.size());
        mem_copy(m_points.data(), coords_row_major.data(), coords_row_major.size() * sizeof(u64));
        m_kind = SelectionKind::Points;
        return Error::ok();
    }

    if (op == SelectOp::Append) {
        if (m_kind == SelectionKind::None) {
            return select_elements(rank, SelectOp::Set, coords_row_major);
        }
        if (m_kind != SelectionKind::Points) return Error{ErrorCode::InvalidArgument, 0};
        const usize old_sz = m_points.size();
        m_points.resize(old_sz + coords_row_major.size());
        mem_copy(m_points.data() + old_sz, coords_row_major.data(), coords_row_major.size() * sizeof(u64));
        return Error::ok();
    }

    if (op == SelectOp::Prepend) {
        if (m_kind == SelectionKind::None) {
            return select_elements(rank, SelectOp::Set, coords_row_major);
        }
        if (m_kind != SelectionKind::Points) return Error{ErrorCode::InvalidArgument, 0};
        Allocator* a = detail::resolve_alloc(m_alloc);
        Array<u64> combined(a);
        combined.resize(coords_row_major.size() + m_points.size());
        mem_copy(combined.data(), coords_row_major.data(), coords_row_major.size() * sizeof(u64));
        mem_copy(combined.data() + coords_row_major.size(), m_points.data(), m_points.size() * sizeof(u64));
        m_points = keel::move(combined);
        return Error::ok();
    }

    return Error{ErrorCode::InvalidArgument, 0};
}

// ============================================================================
// Dataspace
// ============================================================================

Dataspace Dataspace::clone(Allocator* alloc) const {
    Allocator* a = detail::resolve_alloc(alloc ? alloc : m_alloc);
    Dataspace out(a);
    out.m_class = m_class;
    out.m_dims = m_dims.clone(a);
    out.m_max_dims = m_max_dims.clone(a);
    out.m_selection = m_selection.clone(a);
    return out;
}

Dataspace Dataspace::scalar(Allocator* alloc) noexcept {
    Dataspace ds(detail::resolve_alloc(alloc));
    ds.m_class = SpaceClass::Scalar;
    ds.m_selection.select_all();
    return ds;
}

Dataspace Dataspace::null_space(Allocator* alloc) noexcept {
    Dataspace ds(detail::resolve_alloc(alloc));
    ds.m_class = SpaceClass::Null;
    ds.m_selection.select_none();
    return ds;
}

Result<Dataspace> Dataspace::simple(ArrayRef<u64> dims, ArrayRef<u64> max_dims, Allocator* alloc) {
    Dataspace ds(detail::resolve_alloc(alloc));
    KEEL_TRY(ds.set_extent_simple(dims, max_dims));
    return ds;
}

Error Dataspace::set_extent_simple(ArrayRef<u64> dims, ArrayRef<u64> max_dims) {
    if (dims.empty() || dims.size() > kMaxRank) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    if (!max_dims.empty() && max_dims.size() != dims.size()) {
        return Error{ErrorCode::InvalidArgument, 0};
    }
    for (usize d = 0u; d < dims.size(); ++d) {
        if (dims[d] == kUnlimitedDim) return Error{ErrorCode::InvalidArgument, 0};
        const u64 mx = max_dims.empty() ? dims[d] : max_dims[d];
        if (mx != kUnlimitedDim && mx < dims[d]) {
            return Error{ErrorCode::InvalidArgument, 0};
        }
    }
    m_class = SpaceClass::Simple;
    m_dims.resize(dims.size());
    m_max_dims.resize(dims.size());
    for (usize d = 0u; d < dims.size(); ++d) {
        m_dims[d] = dims[d];
        m_max_dims[d] = max_dims.empty() ? dims[d] : max_dims[d];
    }
    m_selection.select_all();
    return Error::ok();
}

void Dataspace::set_extent_scalar() noexcept {
    m_class = SpaceClass::Scalar;
    m_dims.clear();
    m_max_dims.clear();
    m_selection.select_all();
}

void Dataspace::set_extent_null() noexcept {
    m_class = SpaceClass::Null;
    m_dims.clear();
    m_max_dims.clear();
    m_selection.select_none();
}

Optional<u64> Dataspace::extent_numel() const noexcept {
    if (m_class == SpaceClass::Null) return u64{0u};
    if (m_class == SpaceClass::Scalar) return u64{1u};
    u64 prod = 1u;
    for (usize d = 0u; d < m_dims.size(); ++d) {
        if (!detail::mul_u64(prod, m_dims[d], prod)) return kNullOpt;
    }
    return prod;
}

Optional<u64> Dataspace::selected_numel() const noexcept {
    if (m_class == SpaceClass::Null || m_selection.kind() == SelectionKind::None) {
        return u64{0u};
    }
    if (m_selection.kind() == SelectionKind::All) {
        return extent_numel();
    }
    if (m_class == SpaceClass::Scalar) {
        return u64{1u};
    }
    if (m_selection.kind() == SelectionKind::RegularHyperslab) {
        const Hyperslab& hs = m_selection.regular_hyperslab();
        u64 prod = 1u;
        for (usize d = 0u; d < hs.start.size(); ++d) {
            u64 dim_elems = 0u;
            if (!detail::mul_u64(hs.count[d], hs.block[d], dim_elems)) return kNullOpt;
            if (!detail::mul_u64(prod, dim_elems, prod)) return kNullOpt;
        }
        return prod;
    }
    if (m_selection.kind() == SelectionKind::IrregularHyperslab) {
        u64 total = 0u;
        const auto boxes = m_selection.irregular_boxes();
        for (usize i = 0u; i < boxes.size(); ++i) {
            const u64 vol = boxes[i].volume();
            if (vol == Limits<u64>::kMax || !detail::add_u64(total, vol, total)) return kNullOpt;
        }
        return total;
    }
    if (m_selection.kind() == SelectionKind::Points) {
        const usize r = m_dims.size();
        return (r == 0u) ? u64{0u} : as<u64>(m_selection.point_coords_flat().size() / r);
    }
    return u64{0u};
}

Result<Pair<SmallArray<u64, 4>, SmallArray<u64, 4>>> Dataspace::selection_bounds() const {
    const usize r = m_dims.size();
    SmallArray<u64, 4> lo(m_alloc);
    SmallArray<u64, 4> hi(m_alloc);
    if (m_class != SpaceClass::Simple || m_selection.kind() == SelectionKind::None) {
        return Error{ErrorCode::InvalidArgument, 0};
    }

    const auto off = m_selection.offset();
    auto apply_off = [&](usize d, u64 coord, u64& out) -> bool {
        if (off.empty() || off[d] == 0) {
            out = coord;
            return true;
        }
        if (off[d] > 0) {
            return detail::add_u64(coord, as<u64>(off[d]), out);
        }
        const u64 mag = as<u64>(0ULL - as<u64>(off[d]));
        if (coord < mag) return false;
        out = coord - mag;
        return true;
    };

    lo.resize(r);
    hi.resize(r);

    if (m_selection.kind() == SelectionKind::All) {
        for (usize d = 0u; d < r; ++d) {
            if (m_dims[d] == 0u) return Error{ErrorCode::OutOfRange, 0};
            if (!apply_off(d, 0u, lo[d]) || !apply_off(d, m_dims[d] - 1u, hi[d])) {
                return Error{ErrorCode::OutOfRange, 0};
            }
        }
        return make_pair(keel::move(lo), keel::move(hi));
    }

    if (m_selection.kind() == SelectionKind::RegularHyperslab) {
        const Hyperslab& hs = m_selection.regular_hyperslab();
        for (usize d = 0u; d < r; ++d) {
            if (hs.count[d] == 0u || hs.block[d] == 0u) return Error{ErrorCode::InvalidArgument, 0};
            u64 span = 0u;
            u64 raw_hi = 0u;
            if (!detail::mul_u64(hs.count[d] - 1u, hs.stride[d], span) ||
                !detail::add_u64(hs.start[d], span, raw_hi) ||
                !detail::add_u64(raw_hi, hs.block[d] - 1u, raw_hi)) {
                return Error{ErrorCode::Overflow, 0};
            }
            if (!apply_off(d, hs.start[d], lo[d]) || !apply_off(d, raw_hi, hi[d])) {
                return Error{ErrorCode::OutOfRange, 0};
            }
        }
        return make_pair(keel::move(lo), keel::move(hi));
    }

    if (m_selection.kind() == SelectionKind::IrregularHyperslab) {
        const auto boxes = m_selection.irregular_boxes();
        if (boxes.empty()) return Error{ErrorCode::InvalidArgument, 0};
        for (usize d = 0u; d < r; ++d) {
            lo[d] = Limits<u64>::kMax;
            hi[d] = 0u;
        }
        for (usize i = 0u; i < boxes.size(); ++i) {
            for (usize d = 0u; d < r; ++d) {
                u64 b_lo = 0u;
                u64 b_hi = 0u;
                if (!apply_off(d, boxes[i].lo[d], b_lo) || !apply_off(d, boxes[i].hi[d] - 1u, b_hi)) {
                    return Error{ErrorCode::OutOfRange, 0};
                }
                if (b_lo < lo[d]) lo[d] = b_lo;
                if (b_hi > hi[d]) hi[d] = b_hi;
            }
        }
        return make_pair(keel::move(lo), keel::move(hi));
    }

    if (m_selection.kind() == SelectionKind::Points) {
        const auto pts = m_selection.point_coords_flat();
        const usize npts = pts.size() / r;
        if (npts == 0u) return Error{ErrorCode::InvalidArgument, 0};
        for (usize d = 0u; d < r; ++d) {
            lo[d] = Limits<u64>::kMax;
            hi[d] = 0u;
        }
        for (usize p = 0u; p < npts; ++p) {
            for (usize d = 0u; d < r; ++d) {
                u64 c = 0u;
                if (!apply_off(d, pts[p * r + d], c)) return Error{ErrorCode::OutOfRange, 0};
                if (c < lo[d]) lo[d] = c;
                if (c > hi[d]) hi[d] = c;
            }
        }
        return make_pair(keel::move(lo), keel::move(hi));
    }

    return Error{ErrorCode::InvalidArgument, 0};
}

bool Dataspace::selection_valid() const noexcept {
    if (m_class == SpaceClass::Null) {
        return m_selection.kind() == SelectionKind::None;
    }
    if (m_class == SpaceClass::Scalar) {
        return m_selection.offset().empty() &&
               (m_selection.kind() == SelectionKind::All || m_selection.kind() == SelectionKind::None);
    }
    if (m_selection.kind() == SelectionKind::None) return true;
    for (usize d = 0u; d < m_dims.size(); ++d) {
        if (m_dims[d] == 0u) return false;
    }
    const auto b = selection_bounds();
    if (!b.is_ok()) return false;
    for (usize d = 0u; d < m_dims.size(); ++d) {
        if (b.value().second[d] >= m_dims[d]) return false;
    }
    return true;
}

} // namespace keel::hdf5
