//! `nara_fast_core`: Zero-dependency native Rust kernels for NobleNARA safety,
//! LiDAR filtering, RGB-D voxel projection, and occupancy footprint clearance.
//!
//! Safety & FFI invariants:
//! - Every `extern "C"` entrypoint validates pointer alignment, non-nullness,
//!   checked byte sizes (`<= isize::MAX`), buffer non-overlap, dimensions, and
//!   IEEE-754 finiteness, failing CLOSED on any invalid input.
//! - Zero external crate dependencies so offline builds succeed in <2s on both
//!   `x86_64` simulation hosts and `aarch64` NVIDIA Jetson Orin AGX (ROS 2 Jazzy).

use std::mem::{align_of, size_of};
use std::slice;

/// ABI version exposed to Python `ctypes` loader for forward compatibility checks.
pub const NARA_FAST_CORE_ABI_VERSION: u32 = 1;

/// Status codes returned by `nara_filter_lidar_scan`, `nara_rgbd_voxel_project`,
/// and `nara_footprint_batch_free`.
pub const STATUS_OK: i32 = 0;
pub const STATUS_INVALID_INPUT: i32 = -1;
pub const STATUS_LOW_USABLE_RATIO: i32 = -2;
pub const STATUS_BUFFER_TOO_SMALL: i32 = -3;

/// Hard fail-closed upper bound on swept trajectory discretization steps so adversarial
/// or corrupted inputs can never stall safety ticks or trigger Python fallback OOMs.
pub const MAX_SWEPT_STEPS: usize = 4096;

#[no_mangle]
pub extern "C" fn nara_fast_core_abi_version() -> u32 {
    NARA_FAST_CORE_ABI_VERSION
}

// ============================================================================
// Shared FFI Pointer, Slice, Alignment, Overflow & Aliasing Validation Helpers
// ============================================================================

#[derive(Clone, Copy)]
struct ByteRange {
    start: usize,
    len: usize,
}

impl ByteRange {
    #[inline]
    fn empty() -> Self {
        Self { start: 0, len: 0 }
    }

    #[inline]
    fn overlaps(self, other: Self) -> bool {
        if self.len == 0 || other.len == 0 {
            return false;
        }
        let self_end = self.start.saturating_add(self.len);
        let other_end = other.start.saturating_add(other.len);
        self.start < other_end && other.start < self_end
    }
}

/// Validate `(ptr, count * elems_per_item)` for safe creation of `&[T]` or `&mut [T]`.
/// Checks checked multiplication, byte length `<= isize::MAX`, non-nullness and alignment
/// when `total > 0`, and absence of address-space wraparound.
#[inline]
fn validate_buffer_meta<T>(
    ptr: *const T,
    count: usize,
    elems_per_item: usize,
) -> Option<(usize, ByteRange)> {
    let total = count.checked_mul(elems_per_item)?;
    let byte_len = total.checked_mul(size_of::<T>())?;
    if byte_len > isize::MAX as usize {
        return None;
    }
    if total == 0 {
        return Some((0, ByteRange::empty()));
    }
    if ptr.is_null() {
        return None;
    }
    let addr = ptr as usize;
    if (addr & (align_of::<T>() - 1)) != 0 {
        return None;
    }
    addr.checked_add(byte_len)?;
    Some((total, ByteRange { start: addr, len: byte_len }))
}

#[inline]
fn validate_out_struct_range<T>(ptr: *mut T) -> Option<ByteRange> {
    if ptr.is_null() {
        return Some(ByteRange::empty());
    }
    let addr = ptr as usize;
    let byte_len = size_of::<T>();
    if (addr & (align_of::<T>() - 1)) != 0 || byte_len > isize::MAX as usize {
        return None;
    }
    addr.checked_add(byte_len)?;
    Some(ByteRange { start: addr, len: byte_len })
}

#[inline]
unsafe fn slice_from_validated<'a, T>(ptr: *const T, total: usize) -> &'a [T] {
    if total == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, total)
    }
}

#[inline]
unsafe fn slice_from_validated_mut<'a, T>(ptr: *mut T, total: usize) -> &'a mut [T] {
    if total == 0 {
        &mut []
    } else {
        slice::from_raw_parts_mut(ptr, total)
    }
}

// ============================================================================
// Kernel 1: LiDAR scan filtering + close-obstacle clustering + frame transform
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LidarFilterResult {
    pub status: i32,
    pub out_count: usize,
    pub usable_count: usize,
    pub close_hazard_count: usize,
    pub non_finite_count: usize,
    pub pos_inf_count: usize,
    pub self_filtered_count: usize,
}

/// Filter a 2D `LaserScan`, detect contiguous `< range_min` close-obstacle
/// clusters (matching `SafetyNavigationBridge.on_scan`), transform obstacle rays
/// into the robot frame via `(cos_y, sin_y, tx, ty)`, and drop self-footprint hits.
///
/// Self-footprint filtering is active when `fp_xmin <= fp_xmax && fp_ymin <= fp_ymax`
/// (pass `fp_xmin > fp_xmax` to disable self-filtering).
///
/// Returns `STATUS_OK (0)`, `STATUS_INVALID_INPUT (-1)`,
/// `STATUS_LOW_USABLE_RATIO (-2)`, or `STATUS_BUFFER_TOO_SMALL (-3)`.
///
/// # Safety
/// - `ranges_ptr` must be valid for reads of `n_ranges` contiguous `f64` elements.
/// - `out_xy_ptr` must be valid for writes of `out_cap * 2` contiguous `f64` elements
///   whenever `out_cap > 0`, and must not overlap `ranges_ptr` or `out_result`.
/// - `out_result`, if non-null, must be properly aligned and valid for writing one
///   `LidarFilterResult`, and must not overlap `ranges_ptr` or `out_xy_ptr`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nara_filter_lidar_scan(
    ranges_ptr: *const f64,
    n_ranges: usize,
    range_min: f64,
    range_max: f64,
    angle_min: f64,
    angle_increment: f64,
    max_keep_range: f64,
    cos_y: f64,
    sin_y: f64,
    tx: f64,
    ty: f64,
    fp_xmin: f64,
    fp_xmax: f64,
    fp_ymin: f64,
    fp_ymax: f64,
    min_usable_ratio: f64,
    close_cluster_min: usize,
    out_xy_ptr: *mut f64,
    out_cap: usize,
    out_result: *mut LidarFilterResult,
) -> i32 {
    // Validate out_result alignment before any dereference.
    let res_range = match validate_out_struct_range(out_result) {
        Some(r) => r,
        None => return STATUS_INVALID_INPUT,
    };
    let (ranges_total, ranges_range) = match validate_buffer_meta(ranges_ptr, n_ranges, 1) {
        Some(v) => v,
        None => {
            if !out_result.is_null() {
                *out_result = LidarFilterResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };
    let (out_total, out_range) = match validate_buffer_meta(out_xy_ptr, out_cap, 2) {
        Some(v) => v,
        None => {
            if !out_result.is_null() && !res_range.overlaps(ranges_range) {
                *out_result = LidarFilterResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };

    // Reject any aliasing between inputs and outputs BEFORE creating &mut or writing.
    if out_range.overlaps(ranges_range)
        || res_range.overlaps(ranges_range)
        || res_range.overlaps(out_range)
    {
        return STATUS_INVALID_INPUT;
    }

    let mut res = LidarFilterResult {
        status: STATUS_INVALID_INPUT,
        ..Default::default()
    };

    let write_res = |r: LidarFilterResult| -> i32 {
        if !out_result.is_null() {
            *out_result = r;
        }
        r.status
    };

    if n_ranges == 0 {
        return write_res(res);
    }
    if !(range_min.is_finite()
        && range_max.is_finite()
        && angle_min.is_finite()
        && angle_increment.is_finite()
        && max_keep_range.is_finite()
        && cos_y.is_finite()
        && sin_y.is_finite()
        && tx.is_finite()
        && ty.is_finite()
        && fp_xmin.is_finite()
        && fp_xmax.is_finite()
        && fp_ymin.is_finite()
        && fp_ymax.is_finite()
        && min_usable_ratio.is_finite())
    {
        return write_res(res);
    }
    if angle_increment == 0.0
        || range_min < 0.0
        || range_max <= range_min
        || max_keep_range <= 0.0
        || !(0.0..=1.0).contains(&min_usable_ratio)
        || close_cluster_min == 0
    {
        return write_res(res);
    }
    let rot_norm = cos_y.hypot(sin_y);
    if !rot_norm.is_finite() || (rot_norm - 1.0).abs() > 0.05 {
        return write_res(res);
    }

    let ranges = slice_from_validated(ranges_ptr, ranges_total);
    let out_xy = slice_from_validated_mut(out_xy_ptr, out_total);

    // Pass 1: Detect contiguous close-range (< range_min, > 0) clusters of length >= close_cluster_min.
    let mut close_cluster = vec![false; n_ranges];
    let mut i = 0usize;
    while i < n_ranges {
        let r = ranges[i];
        if r.is_finite() && r > 0.0 && r < range_min {
            let start = i;
            i += 1;
            while i < n_ranges {
                let ri = ranges[i];
                if ri.is_finite() && ri > 0.0 && ri < range_min {
                    i += 1;
                } else {
                    break;
                }
            }
            let run_len = i - start;
            if run_len >= close_cluster_min {
                close_cluster[start..i].fill(true);
                res.close_hazard_count += run_len;
            }
        } else {
            i += 1;
        }
    }

    // Pass 2: Count usable rays (+Inf, finite in [range_min, range_max], or close_cluster)
    // and non-finite (NaN / -Inf) hazards fail-closed.
    for (idx, &r) in ranges.iter().enumerate() {
        if r.is_infinite() && r.is_sign_positive() {
            res.pos_inf_count += 1;
            res.usable_count += 1;
        } else if !r.is_finite() {
            res.non_finite_count += 1;
        } else if (r >= range_min && r <= range_max) || close_cluster[idx] {
            res.usable_count += 1;
        }
    }

    if (res.usable_count as f64) / (n_ranges as f64) < min_usable_ratio {
        res.status = STATUS_LOW_USABLE_RATIO;
        return write_res(res);
    }

    // Pass 3: Project valid + close-cluster rays to robot frame & apply optional self-filter.
    let keep_limit = max_keep_range.min(range_max);
    let filter_self = fp_xmin <= fp_xmax && fp_ymin <= fp_ymax;
    let mut overflow = false;

    for (idx, &r) in ranges.iter().enumerate() {
        let is_close = close_cluster[idx];
        let is_valid = r.is_finite() && r >= range_min && r < keep_limit;
        if !(is_valid || is_close) {
            continue;
        }
        let eff_r = if is_close { range_min } else { r };
        let angle = angle_min + (idx as f64) * angle_increment;
        if !angle.is_finite() {
            return write_res(LidarFilterResult {
                status: STATUS_INVALID_INPUT,
                ..Default::default()
            });
        }
        let (sin_a, cos_a) = angle.sin_cos();
        let lx = eff_r * cos_a;
        let ly = eff_r * sin_a;
        let rx = lx * cos_y - ly * sin_y + tx;
        let ry = lx * sin_y + ly * cos_y + ty;
        if !(rx.is_finite() && ry.is_finite()) {
            return write_res(LidarFilterResult {
                status: STATUS_INVALID_INPUT,
                ..Default::default()
            });
        }
        if filter_self && rx >= fp_xmin && rx <= fp_xmax && ry >= fp_ymin && ry <= fp_ymax {
            res.self_filtered_count += 1;
            continue;
        }
        if res.out_count >= out_cap {
            overflow = true;
            continue;
        }
        let base = res.out_count * 2;
        out_xy[base] = rx;
        out_xy[base + 1] = ry;
        res.out_count += 1;
    }

    res.status = if overflow {
        STATUS_BUFFER_TOO_SMALL
    } else {
        STATUS_OK
    };
    write_res(res)
}

// ============================================================================
// Kernel 2: Swept differential-drive minimum clearance (+ exact box collision)
// ============================================================================

/// Evaluate a differential-drive circular swept-footprint arc `(v, w, horizon_s, steps,
/// robot_radius, margin)` against `n_points` 2D obstacle points in robot frame.
///
/// Computes arc poses on the fly with zero heap allocation so extreme `steps` values
/// can never trigger OOM aborts.
///
/// Returns:
/// - `-1.0` fail-closed on ANY `NaN`/`Inf` input, null/misaligned pointer (when `n_points > 0`),
///   negative `horizon_s`/`robot_radius`/`margin`, or `steps` outside `1..=4096`.
/// - `+inf` when `n_points == 0` and all scalar parameters are valid.
/// - `max(0.0, min_center_dist - (robot_radius + margin))` otherwise (`0.0` indicates
///   contact or margin breach; `> 0.0` is exact Euclidean clearance in meters).
///
/// # Safety
/// - When `n_points > 0`, `points_xy` must be properly aligned and valid for reads of
///   `n_points * 2` contiguous `f64` elements (`[x0, y0, x1, y1, ...]`).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nara_swept_collision_min_clearance(
    points_xy: *const f64,
    n_points: usize,
    v: f64,
    w: f64,
    horizon_s: f64,
    steps: usize,
    robot_radius: f64,
    margin: f64,
) -> f64 {
    if !(v.is_finite()
        && w.is_finite()
        && horizon_s.is_finite()
        && robot_radius.is_finite()
        && margin.is_finite())
    {
        return -1.0;
    }
    if horizon_s < 0.0
        || robot_radius < 0.0
        || margin < 0.0
        || !(1..=MAX_SWEPT_STEPS).contains(&steps)
    {
        return -1.0;
    }
    let inflated = robot_radius + margin;
    if !inflated.is_finite() {
        return -1.0;
    }
    if n_points == 0 {
        return f64::INFINITY;
    }
    let (coords_total, _) = match validate_buffer_meta(points_xy, n_points, 2) {
        Some(v) => v,
        None => return -1.0,
    };
    let coords = slice_from_validated(points_xy, coords_total);

    // Fail-closed validation: any non-finite obstacle coordinate returns -1.0 immediately.
    let mut max_abs_coord = 0.0_f64;
    for &c in coords {
        if !c.is_finite() {
            return -1.0;
        }
        let a = c.abs();
        if a > max_abs_coord {
            max_abs_coord = a;
        }
    }

    let eff_steps = if horizon_s == 0.0 || (v == 0.0 && w == 0.0) {
        1
    } else {
        steps
    };

    let curved = eff_steps > 1 && w.abs() > 1e-6;
    let r_turn = if curved { v / w } else { 0.0 };
    if curved && !r_turn.is_finite() {
        return -1.0;
    }
    let max_abs_arc = if eff_steps == 1 {
        0.0
    } else if curved {
        if !(w * horizon_s).is_finite() {
            return -1.0;
        }
        let bound = 2.0 * r_turn.abs();
        if !bound.is_finite() {
            return -1.0;
        }
        bound
    } else {
        let bound = (v * horizon_s).abs();
        if !bound.is_finite() {
            return -1.0;
        }
        bound
    };

    let denom = if eff_steps > 1 { (steps - 1) as f64 } else { 1.0 };
    let use_fast_sq = max_abs_coord < 1e140 && max_abs_arc < 1e140;

    let min_dist = if use_fast_sq {
        let mut min_dist_sq = f64::INFINITY;
        for k in 0..eff_steps {
            let (ax, ay) = if eff_steps == 1 {
                (0.0, 0.0)
            } else {
                let t = horizon_s * ((k as f64) / denom);
                if !t.is_finite() {
                    return -1.0;
                }
                if curved {
                    let theta = w * t;
                    if !theta.is_finite() {
                        return -1.0;
                    }
                    let (s, c) = theta.sin_cos();
                    (r_turn * s, r_turn * (1.0 - c))
                } else {
                    (v * t, 0.0)
                }
            };
            if !(ax.is_finite() && ay.is_finite()) {
                return -1.0;
            }
            for i in 0..n_points {
                let dx = coords[i * 2] - ax;
                let dy = coords[i * 2 + 1] - ay;
                let d2 = dx * dx + dy * dy;
                if d2 < min_dist_sq {
                    min_dist_sq = d2;
                }
            }
        }
        min_dist_sq.sqrt()
    } else {
        let mut min_d = f64::INFINITY;
        for k in 0..eff_steps {
            let (ax, ay) = if eff_steps == 1 {
                (0.0, 0.0)
            } else {
                let t = horizon_s * ((k as f64) / denom);
                if !t.is_finite() {
                    return -1.0;
                }
                if curved {
                    let theta = w * t;
                    if !theta.is_finite() {
                        return -1.0;
                    }
                    let (s, c) = theta.sin_cos();
                    (r_turn * s, r_turn * (1.0 - c))
                } else {
                    (v * t, 0.0)
                }
            };
            if !(ax.is_finite() && ay.is_finite()) {
                return -1.0;
            }
            for i in 0..n_points {
                let dx = coords[i * 2] - ax;
                let dy = coords[i * 2 + 1] - ay;
                if !(dx.is_finite() && dy.is_finite()) {
                    return -1.0;
                }
                let d = dx.hypot(dy);
                if !d.is_finite() {
                    return -1.0;
                }
                if d < min_d {
                    min_d = d;
                }
            }
        }
        min_d
    };

    if !min_dist.is_finite() {
        return -1.0;
    }
    let clearance = min_dist - inflated;
    if clearance <= 0.0 {
        0.0
    } else {
        clearance
    }
}

/// Exact bit-for-bit rectangular-footprint swept collision check matching
/// `nara_safety.py:swept_collision`, including bounding-circle pruning, L2 rounded-box
/// clearance, monotonic slow straight-egress escape, and strict fail-closed overflow guards.
///
/// Returns `1` on collision or fail-closed invalid/overflowing input, `0` when clear.
///
/// # Safety
/// - When `n_points > 0` and `(linear != 0.0 || angular != 0.0)`, `points_xy` must be
///   properly aligned and valid for reads of `n_points * 2` contiguous `f64` elements.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nara_swept_box_collision(
    points_xy: *const f64,
    n_points: usize,
    linear: f64,
    angular: f64,
    horizon: f64,
    margin: f64,
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
) -> i32 {
    if !(linear.is_finite()
        && angular.is_finite()
        && horizon.is_finite()
        && margin.is_finite()
        && xmin.is_finite()
        && xmax.is_finite()
        && ymin.is_finite()
        && ymax.is_finite())
    {
        return 1;
    }
    if horizon < 0.0 || margin < 0.0 || xmin > xmax || ymin > ymax {
        return 1;
    }
    if linear == 0.0 && angular == 0.0 {
        return 0;
    }

    let max_x = xmin.abs().max(xmax.abs());
    let max_y = ymin.abs().max(ymax.abs());
    let max_body_radius = max_x.hypot(max_y);
    let pad_x = max_x + margin;
    let pad_y = max_y + margin;
    let bx_min = xmin - margin;
    let bx_max = xmax + margin;
    let by_min = ymin - margin;
    let by_max = ymax + margin;
    let travel_bound = linear.abs() * horizon;
    let radius = pad_x.hypot(pad_y) + travel_bound;

    if !(max_body_radius.is_finite()
        && pad_x.is_finite()
        && pad_y.is_finite()
        && bx_min.is_finite()
        && bx_max.is_finite()
        && by_min.is_finite()
        && by_max.is_finite()
        && travel_bound.is_finite()
        && radius.is_finite())
    {
        return 1;
    }

    let curved = angular.abs() > 1e-6;
    let r_turn = if curved { linear / angular } else { 0.0 };
    if curved && (!r_turn.is_finite() || !(angular * horizon).is_finite()) {
        return 1;
    }

    let steps: usize = if horizon == 0.0 {
        1
    } else {
        let swept_arc = (linear.abs() + max_body_radius * angular.abs()) * horizon;
        let raw = (swept_arc / 0.03).ceil();
        if !(swept_arc.is_finite() && raw.is_finite())
            || raw < 0.0
            || raw > (MAX_SWEPT_STEPS - 1) as f64
        {
            return 1;
        }
        ((raw as usize) + 1).max(25)
    };
    if !(1..=MAX_SWEPT_STEPS).contains(&steps) {
        return 1;
    }

    if n_points == 0 {
        return 0;
    }
    let (coords_total, _) = match validate_buffer_meta(points_xy, n_points, 2) {
        Some(v) => v,
        None => return 1,
    };
    let coords = slice_from_validated(points_xy, coords_total);

    // Fail-closed: reject non-finite coordinates before pruning.
    for &c in coords {
        if !c.is_finite() {
            return 1;
        }
    }

    let radius_sq = radius * radius;
    let use_sq_prune = radius_sq.is_finite();

    let mut near_pts: Vec<(f64, f64)> = Vec::new();
    for i in 0..n_points {
        let px = coords[i * 2];
        let py = coords[i * 2 + 1];
        let keep = if use_sq_prune {
            let p2 = px * px + py * py;
            if p2.is_finite() {
                p2 <= radius_sq
            } else {
                let d = px.hypot(py);
                if !d.is_finite() {
                    return 1;
                }
                d <= radius
            }
        } else {
            let d = px.hypot(py);
            if !d.is_finite() {
                return 1;
            }
            d <= radius
        };
        if keep {
            near_pts.push((px, py));
        }
    }
    if near_pts.is_empty() {
        return 0;
    }

    #[inline]
    fn box_clearance(px: f64, py: f64, xmin: f64, xmax: f64, ymin: f64, ymax: f64) -> Option<f64> {
        let d_left = xmin - px;
        let d_right = px - xmax;
        let d_bot = ymin - py;
        let d_top = py - ymax;
        if !(d_left.is_finite() && d_right.is_finite() && d_bot.is_finite() && d_top.is_finite()) {
            return None;
        }
        let ox = d_left.max(d_right).max(0.0);
        let oy = d_bot.max(d_top).max(0.0);
        let d = ox.hypot(oy);
        if d.is_finite() {
            Some(d)
        } else {
            None
        }
    }

    #[inline]
    fn in_margin(dist: f64, margin: f64) -> bool {
        if margin > 0.0 {
            dist < margin
        } else {
            dist <= 0.0
        }
    }

    let n_near = near_pts.len();
    let mut initial_clearance = Vec::with_capacity(n_near);
    let mut initial_margin = Vec::with_capacity(n_near);
    let mut any_initial_margin = false;
    let mut all_initial_ge_2cm = true;

    for &(px, py) in &near_pts {
        let d = match box_clearance(px, py, xmin, xmax, ymin, ymax) {
            Some(v) => v,
            None => return 1,
        };
        let im = in_margin(d, margin);
        if im {
            any_initial_margin = true;
            if d < 0.02 {
                all_initial_ge_2cm = false;
            }
        }
        initial_clearance.push(d);
        initial_margin.push(im);
    }

    let egress = angular == 0.0 && linear.abs() <= 0.10 && all_initial_ge_2cm;
    let mut previous_clearance = initial_clearance.clone();
    let mut distances = vec![0.0_f64; n_near];

    for k in 0..steps {
        let t = if steps == 1 {
            0.0
        } else {
            horizon * ((k as f64) / ((steps - 1) as f64))
        };
        if !t.is_finite() {
            return 1;
        }
        let theta = angular * t;
        if !theta.is_finite() {
            return 1;
        }
        let (s, c) = theta.sin_cos();
        let (x, y) = if curved {
            (r_turn * s, r_turn * (1.0 - c))
        } else {
            (linear * t, 0.0)
        };
        if !(x.is_finite() && y.is_finite()) {
            return 1;
        }

        let mut any_box = false;
        for &(ox, oy) in &near_pts {
            let dx = ox - x;
            let dy = oy - y;
            let px = c * dx + s * dy;
            let py = -s * dx + c * dy;
            if !(dx.is_finite() && dy.is_finite() && px.is_finite() && py.is_finite()) {
                return 1;
            }
            if px >= bx_min && px <= bx_max && py >= by_min && py <= by_max {
                any_box = true;
                break;
            }
        }
        if !any_box {
            continue;
        }

        let mut any_overlap = false;
        for (idx, &(ox, oy)) in near_pts.iter().enumerate() {
            let dx = ox - x;
            let dy = oy - y;
            let px = c * dx + s * dy;
            let py = -s * dx + c * dy;
            if !(dx.is_finite() && dy.is_finite() && px.is_finite() && py.is_finite()) {
                return 1;
            }
            let dist = match box_clearance(px, py, xmin, xmax, ymin, ymax) {
                Some(v) => v,
                None => return 1,
            };
            distances[idx] = dist;
            let in_box = px >= bx_min && px <= bx_max && py >= by_min && py <= by_max;
            if in_box && in_margin(dist, margin) {
                any_overlap = true;
                if !egress || !initial_margin[idx] {
                    return 1;
                }
            }
        }
        if any_overlap {
            for idx in 0..n_near {
                if initial_margin[idx] {
                    if distances[idx] < previous_clearance[idx] - 1e-6 {
                        return 1;
                    }
                    if t > 0.0 && distances[idx] <= initial_clearance[idx] {
                        return 1;
                    }
                }
            }
        }
        if egress && any_initial_margin {
            previous_clearance.copy_from_slice(&distances);
        }
    }

    0
}

// ============================================================================
// Kernel 3: RGB-D strided projection + spatial voxel hash downsampling
// ============================================================================

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RgbdProjectResult {
    pub status: i32,
    pub out_count: usize,
    pub total_unique: usize,
    pub valid_pixels: usize,
    pub skipped_non_finite: usize,
    pub skipped_out_of_range: usize,
}

#[inline]
fn hash_voxel_key(kx: i64, ky: i64, kz: i64) -> usize {
    let mut h = (kx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= (ky as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (kz as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 31;
    h as usize
}

/// Fast zero-dependency open-addressing hash set for 3D integer voxel keys.
struct VoxelKeySet {
    keys: Vec<(i64, i64, i64)>,
    occupied: Vec<bool>,
    mask: usize,
    len: usize,
}

impl VoxelKeySet {
    fn with_expected(expected: usize) -> Self {
        let cap = (expected.saturating_mul(2)).next_power_of_two().max(64);
        Self {
            keys: vec![(0, 0, 0); cap],
            occupied: vec![false; cap],
            mask: cap - 1,
            len: 0,
        }
    }

    fn grow(&mut self) {
        let new_cap = self.keys.len().saturating_mul(2);
        let new_mask = new_cap - 1;
        let mut new_keys = vec![(0, 0, 0); new_cap];
        let mut new_occ = vec![false; new_cap];
        for (idx, &occ) in self.occupied.iter().enumerate() {
            if occ {
                let k = self.keys[idx];
                let mut slot = hash_voxel_key(k.0, k.1, k.2) & new_mask;
                while new_occ[slot] {
                    slot = (slot + 1) & new_mask;
                }
                new_occ[slot] = true;
                new_keys[slot] = k;
            }
        }
        self.keys = new_keys;
        self.occupied = new_occ;
        self.mask = new_mask;
    }

    /// Insert key; returns `true` if newly inserted, `false` if already present.
    #[inline]
    fn insert(&mut self, key: (i64, i64, i64)) -> bool {
        if self.len.saturating_mul(2) >= self.keys.len() {
            self.grow();
        }
        let mut slot = hash_voxel_key(key.0, key.1, key.2) & self.mask;
        loop {
            if !self.occupied[slot] {
                self.occupied[slot] = true;
                self.keys[slot] = key;
                self.len += 1;
                return true;
            }
            if self.keys[slot] == key {
                return false;
            }
            slot = (slot + 1) & self.mask;
        }
    }
}

/// Project a `(height x width)` float32 depth image + uint8 RGB image using `k_3x3`
/// intrinsics and `t_4x4` optical-to-fixed rigid transform with `stride` and spatial
/// `voxel_m` hash deduplication (keeping the first valid pixel per voxel in row-major order).
///
/// Output layout:
/// - `out_points_ptr`: `6 * out_cap` f64 values (`[x, y, z, r, g, b]` with `r, g, b` in `[0.0, 1.0]`).
/// - `out_keys_ptr`: optional (nullable) `3 * out_cap` i64 values (`[kx, ky, kz]`).
///
/// # Safety
/// - `depth_ptr` must be aligned and valid for reads of `height * width` `f32` elements.
/// - `rgb_ptr` must be valid for reads of `height * width * 3` `u8` elements.
/// - `k_3x3_ptr` and `t_4x4_ptr` must be aligned and valid for reads of 9 and 16 `f64` elements.
/// - `out_points_ptr` (when `out_cap > 0`), optional `out_keys_ptr` (when non-null and `out_cap > 0`),
///   and optional `out_result` (when non-null) must be aligned, valid for writes, mutually disjoint,
///   and disjoint from all input buffers.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nara_rgbd_voxel_project(
    depth_ptr: *const f32,
    rgb_ptr: *const u8,
    height: usize,
    width: usize,
    k_3x3_ptr: *const f64,
    t_4x4_ptr: *const f64,
    stride: usize,
    min_depth: f64,
    max_depth: f64,
    voxel_m: f64,
    out_points_ptr: *mut f64,
    out_keys_ptr: *mut i64,
    out_cap: usize,
    out_result: *mut RgbdProjectResult,
) -> i32 {
    let res_range = match validate_out_struct_range(out_result) {
        Some(r) => r,
        None => return STATUS_INVALID_INPUT,
    };

    let n_pixels = match height.checked_mul(width) {
        Some(n) if height > 0 && width > 0 => n,
        _ => {
            if !out_result.is_null() {
                *out_result = RgbdProjectResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };

    let (depth_total, depth_range) = match validate_buffer_meta(depth_ptr, n_pixels, 1) {
        Some(v) => v,
        None => {
            if !out_result.is_null() {
                *out_result = RgbdProjectResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };
    let (rgb_total, rgb_range) = match validate_buffer_meta(rgb_ptr, n_pixels, 3) {
        Some(v) => v,
        None => {
            if !out_result.is_null() && !res_range.overlaps(depth_range) {
                *out_result = RgbdProjectResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };
    let (k_total, k_range) = match validate_buffer_meta(k_3x3_ptr, 9, 1) {
        Some(v) => v,
        None => {
            if !out_result.is_null()
                && !res_range.overlaps(depth_range)
                && !res_range.overlaps(rgb_range)
            {
                *out_result = RgbdProjectResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };
    let (t_total, t_range) = match validate_buffer_meta(t_4x4_ptr, 16, 1) {
        Some(v) => v,
        None => {
            if !out_result.is_null()
                && !res_range.overlaps(depth_range)
                && !res_range.overlaps(rgb_range)
                && !res_range.overlaps(k_range)
            {
                *out_result = RgbdProjectResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };
    let (pts_total, pts_range) = match validate_buffer_meta(out_points_ptr, out_cap, 6) {
        Some(v) => v,
        None => {
            if !out_result.is_null()
                && !res_range.overlaps(depth_range)
                && !res_range.overlaps(rgb_range)
                && !res_range.overlaps(k_range)
                && !res_range.overlaps(t_range)
            {
                *out_result = RgbdProjectResult {
                    status: STATUS_INVALID_INPUT,
                    ..Default::default()
                };
            }
            return STATUS_INVALID_INPUT;
        }
    };
    let (keys_total, keys_range) = if out_keys_ptr.is_null() {
        (0, ByteRange::empty())
    } else {
        match validate_buffer_meta(out_keys_ptr, out_cap, 3) {
            Some(v) => v,
            None => {
                if !out_result.is_null()
                    && !res_range.overlaps(depth_range)
                    && !res_range.overlaps(rgb_range)
                    && !res_range.overlaps(k_range)
                    && !res_range.overlaps(t_range)
                    && !res_range.overlaps(pts_range)
                {
                    *out_result = RgbdProjectResult {
                        status: STATUS_INVALID_INPUT,
                        ..Default::default()
                    };
                }
                return STATUS_INVALID_INPUT;
            }
        }
    };

    let inputs = [depth_range, rgb_range, k_range, t_range];
    let outputs = [pts_range, keys_range, res_range];
    for &out_r in &outputs {
        for &in_r in &inputs {
            if out_r.overlaps(in_r) {
                return STATUS_INVALID_INPUT;
            }
        }
    }
    if pts_range.overlaps(keys_range)
        || pts_range.overlaps(res_range)
        || keys_range.overlaps(res_range)
    {
        return STATUS_INVALID_INPUT;
    }

    let mut res = RgbdProjectResult {
        status: STATUS_INVALID_INPUT,
        ..Default::default()
    };

    let write_res = |r: RgbdProjectResult| -> i32 {
        if !out_result.is_null() {
            *out_result = r;
        }
        r.status
    };

    if stride == 0 {
        return write_res(res);
    }
    if !(min_depth.is_finite() && max_depth.is_finite() && voxel_m.is_finite()) {
        return write_res(res);
    }
    if min_depth < 0.0 || max_depth <= min_depth || voxel_m <= 0.0 {
        return write_res(res);
    }

    let k = slice_from_validated(k_3x3_ptr, k_total);
    let t = slice_from_validated(t_4x4_ptr, t_total);
    if !k.iter().all(|v| v.is_finite()) || !t.iter().all(|v| v.is_finite()) {
        return write_res(res);
    }
    let fx = k[0];
    let cx = k[2];
    let fy = k[4];
    let cy = k[5];
    if fx <= 0.0 || fy <= 0.0 {
        return write_res(res);
    }

    let depth = slice_from_validated(depth_ptr, depth_total);
    let rgb = slice_from_validated(rgb_ptr, rgb_total);
    let out_points = slice_from_validated_mut(out_points_ptr, pts_total);
    let mut out_keys = if keys_total > 0 {
        Some(slice_from_validated_mut(out_keys_ptr, keys_total))
    } else {
        None
    };

    let rows_sampled = height.div_ceil(stride);
    let cols_sampled = width.div_ceil(stride);
    let expected = rows_sampled.saturating_mul(cols_sampled).min(65_536);
    let mut seen = VoxelKeySet::with_expected(expected);

    let r00 = t[0];
    let r01 = t[1];
    let r02 = t[2];
    let tx = t[3];
    let r10 = t[4];
    let r11 = t[5];
    let r12 = t[6];
    let ty = t[7];
    let r20 = t[8];
    let r21 = t[9];
    let r22 = t[10];
    let tz = t[11];

    let mut overflow = false;
    let mut v = 0usize;
    while v < height {
        let row_base = v * width;
        let v_f = v as f64;
        let mut u = 0usize;
        while u < width {
            let pix_idx = row_base + u;
            let z_raw = depth[pix_idx];
            if !z_raw.is_finite() {
                res.skipped_non_finite += 1;
                u = u.saturating_add(stride);
                continue;
            }
            let z = z_raw as f64;
            if z < min_depth || z > max_depth {
                res.skipped_out_of_range += 1;
                u = u.saturating_add(stride);
                continue;
            }

            let xc = ((u as f64) - cx) * z / fx;
            let yc = (v_f - cy) * z / fy;
            let wx = r00 * xc + r01 * yc + r02 * z + tx;
            let wy = r10 * xc + r11 * yc + r12 * z + ty;
            let wz = r20 * xc + r21 * yc + r22 * z + tz;

            if !(wx.is_finite() && wy.is_finite() && wz.is_finite()) {
                res.skipped_non_finite += 1;
                u = u.saturating_add(stride);
                continue;
            }

            let qx = (wx / voxel_m).floor();
            let qy = (wy / voxel_m).floor();
            let qz = (wz / voxel_m).floor();
            if !(qx.is_finite()
                && qy.is_finite()
                && qz.is_finite()
                && qx.abs() < 9.0e18
                && qy.abs() < 9.0e18
                && qz.abs() < 9.0e18)
            {
                res.skipped_non_finite += 1;
                u = u.saturating_add(stride);
                continue;
            }

            res.valid_pixels += 1;
            let key = (qx as i64, qy as i64, qz as i64);
            if seen.insert(key) {
                res.total_unique += 1;
                if res.out_count >= out_cap {
                    overflow = true;
                } else {
                    let rgb_base = pix_idx * 3;
                    let pt_base = res.out_count * 6;
                    out_points[pt_base] = wx;
                    out_points[pt_base + 1] = wy;
                    out_points[pt_base + 2] = wz;
                    out_points[pt_base + 3] = (rgb[rgb_base] as f64) / 255.0;
                    out_points[pt_base + 4] = (rgb[rgb_base + 1] as f64) / 255.0;
                    out_points[pt_base + 5] = (rgb[rgb_base + 2] as f64) / 255.0;
                    if let Some(ref mut keys_buf) = out_keys {
                        let key_base = res.out_count * 3;
                        keys_buf[key_base] = key.0;
                        keys_buf[key_base + 1] = key.1;
                        keys_buf[key_base + 2] = key.2;
                    }
                    res.out_count += 1;
                }
            }

            u = u.saturating_add(stride);
        }
        v = v.saturating_add(stride);
    }

    res.status = if overflow {
        STATUS_BUFFER_TOO_SMALL
    } else {
        STATUS_OK
    };
    write_res(res)
}

// ============================================================================
// Kernel 4: Batch 2D occupancy grid footprint clearance
// ============================================================================

/// Evaluate circular 2D footprint clearance across `n_poses` candidate `(x, y)`
/// positions in one C call against a row-major `i16` occupancy grid (`height x width`).
///
/// Output per pose (`out_free_ptr[m]`):
/// - `1`: every grid cell intersecting the closed disk of radius `footprint_radius`
///   centered at `(x, y)` lies strictly inside `[0, width) x [0, height)` and satisfies
///   `0 <= grid[cell] < occ_threshold`.
/// - `0`: blocked, unknown (`< 0`), out-of-bounds, or non-finite (`NaN`/`Inf`) pose.
///
/// On invalid grid parameters, zero-fills `out_free_ptr` (when valid & non-overlapping)
/// fail-closed and returns `STATUS_INVALID_INPUT (-1)`.
///
/// # Safety
/// - `grid_ptr` must be aligned and valid for reads of `height * width` `i16` elements.
/// - When `n_poses > 0`, `poses_xy_ptr` must be aligned and valid for reads of
///   `n_poses * 2` `f64` elements, and `out_free_ptr` must be valid for writes of
///   `n_poses` `u8` elements and disjoint from `grid_ptr` and `poses_xy_ptr`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn nara_footprint_batch_free(
    grid_ptr: *const i16,
    height: usize,
    width: usize,
    origin_x: f64,
    origin_y: f64,
    resolution: f64,
    footprint_radius: f64,
    occ_threshold: i16,
    poses_xy_ptr: *const f64,
    n_poses: usize,
    out_free_ptr: *mut u8,
) -> i32 {
    let (out_total, out_range) = match validate_buffer_meta(out_free_ptr, n_poses, 1) {
        Some(v) => v,
        None => return STATUS_INVALID_INPUT,
    };

    // Validate input buffer ranges before mutating out_free_ptr to prevent aliasing UB.
    let grid_len = height.checked_mul(width);
    let grid_meta = grid_len
        .filter(|&n| n > 0)
        .and_then(|n| validate_buffer_meta(grid_ptr, n, 1));
    let poses_meta = validate_buffer_meta(poses_xy_ptr, n_poses, 2);

    if let Some((_, g_range)) = grid_meta {
        if out_range.overlaps(g_range) {
            return STATUS_INVALID_INPUT;
        }
    }
    if let Some((_, p_range)) = poses_meta {
        if out_range.overlaps(p_range) {
            return STATUS_INVALID_INPUT;
        }
    }

    let out_free = slice_from_validated_mut(out_free_ptr, out_total);
    out_free.fill(0);

    let (grid_total, _) = match grid_meta {
        Some(v) => v,
        None => return STATUS_INVALID_INPUT,
    };
    if !(origin_x.is_finite()
        && origin_y.is_finite()
        && resolution.is_finite()
        && footprint_radius.is_finite())
    {
        return STATUS_INVALID_INPUT;
    }
    if resolution <= 0.0 || footprint_radius < 0.0 {
        return STATUS_INVALID_INPUT;
    }
    if n_poses == 0 {
        return STATUS_OK;
    }
    let (poses_total, _) = match poses_meta {
        Some(v) => v,
        None => return STATUS_INVALID_INPUT,
    };

    let grid = slice_from_validated(grid_ptr, grid_total);
    let poses = slice_from_validated(poses_xy_ptr, poses_total);
    let r_sq = footprint_radius * footprint_radius;
    if !r_sq.is_finite() {
        return STATUS_INVALID_INPUT;
    }
    let w_f = width as f64;
    let h_f = height as f64;

    for m in 0..n_poses {
        let px = poses[m * 2];
        let py = poses[m * 2 + 1];
        if !(px.is_finite() && py.is_finite()) {
            out_free[m] = 0;
            continue;
        }

        let min_gx_f = ((px - footprint_radius - origin_x) / resolution).floor();
        let max_gx_f = ((px + footprint_radius - origin_x) / resolution).floor();
        let min_gy_f = ((py - footprint_radius - origin_y) / resolution).floor();
        let max_gy_f = ((py + footprint_radius - origin_y) / resolution).floor();

        if !(min_gx_f.is_finite()
            && max_gx_f.is_finite()
            && min_gy_f.is_finite()
            && max_gy_f.is_finite())
        {
            out_free[m] = 0;
            continue;
        }
        if min_gx_f < 0.0 || min_gy_f < 0.0 || max_gx_f >= w_f || max_gy_f >= h_f {
            out_free[m] = 0;
            continue;
        }

        let min_gx = min_gx_f as usize;
        let max_gx = max_gx_f as usize;
        let min_gy = min_gy_f as usize;
        let max_gy = max_gy_f as usize;
        if min_gx > max_gx || min_gy > max_gy || max_gx >= width || max_gy >= height {
            out_free[m] = 0;
            continue;
        }

        if footprint_radius == 0.0 {
            let cell = grid[min_gy * width + min_gx];
            out_free[m] = u8::from(cell >= 0 && cell < occ_threshold);
            continue;
        }

        let mut is_free = true;
        'outer: for gy in min_gy..=max_gy {
            let y0 = origin_y + (gy as f64) * resolution;
            let y1 = y0 + resolution;
            if !(y0.is_finite() && y1.is_finite() && y0 <= y1) {
                is_free = false;
                break 'outer;
            }
            let cy = py.clamp(y0, y1);
            let dy = py - cy;
            let dy_sq = dy * dy;
            if !dy_sq.is_finite() {
                is_free = false;
                break 'outer;
            }
            if dy_sq > r_sq {
                continue;
            }
            let row_offset = gy * width;
            for gx in min_gx..=max_gx {
                let x0 = origin_x + (gx as f64) * resolution;
                let x1 = x0 + resolution;
                if !(x0.is_finite() && x1.is_finite() && x0 <= x1) {
                    is_free = false;
                    break 'outer;
                }
                let cx = px.clamp(x0, x1);
                let dx = px - cx;
                let d2 = dx * dx + dy_sq;
                if !d2.is_finite() {
                    is_free = false;
                    break 'outer;
                }
                if d2 <= r_sq {
                    let cell = grid[row_offset + gx];
                    if cell < 0 || cell >= occ_threshold {
                        is_free = false;
                        break 'outer;
                    }
                }
            }
        }
        out_free[m] = u8::from(is_free);
    }

    STATUS_OK
}

// ============================================================================
// Comprehensive Rust Unit & Adversarial FFI Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_version_is_positive() {
        assert_eq!(nara_fast_core_abi_version(), 1);
    }

    #[test]
    fn lidar_filter_normal_and_close_cluster() {
        let ranges = [
            0.05, 0.05, 0.05,
            2.0, 2.0, 2.0,
            f64::INFINITY,
            0.05, 0.05,
            2.5,
        ];
        let mut out_xy = [0.0_f64; 20];
        let mut res = LidarFilterResult::default();
        let status = unsafe {
            nara_filter_lidar_scan(
                ranges.as_ptr(),
                ranges.len(),
                0.10,
                10.0,
                0.0,
                0.1,
                6.0,
                1.0,
                0.0,
                0.5,
                0.0,
                -0.21,
                0.97,
                -0.33,
                0.42,
                0.8,
                3,
                out_xy.as_mut_ptr(),
                ranges.len(),
                &mut res,
            )
        };
        assert_eq!(status, STATUS_OK);
        assert_eq!(res.usable_count, 8);
        assert_eq!(res.close_hazard_count, 3);
        assert_eq!(res.pos_inf_count, 1);
        assert_eq!(res.non_finite_count, 0);
        assert_eq!(res.self_filtered_count, 3);
        assert_eq!(res.out_count, 4);
    }

    #[test]
    fn lidar_filter_close_cluster_outside_footprint_preserved() {
        let ranges = [0.04, 0.04, 0.04, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0];
        let mut out_xy = [0.0_f64; 20];
        let mut res = LidarFilterResult::default();
        let status = unsafe {
            nara_filter_lidar_scan(
                ranges.as_ptr(),
                ranges.len(),
                0.10,
                10.0,
                0.0,
                0.05,
                6.0,
                1.0,
                0.0,
                1.0,
                0.0,
                -0.21,
                0.97,
                -0.33,
                0.42,
                0.8,
                3,
                out_xy.as_mut_ptr(),
                ranges.len(),
                &mut res,
            )
        };
        assert_eq!(status, STATUS_OK);
        assert_eq!(res.close_hazard_count, 3);
        assert_eq!(res.out_count, 10);
        assert!((out_xy[0] - 1.10).abs() < 1e-12);
        assert!(out_xy[1].abs() < 1e-12);
    }

    #[test]
    fn lidar_filter_fail_closed_on_nan_low_usable_and_bad_params() {
        let nan_ranges = [f64::NAN, f64::NEG_INFINITY, 1.0, 1.0, 1.0];
        let mut out_xy = [0.0_f64; 10];
        let mut res = LidarFilterResult::default();
        let status = unsafe {
            nara_filter_lidar_scan(
                nan_ranges.as_ptr(),
                nan_ranges.len(),
                0.10,
                10.0,
                0.0,
                0.1,
                6.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                0.8,
                3,
                out_xy.as_mut_ptr(),
                5,
                &mut res,
            )
        };
        assert_eq!(status, STATUS_LOW_USABLE_RATIO);
        assert_eq!(res.non_finite_count, 2);
        assert_eq!(res.usable_count, 3);
        assert_eq!(res.out_count, 0);

        let good = [1.0, 1.0, 1.0];
        let status2 = unsafe {
            nara_filter_lidar_scan(
                good.as_ptr(),
                good.len(),
                0.10,
                10.0,
                0.0,
                0.1,
                6.0,
                2.0,
                0.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                0.8,
                3,
                out_xy.as_mut_ptr(),
                5,
                &mut res,
            )
        };
        assert_eq!(status2, STATUS_INVALID_INPUT);

        let status3 = unsafe {
            nara_filter_lidar_scan(
                good.as_ptr(),
                0,
                0.10,
                10.0,
                0.0,
                0.1,
                6.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                0.8,
                3,
                out_xy.as_mut_ptr(),
                5,
                &mut res,
            )
        };
        assert_eq!(status3, STATUS_INVALID_INPUT);
    }

    #[test]
    fn swept_clearance_straight_curved_empty_and_fail_closed() {
        let pts = [2.0_f64, 0.0, 3.0, 1.0];
        let c = unsafe {
            nara_swept_collision_min_clearance(pts.as_ptr(), 2, 0.5, 0.0, 1.0, 11, 0.4, 0.1)
        };
        assert!((c - 1.0).abs() < 1e-12);

        let c_hit = unsafe {
            nara_swept_collision_min_clearance(pts.as_ptr(), 2, 1.8, 0.0, 1.0, 11, 0.4, 0.1)
        };
        assert_eq!(c_hit, 0.0);

        let c_empty = unsafe {
            nara_swept_collision_min_clearance(std::ptr::null(), 0, 0.5, 0.2, 1.0, 10, 0.4, 0.1)
        };
        assert!(c_empty.is_infinite() && c_empty.is_sign_positive());

        let bad_pts = [2.0_f64, f64::NAN];
        let c_nan = unsafe {
            nara_swept_collision_min_clearance(bad_pts.as_ptr(), 1, 0.5, 0.0, 1.0, 11, 0.4, 0.1)
        };
        assert_eq!(c_nan, -1.0);

        let c_nan_v = unsafe {
            nara_swept_collision_min_clearance(pts.as_ptr(), 2, f64::NAN, 0.0, 1.0, 11, 0.4, 0.1)
        };
        assert_eq!(c_nan_v, -1.0);

        let c_zero_steps = unsafe {
            nara_swept_collision_min_clearance(pts.as_ptr(), 2, 0.5, 0.0, 1.0, 0, 0.4, 0.1)
        };
        assert_eq!(c_zero_steps, -1.0);

        // Upper bound: steps == 4096 succeeds, steps > 4096 (including 10_000_000) fails closed (-1.0)
        let c_max_steps = unsafe {
            nara_swept_collision_min_clearance(pts.as_ptr(), 2, 0.5, 0.0, 1.0, 4096, 0.4, 0.1)
        };
        assert!((c_max_steps - 1.0).abs() < 1e-12);

        for bad_steps in [4097usize, 10_000_000, usize::MAX] {
            let c_over = unsafe {
                nara_swept_collision_min_clearance(
                    pts.as_ptr(),
                    2,
                    0.5,
                    0.0,
                    1.0,
                    bad_steps,
                    0.4,
                    0.1,
                )
            };
            assert_eq!(c_over, -1.0);
            let c_over_empty = unsafe {
                nara_swept_collision_min_clearance(
                    std::ptr::null(),
                    0,
                    0.5,
                    0.0,
                    1.0,
                    bad_steps,
                    0.4,
                    0.1,
                )
            };
            assert_eq!(c_over_empty, -1.0);
        }

        // Extreme horizon_s = f64::MAX with finite v * horizon_s divides (k / denom) first (no k * horizon_s overflow)
        let extreme_h_pts = [1e150_f64, -1e150, 2.0, 0.0];
        let c_extreme_h = unsafe {
            nara_swept_collision_min_clearance(
                extreme_h_pts.as_ptr(),
                2,
                0.5,
                0.0,
                f64::MAX,
                25,
                0.4,
                0.1,
            )
        };
        assert!((c_extreme_h - 1.5).abs() < 1e-12);
    }

    #[test]
    fn swept_box_collision_matches_egress_and_overflow_fail_closed() {
        let pts = [1.05_f64, 0.0];
        let fwd = unsafe {
            nara_swept_box_collision(pts.as_ptr(), 1, 0.10, 0.0, 1.2, 0.12, -0.21, 0.97, -0.33, 0.42)
        };
        assert_eq!(fwd, 1);

        let rev = unsafe {
            nara_swept_box_collision(pts.as_ptr(), 1, -0.08, 0.0, 1.2, 0.12, -0.21, 0.97, -0.33, 0.42)
        };
        assert_eq!(rev, 0);

        let turn = unsafe {
            nara_swept_box_collision(pts.as_ptr(), 1, -0.05, 0.2, 1.2, 0.12, -0.21, 0.97, -0.33, 0.42)
        };
        assert_eq!(turn, 1);

        let bad = [f64::NAN, 0.0];
        let nan_res = unsafe {
            nara_swept_box_collision(bad.as_ptr(), 1, 0.1, 0.0, 1.2, 0.12, -0.21, 0.97, -0.33, 0.42)
        };
        assert_eq!(nan_res, 1);

        // Extreme velocity / r_turn overflow MUST fail closed (1), never return clear (0)!
        let inside = [0.0_f64, 0.0];
        assert_eq!(
            unsafe {
                nara_swept_box_collision(inside.as_ptr(), 1, 1e305, 1e-5, 1.2, 0.12, -0.21, 0.97, -0.33, 0.42)
            },
            1
        );
        let ahead = [2.0_f64, 0.0];
        assert_eq!(
            unsafe {
                nara_swept_box_collision(ahead.as_ptr(), 1, 1e308, 0.0, 10.0, 0.12, -0.21, 0.97, -0.33, 0.42)
            },
            1
        );
        assert_eq!(
            unsafe {
                nara_swept_box_collision(ahead.as_ptr(), 1, 0.5, 1e308, 10.0, 0.12, -0.21, 0.97, -0.33, 0.42)
            },
            1
        );
        // Trajectory requiring > 4096 steps (e.g. 500 m/s * 1.0 s -> 16,668 steps) MUST fail closed (1)
        // instead of clamping steps and tunneling past mid-arc obstacles!
        let mid_obstacle = [250.0_f64, 0.0];
        assert_eq!(
            unsafe {
                nara_swept_box_collision(mid_obstacle.as_ptr(), 1, 500.0, 0.0, 1.0, 0.12, -0.21, 0.97, -0.33, 0.42)
            },
            1
        );
        assert_eq!(
            unsafe {
                nara_swept_box_collision(std::ptr::null(), 0, 300_000.0, 0.0, 1.0, 0.12, -0.21, 0.97, -0.33, 0.42)
            },
            1
        );
        // Subnormal velocity * f64::MAX horizon stays finite (0.179m arc, 25 steps) without k * horizon overflow
        assert_eq!(
            unsafe {
                nara_swept_box_collision(ahead.as_ptr(), 1, 1e-310, 0.0, f64::MAX, 0.12, -0.21, 0.97, -0.33, 0.42)
            },
            0
        );
    }

    #[test]
    fn rgbd_voxel_project_dedup_bounds_and_skips_non_finite() {
        let h = 4usize;
        let w = 4usize;
        let mut depth = [2.0_f32; 16];
        depth[0] = f32::NAN;
        depth[1] = 0.05;
        depth[2] = 20.0;
        let mut rgb = [0_u8; 48];
        for i in 0..16 {
            rgb[i * 3] = 255;
            rgb[i * 3 + 1] = 128;
            rgb[i * 3 + 2] = 0;
        }
        let k = [200.0, 0.0, 2.0, 0.0, 200.0, 2.0, 0.0, 0.0, 1.0];
        let t = [
            1.0, 0.0, 0.0, 1.5,
            0.0, 1.0, 0.0, 2.5,
            0.0, 0.0, 1.0, 3.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut out_pts = [0.0_f64; 16 * 6];
        let mut out_keys = [0_i64; 16 * 3];
        let mut res = RgbdProjectResult::default();
        let status = unsafe {
            nara_rgbd_voxel_project(
                depth.as_ptr(),
                rgb.as_ptr(),
                h,
                w,
                k.as_ptr(),
                t.as_ptr(),
                1,
                0.25,
                8.0,
                1.0,
                out_pts.as_mut_ptr(),
                out_keys.as_mut_ptr(),
                16,
                &mut res,
            )
        };
        assert_eq!(status, STATUS_OK);
        assert_eq!(res.skipped_non_finite, 1);
        assert_eq!(res.skipped_out_of_range, 2);
        assert_eq!(res.valid_pixels, 13);
        assert_eq!(res.out_count, 1);
        assert_eq!(res.total_unique, 1);
        assert_eq!(&out_keys[0..3], &[1, 2, 5]);
        assert!((out_pts[3] - 1.0).abs() < 1e-12);
        assert!((out_pts[4] - 128.0 / 255.0).abs() < 1e-12);
        assert_eq!(out_pts[5], 0.0);

        // min_depth == max_depth fails closed
        let st_eq = unsafe {
            nara_rgbd_voxel_project(
                depth.as_ptr(),
                rgb.as_ptr(),
                h,
                w,
                k.as_ptr(),
                t.as_ptr(),
                1,
                2.0,
                2.0,
                1.0,
                out_pts.as_mut_ptr(),
                out_keys.as_mut_ptr(),
                16,
                &mut res,
            )
        };
        assert_eq!(st_eq, STATUS_INVALID_INPUT);

        // Huge stride (usize::MAX) saturates cleanly without infinite loop
        let st_huge_stride = unsafe {
            nara_rgbd_voxel_project(
                depth.as_ptr(),
                rgb.as_ptr(),
                h,
                w,
                k.as_ptr(),
                t.as_ptr(),
                usize::MAX,
                0.25,
                8.0,
                1.0,
                out_pts.as_mut_ptr(),
                out_keys.as_mut_ptr(),
                16,
                &mut res,
            )
        };
        assert_eq!(st_huge_stride, STATUS_OK);
        assert_eq!(res.skipped_non_finite, 1); // pixel (0, 0) was NaN

        let bad_k = [0.0, 0.0, 2.0, 0.0, 200.0, 2.0, 0.0, 0.0, 1.0];
        let status_bad = unsafe {
            nara_rgbd_voxel_project(
                depth.as_ptr(),
                rgb.as_ptr(),
                h,
                w,
                bad_k.as_ptr(),
                t.as_ptr(),
                1,
                0.25,
                8.0,
                1.0,
                out_pts.as_mut_ptr(),
                std::ptr::null_mut(),
                16,
                &mut res,
            )
        };
        assert_eq!(status_bad, STATUS_INVALID_INPUT);
    }

    #[test]
    fn footprint_batch_free_normal_unknown_boundary_and_nan() {
        let mut grid = [0_i16; 100];
        grid[5 * 10 + 5] = 100;
        grid[8 * 10 + 2] = -1;

        let poses = [
            0.25, 0.25,
            0.55, 0.55,
            0.25, 0.75,
            0.05, 0.50,
            0.95, 0.50,
            f64::NAN, 0.25,
            0.25, f64::INFINITY,
        ];
        let mut out = [99_u8; 7];
        let status = unsafe {
            nara_footprint_batch_free(
                grid.as_ptr(),
                10,
                10,
                0.0,
                0.0,
                0.1,
                0.12,
                25,
                poses.as_ptr(),
                7,
                out.as_mut_ptr(),
            )
        };
        assert_eq!(status, STATUS_OK);
        assert_eq!(out, [1, 0, 0, 0, 0, 0, 0]);

        let mut out_zero = [99_u8; 2];
        let p_zero = [0.25, 0.25, 0.55, 0.55];
        let status_zero = unsafe {
            nara_footprint_batch_free(
                grid.as_ptr(),
                10,
                10,
                0.0,
                0.0,
                0.1,
                0.0,
                25,
                p_zero.as_ptr(),
                2,
                out_zero.as_mut_ptr(),
            )
        };
        assert_eq!(status_zero, STATUS_OK);
        assert_eq!(out_zero, [1, 0]);

        let mut out_bad = [1_u8; 2];
        let status_bad = unsafe {
            nara_footprint_batch_free(
                grid.as_ptr(),
                10,
                10,
                0.0,
                0.0,
                f64::NAN,
                0.12,
                25,
                p_zero.as_ptr(),
                2,
                out_bad.as_mut_ptr(),
            )
        };
        assert_eq!(status_bad, STATUS_INVALID_INPUT);
        assert_eq!(out_bad, [0, 0]);

        // Extreme finite coordinates (1e308 / -1e308) overflow grid index division -> fail closed (0)
        let mut out_extreme = [1_u8; 3];
        let p_extreme = [1e308_f64, 0.25, -1e308, 0.25, 0.25, 1e308];
        let status_extreme = unsafe {
            nara_footprint_batch_free(
                grid.as_ptr(),
                10,
                10,
                0.0,
                0.0,
                0.05,
                0.12,
                25,
                p_extreme.as_ptr(),
                3,
                out_extreme.as_mut_ptr(),
            )
        };
        assert_eq!(status_extreme, STATUS_OK);
        assert_eq!(out_extreme, [0, 0, 0]);
    }

    #[test]
    fn swept_clearance_curved_arc_and_empty_inputs() {
        let pts = [1.0_f64, 1.5];
        let c = unsafe {
            nara_swept_collision_min_clearance(
                pts.as_ptr(),
                1,
                1.0,
                1.0,
                std::f64::consts::FRAC_PI_2,
                51,
                0.2,
                0.05,
            )
        };
        assert!((c - 0.25).abs() < 1e-6, "got {c}");

        let grid = [0_i16; 4];
        let st = unsafe {
            nara_footprint_batch_free(
                grid.as_ptr(),
                2,
                2,
                0.0,
                0.0,
                0.1,
                0.05,
                25,
                std::ptr::null(),
                0,
                std::ptr::null_mut(),
            )
        };
        assert_eq!(st, STATUS_OK);
    }

    #[test]
    fn ffi_adversarial_overflow_misalignment_and_aliasing_fail_closed() {
        let mut buf = [1.0_f64; 16];
        let mut res = LidarFilterResult::default();

        // 1. out_cap = usize::MAX -> checked_mul fails closed (no saturating_mul UB)
        let st_cap = unsafe {
            nara_filter_lidar_scan(
                buf.as_ptr(),
                4,
                0.1,
                10.0,
                0.0,
                0.1,
                6.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                0.8,
                3,
                buf.as_mut_ptr().add(4),
                usize::MAX,
                &mut res,
            )
        };
        assert_eq!(st_cap, STATUS_INVALID_INPUT);

        // 2. Aliased input & output buffers -> fails closed without creating &mut
        let st_alias = unsafe {
            nara_filter_lidar_scan(
                buf.as_ptr(),
                4,
                0.1,
                10.0,
                0.0,
                0.1,
                6.0,
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                -1.0,
                1.0,
                -1.0,
                0.8,
                3,
                buf.as_mut_ptr(),
                4,
                &mut res,
            )
        };
        assert_eq!(st_alias, STATUS_INVALID_INPUT);

        // 3. Misaligned pointer (offset by 1 byte) -> fails closed without dereference
        let raw_bytes = [0_u8; 64];
        let unaligned_f64 = unsafe { raw_bytes.as_ptr().add(1) as *const f64 };
        let c_unaligned = unsafe {
            nara_swept_collision_min_clearance(unaligned_f64, 2, 0.3, 0.0, 1.0, 10, 0.4, 0.1)
        };
        assert_eq!(c_unaligned, -1.0);

        let box_unaligned = unsafe {
            nara_swept_box_collision(unaligned_f64, 2, 0.3, 0.0, 1.0, 0.1, -0.2, 0.9, -0.3, 0.4)
        };
        assert_eq!(box_unaligned, 1);

        // 4. Aliased out_free_ptr overlapping grid_ptr -> fails closed WITHOUT zeroing grid!
        let mut grid_buf = [42_i16; 16];
        let poses = [0.1_f64, 0.1];
        let st_fp_alias = unsafe {
            nara_footprint_batch_free(
                grid_buf.as_ptr(),
                4,
                4,
                0.0,
                0.0,
                0.1,
                0.05,
                25,
                poses.as_ptr(),
                1,
                grid_buf.as_mut_ptr() as *mut u8,
            )
        };
        assert_eq!(st_fp_alias, STATUS_INVALID_INPUT);
        assert_eq!(grid_buf[0], 42); // Must NOT have zeroed aliased grid!

        // 5. rgbd out_cap = usize::MAX -> fails closed
        let depth = [1.5_f32; 4];
        let rgb = [100_u8; 12];
        let k = [100.0, 0.0, 1.0, 0.0, 100.0, 1.0, 0.0, 0.0, 1.0];
        let t = [
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let mut out_pts = [0.0_f64; 24];
        let mut rgbd_res = RgbdProjectResult::default();
        let st_rgbd_cap = unsafe {
            nara_rgbd_voxel_project(
                depth.as_ptr(),
                rgb.as_ptr(),
                2,
                2,
                k.as_ptr(),
                t.as_ptr(),
                1,
                0.25,
                8.0,
                0.1,
                out_pts.as_mut_ptr(),
                std::ptr::null_mut(),
                usize::MAX,
                &mut rgbd_res,
            )
        };
        assert_eq!(st_rgbd_cap, STATUS_INVALID_INPUT);
    }
}
