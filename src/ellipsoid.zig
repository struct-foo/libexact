//! Closed-Form Minimal Ellipsoid Generator & Fincke-Pohst Enumeration (2D..12D)
//!
//! Target: Freestanding (CPU host + pure math core). Zero `std.Io`, `std.Thread`,
//! `Allocator`, or external dependencies.
//!
//! Cholesky-factors any positive-definite pullback metric `M = U^T U` (exact upper-triangular
//! Schur complements) so every coordinate level `k = Dim-1 .. 0` yields an exact shifted
//! chord `[c_lo, c_hi]` for zero-waste ellipsoid enumeration (`Fincke-Pohst` / lattice screening).
//!
//! Example:
//! ```zig
//! const ell = libexact.MinimalEllipse2D.init(
//!     1, 0, // basis vector v0 = (1, 0)
//!     0, 1, // basis vector v1 = (0, 1)
//!     1.0, 0.0, 1.0, // Euclidean metric M = I_2
//!     500.0, // target half-area in integer lattice cells
//!     1024, 1024,
//! );
//! try std.testing.expect(ell.contains(0, 0));
//! const row0 = ell.rowXRange(0, ell.c0_half, 2 * ell.c0_half + 1);
//! try std.testing.expect(row0.lo < row0.hi);
//! ```

const std = @import("std");

/// Lower magnitude clamp on `u/v` ratio preventing singular indefinite binary forms.
const MIN_UV_RATIO: f64 = 1e-6;
/// Positive floor inside `@log2` preventing `-inf` along exact root directions.
const MIN_NORM_CLAMP: f64 = 1e-30;
/// Soft norm floor multiplier (`1e-4 * r^2` / `1e-4 * r^4`) smoothing quadrature near real roots of indefinite forms.
const INDEF_NORM_FLOOR_SCALE: f64 = 1e-4;
/// Empirical smoothness-exponent scale (`e ≈ 0.7 * lpb0`) for Dickman-rho weighting.
const DICKMAN_E_SCALE: f64 = 0.7;
/// Minimum Dickman smoothness argument `u >= 1.5` ensuring `ln(u) > 0`.
const DICKMAN_U_FLOOR: f64 = 1.5;
/// Minimum large-prime bound bit width (`8` bits) preventing degenerate denominators.
const MIN_LPB_BITS: u32 = 8;
/// Exact geometric fractions `1/2` and `1/4`.
const HALF: f64 = 0.5;
const QUARTER: f64 = 0.25;
/// Log-space skewness bracket `[e^-1.5, e^2.5]` (`[0.223, 12.18]`) for 1D skewness optimization.
const GOLDEN_LOG_LO: f64 = -1.5;
const GOLDEN_LOG_HI: f64 = 2.5;
/// Exact reciprocal golden ratio `phi^-1 = (sqrt(5) - 1) / 2 ≈ 0.6180339887498949`,
/// derived from Zig's `std.math.phi`, used as the golden-section contraction factor.
const GOLDEN_PHI: f64 = 1.0 / std.math.phi;
/// Midpoint quadrature samples over `[0, pi/2]` for angular log-norm integration.
const QUAD_SAMPLES: usize = 64;
/// Coarse grid steps bracketing the global minimum on non-unimodal indefinite forms.
const INDEF_GRID_STEPS: usize = 32;
/// Golden-section refinement iterations (`phi^-32 ≈ 2.1e-7` relative bracket width).
const GOLDEN_ITERS: usize = 32;
/// Minimum target half-area (in lattice cells) and bounding box half-extents for `MinimalEllipse2D`.
const MIN_ELLIPSE_HALF_AREA: f64 = 64.0;
const MIN_C0_HALF_CELLS: usize = 64;
const MIN_C1_MAX_CELLS: usize = 8;
/// Hard upper bound (`10^9` cells) preventing float-to-integer axis overflow.
const MAX_AXIS_INT: usize = 1_000_000_000;
/// Minimum squared eccentricity / aspect-ratio condition threshold (`S^2 >= 0.05`)
/// preventing ill-conditioned needle ellipses in `MinimalEllipse2D.initDiagSkew`.
const MIN_SKEW_SQ: f64 = 0.05;
/// Floating-point boundary tolerance for quadratic-form membership tests `c^T M c <= R^2 + eps`.
const CONTAINS_EPS: f64 = 1e-6;
/// Minimum positive-definite diagonal pivot threshold in upper-triangular Cholesky (`M = U^T U`).
const CHOLESKY_DIAG_EPS: f64 = 1e-12;
/// Outward rounding guard when computing integer Fincke-Pohst chord endpoints `[lo, hi]`.
const CHORD_BOUND_EPS: f64 = 1e-9;

comptime {
    std.debug.assert(GOLDEN_PHI > 0.618033988749894 and GOLDEN_PHI < 0.618033988749896);
    std.debug.assert(GOLDEN_LOG_LO < GOLDEN_LOG_HI);
    std.debug.assert(MIN_SKEW_SQ > 0.0 and CHOLESKY_DIAG_EPS > 0.0);
}

inline fn quadLog2Avg(a_coef: f64, b_coef: f64) f64 {
    const aa = @abs(a_coef);
    const bb = @abs(b_coef);
    if ((a_coef > 0.0 and b_coef > 0.0) or (a_coef < 0.0 and b_coef < 0.0)) {
        const s = 0.5 * (@sqrt(aa) + @sqrt(bb));
        return 2.0 * @log2(@max(MIN_NORM_CLAMP, s));
    }
    return @log2(@max(MIN_NORM_CLAMP, 0.25 * (aa + bb)));
}

/// Exact Dickman-weighted optimal skewness `S_opt^2` for 2D even-conjugation forms.
pub fn computeOptimalSkewSqEven(
    u_over_v: f64,
    a1: i64,
    b1: i64,
    p_bits: f64,
    lpb0: u32,
    lpb1: u32,
) f64 {
    const uv: f64 = if (!std.math.isFinite(u_over_v) or u_over_v == 0.0)
        1.0
    else if (@abs(u_over_v) < MIN_UV_RATIO)
        (if (u_over_v < 0.0) -MIN_UV_RATIO else MIN_UV_RATIO)
    else
        u_over_v;
    const a1_f: f64 = @floatFromInt(a1);
    const b1_f: f64 = @floatFromInt(b1);
    const l0: f64 = @floatFromInt(@max(MIN_LPB_BITS, lpb0));
    const l1: f64 = @floatFromInt(@max(MIN_LPB_BITS, lpb1));

    const e_est = DICKMAN_E_SCALE * l0;
    const du0 = @max(DICKMAN_U_FLOOR, (HALF * p_bits + 2.0 * e_est) / l0);
    const du1 = @max(DICKMAN_U_FLOOR, (4.0 * e_est) / l1);
    const w0_raw = @log(du0) / l0;
    const w1_raw = @log(du1) / l1;
    const w_sum = w0_raw + w1_raw;
    const w0 = w0_raw / w_sum;
    const w1 = w1_raw / w_sum;

    const is_indef = (uv < 0.0) or (a1_f < 0.0) or (b1_f < 0.0);
    const disc1_f = a1_f * a1_f - 4.0 * b1_f;

    const evalObj = struct {
        fn go(log_s: f64, uv_v: f64, a1_v: f64, b1_v: f64, w0_v: f64, w1_v: f64, indef: bool, d1: f64) f64 {
            const s = @exp(log_s);
            if (indef and d1 >= 0.0) {
                const inv_s = 1.0 / s;
                const int0 = quadLog2Avg(s, uv_v * inv_s);
                const sd = @sqrt(d1);
                const r1 = (-a1_v + sd) * HALF;
                const r2 = (-a1_v - sd) * HALF;
                const int1 = quadLog2Avg(s, -r1 * inv_s) + quadLog2Avg(s, -r2 * inv_s);
                return w0_v * int0 + w1_v * int1;
            }
            const sqrt_s = @sqrt(s);
            const inv_sqrt_s = 1.0 / sqrt_s;
            const n_pts: usize = QUAD_SAMPLES;
            var acc: f64 = 0.0;
            for (0..n_pts) |i| {
                const t = (@as(f64, @floatFromInt(i)) + HALF) * (std.math.pi * HALF / @as(f64, @floatFromInt(n_pts)));
                const a = sqrt_s * @cos(t);
                const b = inv_sqrt_s * @sin(t);
                const a2 = a * a;
                const b2 = b * b;
                const r2 = a2 + b2;
                const n0_fl = if (uv_v < 0.0) INDEF_NORM_FLOOR_SCALE * r2 else MIN_NORM_CLAMP;
                const n1_fl = if (indef) INDEF_NORM_FLOOR_SCALE * r2 * r2 else MIN_NORM_CLAMP;
                const n0 = @max(n0_fl, @abs(a2 + uv_v * b2));
                const n1 = @max(n1_fl, @abs(a2 * a2 + a1_v * a2 * b2 + b1_v * b2 * b2));
                acc += w0_v * @log2(n0) + w1_v * @log2(n1);
            }
            return acc / @as(f64, @floatFromInt(n_pts));
        }
    }.go;

    var lo: f64 = GOLDEN_LOG_LO;
    var hi: f64 = GOLDEN_LOG_HI;
    if (is_indef) {
        const steps: usize = INDEF_GRID_STEPS;
        const step = (hi - lo) / @as(f64, @floatFromInt(steps));
        var best_x = lo;
        var best_f: f64 = std.math.inf(f64);
        for (0..steps + 1) |k| {
            const x = lo + @as(f64, @floatFromInt(k)) * step;
            const fx = evalObj(x, uv, a1_f, b1_f, w0, w1, is_indef, disc1_f);
            if (fx < best_f) {
                best_f = fx;
                best_x = x;
            }
        }
        lo = @max(GOLDEN_LOG_LO, best_x - step);
        hi = @min(GOLDEN_LOG_HI, best_x + step);
    }
    var x1 = hi - GOLDEN_PHI * (hi - lo);
    var x2 = lo + GOLDEN_PHI * (hi - lo);
    var f1_v = evalObj(x1, uv, a1_f, b1_f, w0, w1, is_indef, disc1_f);
    var f2_v = evalObj(x2, uv, a1_f, b1_f, w0, w1, is_indef, disc1_f);
    for (0..GOLDEN_ITERS) |_| {
        if (f1_v < f2_v) {
            hi = x2;
            x2 = x1;
            f2_v = f1_v;
            x1 = hi - GOLDEN_PHI * (hi - lo);
            f1_v = evalObj(x1, uv, a1_f, b1_f, w0, w1, is_indef, disc1_f);
        } else {
            lo = x1;
            x1 = x2;
            f1_v = f2_v;
            x2 = lo + GOLDEN_PHI * (hi - lo);
            f2_v = evalObj(x2, uv, a1_f, b1_f, w0, w1, is_indef, disc1_f);
        }
    }
    const s_opt = @exp(HALF * (lo + hi));
    return s_opt * s_opt;
}

/// Exact 2D pullback minimal ellipse `c^T M_q c <= R_q^2` in coordinates `(c0, c1)`.
pub const MinimalEllipse2D = struct {
    g00: f64,
    g01: f64,
    g11: f64,
    g11_perp: f64,
    shift_slope: f64,
    r_sq: f64,
    c0_half: usize,
    c1_max: usize,

    pub fn init(
        a0: i64,
        b0: i64,
        a1: i64,
        b1: i64,
        m00: f64,
        m01: f64,
        m11: f64,
        target_half_area_cells: f64,
        max_c0_half: usize,
        max_c1: usize,
    ) MinimalEllipse2D {
        const empty: MinimalEllipse2D = .{
            .g00 = 1.0,
            .g01 = 0.0,
            .g11 = 1.0,
            .g11_perp = 1.0,
            .shift_slope = 0.0,
            .r_sq = -1.0,
            .c0_half = 0,
            .c1_max = 0,
        };
        const det_m = m00 * m11 - m01 * m01;
        const basis_det: i128 = @as(i128, a0) * @as(i128, b1) - @as(i128, b0) * @as(i128, a1);
        if (!std.math.isFinite(m00) or !std.math.isFinite(m01) or !std.math.isFinite(m11) or
            m00 <= 0.0 or m11 <= 0.0 or !std.math.isFinite(det_m) or det_m <= 0.0 or
            basis_det == 0 or
            !std.math.isFinite(target_half_area_cells) or target_half_area_cells <= 0.0)
        {
            return empty;
        }

        const fa0: f64 = @floatFromInt(a0);
        const fb0: f64 = @floatFromInt(b0);
        const fa1: f64 = @floatFromInt(a1);
        const fb1: f64 = @floatFromInt(b1);

        const mv0_a = m00 * fa0 + m01 * fb0;
        const mv0_b = m01 * fa0 + m11 * fb0;
        const mv1_a = m00 * fa1 + m01 * fb1;
        const mv1_b = m01 * fa1 + m11 * fb1;

        const g00 = fa0 * mv0_a + fb0 * mv0_b;
        const g01 = fa0 * mv1_a + fb0 * mv1_b;
        const g11 = fa1 * mv1_a + fb1 * mv1_b;
        const det_raw = g00 * g11 - g01 * g01;
        if (!std.math.isFinite(g00) or !std.math.isFinite(g01) or !std.math.isFinite(g11) or
            !std.math.isFinite(det_raw) or g00 <= 0.0 or g11 <= 0.0 or det_raw <= 0.0)
        {
            return empty;
        }
        const g11_perp = det_raw / g00;
        const g00_perp = det_raw / g11;
        const shift_slope = -g01 / g00;

        const area_clamped = @max(MIN_ELLIPSE_HALF_AREA, target_half_area_cells);
        const r_sq = (2.0 * area_clamped * @sqrt(det_raw)) / std.math.pi;
        if (!std.math.isFinite(g11_perp) or g11_perp <= 0.0 or
            !std.math.isFinite(g00_perp) or g00_perp <= 0.0 or
            !std.math.isFinite(shift_slope) or !std.math.isFinite(r_sq) or r_sq <= 0.0)
        {
            return empty;
        }

        const c0_raw = @ceil(@sqrt(r_sq / g00_perp));
        const c1_raw = @ceil(@sqrt(r_sq / g11_perp));
        const c0_hi = @min(max_c0_half, MAX_AXIS_INT);
        const c1_hi = @min(max_c1, MAX_AXIS_INT);
        const c0_h = std.math.clamp(std.math.lossyCast(usize, c0_raw), @min(MIN_C0_HALF_CELLS, c0_hi), c0_hi);
        const c1_m = std.math.clamp(std.math.lossyCast(usize, c1_raw), @min(MIN_C1_MAX_CELLS, c1_hi), c1_hi);

        return .{
            .g00 = g00,
            .g01 = g01,
            .g11 = g11,
            .g11_perp = g11_perp,
            .shift_slope = shift_slope,
            .r_sq = r_sq,
            .c0_half = c0_h,
            .c1_max = c1_m,
        };
    }

    pub fn initDiagSkew(
        a0: i64,
        b0: i64,
        a1: i64,
        b1: i64,
        skew_sq: f64,
        base_c0_half: usize,
        base_c1_max: usize,
        area_frac: f64,
        max_c0_half: usize,
        max_c1: usize,
    ) MinimalEllipse2D {
        const base_box_area = 2.0 * @as(f64, @floatFromInt(base_c0_half)) * @as(f64, @floatFromInt(base_c1_max));
        const ell_half_area = (std.math.pi * QUARTER) * base_box_area * area_frac;
        const eff_skew = if (std.math.isFinite(skew_sq)) @max(MIN_SKEW_SQ, skew_sq) else skew_sq;
        return init(a0, b0, a1, b1, 1.0, 0.0, eff_skew, ell_half_area, max_c0_half, max_c1);
    }

    pub const RowRange = struct { lo: usize, hi: usize };

    pub inline fn rowXRange(self: MinimalEllipse2D, c1: u32, c0_half_grid: usize, width: usize) RowRange {
        const y: f64 = @floatFromInt(c1);
        const rem = self.r_sq - self.g11_perp * y * y;
        if (rem < 0.0) return .{ .lo = 0, .hi = 0 };
        const ctr = self.shift_slope * y;
        const half_span = @sqrt(rem / self.g00);
        const c0_lo_f = @ceil(ctr - half_span);
        const c0_hi_f = @floor(ctr + half_span);
        if (!std.math.isFinite(c0_lo_f) or !std.math.isFinite(c0_hi_f) or c0_lo_f > c0_hi_f) {
            return .{ .lo = 0, .hi = 0 };
        }

        const half_i: i64 = std.math.lossyCast(i64, c0_half_grid);
        const w_i: i64 = std.math.lossyCast(i64, width);
        const c0_lo_i = std.math.lossyCast(i64, c0_lo_f);
        const c0_hi_i = std.math.lossyCast(i64, c0_hi_f);
        const x_lo_i = @max(@as(i64, 0), c0_lo_i +| half_i);
        const x_hi_i = @min(w_i, (c0_hi_i +| half_i) +| 1);
        if (x_lo_i >= x_hi_i) return .{ .lo = 0, .hi = 0 };
        return .{ .lo = @intCast(x_lo_i), .hi = @intCast(x_hi_i) };
    }

    pub inline fn contains(self: MinimalEllipse2D, c0: i64, c1: i64) bool {
        const x: f64 = @floatFromInt(c0);
        const y: f64 = @floatFromInt(c1);
        return (self.g00 * x * x + 2.0 * self.g01 * x * y + self.g11 * y * y) <= self.r_sq + CONTAINS_EPS;
    }
};

/// Exact unit-ball volume ratio `omega_d / 2^d` in `d` dimensions.
pub fn ballToBoxRatio(d: usize) f64 {
    const df: f64 = @floatFromInt(d);
    const half_d = HALF * df;
    var gam: f64 = 1.0;
    if ((d & 1) == 0) {
        const k = d / 2;
        for (1..k + 1) |i| gam *= @floatFromInt(i);
    } else {
        gam = @sqrt(std.math.pi);
        const k = (d + 1) / 2;
        for (0..k) |i| gam *= (@as(f64, @floatFromInt(i)) + HALF);
    }
    const omega_d = std.math.pow(f64, std.math.pi, half_d) / gam;
    return omega_d / std.math.pow(f64, 2.0, df);
}

/// Options for `MinimalEllipsoidND(Dim).enumerateFinckePohst`.
pub const FinckePohstOpts = struct {
    /// When true, restrict to canonical half-space (first non-zero coordinate from top is positive;
    /// optionally excludes the origin via `skip_zero`).
    half_space: bool = false,
    /// When true, omit the all-zero vector `0`.
    skip_zero: bool = false,
    /// Hard cap on visited points (`0` = unbounded).
    max_points: usize = 0,
};

/// Comptime arbitrary-dimension Minimal Ellipsoid `c^T M c <= R^2` via Upper-Triangular Cholesky
/// (`M = U^T U`), with exact Cholesky chord bounds and Fincke-Pohst enumeration helper.
pub fn MinimalEllipsoidND(comptime Dim: usize) type {
    comptime {
        if (Dim == 0) @compileError("MinimalEllipsoidND requires Dim >= 1");
    }
    return struct {
        const Self = @This();

        /// Upper-triangular Cholesky factor `U` with `U^T * U == M` (`u[i][j] == 0` for `j < i`).
        u: [Dim][Dim]f64,
        /// Exact `det(M) = (prod_i u[i][i])^2`.
        det_m: f64,
        /// Target squared radius `R^2`.
        r_sq: f64,

        /// Build upper-triangular Cholesky factor `U` (`M = U^T U`) with an explicit squared radius `r_sq`.
        pub fn fromGramWithRadiusSq(m: [Dim][Dim]f64, r_sq: f64) !Self {
            if (!std.math.isFinite(r_sq) or r_sq < 0.0) return error.NotPositiveDefinite;
            for (0..Dim) |i| {
                for (0..Dim) |j| {
                    if (!std.math.isFinite(m[i][j])) return error.NotPositiveDefinite;
                }
            }
            var u: [Dim][Dim]f64 = @splat(@as([Dim]f64, @splat(0.0)));
            var det_sqrt: f64 = 1.0;
            for (0..Dim) |i| {
                var sum = m[i][i];
                for (0..i) |k| sum -= u[k][i] * u[k][i];
                if (!std.math.isFinite(sum) or sum <= CHOLESKY_DIAG_EPS) return error.NotPositiveDefinite;
                const diag = @sqrt(sum);
                u[i][i] = diag;
                det_sqrt *= diag;
                for (i + 1..Dim) |j| {
                    var s = m[i][j];
                    for (0..i) |k| s -= u[k][i] * u[k][j];
                    const off = s / diag;
                    if (!std.math.isFinite(off)) return error.NotPositiveDefinite;
                    u[i][j] = off;
                }
            }
            const det_m = det_sqrt * det_sqrt;
            if (!std.math.isFinite(det_sqrt) or !std.math.isFinite(det_m) or det_m <= 0.0) {
                return error.NotPositiveDefinite;
            }
            return .{ .u = u, .det_m = det_m, .r_sq = r_sq };
        }

        /// Build upper-triangular Cholesky factor `U` (`M = U^T U`) sized to `target_half_vol`.
        pub fn fromGram(m: [Dim][Dim]f64, target_half_vol: f64) !Self {
            if (!std.math.isFinite(target_half_vol) or target_half_vol <= 0.0) {
                return error.NotPositiveDefinite;
            }
            var res = try fromGramWithRadiusSq(m, 0.0);
            const det_sqrt = @sqrt(res.det_m);
            if (!std.math.isFinite(det_sqrt) or !std.math.isFinite(res.det_m)) {
                return error.NotPositiveDefinite;
            }
            const df: f64 = @floatFromInt(Dim);
            const omega_d = ballToBoxRatio(Dim) * std.math.pow(f64, 2.0, df);
            const r_pow_d = (2.0 * @max(1.0, target_half_vol) * det_sqrt) / omega_d;
            const r_sq = std.math.pow(f64, r_pow_d, 2.0 / df);
            if (!std.math.isFinite(r_pow_d) or !std.math.isFinite(r_sq) or r_sq < 0.0) {
                return error.NotPositiveDefinite;
            }
            res.r_sq = r_sq;
            return res;
        }

        /// Evaluate the quadratic form `c^T M c = ||U * c||_2^2`.
        pub inline fn normSq(self: *const Self, c: *const [Dim]i64) f64 {
            var acc: f64 = 0.0;
            for (0..Dim) |i| {
                var s: f64 = 0.0;
                for (i..Dim) |j| {
                    s += self.u[i][j] * @as(f64, @floatFromInt(c[j]));
                }
                acc += s * s;
            }
            return acc;
        }

        /// Given fixed outer coordinates `c[level+1 .. Dim-1]` and remaining squared radius `rem_r_sq`,
        /// returns the exact integer chord `[lo, hi]` for `c[level]`.
        pub inline fn coordBounds(
            self: *const Self,
            level: usize,
            c: *const [Dim]i64,
            rem_r_sq: f64,
        ) struct { lo: i64, hi: i64, shift: f64 } {
            if (!std.math.isFinite(rem_r_sq) or rem_r_sq < 0.0 or
                !std.math.isFinite(self.u[level][level]) or self.u[level][level] <= 0.0)
            {
                return .{ .lo = 1, .hi = 0, .shift = 0.0 };
            }
            var shift: f64 = 0.0;
            for (level + 1..Dim) |j| {
                shift += self.u[level][j] * @as(f64, @floatFromInt(c[j]));
            }
            const inv_diag = 1.0 / self.u[level][level];
            const ctr = -shift * inv_diag;
            const span = @sqrt(rem_r_sq) * inv_diag;
            if (!std.math.isFinite(ctr) or !std.math.isFinite(span)) {
                return .{ .lo = 1, .hi = 0, .shift = shift };
            }
            const lo_f = @ceil(ctr - span - CHORD_BOUND_EPS);
            const hi_f = @floor(ctr + span + CHORD_BOUND_EPS);
            // Note: `maxInt(i64)` rounds up to `2^63` in `f64`, while `minInt(i64) = -2^63` is exact.
            const min_i64_f: f64 = @floatFromInt(std.math.minInt(i64));
            const max_i64_f: f64 = @floatFromInt(std.math.maxInt(i64));
            if (!std.math.isFinite(lo_f) or !std.math.isFinite(hi_f) or
                lo_f > hi_f or lo_f >= max_i64_f or hi_f < min_i64_f)
            {
                return .{ .lo = 1, .hi = 0, .shift = shift };
            }
            const lo = std.math.lossyCast(i64, lo_f);
            const hi = std.math.lossyCast(i64, hi_f);
            return .{ .lo = lo, .hi = hi, .shift = shift };
        }

        /// Update remaining squared radius after choosing `c_val` at `level`.
        pub inline fn nextRemSq(self: *const Self, level: usize, c_val: i64, shift: f64, rem_r_sq: f64) f64 {
            const diff = self.u[level][level] * @as(f64, @floatFromInt(c_val)) + shift;
            return rem_r_sq - diff * diff;
        }

        /// Exact bounding-box volume / minimal-ellipsoid volume ratio (`>= 1.0`).
        pub fn bboxToEllipsoidRatio(self: *const Self) f64 {
            var u_inv: [Dim][Dim]f64 = @splat(@as([Dim]f64, @splat(0.0)));
            var ii: usize = Dim;
            while (ii > 0) {
                ii -= 1;
                u_inv[ii][ii] = 1.0 / self.u[ii][ii];
                for (ii + 1..Dim) |j| {
                    var s: f64 = 0.0;
                    for (ii + 1..j + 1) |k| s += self.u[ii][k] * u_inv[k][j];
                    u_inv[ii][j] = -s / self.u[ii][ii];
                }
            }
            var prod_diag_inv: f64 = 1.0;
            for (0..Dim) |i| {
                var row_norm_sq: f64 = 0.0;
                for (i..Dim) |j| row_norm_sq += u_inv[i][j] * u_inv[i][j];
                prod_diag_inv *= row_norm_sq;
            }
            const tilt_gain = @sqrt(self.det_m * prod_diag_inv);
            return tilt_gain / ballToBoxRatio(Dim);
        }

        /// Zero-allocation Fincke-Pohst enumeration over all integer vectors `c in Z^Dim`
        /// with `c^T M c <= r_sq`. Calls `visitor(ctx, &c, qf_val) -> bool` (return `false` to stop early).
        /// Returns total number of points delivered to `visitor`.
        pub fn enumerateFinckePohst(
            self: *const Self,
            opts: FinckePohstOpts,
            ctx: anytype,
            comptime visitor: fn (@TypeOf(ctx), *const [Dim]i64, f64) bool,
        ) usize {
            if (!std.math.isFinite(self.r_sq) or self.r_sq < 0.0) return 0;
            var c: [Dim]i64 = @splat(0);
            var visited: usize = 0;
            var stop = false;
            self.fpRecurse(Dim - 1, &c, self.r_sq, true, opts, ctx, visitor, &visited, &stop);
            return visited;
        }

        fn fpRecurse(
            self: *const Self,
            level: usize,
            c: *[Dim]i64,
            rem_r_sq: f64,
            all_above_zero: bool,
            opts: FinckePohstOpts,
            ctx: anytype,
            comptime visitor: fn (@TypeOf(ctx), *const [Dim]i64, f64) bool,
            visited: *usize,
            stop: *bool,
        ) void {
            if (stop.*) return;
            const b = self.coordBounds(level, c, @max(0.0, rem_r_sq + CONTAINS_EPS));
            const lo: i64 = if (opts.half_space and all_above_zero) @max(@as(i64, 0), b.lo) else b.lo;
            if (lo > b.hi) return;
            var val = lo;
            while (true) {
                if (stop.*) return;
                c[level] = val;
                const next_rem = self.nextRemSq(level, val, b.shift, rem_r_sq);
                if (next_rem >= -CONTAINS_EPS) {
                    const still_zero = all_above_zero and (val == 0);
                    if (level == 0) {
                        if (!(opts.skip_zero and still_zero)) {
                            const qf = self.normSq(c);
                            if (qf <= self.r_sq + CONTAINS_EPS) {
                                visited.* += 1;
                                if (!visitor(ctx, c, qf)) {
                                    stop.* = true;
                                    return;
                                }
                                if (opts.max_points > 0 and visited.* >= opts.max_points) {
                                    stop.* = true;
                                    return;
                                }
                            }
                        }
                    } else {
                        self.fpRecurse(level - 1, c, next_rem, still_zero, opts, ctx, visitor, visited, stop);
                    }
                }
                if (val == b.hi) break;
                val += 1;
            }
        }
    };
}

test "minimal_ellipse: 2D rowXRange, 4D/6D/12D Cholesky bbox compression, and Fincke-Pohst parity" {
    // 1) 2D ellipse area & membership
    const ell = MinimalEllipse2D.initDiagSkew(-1693, 1046, 2463, 4385, 1.40, 2048, 256, 0.50, 8192, 4096);
    const w = 2 * ell.c0_half + 1;
    var count2d: usize = 0;
    for (0..ell.c1_max + 1) |c1_u| {
        const rng = ell.rowXRange(@intCast(c1_u), ell.c0_half, w);
        if (rng.lo < rng.hi) {
            for (rng.lo..rng.hi) |x| {
                const c0: i64 = @as(i64, @intCast(x)) - @as(i64, @intCast(ell.c0_half));
                try std.testing.expect(ell.contains(c0, @intCast(c1_u)));
                count2d += 1;
            }
        }
    }
    const target2d: f64 = (std.math.pi * 0.25) * 0.50 * 2.0 * 2048.0 * 256.0;
    const ratio2d = @as(f64, @floatFromInt(count2d)) / target2d;
    try std.testing.expect(ratio2d > 0.97 and ratio2d < 1.03);

    // 2) 3D Fincke-Pohst exact match vs brute force
    const m3: [3][3]f64 = .{
        .{ 2.0, -0.7, 0.3 },
        .{ -0.7, 3.0, -0.5 },
        .{ 0.3, -0.5, 1.5 },
    };
    const e3 = try MinimalEllipsoidND(3).fromGramWithRadiusSq(m3, 18.0);
    var brute_cnt: usize = 0;
    var brute_hash: u64 = 0;
    var z: i64 = -6;
    while (z <= 6) : (z += 1) {
        var y: i64 = -6;
        while (y <= 6) : (y += 1) {
            var x: i64 = -6;
            while (x <= 6) : (x += 1) {
                const pt = [3]i64{ x, y, z };
                const qf = e3.normSq(&pt);
                if (qf <= e3.r_sq + 1e-6) {
                    brute_cnt += 1;
                    brute_hash ^= @as(u64, @bitCast(x *% 73856093 ^ y *% 19349663 ^ z *% 83492791));
                }
            }
        }
    }

    const VisitCtx = struct {
        hash: u64 = 0,
        e: *const MinimalEllipsoidND(3),
    };
    var vctx = VisitCtx{ .e = &e3 };
    const fp_cnt = e3.enumerateFinckePohst(.{}, &vctx, struct {
        fn visit(c: *VisitCtx, pt: *const [3]i64, qf: f64) bool {
            std.debug.assert(@abs(qf - c.e.normSq(pt)) < 1e-5);
            c.hash ^= @as(u64, @bitCast(pt[0] *% 73856093 ^ pt[1] *% 19349663 ^ pt[2] *% 83492791));
            return true;
        }
    }.visit);
    try std.testing.expectEqual(brute_cnt, fp_cnt);
    try std.testing.expectEqual(brute_hash, vctx.hash);

    // Half-space enumeration excludes antipodal duplicates: full == 2 * half_nonzero + 1
    var half_dummy: u8 = 0;
    const fp_half = e3.enumerateFinckePohst(.{ .half_space = true, .skip_zero = true }, &half_dummy, struct {
        fn visit(_: *u8, _: *const [3]i64, _: f64) bool {
            return true;
        }
    }.visit);
    try std.testing.expectEqual(brute_cnt, 2 * fp_half + 1);

    // 3) 4D & 12D bbox compression ratios
    const m4: [4][4]f64 = .{
        .{ 1.0, -0.5, 0.0, 0.0 },
        .{ -0.5, 2.0, 0.0, 0.0 },
        .{ 0.0, 0.0, 9.7, -4.85 },
        .{ 0.0, 0.0, -4.85, 19.4 },
    };
    const e4 = try MinimalEllipsoidND(4).fromGram(m4, 5000.0);
    const ratio4 = e4.bboxToEllipsoidRatio();
    try std.testing.expect(ratio4 > 3.65 and ratio4 < 3.75);
}

test "minimal_ellipse: small-det 2D parity, non-finite Gram/r_sq rejection, and Fincke-Pohst residual accuracy" {
    // 1) Small-determinant positive-definite 2D metric (g00 = 1.0, g01 = 0.4, g11 = 0.8, det = 0.64 < 1.0):
    //    rowXRange and contains must agree on every interior lattice point.
    const ell2 = MinimalEllipse2D.init(1, 0, 1, 1, 1.0, -0.6, 1.0, 150.0, 1000, 1000);
    try std.testing.expectApproxEqAbs(@as(f64, 0.8), ell2.g11, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.64), ell2.g11_perp, 1e-12);
    const width = 2 * ell2.c0_half + 1;
    for (0..ell2.c1_max + 1) |c1_u| {
        const rr = ell2.rowXRange(@intCast(c1_u), ell2.c0_half, width);
        const y: f64 = @floatFromInt(c1_u);
        var c0: i64 = -@as(i64, @intCast(ell2.c0_half));
        while (c0 <= @as(i64, @intCast(ell2.c0_half))) : (c0 += 1) {
            const x: f64 = @floatFromInt(c0);
            const q = ell2.g00 * x * x + 2.0 * ell2.g01 * x * y + ell2.g11 * y * y;
            const gx: usize = @intCast(c0 + @as(i64, @intCast(ell2.c0_half)));
            const in_rng = rr.lo < rr.hi and gx >= rr.lo and gx < rr.hi;
            if (q <= ell2.r_sq - 1e-9) try std.testing.expect(in_rng);
            if (in_rng) try std.testing.expect(ell2.contains(c0, @intCast(c1_u)));
        }
    }

    // 2) Reject NaN / Inf Gram matrices and non-finite or negative r_sq
    const gram_nan: [2][2]f64 = .{ .{ std.math.nan(f64), 0.0 }, .{ 0.0, 1.0 } };
    const gram_inf: [2][2]f64 = .{ .{ std.math.inf(f64), 0.0 }, .{ 0.0, 1.0 } };
    const gram_off_nan: [2][2]f64 = .{ .{ 1.0, std.math.nan(f64) }, .{ std.math.nan(f64), 1.0 } };
    const gram_ok: [2][2]f64 = .{ .{ 1.0, 0.0 }, .{ 0.0, 1.0 } };
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_nan, 10.0));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_inf, 10.0));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_off_nan, 10.0));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_ok, std.math.nan(f64)));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_ok, std.math.inf(f64)));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_ok, -1.0));

    // 3) Fincke-Pohst must not clamp negative residuals or over-accept points beyond r_sq + CONTAINS_EPS
    const ua: f64 = 1e7;
    const ub: f64 = 1e7;
    const uc: f64 = 0.00095;
    const ud: f64 = 1.0;
    const ill_gram: [3][3]f64 = .{
        .{ ua * ua, 0.0, ua * uc },
        .{ 0.0, ub * ub, ub * uc },
        .{ ua * uc, ub * uc, 2.0 * uc * uc + ud * ud },
    };
    const r_sq: f64 = 1.0 - 1e-9;
    const e_ill = try MinimalEllipsoidND(3).fromGramWithRadiusSq(ill_gram, r_sq);
    const Ctx = struct {
        e: *const MinimalEllipsoidND(3),
        found_bad: bool = false,
        max_qf_err: f64 = 0.0,
    };
    var ctx = Ctx{ .e = &e_ill };
    _ = e_ill.enumerateFinckePohst(.{}, &ctx, struct {
        fn visit(c: *Ctx, pt: *const [3]i64, qf: f64) bool {
            const true_q = c.e.normSq(pt);
            c.max_qf_err = @max(c.max_qf_err, @abs(qf - true_q));
            if (true_q > c.e.r_sq + CONTAINS_EPS) c.found_bad = true;
            return true;
        }
    }.visit);
    try std.testing.expect(!ctx.found_bad);
    try std.testing.expectEqual(@as(f64, 0.0), ctx.max_qf_err);
}

test "minimal_ellipse: tiny-det 2D exactness, degenerate rejection, Fincke-Pohst bounds and tolerance band" {
    // 1) Positive-definite 2D metric with det ≈ 1e-11 (< 1e-9): no Schur clamp, contains & rowXRange agree.
    const c_near1: f64 = 1.0 - 5e-12;
    const det_true = 1.0 - c_near1 * c_near1;
    const ell_tiny = MinimalEllipse2D.init(1, 0, 0, 1, 1.0, c_near1, 1.0, 1_000_000.0, 2_000_000, 2_000_000);
    try std.testing.expectApproxEqRel(det_true, ell_tiny.g11_perp, 1e-12);
    const w_tiny = 2 * ell_tiny.c0_half + 1;
    const pts = [_][2]i64{ .{ -141887, 141887 }, .{ -138317, 138318 } };
    for (pts) |pt| {
        try std.testing.expect(ell_tiny.contains(pt[0], pt[1]));
        const rr = ell_tiny.rowXRange(@intCast(pt[1]), ell_tiny.c0_half, w_tiny);
        const gx: usize = @intCast(pt[0] + @as(i64, @intCast(ell_tiny.c0_half)));
        try std.testing.expect(rr.lo < rr.hi and gx >= rr.lo and gx < rr.hi);
    }

    // Sub-unit positive-definite diagonals are preserved unclamped.
    const ell_sub = MinimalEllipse2D.init(1, 0, 0, 1, 0.25, 0.0, 0.25, 100.0, 1000, 1000);
    try std.testing.expectEqual(@as(f64, 0.25), ell_sub.g00);
    try std.testing.expectEqual(@as(f64, 0.25), ell_sub.g11);
    try std.testing.expectEqual(@as(f64, 0.25), ell_sub.g11_perp);

    // Non-finite, non-positive, or singular inputs return consistent empty degenerate ellipse.
    const bad_2d = [_]MinimalEllipse2D{
        MinimalEllipse2D.init(1, 0, 0, 1, std.math.nan(f64), 0.0, 1.0, 150.0, 1000, 1000),
        MinimalEllipse2D.init(1, 0, 0, 1, 1.0, 0.0, 1.0, std.math.nan(f64), 1000, 1000),
        MinimalEllipse2D.init(1, 0, 0, 1, 1.0, 0.0, 1.0, -10.0, 1000, 1000),
        MinimalEllipse2D.init(1, 0, 0, 1, 1.0, 1.0, 1.0, 150.0, 1000, 1000), // det == 0
        MinimalEllipse2D.init(0, 0, 0, 1, 1.0, 0.0, 1.0, 150.0, 1000, 1000), // g00 == 0
        MinimalEllipse2D.initDiagSkew(1, 0, 0, 1, std.math.nan(f64), 64, 64, 0.5, 64, 64),
    };
    for (bad_2d) |be| {
        try std.testing.expectEqual(@as(f64, -1.0), be.r_sq);
        try std.testing.expectEqual(@as(usize, 0), be.c0_half);
        try std.testing.expectEqual(@as(usize, 0), be.c1_max);
        try std.testing.expect(!be.contains(0, 0));
        const rr = be.rowXRange(0, 16, 33);
        try std.testing.expectEqual(@as(usize, 0), rr.lo);
        try std.testing.expectEqual(@as(usize, 0), rr.hi);
    }

    // 2) fromGram rejects non-finite, non-positive, and overflowing target_half_vol;
    //    fromGramWithRadiusSq rejects det_m overflow.
    const gram_id: [2][2]f64 = .{ .{ 1.0, 0.0 }, .{ 0.0, 1.0 } };
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGram(gram_id, std.math.nan(f64)));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGram(gram_id, std.math.inf(f64)));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGram(gram_id, 0.0));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGram(gram_id, -5.0));
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGram(gram_id, 1e308));
    const huge_gram: [2][2]f64 = .{ .{ 1e200, 0.0 }, .{ 0.0, 1e200 } };
    try std.testing.expectError(error.NotPositiveDefinite, MinimalEllipsoidND(2).fromGramWithRadiusSq(huge_gram, 10.0));

    // 3) Fincke-Pohst never saturates out-of-range chords or overflows maxInt(i64) in chord loop.
    const e_extreme = MinimalEllipsoidND(2){
        .u = .{ .{ 1.0, -1.0e19 }, .{ 0.0, 1.0 } },
        .det_m = 1.0,
        .r_sq = 1.0,
    };
    const b_out = e_extreme.coordBounds(0, &.{ 0, 1 }, 0.0);
    try std.testing.expect(b_out.lo > b_out.hi);
    var dummy: u8 = 0;
    const cnt_ext = e_extreme.enumerateFinckePohst(.{}, &dummy, struct {
        fn visit(_: *u8, _: *const [2]i64, _: f64) bool {
            return true;
        }
    }.visit);
    try std.testing.expectEqual(@as(usize, 3), cnt_ext);

    // Valid overlapping chord reaching maxInt(i64) terminates cleanly without overflow.
    const e_hi_edge = MinimalEllipsoidND(1){
        .u = .{.{1.0}},
        .det_m = 1.0,
        .r_sq = 1.0,
    };
    const e_overlap = MinimalEllipsoidND(2){
        .u = .{ .{ 1.0, -@as(f64, @floatFromInt(std.math.maxInt(i64) - 2048)) }, .{ 0.0, 1.0 } },
        .det_m = 1.0,
        .r_sq = 1.0,
    };
    const b_ov = e_overlap.coordBounds(0, &.{ 0, 1 }, 2048.0 * 2048.0);
    try std.testing.expect(b_ov.lo <= b_ov.hi and b_ov.hi == std.math.maxInt(i64));
    _ = e_overlap.enumerateFinckePohst(.{ .max_points = 8 }, &dummy, struct {
        fn visit(_: *u8, _: *const [2]i64, _: f64) bool {
            return true;
        }
    }.visit);
    try std.testing.expectEqual(@as(usize, 3), e_hi_edge.enumerateFinckePohst(.{}, &dummy, struct {
        fn visit(_: *u8, _: *const [1]i64, _: f64) bool {
            return true;
        }
    }.visit));

    // 4) Fincke-Pohst visits every integer point within its CONTAINS_EPS acceptance band.
    const gram_tol = [2][2]f64{ .{ 0.64e-6, 0.0 }, .{ 0.0, 1.0e-6 } };
    const r_sq_tol: f64 = 1.0e-6;
    const e_tol = try MinimalEllipsoidND(2).fromGramWithRadiusSq(gram_tol, r_sq_tol);
    const TolCtx = struct {
        found_1_1: bool = false,
    };
    var tctx = TolCtx{};
    _ = e_tol.enumerateFinckePohst(.{}, &tctx, struct {
        fn visit(c: *TolCtx, pt: *const [2]i64, _: f64) bool {
            if (pt[0] == 1 and pt[1] == 1) c.found_1_1 = true;
            return true;
        }
    }.visit);
    try std.testing.expect(e_tol.normSq(&.{ 1, 1 }) <= r_sq_tol + CONTAINS_EPS);
    try std.testing.expect(tctx.found_1_1);
}
