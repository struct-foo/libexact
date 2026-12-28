//! Small-Matrix & General Linear Algebra for Multi-Channel DSP (`libexact.dsp.linalg`).
//!
//! Zero-allocation, freestanding row-major real (`f32`/`f64`) and complex
//! (`Complex(f32)`/`Complex(f64)`) linear algebra with heavily optimized comptime
//! small-matrix kernels for dimensions `2, 4, 8, 16`:
//! - Real & complex matrix multiplication (`matmul`, `matmulFixed(SampleT, N)`)
//! - Matrix-vector multiplication (`matvec`, `matvecFixed(SampleT, N)`)
//! - Outer products (`outerProduct` with `OuterProductMode`: `.unconjugated` `u * v^T` or `.hermitian` `u * v^H`)
//! - Sample covariance & correlation matrices (`covarianceMatrix`, `correlationMatrix`)
//! - Hermitian transpose (`hermitianTranspose`)
//! - Matrix inversion (closed-form 2×2 + Gauss-Jordan partial pivoting)
//! - Cholesky decomposition `A = L * L^H` & solve (`cholesky`, `choleskySolve`)
//! - Householder / Modified Gram-Schmidt QR decomposition `A = Q * R`, solve & least squares (`qrDecompose`, `leastSquares`)
//! - One-sided Jacobi SVD `A = U * diag(S) * V^H` (`svd`)
//! - Cyclic Jacobi Hermitian/symmetric eigendecomposition `A = V * diag(lambda) * V^H` (`hermitianEigen`)
//!
//! Example:
//! ```zig
//! const la = libexact.dsp.linalg;
//! const a = [4]f64{ 4.0, 2.0, 2.0, 3.0 };
//! var l: [4]f64 = undefined;
//! try la.cholesky(f64, &l, &a, 2);
//! const b = [2]f64{ 8.0, 7.0 };
//! var x: [2]f64 = undefined;
//! la.choleskySolve(f64, &x, &l, &b, 2);
//! try std.testing.expectApproxEqAbs(@as(f64, 1.25), x[0], 1e-12);
//! try std.testing.expectApproxEqAbs(@as(f64, 1.5), x[1], 1e-12);
//! ```

const std = @import("std");
const types = @import("types.zig");

const Complex = types.Complex;

pub const LinalgError = error{
    Singular,
    NotPositiveDefinite,
    DidNotConverge,
};

/// Conjugation mode for `outerProduct`.
pub const OuterProductMode = enum(u8) {
    /// Standard bilinear outer product `u * v^T`.
    unconjugated,
    /// Hermitian (sesquilinear) outer product `u * v^H` (conjugates `v` for complex types).
    hermitian,
};

/// Near-zero denominator guard for scalar determinants, correlation scaling, and Gram norms.
pub const ZERO_DENOM_EPS: f64 = 1e-30;
/// Minimum positive-definite diagonal residual in Cholesky factorization and singular-value scaling.
pub const SPD_DIAG_EPS: f64 = 1e-15;
/// Minimum partial pivot magnitude / QR column norm before declaring a matrix `Singular`.
pub const PIVOT_SINGULAR_EPS: f64 = 1e-14;
/// Cyclic / one-sided Jacobi off-diagonal convergence tolerance for `f64` matrices.
pub const JACOBI_TOL_F64: f64 = 1e-13;
/// Cyclic / one-sided Jacobi off-diagonal convergence tolerance for `f32` matrices.
pub const JACOBI_TOL_F32: f64 = 1e-6;

comptime {
    std.debug.assert(ZERO_DENOM_EPS > 0.0 and ZERO_DENOM_EPS < SPD_DIAG_EPS);
    std.debug.assert(SPD_DIAG_EPS < PIVOT_SINGULAR_EPS);
    std.debug.assert(PIVOT_SINGULAR_EPS < JACOBI_TOL_F64 and JACOBI_TOL_F64 < JACOBI_TOL_F32);
}

inline fn jacobiTol(comptime S: type) f64 {
    return if (comptime S == f32) JACOBI_TOL_F32 else JACOBI_TOL_F64;
}

inline fn isComplex(comptime T: type) bool {
    return @typeInfo(T) == .@"struct" and @hasField(T, "re");
}

inline fn ScalarOf(comptime T: type) type {
    return if (isComplex(T)) T.Scalar else T;
}

inline fn zeroVal(comptime T: type) T {
    return if (comptime isComplex(T)) T.zero() else 0;
}

inline fn oneVal(comptime T: type) T {
    return if (comptime isComplex(T)) T.one() else 1;
}

inline fn conjVal(comptime T: type, x: T) T {
    return if (comptime isComplex(T)) x.conj() else x;
}

inline fn addVal(comptime T: type, a: T, b: T) T {
    return if (comptime isComplex(T)) a.add(b) else a + b;
}

inline fn subVal(comptime T: type, a: T, b: T) T {
    return if (comptime isComplex(T)) a.sub(b) else a - b;
}

inline fn mulVal(comptime T: type, a: T, b: T) T {
    return if (comptime isComplex(T)) a.mul(b) else a * b;
}

inline fn divVal(comptime T: type, a: T, b: T) T {
    return if (comptime isComplex(T)) a.div(b) else a / b;
}

inline fn scaleReal(comptime T: type, a: T, s: ScalarOf(T)) T {
    return if (comptime isComplex(T)) a.scale(s) else a * s;
}

inline fn absSqVal(comptime T: type, a: T) ScalarOf(T) {
    return if (comptime isComplex(T)) a.magSq() else a * a;
}

inline fn absVal(comptime T: type, a: T) ScalarOf(T) {
    return if (comptime isComplex(T)) a.mag() else @abs(a);
}

inline fn absValF64(comptime T: type, a: T) f64 {
    return if (comptime isComplex(T))
        std.math.hypot(@as(f64, @floatCast(a.re)), @as(f64, @floatCast(a.im)))
    else
        @abs(@as(f64, @floatCast(a)));
}

inline fn divByRealF64(comptime T: type, a: T, denom: f64) T {
    return if (comptime isComplex(T))
        T.init(
            @floatCast(@as(f64, @floatCast(a.re)) / denom),
            @floatCast(@as(f64, @floatCast(a.im)) / denom),
        )
    else
        @floatCast(@as(f64, @floatCast(a)) / denom);
}

inline fn mulByRealF64(comptime T: type, a: T, scale: f64) T {
    return if (comptime isComplex(T))
        T.init(
            @floatCast(@as(f64, @floatCast(a.re)) * scale),
            @floatCast(@as(f64, @floatCast(a.im)) * scale),
        )
    else
        @floatCast(@as(f64, @floatCast(a)) * scale);
}

fn matrixMaxAbsF64(comptime T: type, mat: []const T) f64 {
    var m: f64 = 0.0;
    for (mat) |x| {
        const v = absValF64(T, x);
        if (!std.math.isFinite(v)) return v;
        if (v > m) m = v;
    }
    return m;
}

// =============================================================================
// Matrix Multiplication (Optimized Small Fixed N = 2, 4, 8, 16 + General m×k×n)
// =============================================================================

/// General row-major matrix multiplication `C (m×n) = A (m×k) * B (k×n)`.
/// Uses `i-p-j` loop ordering for contiguous vectorizable writes across `j`.
pub fn matmul(comptime T: type, c: []T, a: []const T, b: []const T, m: usize, k: usize, n: usize) void {
    std.debug.assert(a.len == m * k and b.len == k * n and c.len == m * n);
    @memset(c, zeroVal(T));
    for (0..m) |i| {
        const c_row = c[i * n .. (i + 1) * n];
        for (0..k) |p| {
            const a_ip = a[i * k + p];
            const b_row = b[p * n .. (p + 1) * n];
            if (comptime !isComplex(T)) {
                for (0..n) |j| c_row[j] = @mulAdd(T, a_ip, b_row[j], c_row[j]);
            } else {
                for (0..n) |j| c_row[j] = c_row[j].add(a_ip.mul(b_row[j]));
            }
        }
    }
}

/// Comptime-specialized fixed-size `N × N` matrix multiply optimized for `N = 2, 4, 8, 16`
/// (SIMD row-vector FMA for real matrices, fully unrolled for `N <= 4`).
pub fn matmulFixed(comptime T: type, comptime N: usize, a: *const [N * N]T, b: *const [N * N]T) [N * N]T {
    @setEvalBranchQuota(20_000);
    comptime std.debug.assert(N > 0);
    var c: [N * N]T = @splat(zeroVal(T));
    if (comptime !isComplex(T) and (N == 2 or N == 4 or N == 8 or N == 16)) {
        const V = @Vector(N, T);
        inline for (0..N) |i| {
            var acc: V = @splat(0);
            inline for (0..N) |p| {
                const va: V = @splat(a[i * N + p]);
                const vb: V = types.loadVec(V, b, p * N);
                acc = @mulAdd(V, va, vb, acc);
            }
            types.storeVec(V, &c, i * N, acc);
        }
        return c;
    }
    matmul(T, &c, a, b, N, N, N);
    return c;
}

/// Matrix-vector multiplication `y (m) = A (m×n) * x (n)`.
pub fn matvec(comptime T: type, y: []T, a: []const T, x: []const T, m: usize, n: usize) void {
    std.debug.assert(a.len == m * n and x.len == n and y.len == m);
    for (0..m) |i| {
        const row = a[i * n .. (i + 1) * n];
        var acc = zeroVal(T);
        for (0..n) |j| acc = addVal(T, acc, mulVal(T, row[j], x[j]));
        y[i] = acc;
    }
}

/// Comptime-specialized `N × N` matrix-vector multiply.
pub fn matvecFixed(comptime T: type, comptime N: usize, a: *const [N * N]T, x: *const [N]T) [N]T {
    @setEvalBranchQuota(20_000);
    comptime std.debug.assert(N > 0);
    var y: [N]T = undefined;
    if (comptime !isComplex(T) and (N == 2 or N == 4 or N == 8 or N == 16)) {
        const V = @Vector(N, T);
        const vx: V = x.*;
        inline for (0..N) |i| {
            const vr = types.loadVec(V, a, i * N);
            y[i] = @reduce(.Add, vr * vx);
        }
        return y;
    }
    matvec(T, &y, a, x, N, N);
    return y;
}

/// Outer product `dst (m×n) = u * v^T` (`.unconjugated`) or `u * v^H` (`.hermitian`).
///
/// Example:
/// ```zig
/// const C = libexact.dsp.Cf64;
/// const u = [_]C{ C.init(1.0, 2.0) };
/// const v = [_]C{ C.init(3.0, 4.0) };
/// var out_h: [1]C = undefined;
/// libexact.dsp.linalg.outerProduct(C, &out_h, &u, &v, .hermitian);
/// // (1 + 2j) * (3 - 4j) = 11 + 2j
/// try std.testing.expectApproxEqAbs(@as(f64, 11.0), out_h[0].re, 1e-12);
/// try std.testing.expectApproxEqAbs(@as(f64, 2.0), out_h[0].im, 1e-12);
/// ```
pub fn outerProduct(comptime T: type, dst: []T, u: []const T, v: []const T, mode: OuterProductMode) void {
    std.debug.assert(dst.len == u.len * v.len);
    for (u, 0..) |uv, i| {
        for (v, 0..) |vv, j| {
            const vb = switch (mode) {
                .unconjugated => vv,
                .hermitian => conjVal(T, vv),
            };
            dst[i * v.len + j] = mulVal(T, uv, vb);
        }
    }
}

/// Hermitian (conjugate) transpose: `dst (cols×rows) = src^H` where `src` is `rows×cols`.
pub fn hermitianTranspose(comptime T: type, dst: []T, src: []const T, rows: usize, cols: usize) void {
    std.debug.assert(src.len == rows * cols and dst.len == rows * cols);
    for (0..rows) |r| {
        for (0..cols) |c| {
            dst[c * rows + r] = conjVal(T, src[r * cols + c]);
        }
    }
}

fn channelMeanF64(comptime T: type, row: []const T) Complex(f64) {
    const C64 = Complex(f64);
    if (row.len == 0) return C64.zero();
    var max_abs: f64 = 0.0;
    for (row) |v| {
        const m = absValF64(T, v);
        if (!std.math.isFinite(m)) {
            var raw_re: f64 = 0.0;
            var raw_im: f64 = 0.0;
            for (row) |rv| {
                if (comptime isComplex(T)) {
                    raw_re += @floatCast(rv.re);
                    raw_im += @floatCast(rv.im);
                } else {
                    raw_re += @floatCast(rv);
                }
            }
            const nf: f64 = @floatFromInt(row.len);
            return C64.init(raw_re / nf, raw_im / nf);
        }
        if (m > max_abs) max_abs = m;
    }
    if (max_abs == 0.0) return C64.zero();
    var acc_re: f64 = 0.0;
    var acc_im: f64 = 0.0;
    for (row) |v| {
        if (comptime isComplex(T)) {
            acc_re += @as(f64, @floatCast(v.re)) / max_abs;
            acc_im += @as(f64, @floatCast(v.im)) / max_abs;
        } else {
            acc_re += @as(f64, @floatCast(v)) / max_abs;
        }
    }
    const nf: f64 = @floatFromInt(row.len);
    return C64.init((acc_re / nf) * max_abs, (acc_im / nf) * max_abs);
}

const ChannelNormStats = struct {
    mean: Complex(f64),
    pre_scale: f64,
    dev_max: f64,
    norm_sq: f64,
    valid: bool,
};

fn channelNormStatsF64(comptime T: type, row: []const T) ChannelNormStats {
    const mean = channelMeanF64(T, row);
    if (!std.math.isFinite(mean.re) or !std.math.isFinite(mean.im)) {
        return .{ .mean = mean, .pre_scale = 1.0, .dev_max = 0.0, .norm_sq = 0.0, .valid = false };
    }
    var row_max: f64 = 0.0;
    for (row) |v| {
        const m = absValF64(T, v);
        if (!std.math.isFinite(m)) {
            return .{ .mean = mean, .pre_scale = 1.0, .dev_max = 0.0, .norm_sq = 0.0, .valid = false };
        }
        if (m > row_max) row_max = m;
    }
    // Power-of-2 pre-scaling avoids deviation overflow near maxFloat(f64) with zero mantissa rounding.
    const pre_scale: f64 = if (row_max > 1e300) 0.25 else 1.0;
    const mean_re_s = mean.re * pre_scale;
    const mean_im_s = mean.im * pre_scale;

    var dev_max: f64 = 0.0;
    for (row) |v| {
        if (comptime isComplex(T)) {
            const dr = @abs(@as(f64, @floatCast(v.re)) * pre_scale - mean_re_s);
            const di = @abs(@as(f64, @floatCast(v.im)) * pre_scale - mean_im_s);
            const dm = @max(dr, di);
            if (!std.math.isFinite(dm)) {
                return .{ .mean = mean, .pre_scale = pre_scale, .dev_max = 0.0, .norm_sq = 0.0, .valid = false };
            }
            if (dm > dev_max) dev_max = dm;
        } else {
            const dm = @abs(@as(f64, @floatCast(v)) * pre_scale - mean_re_s);
            if (!std.math.isFinite(dm)) {
                return .{ .mean = mean, .pre_scale = pre_scale, .dev_max = 0.0, .norm_sq = 0.0, .valid = false };
            }
            if (dm > dev_max) dev_max = dm;
        }
    }
    if (!(dev_max > 0.0) or !std.math.isFinite(dev_max)) {
        return .{ .mean = mean, .pre_scale = pre_scale, .dev_max = 0.0, .norm_sq = 0.0, .valid = false };
    }
    var norm_sq: f64 = 0.0;
    for (row) |v| {
        if (comptime isComplex(T)) {
            const sr = (@as(f64, @floatCast(v.re)) * pre_scale - mean_re_s) / dev_max;
            const si = (@as(f64, @floatCast(v.im)) * pre_scale - mean_im_s) / dev_max;
            norm_sq += sr * sr + si * si;
        } else {
            const s = (@as(f64, @floatCast(v)) * pre_scale - mean_re_s) / dev_max;
            norm_sq += s * s;
        }
    }
    const ok = norm_sq > 0.0 and std.math.isFinite(norm_sq);
    return .{ .mean = mean, .pre_scale = pre_scale, .dev_max = dev_max, .norm_sq = norm_sq, .valid = ok };
}

/// Sample covariance matrix `R (channels × channels) = (X - mu) * (X - mu)^H / (samples - ddof)`.
/// Input `x` is row-major `channels × samples` (channel `c`, sample `t` at `x[c * samples + t]`).
/// Accumulates means and centered products in `f64` to avoid `f32` intermediate overflow.
/// Requires `mean_scratch.len >= channels`.
pub fn covarianceMatrix(
    comptime T: type,
    dst: []T,
    x: []const T,
    channels: usize,
    samples: usize,
    ddof: usize,
    mean_scratch: []T,
) void {
    std.debug.assert(dst.len == channels * channels and x.len == channels * samples and mean_scratch.len >= channels);
    @memset(dst, zeroVal(T));
    if (samples <= ddof or channels == 0) return;
    const denom_f64: f64 = @floatFromInt(samples - ddof);

    for (0..channels) |c| {
        const mu = channelMeanF64(T, x[c * samples .. (c + 1) * samples]);
        mean_scratch[c] = if (comptime isComplex(T))
            T.init(@floatCast(mu.re), @floatCast(mu.im))
        else
            @floatCast(mu.re);
    }

    for (0..channels) |i| {
        const row_i = x[i * samples .. (i + 1) * samples];
        const mu_i = channelMeanF64(T, row_i);
        for (i..channels) |j| {
            const row_j = x[j * samples .. (j + 1) * samples];
            const mu_j = if (j == i) mu_i else channelMeanF64(T, row_j);
            var acc_re: f64 = 0.0;
            var acc_im: f64 = 0.0;
            for (0..samples) |t| {
                if (comptime isComplex(T)) {
                    const xir = @as(f64, @floatCast(row_i[t].re)) - mu_i.re;
                    const xii = @as(f64, @floatCast(row_i[t].im)) - mu_i.im;
                    const xjr = @as(f64, @floatCast(row_j[t].re)) - mu_j.re;
                    const xji = @as(f64, @floatCast(row_j[t].im)) - mu_j.im;
                    acc_re += xir * xjr + xii * xji;
                    acc_im += xii * xjr - xir * xji;
                } else {
                    const xi = @as(f64, @floatCast(row_i[t])) - mu_i.re;
                    const xj = @as(f64, @floatCast(row_j[t])) - mu_j.re;
                    acc_re += xi * xj;
                }
            }
            const val: T = if (comptime isComplex(T))
                T.init(@floatCast(acc_re / denom_f64), @floatCast(acc_im / denom_f64))
            else
                @floatCast(acc_re / denom_f64);
            dst[i * channels + j] = val;
            if (i != j) dst[j * channels + i] = conjVal(T, val);
        }
    }
}

/// Scale-invariant normalized sample correlation matrix
/// `C[i, j] = R[i, j] / sqrt(Re(R[i,i]) * Re(R[j,j]))`.
/// Computes per-channel means and peak-normalized centered inner products in `f64`
/// (dividing by channel deviation peak rather than reciprocating subnormals) so extreme
/// real/complex scales remain accurate and `|C[i, j]| <= 1`.
pub fn correlationMatrix(
    comptime T: type,
    dst: []T,
    x: []const T,
    channels: usize,
    samples: usize,
    mean_scratch: []T,
) void {
    std.debug.assert(dst.len == channels * channels and x.len == channels * samples and mean_scratch.len >= channels);
    @memset(dst, zeroVal(T));
    if (samples <= 1 or channels == 0) return;

    for (0..channels) |c| {
        const mu = channelMeanF64(T, x[c * samples .. (c + 1) * samples]);
        mean_scratch[c] = if (comptime isComplex(T))
            T.init(@floatCast(mu.re), @floatCast(mu.im))
        else
            @floatCast(mu.re);
    }

    for (0..channels) |i| {
        const row_i = x[i * samples .. (i + 1) * samples];
        const si = channelNormStatsF64(T, row_i);
        if (!si.valid) continue;
        dst[i * channels + i] = oneVal(T);

        const sqrt_ni = @sqrt(si.norm_sq);
        const mi_re_s = si.mean.re * si.pre_scale;
        const mi_im_s = si.mean.im * si.pre_scale;

        for (i + 1..channels) |j| {
            const row_j = x[j * samples .. (j + 1) * samples];
            const sj = channelNormStatsF64(T, row_j);
            if (!sj.valid) continue;

            const mj_re_s = sj.mean.re * sj.pre_scale;
            const mj_im_s = sj.mean.im * sj.pre_scale;
            var dot_re: f64 = 0.0;
            var dot_im: f64 = 0.0;
            for (0..samples) |t| {
                if (comptime isComplex(T)) {
                    const xir = (@as(f64, @floatCast(row_i[t].re)) * si.pre_scale - mi_re_s) / si.dev_max;
                    const xii = (@as(f64, @floatCast(row_i[t].im)) * si.pre_scale - mi_im_s) / si.dev_max;
                    const xjr = (@as(f64, @floatCast(row_j[t].re)) * sj.pre_scale - mj_re_s) / sj.dev_max;
                    const xji = (@as(f64, @floatCast(row_j[t].im)) * sj.pre_scale - mj_im_s) / sj.dev_max;
                    dot_re += xir * xjr + xii * xji;
                    dot_im += xii * xjr - xir * xji;
                } else {
                    const xi = (@as(f64, @floatCast(row_i[t])) * si.pre_scale - mi_re_s) / si.dev_max;
                    const xj = (@as(f64, @floatCast(row_j[t])) * sj.pre_scale - mj_re_s) / sj.dev_max;
                    dot_re += xi * xj;
                }
            }
            const denom = sqrt_ni * @sqrt(sj.norm_sq);
            if (comptime isComplex(T)) {
                var rr = dot_re / denom;
                var ri = dot_im / denom;
                const rmag = std.math.hypot(rr, ri);
                if (rmag > 1.0) {
                    rr /= rmag;
                    ri /= rmag;
                }
                var val = T.init(@floatCast(rr), @floatCast(ri));
                if (comptime ScalarOf(T) == f32) {
                    if (std.math.hypot(@as(f64, val.re), @as(f64, val.im)) > 1.0) {
                        if (val.re != 0.0) val.re = std.math.nextAfter(f32, val.re, 0.0);
                        if (val.im != 0.0) val.im = std.math.nextAfter(f32, val.im, 0.0);
                    }
                }
                dst[i * channels + j] = val;
                dst[j * channels + i] = val.conj();
            } else {
                const r = std.math.clamp(dot_re / denom, -1.0, 1.0);
                const val: T = @floatCast(r);
                dst[i * channels + j] = val;
                dst[j * channels + i] = val;
            }
        }
    }
}

// =============================================================================
// Matrix Inversion (Closed-Form 2×2 + Gauss-Jordan Partial Pivoting)
// =============================================================================

/// Invert square `n × n` matrix `a` into `dst` using Gauss-Jordan elimination with partial pivoting
/// (closed-form analytic fast path for `n == 2`). Requires `n > 0` and `work.len >= n * n`.
pub fn invert(comptime T: type, dst: []T, a: []const T, n: usize, work: []T) LinalgError!void {
    const S = ScalarOf(T);
    comptime std.debug.assert(types.isFloat(S));
    std.debug.assert(n > 0 and a.len == n * n and dst.len == n * n and work.len >= n * n);
    const mat_scale = matrixMaxAbsF64(T, a);
    if (!(mat_scale > 0.0) or !std.math.isFinite(mat_scale)) return error.Singular;
    if (n == 1) {
        if (comptime isComplex(T)) {
            const sr = @as(f64, @floatCast(a[0].re)) / mat_scale;
            const si = @as(f64, @floatCast(a[0].im)) / mat_scale;
            const d = sr * sr + si * si;
            if (!(d > 0.0) or !std.math.isFinite(d)) return error.Singular;
            const out = T.init(@floatCast((sr / d) / mat_scale), @floatCast((-si / d) / mat_scale));
            if (!std.math.isFinite(out.re) or !std.math.isFinite(out.im)) return error.Singular;
            dst[0] = out;
        } else {
            const out: T = @floatCast(1.0 / @as(f64, @floatCast(a[0])));
            if (!std.math.isFinite(out)) return error.Singular;
            dst[0] = out;
        }
        return;
    }
    if (n == 2) {
        if (comptime isComplex(T)) {
            const C64 = Complex(f64);
            const s0 = C64.init(@as(f64, @floatCast(a[0].re)) / mat_scale, @as(f64, @floatCast(a[0].im)) / mat_scale);
            const s1 = C64.init(@as(f64, @floatCast(a[1].re)) / mat_scale, @as(f64, @floatCast(a[1].im)) / mat_scale);
            const s2 = C64.init(@as(f64, @floatCast(a[2].re)) / mat_scale, @as(f64, @floatCast(a[2].im)) / mat_scale);
            const s3 = C64.init(@as(f64, @floatCast(a[3].re)) / mat_scale, @as(f64, @floatCast(a[3].im)) / mat_scale);
            const det = s0.mul(s3).sub(s1.mul(s2));
            const det_mag = std.math.hypot(det.re, det.im);
            if (!(det_mag > PIVOT_SINGULAR_EPS) or !std.math.isFinite(det_mag)) return error.Singular;
            const inv_d = C64.one().div(det);
            const r0 = s3.mul(inv_d);
            const r1 = s1.neg().mul(inv_d);
            const r2 = s2.neg().mul(inv_d);
            const r3 = s0.mul(inv_d);
            dst[0] = T.init(@floatCast(r0.re / mat_scale), @floatCast(r0.im / mat_scale));
            dst[1] = T.init(@floatCast(r1.re / mat_scale), @floatCast(r1.im / mat_scale));
            dst[2] = T.init(@floatCast(r2.re / mat_scale), @floatCast(r2.im / mat_scale));
            dst[3] = T.init(@floatCast(r3.re / mat_scale), @floatCast(r3.im / mat_scale));
            for (dst[0..4]) |d| {
                if (!std.math.isFinite(d.re) or !std.math.isFinite(d.im)) return error.Singular;
            }
        } else {
            const s0 = @as(f64, @floatCast(a[0])) / mat_scale;
            const s1 = @as(f64, @floatCast(a[1])) / mat_scale;
            const s2 = @as(f64, @floatCast(a[2])) / mat_scale;
            const s3 = @as(f64, @floatCast(a[3])) / mat_scale;
            const det = s0 * s3 - s1 * s2;
            if (!(@abs(det) > PIVOT_SINGULAR_EPS) or !std.math.isFinite(det)) return error.Singular;
            const inv_d = 1.0 / det;
            dst[0] = @floatCast((s3 * inv_d) / mat_scale);
            dst[1] = @floatCast((-s1 * inv_d) / mat_scale);
            dst[2] = @floatCast((-s2 * inv_d) / mat_scale);
            dst[3] = @floatCast((s0 * inv_d) / mat_scale);
            for (dst[0..4]) |d| {
                if (!std.math.isFinite(d)) return error.Singular;
            }
        }
        return;
    }

    const w = work[0 .. n * n];
    for (0..n * n) |k| w[k] = divByRealF64(T, a[k], mat_scale);
    @memset(dst, zeroVal(T));
    for (0..n) |i| dst[i * n + i] = oneVal(T);

    for (0..n) |col| {
        var piv_row = col;
        var piv_mag = absValF64(T, w[col * n + col]);
        for (col + 1..n) |r| {
            const mag = absValF64(T, w[r * n + col]);
            if (mag > piv_mag) {
                piv_mag = mag;
                piv_row = r;
            }
        }
        if (!(piv_mag > PIVOT_SINGULAR_EPS)) return error.Singular;

        if (piv_row != col) {
            for (0..n) |j| {
                std.mem.swap(T, &w[col * n + j], &w[piv_row * n + j]);
                std.mem.swap(T, &dst[col * n + j], &dst[piv_row * n + j]);
            }
        }

        const inv_piv = divVal(T, oneVal(T), w[col * n + col]);
        for (0..n) |j| {
            w[col * n + j] = mulVal(T, w[col * n + j], inv_piv);
            dst[col * n + j] = mulVal(T, dst[col * n + j], inv_piv);
        }

        for (0..n) |r| {
            if (r == col) continue;
            const factor = w[r * n + col];
            if (absValF64(T, factor) == 0.0) continue;
            for (0..n) |j| {
                w[r * n + j] = subVal(T, w[r * n + j], mulVal(T, factor, w[col * n + j]));
                dst[r * n + j] = subVal(T, dst[r * n + j], mulVal(T, factor, dst[col * n + j]));
            }
        }
    }
    for (dst) |*d| {
        d.* = divByRealF64(T, d.*, mat_scale);
        if (!std.math.isFinite(absValF64(T, d.*))) return error.Singular;
    }
}

// =============================================================================
// Cholesky Decomposition `A = L * L^H` & Linear Solve
// =============================================================================

/// Cholesky-Banachiewicz factorization of symmetric/Hermitian positive-definite `a (n×n)`
/// into lower-triangular `l_out (n×n)` satisfying `l_out * l_out^H = a`.
pub fn cholesky(comptime T: type, l_out: []T, a: []const T, n: usize) LinalgError!void {
    const S = ScalarOf(T);
    comptime std.debug.assert(types.isFloat(S));
    std.debug.assert(n > 0 and l_out.len == n * n and a.len == n * n);
    var max_diag: f64 = 0.0;
    for (0..n) |i| {
        const d_re: f64 = if (comptime isComplex(T)) @floatCast(a[i * n + i].re) else @floatCast(a[i * n + i]);
        if (!(d_re > 0.0) or !std.math.isFinite(d_re)) return error.NotPositiveDefinite;
        if (d_re > max_diag) max_diag = d_re;
    }
    const diag_eps: f64 = SPD_DIAG_EPS * max_diag;
    @memset(l_out, zeroVal(T));
    for (0..n) |i| {
        for (0..i + 1) |j| {
            var sum = zeroVal(T);
            for (0..j) |k| {
                sum = addVal(T, sum, mulVal(T, l_out[i * n + k], conjVal(T, l_out[j * n + k])));
            }
            if (i == j) {
                const diff = subVal(T, a[i * n + i], sum);
                const diag_re: f64 = if (comptime isComplex(T)) @floatCast(diff.re) else @floatCast(diff);
                if (!(diag_re > diag_eps) or !std.math.isFinite(diag_re)) return error.NotPositiveDefinite;
                const sq: S = @floatCast(@sqrt(diag_re));
                l_out[i * n + j] = if (comptime isComplex(T)) T.init(sq, 0) else sq;
            } else {
                l_out[i * n + j] = divVal(T, subVal(T, a[i * n + j], sum), l_out[j * n + j]);
            }
        }
    }
}

/// Solve `A * x = b` given lower Cholesky factor `L` (`A = L * L^H`). Safe when `x.ptr == b.ptr`.
pub fn choleskySolve(comptime T: type, x: []T, l: []const T, b: []const T, n: usize) void {
    comptime std.debug.assert(types.isFloat(ScalarOf(T)));
    std.debug.assert(n > 0 and l.len == n * n and b.len == n and x.len == n);
    // Forward substitution: L * y = b
    for (0..n) |i| {
        var sum = b[i];
        for (0..i) |j| sum = subVal(T, sum, mulVal(T, l[i * n + j], x[j]));
        x[i] = divVal(T, sum, l[i * n + i]);
    }
    // Backward substitution: L^H * x = y
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        var sum = x[i];
        for (i + 1..n) |j| sum = subVal(T, sum, mulVal(T, conjVal(T, l[j * n + i]), x[j]));
        x[i] = divVal(T, sum, conjVal(T, l[i * n + i]));
    }
}

// =============================================================================
// Householder QR Decomposition `A = Q * R` & Least Squares
// =============================================================================

/// Thin/Full Modified Gram-Schmidt with re-orthogonalization QR factorization
/// for `A (m × n)` (`m >= n`): produces unitary `q_out (m × n)` and upper-triangular `r_out (n × n)`
/// satisfying `A = Q * R` and `Q^H * Q = I_n`. Zero heap allocation!
pub fn qrDecompose(comptime T: type, q_out: []T, r_out: []T, a: []const T, m: usize, n: usize) LinalgError!void {
    const S = ScalarOf(T);
    comptime std.debug.assert(types.isFloat(S));
    std.debug.assert(n > 0 and m >= n and a.len == m * n and q_out.len == m * n and r_out.len == n * n);
    const mat_scale = matrixMaxAbsF64(T, a);
    if (!(mat_scale > 0.0) or !std.math.isFinite(mat_scale)) return error.Singular;
    for (0..m * n) |k| q_out[k] = divByRealF64(T, a[k], mat_scale);
    @memset(r_out, zeroVal(T));

    for (0..n) |j| {
        // Two passes of Modified Gram-Schmidt for machine-precision orthogonality
        for (0..2) |_| {
            for (0..j) |i| {
                var dot_val = zeroVal(T);
                for (0..m) |row| {
                    dot_val = addVal(T, dot_val, mulVal(T, conjVal(T, q_out[row * n + i]), q_out[row * n + j]));
                }
                r_out[i * n + j] = addVal(T, r_out[i * n + j], dot_val);
                for (0..m) |row| {
                    q_out[row * n + j] = subVal(T, q_out[row * n + j], mulVal(T, dot_val, q_out[row * n + i]));
                }
            }
        }
        var col_max: f64 = 0.0;
        for (0..m) |row| {
            const v = absValF64(T, q_out[row * n + j]);
            if (!std.math.isFinite(v)) return error.Singular;
            if (v > col_max) col_max = v;
        }
        if (!(col_max > 0.0)) return error.Singular;
        var norm_sq: f64 = 0.0;
        for (0..m) |row| {
            const qv = q_out[row * n + j];
            if (comptime isComplex(T)) {
                const sr = @as(f64, @floatCast(qv.re)) / col_max;
                const si = @as(f64, @floatCast(qv.im)) / col_max;
                norm_sq += sr * sr + si * si;
            } else {
                const s = @as(f64, @floatCast(qv)) / col_max;
                norm_sq += s * s;
            }
        }
        const nrm_f64 = col_max * @sqrt(norm_sq);
        if (!(nrm_f64 > PIVOT_SINGULAR_EPS) or !std.math.isFinite(nrm_f64)) return error.Singular;
        const nrm: S = @floatCast(nrm_f64);
        r_out[j * n + j] = if (comptime isComplex(T)) T.init(nrm, 0) else nrm;
        for (0..m) |row| q_out[row * n + j] = divByRealF64(T, q_out[row * n + j], nrm_f64);
    }
    for (r_out) |*rv| rv.* = mulByRealF64(T, rv.*, mat_scale);
}

/// Solve linear least squares `min ||A * x - b||_2` for `A (m × n)` (`m >= n`) via QR.
/// Safe when `x_out` aliases `b` (computes `Q^H * b` into `q_scratch[0..n]` before writing `x_out`).
/// Requires `q_scratch.len >= m * n` and `r_scratch.len >= n * n`.
pub fn leastSquares(
    comptime T: type,
    x_out: []T,
    a: []const T,
    b: []const T,
    m: usize,
    n: usize,
    q_scratch: []T,
    r_scratch: []T,
) LinalgError!void {
    comptime std.debug.assert(types.isFloat(ScalarOf(T)));
    std.debug.assert(n > 0 and m >= n and a.len == m * n and x_out.len == n and b.len == m);
    std.debug.assert(q_scratch.len >= m * n and r_scratch.len >= n * n);
    try qrDecompose(T, q_scratch[0 .. m * n], r_scratch[0 .. n * n], a, m, n);
    // Compute rhs = Q^H * b into row 0 of q_scratch (column j is never read again after iteration j),
    // keeping b intact until all projections finish so x_out may safely alias b.
    for (0..n) |j| {
        var acc = zeroVal(T);
        for (0..m) |row| acc = addVal(T, acc, mulVal(T, conjVal(T, q_scratch[row * n + j]), b[row]));
        q_scratch[j] = acc;
    }
    for (0..n) |j| x_out[j] = q_scratch[j];
    // Back-substitution R * x = rhs
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        var sum = x_out[i];
        for (i + 1..n) |j| sum = subVal(T, sum, mulVal(T, r_scratch[i * n + j], x_out[j]));
        x_out[i] = divVal(T, sum, r_scratch[i * n + i]);
    }
}

// =============================================================================
// Cyclic Jacobi Hermitian Eigendecomposition & One-Sided Jacobi SVD
// =============================================================================

/// Cyclic Jacobi eigensolver for real symmetric or complex Hermitian `n × n` matrix `a`.
/// Outputs sorted descending real eigenvalues `eigvals[0..n]` and corresponding unitary
/// eigenvector columns in `eigvecs[0..n*n]` (`A = V * diag(eigvals) * V^H`).
/// Requires `work.len >= n * n`.
pub fn hermitianEigen(
    comptime T: type,
    eigvals: []ScalarOf(T),
    eigvecs: []T,
    a: []const T,
    n: usize,
    work: []T,
    max_sweeps: usize,
) LinalgError!void {
    const S = ScalarOf(T);
    comptime std.debug.assert(types.isFloat(S));
    std.debug.assert(n > 0 and max_sweeps > 0);
    std.debug.assert(eigvals.len == n and eigvecs.len == n * n and a.len == n * n and work.len >= n * n);
    @memset(eigvecs, zeroVal(T));
    for (0..n) |i| eigvecs[i * n + i] = oneVal(T);

    const mat_scale = matrixMaxAbsF64(T, a);
    if (!std.math.isFinite(mat_scale)) return error.DidNotConverge;
    if (mat_scale == 0.0) {
        @memset(eigvals, 0);
        return;
    }

    const w = work[0 .. n * n];
    for (0..n * n) |k| w[k] = divByRealF64(T, a[k], mat_scale);

    const eps = jacobiTol(S);
    var converged = false;

    for (0..max_sweeps) |_| {
        var off_max: f64 = 0.0;
        for (0..n) |p| {
            for (p + 1..n) |q| {
                const a_pq = w[p * n + q];
                const mag: f64 = absValF64(T, a_pq);
                if (mag > off_max) off_max = mag;
                if (!(mag > eps)) continue;

                // Phase factor `u = a_pq / |a_pq|` so `conj(u) * a_pq = |a_pq|` is real positive
                const u: T = if (comptime isComplex(T))
                    divByRealF64(T, a_pq, mag)
                else
                    (if (a_pq >= 0) @as(T, 1.0) else -1.0);
                const app: f64 = if (comptime isComplex(T)) @floatCast(w[p * n + p].re) else @floatCast(w[p * n + p]);
                const aqq: f64 = if (comptime isComplex(T)) @floatCast(w[q * n + q].re) else @floatCast(w[q * n + q]);
                const tau = (aqq - app) / (2.0 * mag);
                const t = if (@abs(tau) > 1e150)
                    0.5 / tau
                else if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c: S = @floatCast(1.0 / @sqrt(1.0 + t * t));
                const s: S = @floatCast(t * @as(f64, @floatCast(c)));
                // Unitary rotation G on (p, q):
                // [ c,      s * u ]
                // [ -s*u*,  c     ]
                // Update W <- G^H * W * G, V <- V * G
                const su = scaleReal(T, u, s);
                const su_conj = conjVal(T, su);

                // Left multiply rows p, q by G^H
                for (0..n) |j| {
                    const wpj = w[p * n + j];
                    const wqj = w[q * n + j];
                    w[p * n + j] = subVal(T, scaleReal(T, wpj, c), mulVal(T, su, wqj));
                    w[q * n + j] = addVal(T, mulVal(T, su_conj, wpj), scaleReal(T, wqj, c));
                }
                // Right multiply cols p, q by G
                for (0..n) |i| {
                    const wip = w[i * n + p];
                    const wiq = w[i * n + q];
                    w[i * n + p] = subVal(T, scaleReal(T, wip, c), mulVal(T, wiq, su_conj));
                    w[i * n + q] = addVal(T, mulVal(T, wip, su), scaleReal(T, wiq, c));
                }
                w[p * n + q] = zeroVal(T);
                w[q * n + p] = zeroVal(T);

                // Accumulate eigenvectors V <- V * G
                for (0..n) |i| {
                    const vip = eigvecs[i * n + p];
                    const viq = eigvecs[i * n + q];
                    eigvecs[i * n + p] = subVal(T, scaleReal(T, vip, c), mulVal(T, viq, su_conj));
                    eigvecs[i * n + q] = addVal(T, mulVal(T, vip, su), scaleReal(T, viq, c));
                }
            }
        }
        if (off_max <= eps) {
            converged = true;
            break;
        }
    }
    if (!converged) return error.DidNotConverge;

    for (0..n) |i| {
        const w_re: f64 = if (comptime isComplex(T)) @floatCast(w[i * n + i].re) else @floatCast(w[i * n + i]);
        eigvals[i] = @floatCast(w_re * mat_scale);
    }
    // Sort descending by eigenvalue (selection sort for small DSP dimensions)
    for (0..n) |i| {
        var best = i;
        for (i + 1..n) |j| {
            if (eigvals[j] > eigvals[best]) best = j;
        }
        if (best != i) {
            std.mem.swap(S, &eigvals[i], &eigvals[best]);
            for (0..n) |r| std.mem.swap(T, &eigvecs[r * n + i], &eigvecs[r * n + best]);
        }
    }
}

/// One-sided Jacobi SVD of `A (m × n)` (`m >= n`): `A = U * diag(S) * V^H`.
/// Writes left singular vectors `u_out (m × n)`, descending singular values `s_out (n)`,
/// and right singular vectors `v_out (n × n)`. Zero heap allocations!
pub fn svd(
    comptime T: type,
    u_out: []T,
    s_out: []ScalarOf(T),
    v_out: []T,
    a: []const T,
    m: usize,
    n: usize,
    max_sweeps: usize,
) LinalgError!void {
    const S = ScalarOf(T);
    comptime std.debug.assert(types.isFloat(S));
    std.debug.assert(n > 0 and m >= n and max_sweeps > 0);
    std.debug.assert(a.len == m * n and u_out.len == m * n and s_out.len == n and v_out.len == n * n);

    const mat_scale = matrixMaxAbsF64(T, a);
    if (!std.math.isFinite(mat_scale)) return error.DidNotConverge;

    @memset(v_out, zeroVal(T));
    for (0..n) |i| v_out[i * n + i] = oneVal(T);
    if (mat_scale == 0.0) {
        @memset(s_out, 0);
        @memset(u_out, zeroVal(T));
        for (0..n) |i| u_out[i * n + i] = oneVal(T);
        return;
    }
    @memcpy(u_out, a);

    const eps = jacobiTol(S);
    var converged = false;

    for (0..max_sweeps) |_| {
        var max_rel: f64 = 0.0;
        for (0..n) |p| {
            for (p + 1..n) |q| {
                var s_pq: f64 = 0.0;
                for (0..m) |r| {
                    const vp = absValF64(T, u_out[r * n + p]);
                    const vq = absValF64(T, u_out[r * n + q]);
                    if (vp > s_pq) s_pq = vp;
                    if (vq > s_pq) s_pq = vq;
                }
                if (!(s_pq > 0.0) or !std.math.isFinite(s_pq)) continue;

                var app: f64 = 0.0;
                var aqq: f64 = 0.0;
                var apq_re: f64 = 0.0;
                var apq_im: f64 = 0.0;
                for (0..m) |r| {
                    const up = u_out[r * n + p];
                    const uq = u_out[r * n + q];
                    if (comptime isComplex(T)) {
                        const upr = @as(f64, @floatCast(up.re)) / s_pq;
                        const upi = @as(f64, @floatCast(up.im)) / s_pq;
                        const uqr = @as(f64, @floatCast(uq.re)) / s_pq;
                        const uqi = @as(f64, @floatCast(uq.im)) / s_pq;
                        app += upr * upr + upi * upi;
                        aqq += uqr * uqr + uqi * uqi;
                        // conj(up) * uq = (upr - j*upi) * (uqr + j*uqi)
                        apq_re += upr * uqr + upi * uqi;
                        apq_im += upr * uqi - upi * uqr;
                    } else {
                        const ups = @as(f64, @floatCast(up)) / s_pq;
                        const uqs = @as(f64, @floatCast(uq)) / s_pq;
                        app += ups * ups;
                        aqq += uqs * uqs;
                        apq_re += ups * uqs;
                    }
                }
                const mag: f64 = if (comptime isComplex(T)) std.math.hypot(apq_re, apq_im) else @abs(apq_re);
                const scale = @sqrt(app) * @sqrt(aqq);
                if (!(scale > 0.0)) continue;
                const rel = mag / scale;
                if (rel > max_rel) max_rel = rel;
                if (!(rel > eps)) continue;

                const u_phase: T = if (comptime isComplex(T))
                    T.init(@floatCast(apq_re / mag), @floatCast(apq_im / mag))
                else
                    (if (apq_re >= 0.0) @as(T, 1.0) else -1.0);
                const tau = (aqq - app) / (2.0 * mag);
                const t = if (@abs(tau) > 1e150)
                    0.5 / tau
                else if (tau >= 0.0)
                    1.0 / (tau + @sqrt(1.0 + tau * tau))
                else
                    -1.0 / (-tau + @sqrt(1.0 + tau * tau));
                const c: S = @floatCast(1.0 / @sqrt(1.0 + t * t));
                const s: S = @floatCast(t * @as(f64, @floatCast(c)));
                const su = scaleReal(T, u_phase, s);
                const su_conj = conjVal(T, su);

                for (0..m) |r| {
                    const up = u_out[r * n + p];
                    const uq = u_out[r * n + q];
                    u_out[r * n + p] = subVal(T, scaleReal(T, up, c), mulVal(T, uq, su_conj));
                    u_out[r * n + q] = addVal(T, mulVal(T, up, su), scaleReal(T, uq, c));
                }
                for (0..n) |r| {
                    const vp = v_out[r * n + p];
                    const vq = v_out[r * n + q];
                    v_out[r * n + p] = subVal(T, scaleReal(T, vp, c), mulVal(T, vq, su_conj));
                    v_out[r * n + q] = addVal(T, mulVal(T, vp, su), scaleReal(T, vq, c));
                }
            }
        }
        if (max_rel <= eps) {
            converged = true;
            break;
        }
    }
    if (!converged) return error.DidNotConverge;

    // Compute scale-safe singular values and normalize every nonzero column of U to unit norm
    // so tiny-but-nonzero singular values (e.g. 1e-16 * I) reconstruct without double-scaling.
    for (0..n) |j| {
        var col_max: f64 = 0.0;
        for (0..m) |r| {
            const v = absValF64(T, u_out[r * n + j]);
            if (!std.math.isFinite(v)) return error.DidNotConverge;
            if (v > col_max) col_max = v;
        }
        if (col_max > 0.0) {
            var n2: f64 = 0.0;
            for (0..m) |r| {
                const u = u_out[r * n + j];
                if (comptime isComplex(T)) {
                    const sr = @as(f64, @floatCast(u.re)) / col_max;
                    const si = @as(f64, @floatCast(u.im)) / col_max;
                    n2 += sr * sr + si * si;
                } else {
                    const sv = @as(f64, @floatCast(u)) / col_max;
                    n2 += sv * sv;
                }
            }
            const sqrt_n2 = @sqrt(n2);
            const sig_f64 = col_max * sqrt_n2;
            if (!std.math.isFinite(sig_f64)) return error.DidNotConverge;
            const sig: S = @floatCast(sig_f64);
            if (!std.math.isFinite(sig)) return error.DidNotConverge;
            s_out[j] = sig;
            if (sig > 0) {
                for (0..m) |r| {
                    u_out[r * n + j] = divByRealF64(T, divByRealF64(T, u_out[r * n + j], col_max), sqrt_n2);
                }
            } else {
                for (0..m) |r| u_out[r * n + j] = zeroVal(T);
            }
        } else {
            s_out[j] = 0;
            for (0..m) |r| u_out[r * n + j] = zeroVal(T);
        }
    }

    for (v_out) |vv| {
        if (!std.math.isFinite(absValF64(T, vv))) return error.DidNotConverge;
    }

    // Sort singular values descending so nonzero columns precede zero columns.
    for (0..n) |i| {
        var best = i;
        for (i + 1..n) |j| {
            if (s_out[j] > s_out[best]) best = j;
        }
        if (best != i) {
            std.mem.swap(S, &s_out[i], &s_out[best]);
            for (0..m) |r| std.mem.swap(T, &u_out[r * n + i], &u_out[r * n + best]);
            for (0..n) |r| std.mem.swap(T, &v_out[r * n + i], &v_out[r * n + best]);
        }
    }

    // Complete any exact-zero singular columns of U with orthonormal unit vectors
    // via 2-pass Modified Gram-Schmidt against columns 0..j so U^H * U = I_n holds
    // even for rank-deficient matrices.
    const min_cand_norm = 0.5 / @sqrt(@as(f64, @floatFromInt(m)));
    for (0..n) |j| {
        if (s_out[j] > 0) continue;
        for (0..m) |cand| {
            for (0..m) |r| u_out[r * n + j] = if (r == cand) oneVal(T) else zeroVal(T);
            for (0..2) |_| {
                for (0..j) |prev| {
                    var dot_re: f64 = 0.0;
                    var dot_im: f64 = 0.0;
                    for (0..m) |r| {
                        const up = u_out[r * n + prev];
                        const uj = u_out[r * n + j];
                        if (comptime isComplex(T)) {
                            const pr: f64 = @floatCast(up.re);
                            const pi: f64 = @floatCast(up.im);
                            const jr: f64 = @floatCast(uj.re);
                            const ji: f64 = @floatCast(uj.im);
                            // conj(up) * uj
                            dot_re += pr * jr + pi * ji;
                            dot_im += pr * ji - pi * jr;
                        } else {
                            dot_re += @as(f64, @floatCast(up)) * @as(f64, @floatCast(uj));
                        }
                    }
                    for (0..m) |r| {
                        const up = u_out[r * n + prev];
                        const uj = u_out[r * n + j];
                        if (comptime isComplex(T)) {
                            const pr: f64 = @floatCast(up.re);
                            const pi: f64 = @floatCast(up.im);
                            const sub_re = dot_re * pr - dot_im * pi;
                            const sub_im = dot_re * pi + dot_im * pr;
                            u_out[r * n + j] = T.init(
                                @floatCast(@as(f64, @floatCast(uj.re)) - sub_re),
                                @floatCast(@as(f64, @floatCast(uj.im)) - sub_im),
                            );
                        } else {
                            u_out[r * n + j] = @floatCast(@as(f64, @floatCast(uj)) - dot_re * @as(f64, @floatCast(up)));
                        }
                    }
                }
            }
            var n2: f64 = 0.0;
            for (0..m) |r| {
                const u = u_out[r * n + j];
                if (comptime isComplex(T)) {
                    const ur: f64 = @floatCast(u.re);
                    const ui: f64 = @floatCast(u.im);
                    n2 += ur * ur + ui * ui;
                } else {
                    const uv: f64 = @floatCast(u);
                    n2 += uv * uv;
                }
            }
            const nrm = @sqrt(n2);
            if (nrm >= min_cand_norm) {
                for (0..m) |r| u_out[r * n + j] = divByRealF64(T, u_out[r * n + j], nrm);
                break;
            }
        }
    }
}

test "linalg: fixed 4x4 matmul, invert, complex Cholesky, QR least squares, Hermitian eigen, SVD" {
    // 1. Fixed 4x4 matmul + invert identity check
    const a4 = [16]f64{
        4, 1, 0, 0,
        1, 5, 1, 0,
        0, 1, 6, 1,
        0, 0, 1, 7,
    };
    var a4_inv: [16]f64 = undefined;
    var work4: [16]f64 = undefined;
    try invert(f64, &a4_inv, &a4, 4, &work4);
    const id4 = matmulFixed(f64, 4, &a4, &a4_inv);
    for (0..4) |r| {
        for (0..4) |c| {
            const exp: f64 = if (r == c) 1.0 else 0.0;
            try std.testing.expectApproxEqAbs(exp, id4[r * 4 + c], 1e-11);
        }
    }

    // 2. Complex Hermitian Positive-Definite Cholesky + solve
    const C = types.Cf64;
    const ah = [4]C{
        C.init(4, 0), C.init(1, -1),
        C.init(1, 1), C.init(3, 0),
    };
    var l2: [4]C = undefined;
    try cholesky(C, &l2, &ah, 2);
    const b2 = [2]C{ C.init(5, -1), C.init(4, 2) };
    var x2: [2]C = undefined;
    choleskySolve(C, &x2, &l2, &b2, 2);
    var check2: [2]C = undefined;
    matvec(C, &check2, &ah, &x2, 2, 2);
    for (0..2) |i| {
        try std.testing.expectApproxEqAbs(b2[i].re, check2[i].re, 1e-11);
        try std.testing.expectApproxEqAbs(b2[i].im, check2[i].im, 1e-11);
    }

    // 3. Overdetermined least squares via QR (fits line y = 2 + 3*x)
    const am = [8]f64{ 1, 0, 1, 1, 1, 2, 1, 3 };
    const bm = [4]f64{ 2, 5, 8, 11 };
    var xl: [2]f64 = undefined;
    var qs: [8]f64 = undefined;
    var rs: [4]f64 = undefined;
    try leastSquares(f64, &xl, &am, &bm, 4, 2, &qs, &rs);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), xl[0], 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, 3.0), xl[1], 1e-11);

    // 4. Complex Hermitian eigendecomposition reconstructs A = V * diag(w) * V^H
    var ev: [2]f64 = undefined;
    var vecs: [4]C = undefined;
    var w2: [4]C = undefined;
    try hermitianEigen(C, &ev, &vecs, &ah, 2, &w2, 50);
    // Trace == 4 + 3 == 7, det == 12 - 2 == 10
    try std.testing.expectApproxEqAbs(@as(f64, 7.0), ev[0] + ev[1], 1e-11);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), ev[0] * ev[1], 1e-11);

    // 5. SVD reconstructs rectangular 4x2 matrix A = U * diag(S) * V^H
    var u_svd: [8]f64 = undefined;
    var s_svd: [2]f64 = undefined;
    var v_svd: [4]f64 = undefined;
    try svd(f64, &u_svd, &s_svd, &v_svd, &am, 4, 2, 50);
    var us: [8]f64 = undefined;
    for (0..4) |r| {
        for (0..2) |c| us[r * 2 + c] = u_svd[r * 2 + c] * s_svd[c];
    }
    var vt: [4]f64 = undefined;
    hermitianTranspose(f64, &vt, &v_svd, 2, 2);
    var recon: [8]f64 = undefined;
    matmul(f64, &recon, &us, &vt, 4, 2, 2);
    for (0..8) |i| try std.testing.expectApproxEqAbs(am[i], recon[i], 1e-10);

    // 6. Outer product typed mode (.unconjugated vs .hermitian)
    const u_vec = [_]C{ C.init(1.0, 2.0), C.init(0.0, 1.0) };
    const v_vec = [_]C{C.init(3.0, 4.0)};
    var op_u: [2]C = undefined;
    var op_h: [2]C = undefined;
    outerProduct(C, &op_u, &u_vec, &v_vec, .unconjugated);
    outerProduct(C, &op_h, &u_vec, &v_vec, .hermitian);
    // (1+2j)*(3+4j) = -5 + 10j; (1+2j)*(3-4j) = 11 + 2j
    try std.testing.expectApproxEqAbs(@as(f64, -5.0), op_u[0].re, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0), op_u[0].im, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 11.0), op_h[0].re, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), op_h[0].im, 1e-12);
}

test "linalg: regression tests for correlationMatrix, SVD scaling, scale-relative thresholds, and N=16 fixed kernels" {
    const C = types.Cf64;

    // 1. correlationMatrix: 2-channel, 3-channel (with zero-variance), and complex Hermitian
    {
        const x2 = [_]f64{ 0, 2, 0, 4 };
        var d2: [4]f64 = undefined;
        var m2: [2]f64 = undefined;
        correlationMatrix(f64, &d2, &x2, 2, 2, &m2);
        for (d2) |v| try std.testing.expectApproxEqAbs(@as(f64, 1.0), v, 1e-12);

        const x3 = [_]f64{ 0, 2, 4, 0, 4, 8, 2, 2, 2 };
        var d3: [9]f64 = undefined;
        var m3: [3]f64 = undefined;
        correlationMatrix(f64, &d3, &x3, 3, 3, &m3);
        const exp3 = [_]f64{ 1, 1, 0, 1, 1, 0, 0, 0, 0 };
        for (d3, exp3) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-12);

        const cx = [_]C{ C.init(0, 0), C.init(2, 1), C.init(0, 0), C.init(4, -1) };
        var cd: [4]C = undefined;
        var cm: [2]C = undefined;
        correlationMatrix(C, &cd, &cx, 2, 2, &cm);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), cd[0].re, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), cd[0].im, 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), cd[3].re, 1e-12);
        try std.testing.expectApproxEqAbs(cd[1].re, cd[2].re, 1e-12);
        try std.testing.expectApproxEqAbs(-cd[1].im, cd[2].im, 1e-12);
        try std.testing.expect(cd[2].mag() <= 1.0 + 1e-12);
    }

    // 2. SVD: tiny singular values normalized without double-scaling
    {
        const a_tiny = [_]f64{ 1e-16, 0, 0, 1e-16 };
        var u: [4]f64 = undefined;
        var s: [2]f64 = undefined;
        var v: [4]f64 = undefined;
        try svd(f64, &u, &s, &v, &a_tiny, 2, 2, 30);
        try std.testing.expectApproxEqRel(@as(f64, 1e-16), s[0], 1e-12);
        try std.testing.expectApproxEqRel(@as(f64, 1e-16), s[1], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), @abs(u[0]), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), @abs(u[3]), 1e-12);

        const a_mixed = [_]f64{ 1.0, 0, 0, 1e-16 };
        try svd(f64, &u, &s, &v, &a_mixed, 2, 2, 30);
        try std.testing.expectApproxEqRel(@as(f64, 1.0), s[0], 1e-12);
        try std.testing.expectApproxEqRel(@as(f64, 1e-16), s[1], 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), @abs(u[3]), 1e-12);

        // Non-diagonal matrix scaled by 1e-20 and 1e20
        inline for (.{ 1e-20, 1e20 }) |sc| {
            const as = [_]f64{ 3.0 * sc, 1.0 * sc, 1.0 * sc, 2.0 * sc };
            try svd(f64, &u, &s, &v, &as, 2, 2, 50);
            var us: [4]f64 = undefined;
            for (0..2) |r| for (0..2) |c| {
                us[r * 2 + c] = u[r * 2 + c] * s[c];
            };
            var vt: [4]f64 = undefined;
            hermitianTranspose(f64, &vt, &v, 2, 2);
            var rec: [4]f64 = undefined;
            matmul(f64, &rec, &us, &vt, 2, 2, 2);
            for (as, rec) |want, got| try std.testing.expectApproxEqRel(want, got, 1e-11);
        }
    }

    // 3. Scale-relative thresholds across hermitianEigen, cholesky, qrDecompose, invert
    {
        const small_eig64 = [_]f64{ 0, 1e-14, 1e-14, 0 };
        var ev64: [2]f64 = undefined;
        var vec64: [4]f64 = undefined;
        var w64: [4]f64 = undefined;
        try hermitianEigen(f64, &ev64, &vec64, &small_eig64, 2, &w64, 30);
        try std.testing.expectApproxEqRel(@as(f64, 1e-14), ev64[0], 1e-12);
        try std.testing.expectApproxEqRel(@as(f64, -1e-14), ev64[1], 1e-12);

        const small_eig32 = [_]f32{ 0, 1e-6, 1e-6, 0 };
        var ev32: [2]f32 = undefined;
        var vec32: [4]f32 = undefined;
        var w32: [4]f32 = undefined;
        try hermitianEigen(f32, &ev32, &vec32, &small_eig32, 2, &w32, 30);
        try std.testing.expectApproxEqRel(@as(f32, 1e-6), ev32[0], 1e-5);
        try std.testing.expectApproxEqRel(@as(f32, -1e-6), ev32[1], 1e-5);

        inline for (.{ 4e-16, 1e-20, 1e20 }) |sc| {
            const spd = [_]f64{ 4.0 * sc, 2.0 * sc, 2.0 * sc, 3.0 * sc };
            var l: [4]f64 = undefined;
            try cholesky(f64, &l, &spd, 2);
            var lt: [4]f64 = undefined;
            hermitianTranspose(f64, &lt, &l, 2, 2);
            var rec: [4]f64 = undefined;
            matmul(f64, &rec, &l, &lt, 2, 2, 2);
            for (spd, rec) |want, got| try std.testing.expectApproxEqRel(want, got, 1e-11);

            const qin = [_]f64{ 1.0 * sc, 0.5 * sc, 0.0, 1.0 * sc };
            var q: [4]f64 = undefined;
            var r: [4]f64 = undefined;
            try qrDecompose(f64, &q, &r, &qin, 2, 2);
            matmul(f64, &rec, &q, &r, 2, 2, 2);
            for (qin, rec) |want, got| {
                if (want == 0.0) {
                    try std.testing.expect(@abs(got) <= 1e-12 * sc);
                } else {
                    try std.testing.expectApproxEqRel(want, got, 1e-11);
                }
            }

            const id2_sc = [_]f64{ sc, 0, 0, sc };
            var inv2: [4]f64 = undefined;
            var wk2: [4]f64 = undefined;
            try invert(f64, &inv2, &id2_sc, 2, &wk2);
            try std.testing.expectApproxEqRel(@as(f64, 1.0 / sc), inv2[0], 1e-12);
            try std.testing.expectApproxEqRel(@as(f64, 1.0 / sc), inv2[3], 1e-12);

            const id3_sc = [_]f64{ sc, 0, 0, 0, sc, 0, 0, 0, sc };
            var inv3: [9]f64 = undefined;
            var wk3: [9]f64 = undefined;
            try invert(f64, &inv3, &id3_sc, 3, &wk3);
            try std.testing.expectApproxEqRel(@as(f64, 1.0 / sc), inv3[0], 1e-12);
            try std.testing.expectApproxEqRel(@as(f64, 1.0 / sc), inv3[4], 1e-12);
            try std.testing.expectApproxEqRel(@as(f64, 1.0 / sc), inv3[8], 1e-12);
        }

        // Unified singularity classification between n == 2 and n == 3 for ill-conditioned diag(1, 1e-20)
        const ill2 = [_]f64{ 1, 0, 0, 1e-20 };
        var o2: [4]f64 = undefined;
        var wk2: [4]f64 = undefined;
        try std.testing.expectError(error.Singular, invert(f64, &o2, &ill2, 2, &wk2));
        const ill3 = [_]f64{ 1, 0, 0, 0, 1e-20, 0, 0, 0, 1 };
        var o3: [9]f64 = undefined;
        var wk3: [9]f64 = undefined;
        try std.testing.expectError(error.Singular, invert(f64, &o3, &ill3, 3, &wk3));
    }

    // 4. N = 16 matmulFixed & matvecFixed compile cleanly at default branch quota (real & complex)
    {
        var a16: [256]f64 = undefined;
        var b16: [256]f64 = undefined;
        var x16: [16]f64 = undefined;
        for (0..256) |i| {
            a16[i] = @as(f64, @floatFromInt((i % 7) + 1)) * 0.25;
            b16[i] = @as(f64, @floatFromInt((i % 5) + 1)) * 0.5;
        }
        for (0..16) |i| x16[i] = @floatFromInt(i + 1);

        const c16 = matmulFixed(f64, 16, &a16, &b16);
        var c16_ref: [256]f64 = undefined;
        matmul(f64, &c16_ref, &a16, &b16, 16, 16, 16);
        for (c16, c16_ref) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-11);

        const y16 = matvecFixed(f64, 16, &a16, &x16);
        var y16_ref: [16]f64 = undefined;
        matvec(f64, &y16_ref, &a16, &x16, 16, 16);
        for (y16, y16_ref) |got, want| try std.testing.expectApproxEqAbs(want, got, 1e-11);

        var ca16: [256]C = undefined;
        var cb16: [256]C = undefined;
        var cx16: [16]C = undefined;
        for (0..256) |i| {
            ca16[i] = C.init(a16[i], -0.1 * a16[i]);
            cb16[i] = C.init(b16[i], 0.2 * b16[i]);
        }
        for (0..16) |i| cx16[i] = C.init(x16[i], -x16[i]);
        const cc16 = matmulFixed(C, 16, &ca16, &cb16);
        var cc16_ref: [256]C = undefined;
        matmul(C, &cc16_ref, &ca16, &cb16, 16, 16, 16);
        for (cc16, cc16_ref) |got, want| {
            try std.testing.expectApproxEqAbs(want.re, got.re, 1e-11);
            try std.testing.expectApproxEqAbs(want.im, got.im, 1e-11);
        }
        const cy16 = matvecFixed(C, 16, &ca16, &cx16);
        var cy16_ref: [16]C = undefined;
        matvec(C, &cy16_ref, &ca16, &cx16, 16, 16);
        for (cy16, cy16_ref) |got, want| {
            try std.testing.expectApproxEqAbs(want.re, got.re, 1e-11);
            try std.testing.expectApproxEqAbs(want.im, got.im, 1e-11);
        }
    }
}

test "linalg: scale-invariant correlationMatrix/covarianceMatrix, n=2 invert symmetry, rank-deficient/nonfinite SVD, aliased leastSquares" {
    const C64 = types.Cf64;
    const C32 = types.Cf32;

    // 1. correlationMatrix scale invariance across extreme real & complex scales and |r| <= 1
    {
        inline for (.{ @as(f32, 1e20), @as(f32, 1e-20) }) |sc| {
            const x = [_]f32{ 0, 2 * sc, 0, 4 * sc };
            var d: [4]f32 = undefined;
            var m: [2]f32 = undefined;
            correlationMatrix(f32, &d, &x, 2, 2, &m);
            for (d) |v| {
                try std.testing.expect(@abs(v) <= 1.0);
                try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-6);
            }
        }
        inline for (.{ @as(f64, 1e200), @as(f64, 1e-200) }) |sc| {
            const x = [_]f64{ 0, 2 * sc, 0, 4 * sc };
            var d: [4]f64 = undefined;
            var m: [2]f64 = undefined;
            correlationMatrix(f64, &d, &x, 2, 2, &m);
            for (d) |v| {
                try std.testing.expect(@abs(v) <= 1.0);
                try std.testing.expectApproxEqAbs(@as(f64, 1.0), v, 1e-12);
            }
        }
        // Complex f32 1e20 and Complex f64 1e200 / 1e-200
        {
            const x = [_]C32{ C32.init(0, 0), C32.init(2e20, 1e20), C32.init(0, 0), C32.init(4e20, -1e20) };
            var d: [4]C32 = undefined;
            var m: [2]C32 = undefined;
            correlationMatrix(C32, &d, &x, 2, 2, &m);
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), d[0].re, 1e-6);
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), d[3].re, 1e-6);
            try std.testing.expect(d[1].mag() <= 1.0);
            try std.testing.expectApproxEqAbs(@as(f32, 1.0), d[1].mag(), 1e-5);
            try std.testing.expectApproxEqAbs(d[1].re, d[2].re, 1e-6);
            try std.testing.expectApproxEqAbs(-d[1].im, d[2].im, 1e-6);
        }
        inline for (.{ @as(f64, 1e200), @as(f64, 1e-200) }) |sc| {
            const x = [_]C64{ C64.init(0, 0), C64.init(2 * sc, sc), C64.init(0, 0), C64.init(4 * sc, -sc) };
            var d: [4]C64 = undefined;
            var m: [2]C64 = undefined;
            correlationMatrix(C64, &d, &x, 2, 2, &m);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), d[0].re, 1e-12);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), d[3].re, 1e-12);
            try std.testing.expect(d[1].mag() <= 1.0 + 1e-15);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), d[1].mag(), 1e-12);
        }
        // covarianceMatrix accumulates in f64 so f32 sums do not overflow before dividing by (samples - ddof)
        var x_cov: [2 * 10]f32 = undefined;
        for (0..10) |t| {
            const s: f32 = if ((t & 1) == 0) 1e19 else -1e19;
            x_cov[t] = s;
            x_cov[10 + t] = s;
        }
        var cov_d: [4]f32 = undefined;
        var cov_m: [2]f32 = undefined;
        covarianceMatrix(f32, &cov_d, &x_cov, 2, 10, 1, &cov_m);
        for (cov_d) |v| {
            try std.testing.expect(std.math.isFinite(v));
            try std.testing.expectApproxEqRel(@as(f32, 10.0 / 9.0 * 1e38), v, 1e-5);
        }
    }

    // 2. invert n==2 singularity classification is invariant under column/row swaps and transpose
    {
        const a_sing = [_]f64{ 0.01, 1.0, 0.01, 1.0 + 5e-13 };
        const a_col_swap = [_]f64{ 1.0, 0.01, 1.0 + 5e-13, 0.01 };
        const a_row_swap = [_]f64{ 0.01, 1.0 + 5e-13, 0.01, 1.0 };
        const a_transp = [_]f64{ 0.01, 0.01, 1.0, 1.0 + 5e-13 };
        var out: [4]f64 = undefined;
        var wk: [4]f64 = undefined;
        try std.testing.expectError(error.Singular, invert(f64, &out, &a_sing, 2, &wk));
        try std.testing.expectError(error.Singular, invert(f64, &out, &a_col_swap, 2, &wk));
        try std.testing.expectError(error.Singular, invert(f64, &out, &a_row_swap, 2, &wk));
        try std.testing.expectError(error.Singular, invert(f64, &out, &a_transp, 2, &wk));

        const ca_sing = [_]C64{ C64.init(0.01, 0), C64.init(1.0, 0), C64.init(0.01, 0), C64.init(1.0 + 5e-13, 0) };
        const ca_swap = [_]C64{ C64.init(1.0, 0), C64.init(0.01, 0), C64.init(1.0 + 5e-13, 0), C64.init(0.01, 0) };
        var cout: [4]C64 = undefined;
        var cwk: [4]C64 = undefined;
        try std.testing.expectError(error.Singular, invert(C64, &cout, &ca_sing, 2, &cwk));
        try std.testing.expectError(error.Singular, invert(C64, &cout, &ca_swap, 2, &cwk));
    }

    // 3. SVD rejects non-finite matrices and completes exact-zero columns of U to orthonormal U^H U = I
    {
        var u: [4]f64 = undefined;
        var s: [2]f64 = undefined;
        var v: [4]f64 = undefined;
        const nan_mat = [_]f64{ std.math.nan(f64), 0, 0, 1 };
        const inf_mat = [_]f64{ std.math.inf(f64), 0, 0, 1 };
        try std.testing.expectError(error.DidNotConverge, svd(f64, &u, &s, &v, &nan_mat, 2, 2, 30));
        try std.testing.expectError(error.DidNotConverge, svd(f64, &u, &s, &v, &inf_mat, 2, 2, 30));

        // Rank-1 [[1, 1], [1, 1]], diag(1, 0), and all-zero [[0, 0], [0, 0]]
        const cases = [_][4]f64{
            .{ 1, 1, 1, 1 },
            .{ 1, 0, 0, 0 },
            .{ 0, 0, 0, 0 },
        };
        for (cases) |mat| {
            try svd(f64, &u, &s, &v, &mat, 2, 2, 60);
            var ut: [4]f64 = undefined;
            var utu: [4]f64 = undefined;
            hermitianTranspose(f64, &ut, &u, 2, 2);
            matmul(f64, &utu, &ut, &u, 2, 2, 2);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), utu[0], 1e-12);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), utu[1], 1e-12);
            try std.testing.expectApproxEqAbs(@as(f64, 0.0), utu[2], 1e-12);
            try std.testing.expectApproxEqAbs(@as(f64, 1.0), utu[3], 1e-12);
        }

        // Complex 4x3 rank-1 matrix: U^H U = I_3
        const ca = [_]C64{
            C64.init(1, 1),  C64.init(2, 2),  C64.init(0, 0),
            C64.init(0, 1),  C64.init(0, 2),  C64.init(0, 0),
            C64.init(-1, 0), C64.init(-2, 0), C64.init(0, 0),
            C64.init(1, -1), C64.init(2, -2), C64.init(0, 0),
        };
        var cu: [12]C64 = undefined;
        var cs: [3]f64 = undefined;
        var cv: [9]C64 = undefined;
        try svd(C64, &cu, &cs, &cv, &ca, 4, 3, 60);
        var cuh: [12]C64 = undefined;
        var cuhu: [9]C64 = undefined;
        hermitianTranspose(C64, &cuh, &cu, 4, 3);
        matmul(C64, &cuhu, &cuh, &cu, 3, 4, 3);
        for (0..3) |r| {
            for (0..3) |c| {
                const exp: f64 = if (r == c) 1.0 else 0.0;
                try std.testing.expectApproxEqAbs(exp, cuhu[r * 3 + c].re, 1e-11);
                try std.testing.expectApproxEqAbs(@as(f64, 0.0), cuhu[r * 3 + c].im, 1e-11);
            }
        }
    }

    // 4. leastSquares is safe when x_out aliases b
    {
        const am = [_]f64{ 1, 0, 1, 1, 1, 2, 1, 3 };
        var bm = [_]f64{ 2, 5, 8, 11 };
        var qs: [8]f64 = undefined;
        var rs: [4]f64 = undefined;
        try leastSquares(f64, bm[0..2], &am, &bm, 4, 2, &qs, &rs);
        try std.testing.expectApproxEqAbs(@as(f64, 2.0), bm[0], 1e-11);
        try std.testing.expectApproxEqAbs(@as(f64, 3.0), bm[1], 1e-11);
    }
}
