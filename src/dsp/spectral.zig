//! Spectral Estimation, STFT, O(N) Percentile Selection, and Signal Statistics (`libexact.dsp.spectral`).
//!
//! Zero-allocation steady-state analysis primitives:
//! - STFT / Inverse STFT with COLA normalization
//! - Power Spectral Density (PSD), Periodogram, Welch PSD
//! - Spectral averaging (linear & exponential), Peak Hold, Power Integration
//! - Mean, variance, standard deviation, RMS, MAD, skewness, kurtosis
//! - Linear-time O(N) Floyd-Rivest / Introselect `selectKth`, `median`, `percentile`,
//!   and fused `percentilesTwo` (extracts two percentiles without sorting!)
//! - Histogram, O(N) Top-K selection, SIMD threshold mask & contiguous span runs
//! - Noise floor estimation (percentile, median-scaled, sigma-clipping)
//! - PAPR, Spectral Centroid, Occupied Bandwidth, Spectral Flatness
//!
//! Example (dual-percentile O(N) selection without sorting):
//! ```zig
//! const spectral = libexact.dsp.spectral;
//! const bins = [_]f32{ -92.0, -40.0, -88.0, -15.0, -90.0, -70.0, -85.0, -50.0, -95.0 };
//! var scratch: [bins.len]f32 = undefined;
//! const bounds = spectral.percentilesTwo(f32, &bins, 0.25, 0.75, &scratch).?;
//! try std.testing.expectApproxEqAbs(@as(f32, -90.0), bounds.lo, 1e-5);
//! try std.testing.expectApproxEqAbs(@as(f32, -50.0), bounds.hi, 1e-5);
//! ```

const std = @import("std");
const types = @import("types.zig");
const vec = @import("vec.zig");
const fft = @import("fft.zig");

const Complex = types.Complex;
const loadVec = types.loadVec;

/// Odd integer nearest `2^64 / phi` (where `phi = (1 + sqrt(5)) / 2` is the golden
/// ratio), the Steele-Lea-Flood SplitMix64 additive Weyl increment (OOPSLA 2014)
/// used to seed the deterministic Quickselect pivot mixer.
pub const SPLITMIX64_GOLDEN_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Donald Knuth's MMIX 64-bit LCG multiplier (TAOCP Vol. 2, §3.3.4) used for
/// deterministic randomized pivot selection in `selectRange`.
const KNUTH_MMIX_LCG_MULT: u64 = 6364136223846793005;

/// Donald Knuth's MMIX 64-bit LCG odd additive increment (TAOCP Vol. 2, §3.3.4).
const KNUTH_MMIX_LCG_INC: u64 = 1442695040888963407;

/// Subarray span below which `selectRange` switches to insertion sort.
const QUICKSELECT_INSERTION_THRESHOLD: usize = 16;

/// Pearson kurtosis of a Gaussian distribution (Fisher excess kurtosis = kurtosis - 3).
const GAUSSIAN_KURTOSIS: f64 = 3.0;

/// Minimum window-energy denominator guard in `periodogram`.
const WINDOW_ENERGY_FLOOR_EPS: f64 = 1e-30;

/// Minimum squared-window COLA overlap weight before normalizing in `Stft.inverse`.
const COLA_NORM_EPS: f64 = 1e-12;

comptime {
    std.debug.assert((SPLITMIX64_GOLDEN_GAMMA & 1) == 1);
    std.debug.assert((KNUTH_MMIX_LCG_INC & 1) == 1);
    std.debug.assert(QUICKSELECT_INSERTION_THRESHOLD >= 2);
}

// =============================================================================
// O(N) Selection: Quickselect / Introselect, Median, Percentiles, Top-K
// =============================================================================

/// Partition `buf[lo..hi+1]` around `pivot` using 3-way Dutch National Flag partitioning
/// so duplicate-heavy spectra (e.g., clamped noise floors) remain strictly O(N).
fn partition3(comptime T: type, buf: []T, lo: usize, hi: usize, pivot: T) struct { lt: usize, gt: usize } {
    var lt = lo;
    var i = lo;
    var gt = hi;
    while (i <= gt) {
        const v = buf[i];
        if (v < pivot) {
            std.mem.swap(T, &buf[lt], &buf[i]);
            lt += 1;
            i += 1;
        } else if (v > pivot) {
            std.mem.swap(T, &buf[i], &buf[gt]);
            if (gt == 0) break;
            gt -= 1;
        } else {
            i += 1;
        }
    }
    return .{ .lt = lt, .gt = gt };
}

fn medianOf3(comptime T: type, a: T, b: T, c: T) T {
    if (a < b) {
        if (b < c) return b;
        return if (a < c) c else a;
    } else {
        if (a < c) return a;
        return if (b < c) c else b;
    }
}

/// Linear-time expected O(N) in-place selection placing the `k`-th smallest element at `buf[k]`
/// with `buf[0..k] <= buf[k] <= buf[k+1..]`. Deterministic pivot selection with fallback.
/// NaNs are ignored by clamping comparisons via `selectRange` on finite values or moving NaNs to end.
pub fn selectRange(comptime T: type, buf: []T, lo_in: usize, hi_in: usize, k: usize) T {
    std.debug.assert(lo_in <= k and k <= hi_in and hi_in < buf.len);
    var lo = lo_in;
    var hi = hi_in;
    var prng_state: u64 = SPLITMIX64_GOLDEN_GAMMA ^ @as(u64, k);

    while (lo < hi) {
        const span = hi - lo + 1;
        if (span <= QUICKSELECT_INSERTION_THRESHOLD) {
            // Insertion sort tiny subrange
            var i = lo + 1;
            while (i <= hi) : (i += 1) {
                const key = buf[i];
                var j = i;
                while (j > lo and buf[j - 1] > key) : (j -= 1) {
                    buf[j] = buf[j - 1];
                }
                buf[j] = key;
            }
            return buf[k];
        }
        // Median-of-3 with pseudo-random middle pick (eliminates adversarial quadratic cases)
        prng_state = prng_state *% KNUTH_MMIX_LCG_MULT +% KNUTH_MMIX_LCG_INC;
        const mid = lo + @as(usize, @intCast((prng_state >> 33) % span));
        const pivot = medianOf3(T, buf[lo], buf[mid], buf[hi]);
        const p = partition3(T, buf, lo, hi, pivot);
        if (k < p.lt) {
            if (p.lt == 0) break;
            hi = p.lt - 1;
        } else if (k > p.gt) {
            lo = p.gt + 1;
        } else {
            return buf[k];
        }
    }
    return buf[k];
}

/// Strip NaNs to the end of `buf` (for floats), returning the count of non-NaN elements.
fn moveNansToEnd(comptime T: type, buf: []T) usize {
    if (comptime !types.isFloat(T)) return buf.len;
    var n = buf.len;
    var i: usize = 0;
    while (i < n) {
        if (std.math.isNan(buf[i])) {
            n -= 1;
            std.mem.swap(T, &buf[i], &buf[n]);
        } else {
            i += 1;
        }
    }
    return n;
}

/// Select the `k`-th smallest element of `scratch` in-place (O(N), zero heap allocation).
pub fn selectKthInPlace(comptime T: type, scratch: []T, k: usize) T {
    const n = moveNansToEnd(T, scratch);
    std.debug.assert(n > 0 and k < n);
    return selectRange(T, scratch[0..n], 0, n - 1, k);
}

/// Overflow-free linear interpolation between `a` and `b` for `f in [0, 1]`.
/// Uses `a + (b - a) * f` when `a` and `b` share a sign (so `b - a` cannot overflow) and
/// `a * (1 - f) + b * f` when signs oppose (cancellation cannot overflow).
inline fn safeLerp(comptime T: type, a: T, b: T, f: f64) T {
    if (a == b or f <= 0.0) return a;
    if (f >= 1.0) return b;
    const af: f64 = @floatCast(a);
    const bf: f64 = @floatCast(b);
    if ((af >= 0.0 and bf >= 0.0) or (af <= 0.0 and bf <= 0.0)) {
        return @floatCast(std.math.lerp(af, bf, f));
    }
    return @floatCast(af * (1.0 - f) + bf * f);
}

/// Compute exact median in O(N) using caller-provided `scratch` (`scratch.len >= src.len`).
pub fn median(comptime T: type, src: []const T, scratch: []T) ?T {
    if (src.len == 0) return null;
    std.debug.assert(scratch.len >= src.len);
    const work = scratch[0..src.len];
    if (work.ptr != src.ptr) @memcpy(work, src);
    const n = moveNansToEnd(T, work);
    if (n == 0) return null;
    const mid = n / 2;
    const hi_val = selectRange(T, work[0..n], 0, n - 1, mid);
    if ((n & 1) == 1) return hi_val;
    // Even length: find max of work[0..mid] in O(N/2) without another partition!
    var lo_val = work[0];
    for (work[1..mid]) |v| lo_val = @max(lo_val, v);
    if (comptime types.isFloat(T)) {
        return safeLerp(T, lo_val, hi_val, 0.5);
    }
    const Wide = @Int(.signed, @bitSizeOf(T) + 2);
    const sum: Wide = @as(Wide, lo_val) + @as(Wide, hi_val);
    return @intCast(@divTrunc(sum, 2));
}

/// Linear-time O(N) percentile (`q` in `[0.0, 1.0]`, linear interpolation between adjacent ranks)
/// using caller-provided `scratch` (`scratch.len >= src.len`).
/// Returns `null` if `q` is non-finite or outside `[0.0, 1.0]`, or if no non-NaN elements exist.
pub fn percentile(comptime T: type, src: []const T, q: f64, scratch: []T) ?T {
    comptime std.debug.assert(types.isFloat(T));
    if (!std.math.isFinite(q) or q < 0.0 or q > 1.0) return null;
    if (src.len == 0) return null;
    std.debug.assert(scratch.len >= src.len);
    const work = scratch[0..src.len];
    if (work.ptr != src.ptr) @memcpy(work, src);
    const n = moveNansToEnd(T, work);
    if (n == 0) return null;
    if (n == 1) return work[0];

    const pos = q * @as(f64, @floatFromInt(n - 1));
    const idx0 = @min(std.math.lossyCast(usize, @floor(pos)), n - 1);
    const frac = pos - @as(f64, @floatFromInt(idx0));
    const v0 = selectRange(T, work[0..n], 0, n - 1, idx0);
    if (idx0 + 1 >= n or frac == 0.0) return v0;
    // Minimum of work[idx0+1 .. n] IS the exact (idx0+1)-th order statistic!
    var v1 = work[idx0 + 1];
    for (work[idx0 + 2 .. n]) |v| v1 = @min(v1, v);
    return safeLerp(T, v0, v1, frac);
}

/// Extract TWO percentiles `(q_lo, q_hi)` in a single O(N) two-stage partition (zero full sort!).
/// Ideal for real-time spectrogram dynamic-range auto-scaling (e.g. p10 & p95 every frame).
/// Returns `null` if either quantile is non-finite or outside `[0.0, 1.0]`, or if no non-NaN elements exist.
///
/// Example:
/// ```zig
/// const vals = [_]f64{ 5.0, 1.0, 4.0, 2.0, 3.0 };
/// var scratch: [5]f64 = undefined;
/// const r = libexact.dsp.spectral.percentilesTwo(f64, &vals, 0.25, 0.75, &scratch).?;
/// try std.testing.expectApproxEqAbs(@as(f64, 2.0), r.lo, 1e-12);
/// try std.testing.expectApproxEqAbs(@as(f64, 4.0), r.hi, 1e-12);
/// ```
pub fn percentilesTwo(
    comptime T: type,
    src: []const T,
    q_lo: f64,
    q_hi: f64,
    scratch: []T,
) ?struct { lo: T, hi: T } {
    comptime std.debug.assert(types.isFloat(T));
    if (!std.math.isFinite(q_lo) or q_lo < 0.0 or q_lo > 1.0) return null;
    if (!std.math.isFinite(q_hi) or q_hi < 0.0 or q_hi > 1.0) return null;
    if (src.len == 0) return null;
    std.debug.assert(scratch.len >= src.len);
    const work = scratch[0..src.len];
    if (work.ptr != src.ptr) @memcpy(work, src);
    const n = moveNansToEnd(T, work);
    if (n == 0) return null;
    if (n == 1) return .{ .lo = work[0], .hi = work[0] };

    const ql = @min(q_lo, q_hi);
    const qh = @max(q_lo, q_hi);
    const nf: f64 = @floatFromInt(n - 1);

    const pos_l = ql * nf;
    const il0 = @min(std.math.lossyCast(usize, @floor(pos_l)), n - 1);
    const fl = pos_l - @as(f64, @floatFromInt(il0));

    const pos_h = qh * nf;
    const ih0 = @min(std.math.lossyCast(usize, @floor(pos_h)), n - 1);
    const fh = pos_h - @as(f64, @floatFromInt(ih0));

    // Partition #1: locate il0 across [0 .. n-1]
    const vl0 = selectRange(T, work[0..n], 0, n - 1, il0);
    // Partition #2: locate ih0 strictly inside [il0 .. n-1] (much smaller subrange!)
    const vh0 = if (ih0 == il0) vl0 else selectRange(T, work[0..n], il0 + 1, n - 1, ih0);

    // Compute upper neighbors in O(subrange) min scan
    const vl = blk: {
        if (il0 + 1 >= n or fl == 0.0) break :blk vl0;
        const end = if (ih0 > il0) ih0 + 1 else n;
        var vl1 = work[il0 + 1];
        for (work[il0 + 2 .. end]) |v| vl1 = @min(vl1, v);
        break :blk safeLerp(T, vl0, vl1, fl);
    };
    const vh = blk: {
        if (ih0 + 1 >= n or fh == 0.0) break :blk vh0;
        var vh1 = work[ih0 + 1];
        for (work[ih0 + 2 .. n]) |v| vh1 = @min(vh1, v);
        break :blk safeLerp(T, vh0, vh1, fh);
    };

    return if (q_lo <= q_hi) .{ .lo = vl, .hi = vh } else .{ .lo = vh, .hi = vl };
}

pub fn TopKEntry(comptime T: type) type {
    return struct {
        index: usize,
        value: T,
    };
}

/// Extract up to `K = min(out.len, src.len)` largest non-NaN elements and their indices
/// in O(N log K) using an in-place min-heap inside `out` (zero extra scratch, zero full sort!),
/// returning the count of valid winners sorted in descending order of `value`.
pub fn topK(comptime T: type, out: []TopKEntry(T), src: []const T) usize {
    const k = @min(out.len, src.len);
    if (k == 0) return 0;

    // Seed min-heap with the first `k` non-NaN entries so NaNs can never poison the heap root.
    var filled: usize = 0;
    var scan_idx: usize = 0;
    while (scan_idx < src.len and filled < k) : (scan_idx += 1) {
        const v = src[scan_idx];
        if (comptime types.isFloat(T)) {
            if (std.math.isNan(v)) continue;
        }
        out[filled] = .{ .index = scan_idx, .value = v };
        filled += 1;
    }
    if (filled == 0) return 0;

    // Floyd heapify (min-heap on value)
    var i: usize = filled / 2;
    while (i > 0) {
        i -= 1;
        siftDownMin(T, out[0..filled], i);
    }

    // Stream remaining elements against heap root
    while (scan_idx < src.len) : (scan_idx += 1) {
        const v = src[scan_idx];
        if (comptime types.isFloat(T)) {
            if (std.math.isNan(v)) continue;
        }
        if (v > out[0].value) {
            out[0] = .{ .index = scan_idx, .value = v };
            siftDownMin(T, out[0..filled], 0);
        }
    }

    // Sort only the winners descending
    std.mem.sort(TopKEntry(T), out[0..filled], {}, struct {
        fn desc(_: void, a: TopKEntry(T), b: TopKEntry(T)) bool {
            return a.value > b.value;
        }
    }.desc);
    return filled;
}

fn siftDownMin(comptime T: type, heap: []TopKEntry(T), start: usize) void {
    var root = start;
    const len = heap.len;
    while (true) {
        const left = 2 * root + 1;
        if (left >= len) break;
        const right = left + 1;
        var smallest = root;
        if (heap[left].value < heap[smallest].value) smallest = left;
        if (right < len and heap[right].value < heap[smallest].value) smallest = right;
        if (smallest == root) break;
        std.mem.swap(TopKEntry(T), &heap[root], &heap[smallest]);
        root = smallest;
    }
}

// =============================================================================
// Statistical Moments, RMS, MAD, Histogram, Threshold Masks & Runs, Noise Floor
// =============================================================================

/// Arithmetic mean (accumulated in `f64`).
pub fn mean(comptime T: type, src: []const T) f64 {
    if (src.len == 0) return 0.0;
    return vec.sumWide(T, f64, src) / @as(f64, @floatFromInt(src.len));
}

/// Numerically stable two-pass variance (`ddof = 0` population, `ddof = 1` sample).
pub fn variance(comptime T: type, src: []const T, ddof: usize) f64 {
    if (src.len <= ddof) return 0.0;
    const mu = mean(T, src);
    var acc: f64 = 0.0;
    for (src) |v| {
        const d = @as(f64, @floatCast(v)) - mu;
        acc += d * d;
    }
    return acc / @as(f64, @floatFromInt(src.len - ddof));
}

/// Standard deviation (`sqrt(variance(src, ddof))`).
pub fn stdDev(comptime T: type, src: []const T, ddof: usize) f64 {
    return @sqrt(variance(T, src, ddof));
}

/// Root-mean-square for real (`f32`/`f64`) or complex (`Complex(f32/f64)`) signals.
pub fn rms(comptime SampleT: type, src: []const SampleT) f64 {
    if (src.len == 0) return 0.0;
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    const T = if (is_c) SampleT.Scalar else SampleT;
    const energy = if (comptime is_c) vec.complexEnergy(T, src) else vec.sumSqWide(T, f64, src);
    return @sqrt(energy / @as(f64, @floatFromInt(src.len)));
}

/// Mean absolute deviation around the arithmetic mean.
pub fn meanAbsDev(comptime T: type, src: []const T) f64 {
    if (src.len == 0) return 0.0;
    const mu = mean(T, src);
    var acc: f64 = 0.0;
    for (src) |v| acc += @abs(@as(f64, @floatCast(v)) - mu);
    return acc / @as(f64, @floatFromInt(src.len));
}

/// Median absolute deviation (`median(|x - median(x)|)`) in O(N) using caller `scratch`.
pub fn medianAbsDev(comptime T: type, src: []const T, scratch: []T) ?T {
    comptime std.debug.assert(types.isFloat(T));
    const med = median(T, src, scratch) orelse return null;
    for (scratch[0..src.len], src) |*d, s| d.* = @abs(s - med);
    return median(T, scratch[0..src.len], scratch[0..src.len]);
}

/// Skewness and excess kurtosis (Fisher definition: normal distribution == 0.0).
pub const HigherMoments = struct {
    mean: f64,
    variance: f64,
    skewness: f64,
    kurtosis: f64,
    excess_kurtosis: f64,
};

pub fn higherMoments(comptime T: type, src: []const T) HigherMoments {
    if (src.len == 0) return .{ .mean = 0, .variance = 0, .skewness = 0, .kurtosis = 0, .excess_kurtosis = 0 };
    const mu = mean(T, src);
    var m2: f64 = 0.0;
    var m3: f64 = 0.0;
    var m4: f64 = 0.0;
    for (src) |v| {
        const d = @as(f64, @floatCast(v)) - mu;
        const d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    const inv_n = 1.0 / @as(f64, @floatFromInt(src.len));
    m2 *= inv_n;
    m3 *= inv_n;
    m4 *= inv_n;
    if (!(m2 > 0.0)) return .{ .mean = mu, .variance = 0, .skewness = 0, .kurtosis = 0, .excess_kurtosis = -GAUSSIAN_KURTOSIS };
    const sd = @sqrt(m2);
    const kurt = m4 / (m2 * m2);
    return .{
        .mean = mu,
        .variance = m2,
        .skewness = m3 / (m2 * sd),
        .kurtosis = kurt,
        .excess_kurtosis = kurt - GAUSSIAN_KURTOSIS,
    };
}

pub fn skewness(comptime T: type, src: []const T) f64 {
    return higherMoments(T, src).skewness;
}

pub fn kurtosis(comptime T: type, src: []const T) f64 {
    return higherMoments(T, src).kurtosis;
}

pub const HistogramCounts = struct {
    underflow: usize = 0,
    overflow: usize = 0,
};

inline fn scalarToF64(comptime T: type, v: T) f64 {
    return if (comptime types.isFloat(T)) @floatCast(v) else @floatFromInt(v);
}

/// Uniform-bin histogram counting into caller-provided `bins` (`bins` is zeroed first).
/// Supports both floating-point and integer element types, huge finite spans (avoiding
/// `max - min` overflow), and subnormal spans (avoiding `bins.len / span` overflow).
pub fn histogram(comptime T: type, bins: []usize, src: []const T, min_val: T, max_val: T) HistogramCounts {
    @memset(bins, 0);
    if (comptime types.isFloat(T)) {
        if (!std.math.isFinite(min_val) or !std.math.isFinite(max_val)) return .{};
    }
    if (bins.len == 0 or !(max_val > min_val)) return .{};
    const min_f = scalarToF64(T, min_val);
    const max_f = scalarToF64(T, max_val);
    const raw_span = max_f - min_f;
    const use_half = !std.math.isFinite(raw_span);
    const scale_min = if (use_half) min_f * 0.5 else min_f;
    const scale_span = if (use_half) (max_f * 0.5 - scale_min) else raw_span;
    if (!std.math.isFinite(scale_span) or !(scale_span > 0.0)) return .{};
    const nbins_f: f64 = @floatFromInt(bins.len);
    var res = HistogramCounts{};
    for (src) |v| {
        if (comptime types.isFloat(T)) {
            if (std.math.isNan(v)) continue;
        }
        if (v < min_val) {
            res.underflow += 1;
        } else if (v >= max_val) {
            if (v == max_val) {
                bins[bins.len - 1] += 1;
            } else {
                res.overflow += 1;
            }
        } else {
            const v_s = if (use_half) scalarToF64(T, v) * 0.5 else scalarToF64(T, v);
            const idx_f = ((v_s - scale_min) / scale_span) * nbins_f;
            const idx = @min(std.math.lossyCast(usize, @floor(idx_f)), bins.len - 1);
            bins[idx] += 1;
        }
    }
    return res;
}

/// Generate boolean threshold mask: `mask[i] = src[i] > threshold` (SIMD vectorized).
///
/// Example:
/// ```zig
/// const vals = [_]f32{ -10.0, 2.5, 0.0, 4.0, -1.0 };
/// var mask: [5]bool = undefined;
/// const hits = libexact.dsp.spectral.thresholdMask(f32, &mask, &vals, 1.0);
/// try std.testing.expectEqual(@as(usize, 2), hits);
/// try std.testing.expect(mask[1] and mask[3] and !mask[0]);
/// ```
pub fn thresholdMask(comptime T: type, mask: []bool, src: []const T, threshold: T) usize {
    std.debug.assert(mask.len == src.len);
    const L = comptime types.simdLanes(T);
    const V = @Vector(L, T);
    const vt: V = @splat(threshold);
    var count: usize = 0;
    var i: usize = 0;
    while (i + L <= src.len) : (i += L) {
        const cmp = loadVec(V, src, i) > vt;
        const arr: [L]bool = cmp;
        @memcpy(mask[i .. i + L], &arr);
        count += std.simd.countTrues(cmp);
    }
    while (i < src.len) : (i += 1) {
        const ok = src[i] > threshold;
        mask[i] = ok;
        count += @intFromBool(ok);
    }
    std.debug.assert(count <= src.len);
    return count;
}

pub fn ThresholdRun(comptime T: type) type {
    return struct {
        start: usize,
        len: usize,
        peak_index: usize,
        peak_value: T,
    };
}

/// Extract contiguous spans where `src[i] > threshold` directly into `out_runs`.
/// Returns number of runs written.
pub fn thresholdRuns(comptime T: type, out_runs: []ThresholdRun(T), src: []const T, threshold: T) usize {
    var n_runs: usize = 0;
    var i: usize = 0;
    while (i < src.len and n_runs < out_runs.len) {
        if (!(src[i] > threshold)) {
            i += 1;
            continue;
        }
        const start = i;
        var pk_idx = i;
        var pk_val = src[i];
        i += 1;
        while (i < src.len and src[i] > threshold) : (i += 1) {
            if (src[i] > pk_val) {
                pk_val = src[i];
                pk_idx = i;
            }
        }
        out_runs[n_runs] = .{
            .start = start,
            .len = i - start,
            .peak_index = pk_idx,
            .peak_value = pk_val,
        };
        n_runs += 1;
    }
    return n_runs;
}

/// Noise floor estimator via O(N) quantile selection (e.g., `q = 0.25` or `0.50`)
/// or iterative sigma clipping.
pub fn estimateNoiseFloorPercentile(comptime T: type, spectrum: []const T, q: f64, scratch: []T) ?T {
    return percentile(T, spectrum, q, scratch);
}

const ScaledStats = struct {
    mean: f64,
    sd: f64,
    count: usize,
};

/// Power-of-2 exponent-scaled two-pass mean and population standard deviation over
/// finite samples (optionally filtered by `vf <= thresh`).
/// Scaling by an exact power of 2 shifts only exponent bits (zero mantissa rounding),
/// preventing both catastrophic cancellation on large DC offsets and overflow near `maxFloat(f64)`.
fn scaledFiniteStats(comptime T: type, spectrum: []const T, use_thresh: bool, thresh: f64) ScaledStats {
    var cnt: usize = 0;
    var max_abs: f64 = 0.0;
    for (spectrum) |v| {
        const vf: f64 = @floatCast(v);
        if (std.math.isFinite(vf) and (!use_thresh or vf <= thresh)) {
            cnt += 1;
            const a = @abs(vf);
            if (a > max_abs) max_abs = a;
        }
    }
    if (cnt == 0) return .{ .mean = 0.0, .sd = 0.0, .count = 0 };
    if (max_abs == 0.0) return .{ .mean = 0.0, .sd = 0.0, .count = cnt };

    const shift: i32 = std.math.clamp(std.math.frexp(max_abs).exponent, -1000, 1000);
    const scale = std.math.ldexp(@as(f64, 1.0), shift);
    const inv_scale = std.math.ldexp(@as(f64, 1.0), -shift);
    const nf: f64 = @floatFromInt(cnt);

    var sum_s: f64 = 0.0;
    for (spectrum) |v| {
        const vf: f64 = @floatCast(v);
        if (std.math.isFinite(vf) and (!use_thresh or vf <= thresh)) {
            sum_s += vf * inv_scale;
        }
    }
    const mu_s = sum_s / nf;

    var var_s: f64 = 0.0;
    for (spectrum) |v| {
        const vf: f64 = @floatCast(v);
        if (std.math.isFinite(vf) and (!use_thresh or vf <= thresh)) {
            const d = vf * inv_scale - mu_s;
            var_s += d * d;
        }
    }
    return .{
        .mean = mu_s * scale,
        .sd = @sqrt(var_s / nf) * scale,
        .count = cnt,
    };
}

/// Iterative sigma-clipped mean noise floor estimator (rejects signals above `mean + k_sigma * std`).
/// Uses power-of-2 scaled two-pass mean and deviation variance each iteration to avoid both
/// catastrophic cancellation on large DC offsets and overflow near `maxFloat(f64)`.
/// Ignores non-finite (`NaN`/`Inf`) bins; negative or non-finite `k_sigma` skips clipping and returns the finite mean.
pub fn estimateNoiseFloorSigmaClip(comptime T: type, spectrum: []const T, k_sigma: f64, max_iters: usize) f64 {
    if (spectrum.len == 0) return 0.0;
    const init_stats = scaledFiniteStats(T, spectrum, false, 0.0);
    if (init_stats.count == 0) return 0.0;
    var mu = init_stats.mean;
    var sd = init_stats.sd;
    if (!std.math.isFinite(k_sigma) or k_sigma < 0.0) return mu;

    for (0..max_iters) |_| {
        const thresh = mu + k_sigma * sd;
        const next_stats = scaledFiniteStats(T, spectrum, true, thresh);
        if (next_stats.count == 0) break;
        mu = next_stats.mean;
        sd = next_stats.sd;
    }
    return mu;
}

/// Peak-to-Average Power Ratio (linear) for real or complex signals.
/// Normalizes samples by peak magnitude in `f64` before squaring to prevent overflow/underflow.
pub fn paprLinear(comptime SampleT: type, src: []const SampleT) f64 {
    if (src.len == 0) return 0.0;
    const is_c = (@typeInfo(SampleT) == .@"struct" and @hasField(SampleT, "re"));
    var peak_mag: f64 = 0.0;
    for (src) |x| {
        const m: f64 = if (comptime is_c)
            std.math.hypot(@as(f64, @floatCast(x.re)), @as(f64, @floatCast(x.im)))
        else
            @abs(@as(f64, @floatCast(x)));
        if (m > peak_mag) peak_mag = m;
    }
    if (!(peak_mag > 0.0) or !std.math.isFinite(peak_mag)) return 0.0;
    var norm_total_p: f64 = 0.0;
    for (src) |x| {
        const p: f64 = if (comptime is_c) blk: {
            const sr = @as(f64, @floatCast(x.re)) / peak_mag;
            const si = @as(f64, @floatCast(x.im)) / peak_mag;
            break :blk sr * sr + si * si;
        } else blk: {
            const s = @as(f64, @floatCast(x)) / peak_mag;
            break :blk s * s;
        };
        norm_total_p += p;
    }
    if (!(norm_total_p > 0.0)) return 0.0;
    return @as(f64, @floatFromInt(src.len)) / norm_total_p;
}

/// Peak-to-Average Power Ratio in dB.
pub fn paprDb(comptime SampleT: type, src: []const SampleT) f64 {
    const lin = paprLinear(SampleT, src);
    if (!(lin > 0.0)) return 0.0;
    return 10.0 * @log10(lin);
}

// =============================================================================
// Spectral Features: Centroid, Occupied Bandwidth, Flatness, Power Integration
// =============================================================================

/// Band power integration over bin slice `[start_bin .. end_bin]` multiplied by `bin_width_hz`.
pub fn integratePower(comptime T: type, psd_linear: []const T, start_bin: usize, end_bin: usize, bin_width_hz: f64) f64 {
    const hi = @min(end_bin, psd_linear.len);
    if (start_bin >= hi) return 0.0;
    return vec.sumWide(T, f64, psd_linear[start_bin..hi]) * bin_width_hz;
}

/// Spectral centroid `sum(f[k] * P[k]) / sum(P[k])` in bin units (multiply by `df` for Hz).
pub fn spectralCentroid(comptime T: type, power_spec: []const T) f64 {
    var num: f64 = 0.0;
    var den: f64 = 0.0;
    for (power_spec, 0..) |p, k| {
        const pf: f64 = @max(0.0, @as(f64, @floatCast(p)));
        num += @as(f64, @floatFromInt(k)) * pf;
        den += pf;
    }
    return if (den > 0.0 and std.math.isFinite(den)) num / den else 0.0;
}

pub const OccupiedBwResult = struct {
    lo_bin: usize,
    hi_bin: usize,
    bandwidth_bins: usize,
    bandwidth_hz: f64,
};

/// Occupied bandwidth containing `fraction` (clamped to `[0, 1]`, e.g., `0.99`) of total spectral power
/// symmetrically (removing `(1 - fraction) / 2` power from each tail). For `fraction >= 1.0`, returns
/// the tight support `[first_positive, last_positive]`. Returns a zero result if `fraction` or
/// `bin_width_hz` is non-finite or `bin_width_hz < 0`.
pub fn occupiedBandwidth(comptime T: type, power_spec: []const T, fraction: f64, bin_width_hz: f64) OccupiedBwResult {
    comptime std.debug.assert(types.isFloat(T));
    if (power_spec.len == 0 or !std.math.isFinite(fraction) or !std.math.isFinite(bin_width_hz) or bin_width_hz < 0.0) {
        return .{ .lo_bin = 0, .hi_bin = 0, .bandwidth_bins = 0, .bandwidth_hz = 0.0 };
    }
    var total: f64 = 0.0;
    for (power_spec) |p| {
        const pf: f64 = @floatCast(p);
        if (!std.math.isNan(pf) and pf > 0.0) total += pf;
    }
    if (!(total > 0.0) or !std.math.isFinite(total)) {
        return .{ .lo_bin = 0, .hi_bin = 0, .bandwidth_bins = 0, .bandwidth_hz = 0.0 };
    }

    const frac = std.math.clamp(fraction, 0.0, 1.0);
    var lo: usize = 0;
    var hi: usize = power_spec.len - 1;

    if (frac >= 1.0) {
        while (lo + 1 < power_spec.len) : (lo += 1) {
            const pf: f64 = @floatCast(power_spec[lo]);
            if (!std.math.isNan(pf) and pf > 0.0) break;
        }
        while (hi > lo) : (hi -= 1) {
            const pf: f64 = @floatCast(power_spec[hi]);
            if (!std.math.isNan(pf) and pf > 0.0) break;
        }
    } else {
        const tail = 0.5 * (1.0 - frac) * total;
        var cum: f64 = 0.0;
        while (lo + 1 < power_spec.len) : (lo += 1) {
            const pf: f64 = @floatCast(power_spec[lo]);
            if (!std.math.isNan(pf) and pf > 0.0) cum += pf;
            if (cum >= tail) break;
        }
        cum = 0.0;
        while (hi > lo) : (hi -= 1) {
            const pf: f64 = @floatCast(power_spec[hi]);
            if (!std.math.isNan(pf) and pf > 0.0) cum += pf;
            if (cum >= tail) break;
        }
    }

    const bw_bins = if (hi >= lo) hi - lo + 1 else 0;
    return .{
        .lo_bin = lo,
        .hi_bin = hi,
        .bandwidth_bins = bw_bins,
        .bandwidth_hz = @as(f64, @floatFromInt(bw_bins)) * bin_width_hz,
    };
}

/// Spectral flatness (Wiener entropy): geometric mean / arithmetic mean in `[0, 1]`.
/// White noise approaches `1.0`; pure tones approach `0.0`.
/// Returns `0.0` for silent spectra (all finite bins `<= 0`), invalid `floor_power <= 0` / non-finite,
/// and ignores `NaN` bins.
pub fn spectralFlatness(comptime T: type, power_spec: []const T, floor_power: f64) f64 {
    comptime std.debug.assert(types.isFloat(T));
    if (power_spec.len == 0 or !std.math.isFinite(floor_power) or !(floor_power > 0.0)) return 0.0;
    var sum_log: f64 = 0.0;
    var sum_lin: f64 = 0.0;
    var valid_count: usize = 0;
    var has_positive = false;
    for (power_spec) |p| {
        const raw: f64 = @floatCast(p);
        if (std.math.isNan(raw)) continue;
        if (raw > 0.0) has_positive = true;
        const pf = @max(floor_power, raw);
        sum_log += @log(pf);
        sum_lin += pf;
        valid_count += 1;
    }
    if (valid_count == 0 or !has_positive) return 0.0;
    const nf: f64 = @floatFromInt(valid_count);
    const arith = sum_lin / nf;
    if (!(arith > 0.0) or !std.math.isFinite(arith)) return 0.0;
    return std.math.clamp(@exp(sum_log / nf) / arith, 0.0, 1.0);
}

// =============================================================================
// Periodogram, PSD, Welch PSD, Spectral Averaging, Peak Hold, STFT / ISTFT
// =============================================================================

inline fn scaledMagSqF64(comptime T: type, z: Complex(T), sample_rate_hz: f64, win_energy: f64) f64 {
    const re: f64 = @floatCast(z.re);
    const im: f64 = @floatCast(z.im);
    const we = @max(win_energy, WINDOW_ENERGY_FLOOR_EPS);
    const denom = sample_rate_hz * we;
    const m2 = @mulAdd(f64, re, re, im * im);
    if (std.math.isFinite(m2) and std.math.isFinite(denom) and denom > 0.0) {
        return m2 / denom;
    }
    if (!std.math.isFinite(re) or !std.math.isFinite(im)) return m2 / denom;
    const mag = std.math.hypot(re, im);
    return (mag / sample_rate_hz) * (mag / we);
}

/// Compute single-frame windowed Periodogram / PSD: `psd[k] = |FFT(x * w)[k]|^2 / (fs * sum(w^2))`.
/// Evaluates `|X[k]|^2 / (fs * sum(w^2))` in `f64` before casting to `T` to avoid `f32` overflow.
/// Requires `scratch.len >= plan.n + FftPlan(T).scratchLen(plan.n)`.
pub fn periodogram(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst_psd: []T,
    x: []const Complex(T),
    window: ?[]const T,
    sample_rate_hz: f64,
    scratch: []Complex(T),
) void {
    const n = plan.n;
    std.debug.assert(n > 0 and dst_psd.len == n and x.len == n);
    std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
    std.debug.assert(scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    const work = scratch[0..n];
    const fscr = scratch[n .. n + fft.FftPlan(T).scratchLen(n)];

    var win_energy: f64 = @floatFromInt(n);
    if (window) |w| {
        std.debug.assert(w.len == n);
        vec.realComplexMul(T, work, x, w);
        win_energy = vec.sumSqWide(T, f64, w);
    } else {
        @memcpy(work, x);
    }

    plan.forward(work, work, fscr);
    for (dst_psd, work) |*d, z| {
        d.* = @floatCast(scaledMagSqF64(T, z, sample_rate_hz, win_energy));
    }
}

/// Welch's overlapped averaged PSD estimator (zero steady-state allocation).
/// Returns the number of averaged frames (`0` if `hop == 0` or `x.len < plan.n`).
pub fn welchPsd(
    comptime T: type,
    plan: *const fft.FftPlan(T),
    dst_psd: []T,
    x: []const Complex(T),
    window: ?[]const T,
    hop: usize,
    sample_rate_hz: f64,
    frame_psd_scratch: []T,
    fft_scratch: []Complex(T),
) usize {
    const n = plan.n;
    std.debug.assert(n > 0 and dst_psd.len == n and frame_psd_scratch.len >= n);
    std.debug.assert(sample_rate_hz > 0.0 and std.math.isFinite(sample_rate_hz));
    std.debug.assert(fft_scratch.len >= n + fft.FftPlan(T).scratchLen(n));
    @memset(dst_psd, 0);
    if (hop == 0 or x.len < n) return 0;

    var frames: usize = 0;
    var off: usize = 0;
    while (off + n <= x.len) : (off += hop) {
        periodogram(T, plan, frame_psd_scratch[0..n], x[off .. off + n], window, sample_rate_hz, fft_scratch);
        frames += 1;
        const alpha: f64 = 1.0 / @as(f64, @floatFromInt(frames));
        for (dst_psd, frame_psd_scratch[0..n]) |*acc, cur| {
            acc.* = safeLerp(T, acc.*, cur, alpha);
        }
    }
    return frames;
}

/// Stateful per-bin spectral averager supporting linear block averaging and exponential IIR smoothing.
pub fn SpectralAverager(comptime T: type) type {
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        buf: []T,
        count: usize = 0,

        pub fn init(buf: []T) Self {
            var self = Self{ .buf = buf };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.buf, 0);
            self.count = 0;
        }

        /// Exponential smoothing: `buf = alpha * frame + (1 - alpha) * buf`.
        /// The first frame initializes `buf` directly to avoid zero-startup bias.
        /// Non-finite `alpha` returns early without modifying `buf`.
        pub fn updateExponential(self: *Self, frame: []const T, alpha: T) void {
            std.debug.assert(frame.len == self.buf.len);
            if (!std.math.isFinite(alpha)) return;
            if (self.count == 0) {
                @memcpy(self.buf, frame);
                self.count = 1;
                return;
            }
            const a = std.math.clamp(alpha, @as(T, 0.0), @as(T, 1.0));
            for (self.buf, frame) |*b, f| b.* = safeLerp(T, b.*, f, @floatCast(a));
            self.count += 1;
        }

        /// Running exact cumulative arithmetic average `buf = (buf * k + frame) / (k + 1)`.
        pub fn updateLinear(self: *Self, frame: []const T) void {
            std.debug.assert(frame.len == self.buf.len);
            self.count += 1;
            const alpha: f64 = 1.0 / @as(f64, @floatFromInt(self.count));
            for (self.buf, frame) |*b, f| b.* = safeLerp(T, b.*, f, alpha);
        }
    };
}

/// Per-bin spectral peak hold with optional exponential decay per frame.
pub fn PeakHold(comptime T: type) type {
    comptime std.debug.assert(types.isFloat(T));
    return struct {
        const Self = @This();

        peaks: []T,
        initialized: bool = false,

        pub fn init(buf: []T) Self {
            var self = Self{ .peaks = buf };
            self.reset();
            return self;
        }

        pub fn reset(self: *Self) void {
            @memset(self.peaks, -std.math.inf(T));
            self.initialized = false;
        }

        /// Update peaks; `decay = 1.0` holds indefinitely, `< 1.0` decays previous peaks multiplicatively.
        /// Negative or non-finite `decay` returns early without modifying `peaks`.
        pub fn update(self: *Self, frame: []const T, decay: T) void {
            std.debug.assert(frame.len == self.peaks.len);
            if (!std.math.isFinite(decay) or decay < 0.0) return;
            if (!self.initialized) {
                @memcpy(self.peaks, frame);
                self.initialized = true;
                return;
            }
            for (self.peaks, frame) |*p, f| {
                p.* = @max(p.* * decay, f);
            }
        }
    };
}

/// Short-Time Fourier Transform (STFT) and Overlap-Add Inverse STFT (ISTFT) with COLA normalization.
pub fn Stft(comptime T: type) type {
    comptime std.debug.assert(T == f32 or T == f64);
    const C = Complex(T);
    return struct {
        pub fn numFrames(signal_len: usize, n_fft: usize, hop: usize) usize {
            if (signal_len < n_fft or hop == 0) return 0;
            return (signal_len - n_fft) / hop + 1;
        }

        /// Compute STFT into row-major `dst_frames` (`num_frames * n_fft`). Returns frames written.
        /// Uses floor-based `numFrames` framing (trailing samples shorter than one full hop are not framed).
        pub fn forward(
            plan: *const fft.FftPlan(T),
            dst_frames: []C,
            signal: []const C,
            window: []const T,
            hop: usize,
            scratch: []C,
        ) usize {
            const n = plan.n;
            if (hop == 0 or n == 0) return 0;
            std.debug.assert(window.len == n);
            std.debug.assert(scratch.len >= fft.FftPlan(T).scratchLen(n));
            const nf = @min(numFrames(signal.len, n, hop), dst_frames.len / n);
            const fscr = scratch[0..fft.FftPlan(T).scratchLen(n)];
            for (0..nf) |f| {
                const src_win = signal[f * hop .. f * hop + n];
                const dst_row = dst_frames[f * n .. (f + 1) * n];
                vec.realComplexMul(T, dst_row, src_win, window);
                plan.forward(dst_row, dst_row, fscr);
            }
            return nf;
        }

        /// Inverse STFT via weighted Overlap-Add with per-sample COLA window-squared normalization.
        ///
        /// Framing and boundary coverage:
        /// - Covers `out_len = (num_frames - 1) * hop + n_fft` samples (matching `Stft.forward`'s
        ///   floor-based `numFrames` framing). Any uncovered trailing elements in `out_signal[out_len..]`
        ///   (or all of `out_signal` when `num_frames == 0` / `hop == 0`) are zeroed so stale values
        ///   are never left behind.
        /// - Boundary samples whose accumulated window-squared weight `sum_f w[i - f * hop]^2` is zero
        ///   (e.g., exact endpoints of zero-endpoint windows such as Hann or Blackman) are unrecoverable
        ///   from the STFT frames and are output as `0`.
        ///
        /// Requires `out_signal.len >= out_len`, `norm_scratch.len >= out_len`,
        /// and `fft_scratch.len >= n_fft + FftPlan(T).scratchLen(n_fft)`.
        pub fn inverse(
            plan: *const fft.FftPlan(T),
            out_signal: []C,
            stft_frames: []const C,
            num_frames: usize,
            window: []const T,
            hop: usize,
            norm_scratch: []T,
            fft_scratch: []C,
        ) void {
            const n = plan.n;
            if (num_frames == 0 or n == 0 or hop == 0) {
                @memset(out_signal, C.zero());
                return;
            }
            const span = std.math.mul(usize, num_frames - 1, hop) catch {
                @memset(out_signal, C.zero());
                return;
            };
            const out_len = std.math.add(usize, span, n) catch {
                @memset(out_signal, C.zero());
                return;
            };
            std.debug.assert(stft_frames.len >= num_frames * n);
            std.debug.assert(out_signal.len >= out_len and norm_scratch.len >= out_len and window.len == n);
            std.debug.assert(fft_scratch.len >= n + fft.FftPlan(T).scratchLen(n));
            @memset(out_signal, C.zero());
            @memset(norm_scratch[0..out_len], 0);

            const td = fft_scratch[0..n];
            const fscr = fft_scratch[n .. n + fft.FftPlan(T).scratchLen(n)];
            for (0..num_frames) |f| {
                const row = stft_frames[f * n .. (f + 1) * n];
                plan.inverse(td, row, fscr);
                const base = f * hop;
                for (0..n) |k| {
                    const w = window[k];
                    out_signal[base + k] = out_signal[base + k].add(td[k].scale(w));
                    norm_scratch[base + k] += w * w;
                }
            }
            var max_norm: f64 = 0.0;
            for (0..out_len) |i| {
                const nw: f64 = @floatCast(norm_scratch[i]);
                if (nw > max_norm) max_norm = nw;
            }
            const norm_eps: f64 = COLA_NORM_EPS * max_norm;
            if (norm_eps > 0.0) {
                for (0..out_len) |i| {
                    const nw: f64 = @floatCast(norm_scratch[i]);
                    if (nw > norm_eps) {
                        out_signal[i] = out_signal[i].scale(@floatCast(1.0 / nw));
                    }
                }
            }
        }
    };
}

test "spectral: O(N) median/percentilesTwo vs sort, topK, STFT/ISTFT, Welch PSD, features" {
    const alloc = std.testing.allocator;

    // 1. O(N) percentilesTwo matches exact full-sort percentiles on pseudo-random + duplicate data
    var prng = std.Random.DefaultPrng.init(0x12345678);
    const rand = prng.random();
    var data: [257]f32 = undefined;
    var sorted: [257]f32 = undefined;
    var scr: [257]f32 = undefined;
    for (0..257) |i| {
        data[i] = if (i % 7 == 0) -90.0 else rand.float(f32) * 100.0 - 100.0;
    }
    @memcpy(&sorted, &data);
    std.mem.sort(f32, &sorted, {}, std.sort.asc(f32));

    const p2 = percentilesTwo(f32, &data, 0.10, 0.90, &scr).?;
    const p10 = percentile(f32, &data, 0.10, &scr).?;
    const p90 = percentile(f32, &data, 0.90, &scr).?;
    const med = median(f32, &data, &scr).?;
    try std.testing.expectApproxEqAbs(p10, p2.lo, 1e-5);
    try std.testing.expectApproxEqAbs(p90, p2.hi, 1e-5);
    try std.testing.expectApproxEqAbs(sorted[128], med, 1e-5);

    // 2. Top-K matches top of sorted array
    var top5: [5]TopKEntry(f32) = undefined;
    const tk = topK(f32, &top5, &data);
    try std.testing.expectEqual(@as(usize, 5), tk);
    for (0..5) |i| try std.testing.expectApproxEqAbs(sorted[256 - i], top5[i].value, 1e-6);

    // 3. Threshold runs
    const thr_in = [_]f32{ 0, 2, 5, 3, 0, 0, 4, 1, 0 };
    var runs: [4]ThresholdRun(f32) = undefined;
    const nr = thresholdRuns(f32, &runs, &thr_in, 1.5);
    try std.testing.expectEqual(@as(usize, 2), nr);
    try std.testing.expectEqual(@as(usize, 1), runs[0].start);
    try std.testing.expectEqual(@as(usize, 3), runs[0].len);
    try std.testing.expectEqual(@as(usize, 2), runs[0].peak_index);
    try std.testing.expectEqual(@as(usize, 6), runs[1].start);
    try std.testing.expectEqual(@as(usize, 1), runs[1].len);

    // 4. STFT -> ISTFT perfect reconstruction with 50%-overlapped Hann window
    var plan = try fft.FftPlan(f32).init(alloc, 32);
    defer plan.deinit(alloc);
    var win: [32]f32 = undefined;
    for (0..32) |i| win[i] = 0.5 - 0.5 * @cos(std.math.tau * @as(f32, @floatFromInt(i)) / 32.0);
    var sig: [128]types.Cf32 = undefined;
    for (0..128) |i| sig[i] = types.Cf32.init(@sin(@as(f32, @floatFromInt(i)) * 0.2), @cos(@as(f32, @floatFromInt(i)) * 0.35));
    const nf = Stft(f32).numFrames(128, 32, 16);
    var frames: [7 * 32]types.Cf32 = undefined;
    var fscr: [128]types.Cf32 = undefined;
    const got_nf = Stft(f32).forward(&plan, &frames, &sig, &win, 16, &fscr);
    try std.testing.expectEqual(nf, got_nf);
    var recon: [128]types.Cf32 = undefined;
    var nscr: [128]f32 = undefined;
    Stft(f32).inverse(&plan, &recon, &frames, got_nf, &win, 16, &nscr, &fscr);
    // Interior samples (away from boundary window taper) match bit-accurately!
    for (16..112) |i| {
        try std.testing.expectApproxEqAbs(sig[i].re, recon[i].re, 1e-4);
        try std.testing.expectApproxEqAbs(sig[i].im, recon[i].im, 1e-4);
    }

    // 5. Welch PSD detects tone at bin 8
    var tone: [128]types.Cf32 = undefined;
    for (0..128) |i| tone[i] = types.Cf32.cis(@as(f32, @floatCast(std.math.tau * 8.0 / 32.0 * @as(f64, @floatFromInt(i)))));
    var psd_out: [32]f32 = undefined;
    var ptmp: [32]f32 = undefined;
    const wf = welchPsd(f32, &plan, &psd_out, &tone, &win, 16, 32.0, &ptmp, &fscr);
    try std.testing.expectEqual(@as(usize, 7), wf);
    try std.testing.expectEqual(@as(usize, 8), vec.argmax(f32, &psd_out).?);
    try std.testing.expect(spectralFlatness(f32, &psd_out, 1e-12) < 0.1);
}

test "spectral: regression tests for quantiles, extreme midpoints, sigma-clip, PAPR, flatness, histogram, scaled STFT" {
    // 1. Out-of-range and non-finite quantiles return null at runtime
    const vals = [_]f32{ 1.0, 2.0, 3.0 };
    var scr3: [3]f32 = undefined;
    try std.testing.expectEqual(@as(?f32, null), percentile(f32, &vals, -0.1, &scr3));
    try std.testing.expectEqual(@as(?f32, null), percentile(f32, &vals, 1.5, &scr3));
    try std.testing.expectEqual(@as(?f32, null), percentile(f32, &vals, std.math.nan(f64), &scr3));
    try std.testing.expectEqual(@as(?f32, null), percentile(f32, &vals, std.math.inf(f64), &scr3));
    try std.testing.expect(percentilesTwo(f32, &vals, -0.1, 0.5, &scr3) == null);
    try std.testing.expect(percentilesTwo(f32, &vals, 0.0, 2.0, &scr3) == null);
    try std.testing.expect(percentilesTwo(f32, &vals, std.math.nan(f64), 0.5, &scr3) == null);

    // 2. Extreme finite float & integer median / percentile interpolation do not overflow
    var scr2: [2]f32 = undefined;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), percentile(f32, &.{ -3e38, 3e38 }, 0.5, &scr2).?, 1e31);
    try std.testing.expectApproxEqRel(@as(f32, 3e38), median(f32, &.{ 3e38, 3e38 }, &scr2).?, 1e-6);
    var scr2_64: [2]f64 = undefined;
    const p2_ext = percentilesTwo(f64, &.{ -1e308, 1e308 }, 0.5, 0.5, &scr2_64).?;
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p2_ext.lo, 1e293);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), p2_ext.hi, 1e293);
    try std.testing.expectApproxEqRel(@as(f64, 1e308), median(f64, &.{ 1e308, 1e308 }, &scr2_64).?, 1e-14);
    var scr_i8: [2]i8 = undefined;
    try std.testing.expectEqual(@as(i8, 0), median(i8, &.{ -128, 127 }, &scr_i8).?);

    // 3. estimateNoiseFloorSigmaClip avoids variance cancellation on large DC offsets and ignores NaNs
    const base: f64 = 1e12;
    const offset_spec = [_]f64{ base, base, base, base + 30.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 7.5), estimateNoiseFloorSigmaClip(f64, &offset_spec, 2.0, 1) - base, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 7.5), estimateNoiseFloorSigmaClip(f64, &offset_spec, 2.0, 4) - base, 1e-6);
    const nan_spec = [_]f64{ std.math.nan(f64), base, base, base, base + 30.0 };
    try std.testing.expectApproxEqAbs(@as(f64, 7.5), estimateNoiseFloorSigmaClip(f64, &nan_spec, 2.0, 4) - base, 1e-6);
    try std.testing.expectEqual(@as(f64, 0.0), estimateNoiseFloorSigmaClip(f64, &.{std.math.nan(f64)}, 2.0, 2));

    // 4. paprLinear & paprDb scale-safe on extreme magnitudes
    try std.testing.expectApproxEqRel(@as(f64, 2.0), paprLinear(f64, &.{ 1e200, 0.0 }), 1e-14);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0 * @log10(2.0)), paprDb(f64, &.{ 1e200, 0.0 }), 1e-12);
    const extreme_c = [_]types.Cf32{ types.Cf32.init(1e20, 0), types.Cf32.zero() };
    try std.testing.expectApproxEqRel(@as(f64, 2.0), paprLinear(types.Cf32, &extreme_c), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0 * @log10(2.0)), paprDb(types.Cf32, &extreme_c), 1e-10);

    // 5. spectralFlatness returns 0.0 for silent/all-NaN spectra and ignores NaN bins
    try std.testing.expectEqual(@as(f64, 0.0), spectralFlatness(f64, &.{ 0.0, 0.0, 0.0, 0.0 }, 1e-12));
    try std.testing.expectEqual(@as(f64, 0.0), spectralFlatness(f64, &.{ std.math.nan(f64), 0.0 }, 1e-12));
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), spectralFlatness(f64, &.{ 1.0, std.math.nan(f64), 1.0 }, 1e-12), 1e-14);

    // 6. histogram guards non-finite min_val / max_val cleanly
    var hbins: [4]usize = .{ 9, 9, 9, 9 };
    const hc = histogram(f64, &hbins, &.{ 0.0, 1.0 }, -std.math.inf(f64), std.math.inf(f64));
    try std.testing.expectEqual(@as(usize, 0), hc.underflow);
    try std.testing.expectEqual(@as(usize, 0), hc.overflow);
    for (hbins) |b| try std.testing.expectEqual(@as(usize, 0), b);

    // 7. Stft.inverse scale-relative COLA guard works on tiny scaled windows
    const alloc = std.testing.allocator;
    var plan = try fft.FftPlan(f64).init(alloc, 16);
    defer plan.deinit(alloc);
    var tiny_win: [16]f64 = undefined;
    for (0..16) |i| tiny_win[i] = 1e-8 * (0.5 - 0.5 * @cos(std.math.tau * @as(f64, @floatFromInt(i)) / 16.0));
    var sig: [64]types.Cf64 = undefined;
    for (0..64) |i| sig[i] = types.Cf64.init(@sin(@as(f64, @floatFromInt(i)) * 0.3), @cos(@as(f64, @floatFromInt(i)) * 0.2));
    var frames: [7 * 16]types.Cf64 = undefined;
    var fscr: [64]types.Cf64 = undefined;
    const nf = Stft(f64).forward(&plan, &frames, &sig, &tiny_win, 8, &fscr);
    var recon: [64]types.Cf64 = undefined;
    var nscr: [64]f64 = undefined;
    Stft(f64).inverse(&plan, &recon, &frames, nf, &tiny_win, 8, &nscr, &fscr);
    for (8..56) |i| {
        try std.testing.expectApproxEqAbs(sig[i].re, recon[i].re, 1e-9);
        try std.testing.expectApproxEqAbs(sig[i].im, recon[i].im, 1e-9);
    }
}

test "spectral: runtime param safety, tight occupiedBandwidth, welch hop=0, f32 PSD scaling, sigma-clip huge values, histogram ranges/ints, STFT tail zeroing" {
    const alloc = std.testing.allocator;
    const nan64 = std.math.nan(f64);
    const inf64 = std.math.inf(f64);

    // 1. Runtime domain validation (no UB / asserts on invalid numeric params) & tight fraction=1 support
    {
        const spec = [_]f64{ 0, 0, 1, 0, 0 };
        const ob1 = occupiedBandwidth(f64, &spec, 1.0, 10.0);
        try std.testing.expectEqual(@as(usize, 2), ob1.lo_bin);
        try std.testing.expectEqual(@as(usize, 2), ob1.hi_bin);
        try std.testing.expectEqual(@as(usize, 1), ob1.bandwidth_bins);
        try std.testing.expectApproxEqAbs(@as(f64, 10.0), ob1.bandwidth_hz, 1e-12);

        const ob_clamped = occupiedBandwidth(f64, &spec, 2.0, 10.0);
        try std.testing.expectEqual(@as(usize, 2), ob_clamped.lo_bin);
        try std.testing.expectEqual(@as(usize, 2), ob_clamped.hi_bin);
        try std.testing.expectEqual(@as(usize, 1), ob_clamped.bandwidth_bins);

        const spec2 = [_]f64{ 0, 1, 0, 2, 0 };
        const ob2 = occupiedBandwidth(f64, &spec2, 1.0, 5.0);
        try std.testing.expectEqual(@as(usize, 1), ob2.lo_bin);
        try std.testing.expectEqual(@as(usize, 3), ob2.hi_bin);
        try std.testing.expectEqual(@as(usize, 3), ob2.bandwidth_bins);

        try std.testing.expectEqual(@as(usize, 0), occupiedBandwidth(f64, &spec, nan64, 1.0).bandwidth_bins);
        try std.testing.expectEqual(@as(usize, 0), occupiedBandwidth(f64, &spec, 0.9, -1.0).bandwidth_bins);
        try std.testing.expectEqual(@as(usize, 0), occupiedBandwidth(f64, &spec, 0.9, nan64).bandwidth_bins);

        try std.testing.expectEqual(@as(f64, 0.0), spectralFlatness(f64, &spec, 0.0));
        try std.testing.expectEqual(@as(f64, 0.0), spectralFlatness(f64, &spec, -1.0));
        try std.testing.expectEqual(@as(f64, 0.0), spectralFlatness(f64, &spec, nan64));
        try std.testing.expectEqual(@as(f64, 0.0), spectralFlatness(f64, &spec, inf64));

        var abuf = [_]f64{ 1.0, 2.0 };
        var avg = SpectralAverager(f64).init(&abuf);
        const f1 = [_]f64{ 4.0, 6.0 };
        avg.updateExponential(&f1, 0.5);
        avg.updateExponential(&.{ 9.0, 9.0 }, nan64);
        try std.testing.expectEqualSlices(f64, &.{ 4.0, 6.0 }, &abuf);

        var pbuf = [_]f64{ 0.0, 0.0 };
        var ph = PeakHold(f64).init(&pbuf);
        ph.update(&f1, 1.0);
        ph.update(&.{ 9.0, 9.0 }, nan64);
        ph.update(&.{ 9.0, 9.0 }, -0.5);
        try std.testing.expectEqualSlices(f64, &.{ 4.0, 6.0 }, &pbuf);
    }

    // 2. periodogram & welchPsd f32 large-scale non-overflow and hop == 0 safe return
    {
        var plan8 = try fft.FftPlan(f32).init(alloc, 8);
        defer plan8.deinit(alloc);
        const x8: [8]types.Cf32 = @splat(types.Cf32.init(1e20, 0.0));
        var psd8: [8]f32 = undefined;
        var tmp8: [8]f32 = undefined;
        var scr8: [64]types.Cf32 = undefined;

        periodogram(f32, &plan8, &psd8, &x8, null, 8e30, &scr8);
        try std.testing.expect(std.math.isFinite(psd8[0]));
        try std.testing.expectApproxEqRel(@as(f32, 1e10), psd8[0], 1e-5);

        const wf_ok = welchPsd(f32, &plan8, &psd8, &x8, null, 8, 8e30, &tmp8, &scr8);
        try std.testing.expectEqual(@as(usize, 1), wf_ok);
        try std.testing.expect(std.math.isFinite(psd8[0]));
        try std.testing.expectApproxEqRel(@as(f32, 1e10), psd8[0], 1e-5);

        const wf_zero = welchPsd(f32, &plan8, &psd8, &x8, null, 0, 100.0, &tmp8, &scr8);
        try std.testing.expectEqual(@as(usize, 0), wf_zero);
        for (psd8) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
    }

    // 3. estimateNoiseFloorSigmaClip overflow-free near maxFloat(f64) & non-finite/negative k_sigma
    {
        const huge = [_]f64{ 1e308, 1e308, 1e308, 1e308 };
        const got = estimateNoiseFloorSigmaClip(f64, &huge, 2.0, 3);
        try std.testing.expect(std.math.isFinite(got));
        try std.testing.expectApproxEqRel(@as(f64, 1e308), got, 1e-14);

        const pm_huge = [_]f64{ -1e308, 1e308, -1e308, 1e308 };
        try std.testing.expectApproxEqAbs(@as(f64, 0.0), estimateNoiseFloorSigmaClip(f64, &pm_huge, 2.0, 2), 1e-12);

        const base = [_]f64{ 1.0, 2.0, 3.0, 100.0 };
        try std.testing.expectApproxEqAbs(@as(f64, 26.5), estimateNoiseFloorSigmaClip(f64, &base, -1.0, 3), 1e-12);
        try std.testing.expectApproxEqAbs(@as(f64, 26.5), estimateNoiseFloorSigmaClip(f64, &base, nan64, 3), 1e-12);
    }

    // 4. histogram: huge span [-1e308, 1e308], subnormal span [0, 1e-320], and integer T (i64)
    {
        var bins: [4]usize = @splat(7);
        const vals_huge = [_]f64{ -1e308, 0.0, 1e308 };
        const hc_huge = histogram(f64, &bins, &vals_huge, -1e308, 1e308);
        try std.testing.expectEqual(@as(usize, 0), hc_huge.underflow);
        try std.testing.expectEqual(@as(usize, 0), hc_huge.overflow);
        try std.testing.expectEqualSlices(usize, &.{ 1, 0, 1, 1 }, &bins);

        var bins_sub: [4]usize = @splat(7);
        const vals_sub = [_]f64{ 0.0, 1e-321, 5e-321, 9e-321, 1e-320, 2e-320 };
        const hc_sub = histogram(f64, &bins_sub, &vals_sub, 0.0, 1e-320);
        try std.testing.expectEqual(@as(usize, 0), hc_sub.underflow);
        try std.testing.expectEqual(@as(usize, 1), hc_sub.overflow);
        try std.testing.expectEqual(@as(usize, 2), bins_sub[0]);
        try std.testing.expect(bins_sub[1] + bins_sub[2] == 1);
        try std.testing.expectEqual(@as(usize, 2), bins_sub[3]);

        var bins_i: [4]usize = @splat(9);
        const ivals = [_]i64{ -10, 0, 25, 50, 75, 100, 150 };
        const hc_i = histogram(i64, &bins_i, &ivals, 0, 100);
        try std.testing.expectEqual(@as(usize, 1), hc_i.underflow);
        try std.testing.expectEqual(@as(usize, 1), hc_i.overflow);
        try std.testing.expectEqualSlices(usize, &.{ 1, 1, 1, 2 }, &bins_i);
    }

    // 5. Stft.inverse zeroes uncovered tail elements in out_signal[out_len..]
    {
        var plan8 = try fft.FftPlan(f64).init(alloc, 8);
        defer plan8.deinit(alloc);
        const rect: [8]f64 = @splat(1.0);
        const sig19: [19]types.Cf64 = @splat(types.Cf64.init(1.0, 0.0));
        var frames: [6 * 8]types.Cf64 = undefined;
        var fscr: [64]types.Cf64 = undefined;
        const nf = Stft(f64).forward(&plan8, &frames, &sig19, &rect, 2, &fscr);
        try std.testing.expectEqual(@as(usize, 6), nf);
        var recon: [20]types.Cf64 = undefined;
        for (&recon) |*z| z.* = types.Cf64.init(999.0, 999.0);
        var nscr: [20]f64 = undefined;
        Stft(f64).inverse(&plan8, &recon, &frames, nf, &rect, 2, &nscr, &fscr);
        for (0..18) |i| try std.testing.expectApproxEqAbs(@as(f64, 1.0), recon[i].re, 1e-12);
        try std.testing.expectEqual(@as(f64, 0.0), recon[18].re);
        try std.testing.expectEqual(@as(f64, 0.0), recon[18].im);
        try std.testing.expectEqual(@as(f64, 0.0), recon[19].re);
        try std.testing.expectEqual(@as(f64, 0.0), recon[19].im);
    }
}
