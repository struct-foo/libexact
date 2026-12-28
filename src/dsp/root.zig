//! Freestanding Multi-Architecture DSP Suite (`libexact.dsp`).
//!
//! Zero-allocation steady-state DSP kernels built on Zig's standard library math
//! operations and native SIMD `@Vector` lanes across ARM64 NEON (Cortex-A76),
//! x86-64 AVX2+FMA / AVX-512, RISC-V RVV, WebAssembly SIMD128, and scalar targets.
//!
//! Example:
//! ```zig
//! const dsp = libexact.dsp;
//! var a = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
//! var b = [_]f32{ 0.5, 1.5, 2.5, 3.5 };
//! var out: [4]f32 = undefined;
//! dsp.vec.add(f32, &out, &a, &b);
//! try std.testing.expectApproxEqAbs(@as(f32, 7.5), out[3], 1e-6);
//! ```

pub const types = @import("types.zig");
pub const vec = @import("vec.zig");
pub const math = @import("math.zig");
pub const fft = @import("fft.zig");
pub const filter = @import("filter.zig");
pub const osc = @import("osc.zig");
pub const resample = @import("resample.zig");
pub const corr = @import("corr.zig");
pub const spectral = @import("spectral.zig");
pub const window = @import("window.zig");
pub const demod = @import("demod.zig");
pub const bits = @import("bits.zig");
pub const linalg = @import("linalg.zig");
pub const advanced = @import("advanced.zig");
pub const convert = @import("convert.zig");
pub const fused = @import("fused.zig");

// Convenience core type re-exports
pub const Complex = types.Complex;
pub const PlanarComplex = types.PlanarComplex;
pub const PlanarComplexConst = types.PlanarComplexConst;
pub const Q15 = types.Q15;
pub const Q31 = types.Q31;
pub const Cf16 = types.Cf16;
pub const Cf32 = types.Cf32;
pub const Cf64 = types.Cf64;
pub const Ci8 = types.Ci8;
pub const Cu8 = types.Cu8;
pub const Ci16 = types.Ci16;
pub const Ci32 = types.Ci32;
pub const Ci64 = types.Ci64;
pub const Cq15 = types.Cq15;
pub const Cq31 = types.Cq31;
pub const Accuracy = types.Accuracy;
pub const StreamCounts = types.StreamCounts;

test {
    _ = types;
    _ = vec;
    _ = math;
    _ = fft;
    _ = filter;
    _ = osc;
    _ = resample;
    _ = corr;
    _ = spectral;
    _ = window;
    _ = demod;
    _ = bits;
    _ = linalg;
    _ = advanced;
    _ = convert;
    _ = fused;
}
