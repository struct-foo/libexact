//! `libexact`: Multi-Architecture Freestanding Exact Arithmetic & SIMD DSP Library.
//!
//! Zero-libc, self-contained Zig library (with optional C ABI) unifying:
//! - Width-parameterized multi-limb modular arithmetic (`wide_arith`: AVX-512 IFMA,
//!   AVX-IFMA 256b VEX, AVX2, SSE2, ARM64 NEON/SVE2, RISC-V RVV, WASM SIMD128, scalar)
//! - Comptime-specialized sparse Montgomery rings (`sparse_mont`)
//! - Fast curve field kernels (`curves`: `secp112r1`, `curve125`)
//! - 24x50-bit Crandall RNS FWHT + 1280-bit Garner CRT + dual comptime/runtime batch
//!   dispatch (`crandall_rns_fwht`, `dispatch`)
//! - `f64`/`f128` Cholesky/Gram LLL & Gauss 2D (`lattice`)
//! - Minimal ellipsoids & Fincke-Pohst enumeration (`ellipsoid`)
//! - Invertible affine groupoids & backtrackable `UndoGroupoidF2` (`groupoid`)
//! - Frozen-ABI Graf-Lemire `BinaryFuse8` static filters (`bfuse`)
//! - Cross-architecture CPU feature/topology probing & `TropicalCost` monoid (`cpu`)
//! - Freestanding SIMD DSP suite (`dsp`: vector/complex math, transcendentals,
//!   multi-radix/Bluestein/real FFT, FIR/IIR/CIC/OLA/OLS filters, NCO/DDS/chirp,
//!   resamplers & PFB channelizers, correlation, STFT/Welch/O(N) percentiles,
//!   windows, demod/recovery, CRC/GF(256)/Reed-Solomon/Viterbi, small-matrix
//!   linear algebra, wavelets/CZT/multitaper, IQ conversion, and fused SDR kernels)
//!
//! Example:
//! ```zig
//! const feats = libexact.hostFeatures();
//! try std.testing.expect(feats.bestSimdBits() >= 64);
//! const c = libexact.dsp.Cf32.init(3.0, 4.0);
//! try std.testing.expectApproxEqAbs(@as(f32, 5.0), c.mag(), 1e-6);
//! ```

const build_opts = @import("libexact_build_options");

pub const version: []const u8 = build_opts.version;

pub const wide_arith = @import("wide_arith.zig");
pub const sparse_mont = @import("sparse_mont.zig");
pub const curves = @import("curves.zig");
pub const crandall_rns_fwht = @import("crandall_rns_fwht.zig");
pub const lattice = @import("lattice.zig");
pub const ellipsoid = @import("ellipsoid.zig");
pub const groupoid = @import("groupoid.zig");
pub const bfuse = @import("bfuse.zig");
pub const cpu = @import("cpu.zig");
pub const dispatch = @import("dispatch.zig");
pub const simd_kernels = @import("simd_kernels.zig");
pub const dsp = @import("dsp/root.zig");

// Top-level convenience re-exports
pub const DispatchMode = dispatch.DispatchMode;
pub const dispatch_mode = dispatch.configured_mode;
pub const runtime_dispatch_enabled = dispatch.is_runtime_enabled;
pub const activeIsa = dispatch.activeIsa;

pub const Vec = wide_arith.Vec;
pub const ShiftVec = wide_arith.ShiftVec;
pub const vecLen = wide_arith.vecLen;
pub const loadVec = wide_arith.loadVec;
pub const storeVec = wide_arith.storeVec;
pub const NativeWidth = wide_arith.NativeWidth;
pub const VecNative = wide_arith.VecNative;
pub const VecLimb2 = wide_arith.VecLimb2;
pub const VecLimb3 = wide_arith.VecLimb3;
pub const madd52lo = wide_arith.madd52lo;
pub const madd52hi = wide_arith.madd52hi;
pub const runtimeHasIfma = wide_arith.runtimeHasIfma;
pub const runtimeHasAvx512Ifma = wide_arith.runtimeHasAvx512Ifma;
pub const runtimeHasAvxIfma = wide_arith.runtimeHasAvxIfma;

pub const SparseMont = sparse_mont.SparseMont;
pub const SparseMontNative = sparse_mont.SparseMontNative;
pub const optimalRadix52Limbs = sparse_mont.optimalRadix52Limbs;

pub const GarnerCrt24 = crandall_rns_fwht.GarnerCrt24;
pub const mulModCrandall50Vec = crandall_rns_fwht.mulModCrandall50Vec;
pub const mulModCrandall50Batch = crandall_rns_fwht.mulModCrandall50Batch;
pub const addMod50Batch = crandall_rns_fwht.addMod50Batch;
pub const subMod50Batch = crandall_rns_fwht.subMod50Batch;
pub const fwhtInPlaceMod50 = crandall_rns_fwht.fwhtInPlaceMod50;
pub const pairConv4ArrayPrimeInPlace = crandall_rns_fwht.pairConv4ArrayPrimeInPlace;
pub const pairConv4ArrayRns = crandall_rns_fwht.pairConv4ArrayRns;

pub const LllOpts = lattice.LllOpts;
pub const gaussReduce2D = lattice.gaussReduce2D;
pub const lllReduceGram = lattice.lllReduceGram;
pub const lllReduceEuclidean = lattice.lllReduceEuclidean;
pub const lllReduceWeighted = lattice.lllReduceWeighted;
pub const lllReduceGramDynamic = lattice.lllReduceGramDynamic;

pub const MinimalEllipse2D = ellipsoid.MinimalEllipse2D;
pub const MinimalEllipsoidND = ellipsoid.MinimalEllipsoidND;

pub const GroupoidOpts = groupoid.GroupoidOpts;
pub const DirectModRing = groupoid.DirectModRing;
pub const MontScalarRing = groupoid.MontScalarRing;
pub const UIntLimbs = groupoid.UIntLimbs;
pub const AffineGroupoidEx = groupoid.AffineGroupoidEx;
pub const AffineGroupoid = groupoid.AffineGroupoid;
pub const WitnessAffineGroupoid = groupoid.WitnessAffineGroupoid;
pub const OnlineG2Pool = groupoid.OnlineG2Pool;
pub const LazyG2Pool = groupoid.LazyG2Pool;
pub const UndoGroupoidF2 = groupoid.UndoGroupoidF2;

pub const BinaryFuse8 = bfuse.BinaryFuse8;
pub const BinaryFuse8View = bfuse.BinaryFuse8View;
pub const BinaryFuse8PtrView = bfuse.BinaryFuse8PtrView;
pub const OwnedBinaryFuse8 = bfuse.OwnedBinaryFuse8;

pub const CpuArch = cpu.CpuArch;
pub const CpuVendor = cpu.CpuVendor;
pub const CpuIsa = cpu.CpuIsa;
pub const CpuFeatures = cpu.CpuFeatures;
pub const CpuTopology = cpu.CpuTopology;
pub const CpuArchSpec = cpu.CpuArchSpec;
pub const TropicalCost = cpu.TropicalCost;
pub const detectCpuFeatures = cpu.detectCpuFeatures;
pub const detectCpuTopology = cpu.detectCpuTopology;
pub const detectHostArchSpec = cpu.detectHostArchSpec;
pub const hostFeatures = cpu.hostFeatures;
pub const hostTopology = cpu.hostTopology;

pub const dotI8U8 = simd_kernels.dotI8U8;
pub const dotI8U8Auto = simd_kernels.dotI8U8Auto;
pub const dotI8U8Scalar = simd_kernels.dotI8U8Scalar;
pub const dotI8U8Simd = simd_kernels.dotI8U8Simd;
pub const evalBatch16DotsI8U8 = simd_kernels.evalBatch16DotsI8U8;
pub const evalBatch16DotsI8U8Auto = simd_kernels.evalBatch16DotsI8U8Auto;
pub const SHA256_K = simd_kernels.SHA256_K;
pub const SHA256_IV = simd_kernels.SHA256_IV;
pub const sha256CompressScalar = simd_kernels.sha256CompressScalar;
pub const sha256Compress1x = simd_kernels.sha256Compress1x;
pub const sha256Compress2x = simd_kernels.sha256Compress2x;
pub const gf2AffineTransform8x8 = simd_kernels.gf2AffineTransform8x8;
pub const gf2AffineTransform8x8Auto = simd_kernels.gf2AffineTransform8x8Auto;
pub const pext64 = simd_kernels.pext64;
pub const pext64Auto = simd_kernels.pext64Auto;
pub const pext64Portable = simd_kernels.pext64Portable;
pub const ternlog3U64x8 = simd_kernels.ternlog3U64x8;

test {
    _ = wide_arith;
    _ = sparse_mont;
    _ = curves;
    _ = crandall_rns_fwht;
    _ = lattice;
    _ = ellipsoid;
    _ = groupoid;
    _ = bfuse;
    _ = cpu;
    _ = dispatch;
    _ = simd_kernels;
    _ = dsp;
}
