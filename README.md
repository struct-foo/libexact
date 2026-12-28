<p align="center">
  <img src="docs/brand/libexact.svg" width="112" height="112" alt="libexact logo">
</p>

# libexact: Multi-Architecture Exact Arithmetic & SIMD DSP Library

[![CI](https://github.com/struct-foo/libexact/actions/workflows/ci.yml/badge.svg)](https://github.com/struct-foo/libexact/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/struct-foo/libexact)](https://github.com/struct-foo/libexact/releases)
[![Docs](https://img.shields.io/badge/Docs-GitHub%20Pages-1c1a18.svg)](https://struct-foo.github.io/libexact/)
[![Lean 4.37.1](https://img.shields.io/badge/Lean%204.37.1-426%20theorems-ff5018.svg)](verification/README.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-ff5018.svg)](LICENSE)

**Current release:** `v0.8.0` ([documentation](docs/index.md) · [changelog](CHANGELOG.md) · [DSP & SDR guide](docs/user/dsp-guide.md) · [exact math](docs/user/exact-math.md) · [formal verification](verification/README.md) · [C ABI](docs/developer/c-abi.md))

`libexact` is a freestanding, zero-libc, MIT-licensed **Exact Arithmetic, Lattice, Algebraic & SIMD DSP Library** for **Zig** and **C99 / C++17**.

## Highlights

- **Zero steady-state allocations** & freestanding-compatible core (no mandatory libc, OS, or threading dependencies).
- **Multi-architecture SIMD**: ARM64 NEON (`cortex_a76`, Apple Silicon, SVE2), x86-64 AVX2+FMA & AVX-512 (IFMA/VNNI/GFNI/SHA-NI), RISC-V RVV 1.0, WebAssembly `SIMD128`, and portable scalar fallbacks.
- **Complete 14-Category SIMD DSP & SDR Suite (`libexact.dsp`)** built on Zig standard library math:
  - Vector & complex arithmetic (`f32`, `f64`, `f16`, `i8`, `u8`, `i16`, `i32`, `i64`, `Q15`, `Q31`, interleaved & planar IQ)
  - Exact & bounded-error fast SIMD transcendentals (`sin`, `cos`, `sincos`, `sinc`, `atan`, `atan2`, `sqrt`, `rsqrt`, `exp`, `exp2`, `log`, `log2`, `log10`, `pow`, `hypot`, `tanh`, `cis`, Payne-Hanek phase wrap/unwrap, linear <-> dB)
  - Multi-radix (`2/4/8/3/5/7`), Bluestein arbitrary-length, Real (`RealFftPlan`), batched & strided FFTs optimized for 32-8192
  - FIR (complex-input × real-taps SIMD hot path, symmetric, half-band, decimating, interpolating, polyphase), IIR, Biquad/SOS, DC blocker, moving average, EMA, FFT/OLA/OLS convolution, matched filtering, and bit-exact `i64` CIC filters
  - NCO, LUT-interpolated DDS, self-renormalizing recursive oscillator, frequency translation/derotation/CFO correction, and linear chirps
  - Integer/rational (`L/M`)/polyphase/arbitrary Farrow resamplers, fractional delay, multistage decimation, DDC, critically-sampled & oversampled **Polyphase FFT Filter Banks (PFB)**, and synthesis filter banks
  - Autocorrelation, cross-correlation, normalized correlation, FFT correlation, lagged complex products, running energy, peak detection, scale-invariant parabolic/Quinn/Jacobsen sub-bin interpolation, phase diff, instantaneous frequency
  - STFT/ISTFT, PSD, Periodogram, Welch PSD, spectral averaging, peak hold, **linear-time O(N) median & dual percentile selection** (`percentilesTwo`), O(N) Top-K, histograms, threshold masks/runs, noise floor, PAPR, centroid, occupied bandwidth, spectral flatness, skewness/kurtosis
  - Windows (Hann, Hamming, Blackman, Blackman-Harris, Kaiser, Gaussian, Tukey, Flat-Top, Dolph-Chebyshev), RC/RRC, full-range Bessel `I0`/`I1`/`J0`, windowed-sinc LP/HP/BP/BS, Hilbert & fractional-delay design
  - Demodulation & recovery: FM discriminator, envelope, AM sync, Hilbert/analytic signal, PLL, FLL, Costas loop, chunk-invariant Gardner/Mueller-Müller/Early-Late timing recovery, AGC, Moose/Kay CFO & SCO estimators, slicing, soft LLR, EVM, ZF/MMSE one-tap equalization, LMS/NLMS adaptive FIR
  - Bit & coding primitives: popcount, CLZ/CTZ, bit reversal, pack/unpack, SWAR 8×8 & general bit-matrix transpose, block interleaver, Hamming distance, bitwise correlation, comptime & runtime CRC, Gray code, GF(2), GF(256), Viterbi ACS, soft-bit quantization, full Reed-Solomon encode/decode
  - Small-matrix (`2, 4, 8, 16`) & general real/complex linear algebra: matmul, matvec, outer product, scale-invariant covariance/correlation, Hermitian transpose, inversion, Cholesky, QR, least squares, Jacobi SVD, Hermitian eigendecomposition
  - Advanced spectral analysis: Goertzel & batched Goertzel, Sliding DFT, Chirp Z-transform, Zoom FFT, wavelets (Haar, `db2`, `db4`, `sym4`), real/power/complex cepstrum, spectral kurtosis, cyclostationary spectral correlation, Slepian DPSS multitaper PSD, short-time autocorrelation
  - Data conversion & memory ops: interleaved <-> planar IQ, int <-> float, Q15/Q31, saturating float->int, IQ swap, byte swap, packed 12-bit IQ, gather/scatter, matrix transpose, strided load/store, fused convert+scale+DC removal
  - **10 Fused SDR Kernels** (`dsp.fused`): `iqConvert`, `MixDecimate`, `channelize`, `spectrum`, `powerStats`, `correlateNormalizedSingle`, `dechirpFftPeak`, `fmDiscriminator`, `ResampleMix`, `thresholdRuns`
- **Exact Arithmetic & Algebraic Suite**: `wide_arith`, `sparse_mont`, `curves`, `crandall_rns_fwht`, `lattice`, `ellipsoid`, `groupoid`, `bfuse`, `simd_kernels`, `cpu`, `dispatch`.
- **Native C ABI + `pkg-config`**: `libexact.{a,so,dylib}`, `exact.dll`/`exact-static.lib`, drift-checked `include/libexact.h`, and `lib/pkgconfig/libexact.pc`.
- **100% Pure Zig Tooling**: auditing (`audit-safety`, `audit-limits`, `audit-codebase`), 1,000,000+ iteration multi-threaded fuzzing (`fuzz`) & native `std.testing.fuzz` (`test-fuzz`), doc site & autodocs (`docs`), runnable doctests across every public module (`doctest`), C ABI verification (`test-c-abi`), 18-target cross-compile matrix (`cross-check`), and release packaging (`package-rc`).
- **Formally Verified in Lean 4.37.1 + Mathlib** ([verification/](verification/README.md)): **426** machine-checked theorems with strict axiom auditing (`0` `sorry`, `0` `native_decide`/`bv_decide`, `0` custom axioms) plus published standard reference test suites ([tests/reference_vectors.zig](tests/reference_vectors.zig)). See [Architecture, Formal Verification & References](docs/architecture/overview.md).

## Zig Package Usage

```console
$ zig fetch --save https://github.com/struct-foo/libexact/archive/refs/tags/v0.8.0.tar.gz
```

```zig
const libexact_mod = b.dependency("libexact", .{
    .target = target,
    .optimize = optimize,
    .dispatch = .auto, // or .@"comptime" for freestanding / -Dcpu=native
}).module("libexact");

exe.root_module.addImport("libexact", libexact_mod);
```

## Build, Audit, Fuzz, Docs & Formal Verification

```console
$ nix develop -c zig build
$ nix develop -c zig build test
$ nix develop -c zig build audit
$ nix develop -c zig build fuzz
$ nix develop -c zig build test-fuzz
$ nix develop -c zig build doctest
$ nix develop -c zig build docs
$ nix develop -c zig build check-headers
$ nix develop -c zig build test-c-abi
$ nix develop -c zig build cross-check
$ nix develop .#verification -c sh -c 'cd verification && lake build Exact && lake env lean Exact/AxiomAudit.lean'
```

## License

MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
