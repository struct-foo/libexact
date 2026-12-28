# Changelog

All notable changes to `libexact` are documented in this file.

## [0.8.1] (2026-12-28)

### Fixes & Verification Hardening

- **Fix `HI50_SHIFT_U64` narrow-integer shift overflow in `crandall_rns_fwht.zig`**: Use explicit `@intCast(@bitSizeOf(u64) - @as(comptime_int, PRIME_BITS))` (and likewise for `HI50_SHIFT_RADIX52` and `lattice.zig` sign shifts) so `mulModCrandall50(Ptx, ...)` compiles cleanly when instantiated by downstream callers.
- **Fix `montProduct` comptime branch quota in `wide_arith.zig`**: Add `@setEvalBranchQuota(16_384)` inside `montProduct` so `mulMont3Limb` / `montProduct` instantiate cleanly inside `inline for` loops and comptime contexts.
- **Public Generic Instantiation Gate (`zig build audit-generics` + `tests/generic_instantiation.zig`)**: Add a tokenizer-based audit gate verifying that 100% (`421/421`) of `pub` generic functions and type constructors (`comptime` / `anytype`) in `src/` are concretely instantiated in tests, plus comprehensive instantiation tests and `std.testing.refAllDecls` checks across exact math and all 16 DSP modules.
- **Safety Linter Rule 10 (`narrow-bitsize-arith`)**: Enforce explicit `@intCast` whenever `u1`..`u7` declarations perform arithmetic with `@bitSizeOf(...)` in `tools/audit_zig_safety.zig`.

## [0.8.0] (2026-12-28)

### Initial Release

- **Exact Arithmetic & Algebraic Primitives (`libexact`)**:
  - Width-parameterized multi-limb radix-52 IFMA arithmetic (`wide_arith`), sparse Montgomery rings (`sparse_mont`), fast curve fields (`curves`), 24×50-bit Crandall RNS FWHT & 1280-bit Garner CRT (`crandall_rns_fwht`), 2D Lagrange-Gauss & LLL lattice reduction (`lattice`), minimal 2D/ND ellipsoids & Fincke-Pohst enumeration (`ellipsoid`), backtrackable affine & GF(2) groupoids (`groupoid`), frozen-ABI `BinaryFuse8` filters (`bfuse`), cross-architecture SIMD kernels (`simd_kernels`: VNNI/DotProd, SHA-NI/ARMv8-SHA2, GFNI/NEON-tbl, `pext64`, `ternlog3`), zero-libc host CPU feature/topology probing (`cpu`), and dual comptime/runtime multi-object ISA dispatch (`dispatch`).
- **Complete 14-Category Freestanding SIMD DSP & SDR Suite (`libexact.dsp`)**:
  - `dsp.types`: guaranteed-layout `Complex(T)`, `PlanarComplex(T)`, saturating `Q15`/`Q31`, `StreamCounts`, `Accuracy`, target-aware `simdWidth`/`simdLanes`.
  - `dsp.vec`: vector & complex arithmetic, FMA/FMS/FNMA, mixed-precision dot products, overflow-safe normalization, horizontal reductions, masked selection, saturating ops, prefix sums, cumulative products.
  - `dsp.math`: exact stdlib & bounded-error fast SIMD transcendentals (`sin`, `cos`, `sincos`, `sinc`, `atan`, `atan2`, `sqrt`, `rsqrt`, `exp`, `exp2`, `log`, `log2`, `log10`, `pow`, `hypot`, `tanh`, `cis`), high-precision phase wrap/unwrap, linear <-> dB.
  - `dsp.fft`: reusable Stockham radix-8/4/2, mixed-radix `{2,3,4,5,7,8}`, Bluestein arbitrary-length FFT, `RealFftPlan`, batched/strided transforms, `fftShift`/`ifftShift`.
  - `dsp.filter`: complex-input × real-taps SIMD FIR, symmetric/half-band/decimating/interpolating/polyphase FIR, IIR, Biquad/SOS, DC blocker, moving average, EMA, sliding sum, FFT/OLA/OLS convolution, matched filter, bit-exact `i64` CIC decimator & interpolator.
  - `dsp.osc`: exact 192-bit offset `PhaseAccumulator`, `Nco`, LUT-interpolated `Dds`, `RecursiveOsc`, `FrequencyTranslator`, `FrequencyOffsetCorrector`, `derotate`, `LinearChirp`.
  - `dsp.resample`: integer/rational (`L/M`)/polyphase/Farrow arbitrary resamplers, fractional delay, multistage decimation, DDC, critically-sampled & oversampled **Polyphase FFT Filter Banks (PFB)**, and `PfbSynthesizer`.
  - `dsp.corr`: auto/cross/normalized/FFT correlation, `SlidingCorrelator`, lagged complex products, running energy, peak detection, scale-invariant parabolic/Jacobsen/Quinn sub-bin interpolation, phase difference, instantaneous frequency.
  - `dsp.spectral`: STFT/ISTFT, PSD, Periodogram, Welch PSD, spectral averaging, peak hold, linear-time O(N) `selectKthInPlace`/`median`/`percentile`/`percentilesTwo`, O(N) `topK`, histogram, threshold masks/runs, noise floor, PAPR, centroid, occupied bandwidth, spectral flatness, skewness/kurtosis.
  - `dsp.window`: Hann, Hamming, Blackman, Blackman-Harris, Kaiser, Gaussian, Tukey, Flat-Top, Dolph-Chebyshev, RC/RRC, full-range Bessel `I0`/`I1`/`J0`, windowed-sinc LP/HP/BP/BS, Hilbert, fractional-delay design.
  - `dsp.demod`: FM discriminator, envelope, AM sync, Hilbert/analytic signal, PLL, FLL, Costas loop, chunk-invariant Gardner/Mueller-Müller/Early-Late timing recovery, AGC, Moose/Kay CFO & pilot SCO, slicing, soft LLR, EVM, ZF/MMSE one-tap equalization, LMS/NLMS adaptive FIR.
  - `dsp.bits`: popcount, CLZ/CTZ, bit reversal, pack/unpack, SWAR 8×8 & rectangular bit-matrix transpose, block interleaver, Hamming distance, bitwise correlation, comptime & runtime CRC, Gray code, GF(2), GF(256), Viterbi ACS, soft-bit quantization, Reed-Solomon encode/decode.
  - `dsp.linalg`: small-matrix (`2, 4, 8, 16`) & general real/complex matmul, matvec, outer products, scale-invariant covariance/correlation, Hermitian transpose, inversion, Cholesky, QR, least squares, Jacobi SVD, Hermitian eigendecomposition.
  - `dsp.advanced`: Goertzel & batched Goertzel, Sliding DFT, Chirp Z-transform, Zoom FFT, Haar/`db2`/`db4`/`sym4` DWT/IDWT, real/power/complex cepstrum, scale-invariant spectral kurtosis, cyclostationary spectral correlation, Slepian DPSS multitaper PSD, short-time autocorrelation.
  - `dsp.convert`: interleaved <-> planar IQ, int <-> float, Q15/Q31, saturating float->int, IQ swap, byte swap, packed 12-bit IQ, gather/scatter, cache-blocked transpose, strided load/store, fused conversion + scale + DC removal.
  - `dsp.fused`: all 10 fused SDR receive-path kernels (`iqConvert`, `MixDecimate`, `channelize`, `spectrum`, `powerStats`, `correlateNormalizedSingle`, `dechirpFftPeak`, `fmDiscriminator`, `ResampleMix`, `thresholdRuns`).
- **Native C ABI & Packaging**: static (`libexact.a` / `exact-static.lib`) and shared (`libexact.so` / `libexact.dylib` / `exact.dll`) libraries, auto-generated drift-checked `include/libexact.h`, and installed `lib/pkgconfig/libexact.pc`.
- **100% Pure Zig Tooling & Audits**: `audit-safety` (9 rules), `audit-limits`, `audit-codebase`, runnable doctests across every public module (`doctest`), branded HTML + Zig autodocs site (`docs`), C99/C++17 ABI smoke harness (`test-c-abi`), 18-target cross-compile & freestanding matrix (`cross-check`), release packager (`package-rc`), native `std.testing.fuzz` (`test-fuzz`), and 1,000,000+ iteration multi-threaded reproducible fuzzer (`fuzz`).
- **Standard Published Reference Tests & Formal Verification**:
  - Authoritative Known-Answer Test vectors (`tests/reference_vectors.zig`: NIST FIPS 180-4/186-5/197, RevEng CRC Catalogue, ISO/IEC 18004 QR Reed-Solomon, NIST DLMF Bessel, NIST StRD, FFTW/SciPy FFT, Harris windows & Daubechies wavelets, LAPACK/Golub-Van Loan, Hogenauer CIC / RBJ biquad / Moose CFO / Barker-13).
  - Formal verification suite in **Lean 4.37.1 + Mathlib `v4.37.1`** (`verification/Exact/`) with **426** strict axiom-audited theorems (`0` `sorry`, `0` `native_decide`/`bv_decide`, `0` custom axioms).
- **CI/CD**: Multi-platform GitHub Actions (`Linux x86_64`, `Linux ARM64`, `macOS ARM64`, `Windows x86_64`, 18-target cross-compile matrix, and Lean 4.37.1 formal verification & axiom audit), GitHub Pages docs deployment, and tagged release workflows.
