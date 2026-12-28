# DSP & SDR Suite (`libexact.dsp`)

`libexact.dsp` provides a freestanding, zero-allocation steady-state DSP suite built on Zig standard library math (`std.math`, `@sin`, `@cos`, `@exp`, `@log`, `@sqrt`, `@mulAdd`, `@select`, `@reduce`, `std.hash.crc.Generic`) and native SIMD `@Vector` lanes across ARM64 NEON (`cortex_a76`), x86-64 AVX2+FMA / AVX-512, RISC-V RVV, WebAssembly SIMD128, and scalar targets.

## Supported Data Types

| Type | Layout | Notes |
|---|---|---|
| `f32` / `Cf32` (`Complex(f32)`) | 4 B / 8 B `extern struct` | Primary SIMD receive-path type |
| `f64` / `Cf64` (`Complex(f64)`) | 8 B / 16 B `extern struct` | High-precision accumulation & linear algebra |
| `i16` / `Ci16` | 2 B / 4 B | SDR ADC/DAC IQ samples |
| `i8`, `u8` / `Ci8`, `Cu8` | 1 B / 2 B | HackRF / RTL-SDR raw IQ samples |
| `i32`, `i64` | 4 B / 8 B | Wide accumulators & bit-exact CIC stages |
| `Q15`, `Q31` / `Cq15`, `Cq31` | 2 B / 4 B | Saturating fixed-point Q1.15 and Q1.31 |
| `f16` / `Cf16` | 2 B / 4 B | Half-precision storage & vector ops |

## Module Overview

1. **`dsp.vec`**: Elementwise add/sub/mul/div, FMA/FMS/FNMA, interleaved & planar complex multiply/multiply-conjugate/MAC/div/reciprocal/mag/mag²/phase/rotate, mixed-precision dot products, L2 normalization, horizontal reductions, masked `@select`, min/max/argmin/argmax, saturating ops, prefix sums, cumulative products.
2. **`dsp.math`**: Exact and bounded-error fast SIMD `sin`, `cos`, `sincos`, `sinc`, `atan`, `atan2`, `sqrt`, `rsqrt`, `exp`, `exp2`, `log`, `log2`, `log10`, `pow`, `hypot`, `tanh`, `cis`, phase wrap/unwrap, and linear power/amplitude <-> dB conversions.
3. **`dsp.fft`**: Reusable `FftPlan(T)` (caller-buffer `initBuf` or allocator `init`), Stockham radix-8/4/2 optimized for 32-8192 (256/512/1024/2048), mixed-radix `{2,3,4,5,7,8}`, Bluestein arbitrary-length FFT, `RealFftPlan(T)`, batched & strided transforms, `fftShift`/`ifftShift`.
4. **`dsp.filter`**: Streaming zero-alloc FIR (including SIMD complex-input × real-taps hot path), symmetric FIR, decimating/interpolating FIR, half-band FIR, polyphase FIR, IIR, Biquad & SOS cascades, DC blocker, moving average, EMA, sliding window sum, direct & FFT convolution, Overlap-Add, Overlap-Save, matched filtering, and bit-exact `i64` CIC decimators/interpolators.
5. **`dsp.osc`**: `PhaseAccumulator`, `Nco`, LUT-interpolated `Dds`, self-renormalizing `RecursiveOsc`, `FrequencyTranslator`, `FrequencyOffsetCorrector`, `derotate`, and `LinearChirp` (generate, multiply, dechirp) with persistent state and arbitrary starting sample offsets.
6. **`dsp.resample`**: Integer decimation/interpolation, GCD-reduced rational `L/M` resampler, polyphase & arbitrary-rate Farrow resamplers, fractional delay filters, linear/cubic interpolation, multistage decimation, DDC, critically-sampled `PfbChannelizer`, `OversampledPfb`, and `PfbSynthesizer`.
7. **`dsp.corr`**: Autocorrelation, cross-correlation, complex conjugate & normalized correlation, `SlidingCorrelator`, FFT correlation, lagged complex products, running window energy, peak detection, parabolic/Jacobsen/Quinn sub-bin interpolation, phase difference, and instantaneous frequency.
8. **`dsp.spectral`**: STFT / COLA ISTFT, PSD, periodogram, Welch PSD, spectral averaging, peak hold, band power integration, moments (mean/var/std/RMS/MAD/skewness/kurtosis), O(N) `selectKthInPlace`, `median`, `percentile`, and fused `percentilesTwo` (extracts two percentiles without full sorting!), histogram, O(N) `topK`, threshold masks/runs, noise floor estimation, PAPR, centroid, occupied bandwidth, spectral flatness.
9. **`dsp.window`**: Hann, Hamming, Blackman, Blackman-Harris, Kaiser, Gaussian, Tukey, Flat-Top, Dolph-Chebyshev, RC/RRC, Bessel `I0`/`I1`/`J0`, windowed-sinc LP/HP/BP/BS design, Hilbert transformer, fractional-delay design.
10. **`dsp.demod`**: Quadrature FM discriminator, envelope detection, AM sync detector, Hilbert/analytic signal, PLL, FLL, Costas loop (BPSK/QPSK/8PSK), Gardner / Mueller-Müller / Early-Late timing recovery, AGC, Moose/Kay CFO & pilot SCO estimators, constellation slicing, soft-decision LLRs, EVM, ZF/MMSE one-tap equalization, LMS/NLMS adaptive FIR.
11. **`dsp.bits`**: Popcount, CLZ/CTZ, bit reversal, pack/unpack, SWAR 8×8 & general bit-matrix transpose, block interleave/deinterleave, Hamming distance, bitwise correlation, comptime & runtime CRC, Gray code, GF(2) ops, GF(256) nibble-LUT arithmetic, Viterbi ACS, soft-bit quantization, and full Reed-Solomon encode/syndrome/Berlekamp-Massey/Chien/Forney decode.
12. **`dsp.linalg`**: Real & complex small-matrix kernels optimized for dimensions 2, 4, 8, and 16 (`matmulFixed`, `matvecFixed`), general `matmul`/`matvec`, outer products, covariance/correlation matrices, Hermitian transpose, inversion, Cholesky, QR, least squares, Jacobi SVD, and Hermitian eigendecomposition.
13. **`dsp.advanced`**: Goertzel & batched Goertzel, stabilized Sliding DFT, Chirp Z-transform, Zoom FFT, Haar/`db2`/`db4`/`sym4` single/multilevel DWT & IDWT, real/power/complex cepstrum, spectral kurtosis, cyclostationary spectral correlation, Slepian DPSS multitaper PSD, short-time autocorrelation.
14. **`dsp.convert`**: Interleaved <-> planar IQ, int <-> float scaling, Q15/Q31 conversion, NaN-safe saturating float->int, IQ swap, byte swap, packed 12-bit LE/BE IQ unpacking/packing, gather/scatter, permutation, cache-blocked matrix transpose, strided load/store, fused conversion + scaling + DC removal.

## Fused SDR Kernels (`dsp.fused`)

| Kernel | Fused Pipeline |
|---|---|
| `iqConvert` | Unpack (`u8`/`i8`/`i16`/12-bit) -> normalize -> EMA DC removal |
| `mixDecimate` | NCO -> complex multiply -> complex×real FIR -> decimate |
| `channelize` | Polyphase FIR -> batched FFT -> selected channel extraction |
| `spectrum` | Window -> FFT -> magnitude² -> FFT shift -> dB |
| `powerStats` | Single-pass magnitude² -> sum -> max -> argmax |
| `correlateNormalizedSingle` | Conjugate multiply -> accumulate -> energy normalization |
| `dechirpFftPeak` | Dechirp multiply -> FFT -> magnitude² -> argmax + parabolic delta |
| `fmDiscriminator` | Delay -> multiply-conjugate -> `atan2` -> scale |
| `ResampleMix` | Cubic Farrow fractional interpolation -> NCO frequency shift |
| `thresholdRuns` | Threshold -> optional mask -> contiguous span + per-run peak |
