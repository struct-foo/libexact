# System Architecture & Multi-Target SIMD Dispatch

`libexact` separates its freestanding algorithmic core from hosted OS feature probing and optional multi-object runtime dispatch.

## Target Coverage

| Architecture | SIMD Tiers | Freestanding |
|---|---|---|
| **x86-64** | SSE2, AVX2+FMA (`x86_64_v3`), AVX-IFMA, AVX-512F/IFMA/VNNI/GFNI | Yes (`x86_64-freestanding`) |
| **ARM64 (`aarch64`)** | NEON (`cortex_a76`, Apple Silicon), DotProd, SHA-2/SHA-3, SVE2 (`neoverse_v2`) | Yes (`aarch64-freestanding`) |
| **RISC-V 64** | RV64GC scalar, RVV 1.0 (`+v`) | Yes |
| **WebAssembly** | `wasm32` / `wasm64` scalar & `SIMD128` | Yes (`wasm32-freestanding`) |

## Dispatch Modes (`-Ddispatch`)

- **`auto` (default)**: On hosted `x86_64`/`aarch64`/`riscv64`, compiles per-ISA dispatch `.o` objects strictly for tiers above `-Dcpu`, resolving once via lock-free atomic probing (`cpu.detectCpuFeatures()`). On freestanding, WebAssembly, or top-tier `-Dcpu`, compiles cleanly to pure comptime with zero extra objects.
- **`comptime`**: Pure comptime selection from `builtin.cpu.features`. Zero dispatch tables and zero extra `.o` objects. Ideal for `-Dcpu=native`, embedded/freestanding targets, and LTO/PGO builds.
- **`runtime`**: Always builds and links all target architecture ISA dispatch objects.

## DSP Memory & Concurrency Contract

- **Zero steady-state heap allocations**: all transforms, filters, resamplers, PFB channelizers, O(N) selection routines, and fused kernels accept caller-provided scratch and state slices.
- **Explicit sample accounting**: rate-changing blocks return `StreamCounts { consumed, produced }` and expose `groupDelay()`.
- **Independent worker contexts**: zero mutable global state inside DSP objects so concurrent threads/workers run lock-free.

## Formal Verification (Lean 4.37.1 + Mathlib)

`verification/Exact/` formally verifies the library's core exact arithmetic, algebraic, and DSP algorithms in **Lean 4.37.1** with **Mathlib `v4.37.1`**:

- **10 proof modules**: `WideArith`, `CurvesAndMont`, `CrandallRnsFwht`, `LatticeAndEllipsoid`, `Groupoid`, `BfuseAndSimd`, `DspCore`, `DspFourier`, `DspSignalProcessing`, `DspStatsCodingLinalg`.
- **Strict axiom audit** (`verification/Exact/AxiomAudit.lean`): verifies **426** theorems use only standard Lean/Mathlib foundations (`propext`, `Classical.choice`, `Quot.sound`), with **zero `sorry`**, **zero custom axioms**, and **zero `native_decide`/`bv_decide`** (`Lean.ofReduceBool`/`Lean.trustCompiler`).

## Authoritative Reference Material & Standard Test Vectors

All algorithmic implementations, published Known-Answer Test (KAT) vectors in `tests/reference_vectors.zig`, and formal specifications in `verification/Exact/` cite primary standards and literature:

| Domain | Reference | Link |
|---|---|---|
| **Zig Language & Stdlib** | Zig Programming Language & Standard Library (`std.math`, `std.simd`, `std.hash.crc`) | [codeberg.org/ziglang/zig](https://codeberg.org/ziglang/zig) |
| **Systems Safety & Style** | TigerBeetle TigerStyle Engineering Guide | [github.com/tigerbeetle/tigerbeetle](https://github.com/tigerbeetle/tigerbeetle/blob/main/docs/TIGER_STYLE.md) |
| **SHA-256 KATs** | NIST FIPS 180-4, *Secure Hash Standard (SHS)* | [doi.org/10.6028/NIST.FIPS.180-4](https://doi.org/10.6028/NIST.FIPS.180-4) |
| **CRC Catalogue** | Greg Cook, *Catalogue of Parametrised CRC Algorithms (RevEng)* | [reveng.sourceforge.io/crc-catalogue](https://reveng.sourceforge.io/crc-catalogue/all.htm) |
| **GF(256) / AES Field** | NIST FIPS 197, *Advanced Encryption Standard (AES)* | [doi.org/10.6028/NIST.FIPS.197](https://doi.org/10.6028/NIST.FIPS.197) |
| **Reed-Solomon QR KATs** | ISO/IEC 18004:2015, *QR Code Bar Code Symbology Specification* | [iso.org/standard/62021.html](https://www.iso.org/standard/62021.html) |
| **Bessel `I0`, `I1`, `J0`** | NIST Digital Library of Mathematical Functions (DLMF), Ch. 10 | [dlmf.nist.gov/10](https://dlmf.nist.gov/10) |
| **Numerical Statistics** | NIST StRD, *Statistical Reference Datasets (`NumAcc1`-`NumAcc3`)* | [itl.nist.gov/div898/strd](https://www.itl.nist.gov/div898/strd/univ/univ.html) |
| **Elliptic Curve Fields** | NIST FIPS 186-5, SEC 2 v2.0, RFC 7748 (`Curve25519`/`Ed25519`), BN254 | [doi.org/10.6028/NIST.FIPS.186-5](https://doi.org/10.6028/NIST.FIPS.186-5) · [datatracker.ietf.org/doc/html/rfc7748](https://datatracker.ietf.org/doc/html/rfc7748) |
| **Montgomery & CIOS** | P. L. Montgomery (1985), *Modular Multiplication Without Trial Division*; Koç, Acar & Kaliski (1996) | [doi.org/10.1090/S0025-5718-1985-0777282-X](https://doi.org/10.1090/S0025-5718-1985-0777282-X) · [doi.org/10.1109/40.502403](https://doi.org/10.1109/40.502403) |
| **Garner CRT & Crandall RNS** | H. L. Garner (1959), *The Residue Number System*; R. Crandall (1999) | [doi.org/10.1109/TEC.1959.5219515](https://doi.org/10.1109/TEC.1959.5219515) |
| **Gauss / LLL & Fincke-Pohst** | Lenstra, Lenstra & Lovász (1982); Fincke & Pohst (1985) | [doi.org/10.1007/BF01457454](https://doi.org/10.1007/BF01457454) · [doi.org/10.1090/S0025-5718-1985-0777278-8](https://doi.org/10.1090/S0025-5718-1985-0777278-8) |
| **Binary Fuse Filters** | Graf & Lemire (2022), *Binary Fuse Filters: Fast and Smaller Than Xor Filters*, ACM JEA | [doi.org/10.1145/3510449](https://doi.org/10.1145/3510449) |
| **FFT, Bluestein & CZT** | Cooley & Tukey (1965); Bluestein (1970); Rabiner, Schafer & Rader (1969); Frigo & Johnson (FFTW) | [doi.org/10.1090/S0025-5718-1965-0178586-1](https://doi.org/10.1090/S0025-5718-1965-0178586-1) · [doi.org/10.1109/TAU.1970.1162132](https://doi.org/10.1109/TAU.1970.1162132) · [doi.org/10.1109/JPROC.2004.840301](https://doi.org/10.1109/JPROC.2004.840301) |
| **Windows & Spectral Analysis** | F. J. Harris (1978), *On the Use of Windows for Harmonic Analysis*; Welch (1967); Thomson (1982) | [doi.org/10.1109/PROC.1978.10837](https://doi.org/10.1109/PROC.1978.10837) · [doi.org/10.1109/TAU.1967.1161901](https://doi.org/10.1109/TAU.1967.1161901) · [doi.org/10.1109/PROC.1982.12433](https://doi.org/10.1109/PROC.1982.12433) |
| **CIC & Polyphase PFB** | E. B. Hogenauer (1981), *An Economical Class of Digital Filters*; Vaidyanathan (1993); f. harris (2004) | [doi.org/10.1109/TASSP.1981.1163535](https://doi.org/10.1109/TASSP.1981.1163535) |
| **Wavelets** | I. Daubechies (1992), *Ten Lectures on Wavelets* (SIAM) | [doi.org/10.1137/1.9781611970104](https://doi.org/10.1137/1.9781611970104) |
| **Demodulation, Timing & CFO** | Gardner (1986); Mueller & Müller (1976); Moose (1994); Kay (1989); Viterbi (1967) | [doi.org/10.1109/TCOM.1986.1096561](https://doi.org/10.1109/TCOM.1986.1096561) · [doi.org/10.1109/TCOM.1976.1093326](https://doi.org/10.1109/TCOM.1976.1093326) · [doi.org/10.1109/26.328961](https://doi.org/10.1109/26.328961) · [doi.org/10.1109/TIT.1967.1054010](https://doi.org/10.1109/TIT.1967.1054010) |
| **Linear Algebra & Complex Div** | Golub & Van Loan (*Matrix Computations*, 4th ed.); Baudin & Smith (2012) | [arxiv.org/abs/1210.4539](https://arxiv.org/abs/1210.4539) |
| **Selection & Order Statistics** | Floyd & Rivest (1975); Hoare (1961) Quickselect | [doi.org/10.1145/360680.360691](https://doi.org/10.1145/360680.360691) |
| **Biquad Audio EQ** | R. Bristow-Johnson, *Audio EQ Cookbook* (W3C Web Audio) | [w3.org/TR/audio-eq-cookbook](https://www.w3.org/TR/audio-eq-cookbook/) |
