# `libexact`: Multi-Architecture Exact Arithmetic & SIMD DSP Library

**`libexact`** is a freestanding, zero-libc, MIT-licensed Zig and C99/C++17 library unifying:

- **Exact Arithmetic & Algebraic Primitives**: width-parameterized multi-limb modular arithmetic (`wide_arith`), sparse Montgomery rings (`sparse_mont`), fast curve fields (`curves`), 24×50-bit Crandall RNS FWHT & 1280-bit Garner CRT (`crandall_rns_fwht`), Gauss/LLL lattice reduction (`lattice`), minimal ellipsoids (`ellipsoid`), backtrackable affine groupoids (`groupoid`), frozen-ABI `BinaryFuse8` filters (`bfuse`), hardware SIMD exact kernels (`simd_kernels`), and zero-libc CPU probing (`cpu`).
- **Complete SIMD DSP & SDR Suite (`libexact.dsp`)**: zero-allocation steady-state vector/complex math, exact & bounded-error fast transcendentals, multi-radix (2/4/8/3/5/7) + Bluestein + Real FFTs, FIR/IIR/CIC/OLA/OLS filters, NCO/DDS/chirp oscillators, rational/Farrow resamplers & Polyphase FFT Filter Banks (PFB), correlation & peak interpolation, STFT/Welch/O(N) percentile selection, window & filter design, demodulation & timing/carrier recovery, bit/CRC/GF(256)/Viterbi/Reed-Solomon coding, small-matrix linear algebra (2/4/8/16), wavelets/CZT/multitaper analysis, IQ packing/conversion, and 10 fused SDR receive-path kernels.
- **Native C ABI**: static (`libexact.a` / `exact-static.lib`) and shared (`libexact.so` / `libexact.dylib` / `exact.dll`) libraries with auto-generated, drift-checked `include/libexact.h` and `pkg-config` metadata.
- **Formal Verification & Standard KATs**: **426** axiom-audited theorems in **Lean 4.37.1 + Mathlib `v4.37.1`** (`verification/Exact/`) plus published standard Known-Answer Test suites (`tests/reference_vectors.zig`: NIST FIPS 180-4/186-5/197, RevEng CRC, ISO/IEC 18004 RS, NIST DLMF Bessel, NIST StRD, FFTW/SciPy, Harris/Daubechies, LAPACK/Golub-Van Loan).

---

## Documentation Sections

- **[Getting Started](user/getting-started.md)**: Installing via Zig package manager, Nix devshell, dispatch modes, and building.
- **[DSP & SDR Suite](user/dsp-guide.md)**: Complete reference for all 14 DSP categories, data types, PFB channelization, O(N) percentiles, and the 10 fused kernels.
- **[Exact Math & Lattice](user/exact-math.md)**: Radix-52 IFMA arithmetic, Crandall-50 RNS FWHT, LLL, minimal ellipsoids, groupoids, and `BinaryFuse8`.
- **[Contributing & Quality Gates](developer/contributing.md)**: Native Zig safety, limit, and codebase hygiene audits, doctests, and fuzzing.
- **[C ABI & Headers](developer/c-abi.md)**: Linking `libexact` from C99 / C++17 and regenerating `include/libexact.h`.
- **[System & SIMD Dispatch](architecture/overview.md)**: Multi-object runtime vs. pure-comptime dispatch across x86-64, ARM64, RISC-V, and WebAssembly.
- **[Release Process](maintainer/release-process.md)**: Pre-release checklist, multi-target packaging, and GitHub Actions workflows.
- **[Zig API Reference](api/index.html)**: Generated Zig autodocs for the full `libexact` module tree.
