<p align="center">
  <img src="../docs/brand/libexact.svg" width="84" height="84" alt="libexact logo">
</p>

# `libexact` Formal Verification Suite (`verification/`)

[![Lean 4.37.1](https://img.shields.io/badge/Lean-4.37.1-ff5018.svg)](lean-toolchain)
[![Mathlib v4.37.1](https://img.shields.io/badge/Mathlib-v4.37.1-1c1a18.svg)](lakefile.toml)
[![Audited Theorems](https://img.shields.io/badge/Audited%20Theorems-426-ff5018.svg)](Exact/AxiomAudit.lean)

Machine-checked **Lean 4.37.1 + Mathlib `v4.37.1`** proof suite covering the exact-arithmetic engines (`src/*.zig`) and the 14-category SIMD DSP & SDR suite + 10 fused kernels (`src/dsp/*.zig`). Every public theorem is checked by [`Exact/AxiomAudit.lean`](Exact/AxiomAudit.lean) and enforced in CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml)).

---

## Quick Start

### Option A: Standalone `elan` (Recommended for fast setup; uses prebuilt Mathlib `.olean` cache)

Matches the exact CI workflow and fetches Mathlib `v4.37.1` prebuilt `.olean` artifacts in seconds:

```console
$ curl -sSfL https://raw.githubusercontent.com/leanprover/elan/master/elan-init.sh | sh -s -- -y --default-toolchain "$(cat verification/lean-toolchain)"
$ cd verification
$ lake exe cache get
$ lake build Exact
$ lake env lean Exact/AxiomAudit.lean
```

### Option B: Pinned Nix DevShell (Reproducible offline/NixOS workflow)

Uses the pinned `lean4` (`4.37.1`) from [`flake.nix`](../flake.nix):

```console
$ nix develop .#verification -c sh -eu -c '
  cd verification
  lake build Exact
  lake env lean Exact/AxiomAudit.lean > /tmp/axiom_audit.log 2>&1
  if grep -E "sorryAx|ofReduceBool|trustCompiler|error:|warning:" /tmp/axiom_audit.log; then
    exit 1
  fi
  echo "OK: $(wc -l < /tmp/axiom_audit.log) axiom-audit lines verified clean."
'
```

> **Note on Mathlib cache with Nix:** `lake exe cache get` keys `.olean` hashes on the upstream `elan` Lean binary; when running under Nix's `lean4` package, the first `lake build Exact` compiles imported Mathlib modules into `verification/.lake/` and subsequent incremental rebuilds take a few seconds.

### Checking a Single Proof Module

While iterating on one module, build only that target instead of the whole `Exact` library:

```console
$ cd verification
$ lake build Exact.WideArith
$ lake build Exact.LatticeAndEllipsoid
$ lake build Exact.DspFourier
$ lake build Exact.DspSignalProcessing
$ lake build Exact.DspStatsCodingLinalg
```

To inspect the exact axiom footprint of an individual theorem:

```console
$ lake env lean -e 'import Exact; #print axioms Exact.DspSignalProcessing.cic_bitvec64_wrap_around_soundness'
```

---

## Verification Architecture & Trust Boundary

`libexact` deliberately separates **machine-checked mathematical correctness** (Lean 4.37.1) from **hardware/IEEE-754/ABI verification** (Zig tests, KAT vectors, and 1,000,000+ iteration fuzzing) so every claim has an honest, inspectable trust boundary:

| Layer | Verified By | What Is Guaranteed |
|---|---|---|
| **Exact algebra, integer/modular/bitvector/fixed-point semantics & DSP identities** | **Lean 4.37.1** ([`verification/Exact/`](Exact/)) | Machine-checked proofs of radix-52 reassembly, Crandall/Montgomery/CIOS/Garner-CRT congruences, 2D Gauss shortest-vector (rank-1 & rank-2), LLL Lovász potential decrease, `UndoGroupoidF2` UNSAT & rollback soundness, `BinaryFuse8` zero-false-negative peeling, `BitVec 64` CIC wrap-around exactness, Stockham/Bluestein/CZT/RFFT/PFB/wavelet identities, `O(N)` partition order statistics, GF(256)/CRC/Reed-Solomon/Viterbi algebra, and all 10 fused-kernel semantic equivalences. |
| **IEEE-754 rounding, extreme exponents, subnormals & NaN/Inf behavior** | **Published KATs + Unit Tests** ([`tests/reference_vectors.zig`](../tests/reference_vectors.zig), `src/**/*.zig`) | Tested against NIST FIPS 180-4/186-5/197, RevEng CRC, ISO/IEC 18004 QR RS, NIST DLMF Bessel `I0`/`I1`/`J0`, NIST StRD, FFTW/SciPy FFT, Harris windows, Daubechies wavelets, and LAPACK/Golub-Van Loan, plus `f128`/`mpmath` differential sweeps across `5e-324..1e308`. |
| **Memory safety, SIMD tails, aliasing, C ABI & multi-arch codegen** | **Audits + 1M+ Fuzz + Cross-Matrix** (`zig build audit`, `fuzz`, `test-c-abi`, `cross-check`) | 9-rule safety linter (`0` findings), 1,000,000+ iteration multi-threaded fuzzer across all public APIs, strict C99/C++17 static/shared smoke tests, and 18-target cross-compilation (x86-64 AVX2/AVX-512, ARM64 NEON/SVE2, RISC-V RVV, WASM SIMD128 & freestanding). |

**Explicitly outside the Lean model** (verified by the Zig/C test and fuzz layers instead):
- IEEE-754 rounding errors, subnormal/overflow scaling branches, and `NaN`/`±inf` propagation in floating-point kernels (Lean models real/complex kernels over exact `ℝ`/`ℂ`).
- Inline x86-64/ARM64 assembly register clobbers, runtime CPU feature probing (`src/cpu.zig`), and multi-object ISA dispatch (`src/dispatch.zig`).
- `AffineGroupoidEx` composite-modulus runtime bookkeeping (`Groupoid.lean` proves `UndoGroupoidF2`), Berlekamp-Massey/Chien/Forney decoding steps (`DspStatsCodingLinalg.lean` proves Reed-Solomon generator monicity, root vanishing, and syndrome invariance), and STFT/Welch framing schedules.

---

## Proof Inventory (426 Audited Theorems across 10 Modules)

Total: **13,992 lines** of Lean 4.37.1, **426** theorems audited in [`Exact/AxiomAudit.lean`](Exact/AxiomAudit.lean).

| Module | Lines | Audited | Zig Target(s) | Highlight Proved Theorems |
|---|---:|---:|---|---|
| [`Exact/WideArith.lean`](Exact/WideArith.lean) | 513 | 28 | [`src/wide_arith.zig`](../src/wide_arith.zig) | `madd52_accum_reassemble`, `crandallFold_modEq`, `hensel6_mod_2pow64`, `hensel6_mod_2pow52`, `montRedcCanon_mul_R_modEq`, `mulMont_modEq`, `fromMont_toMont` |
| [`Exact/CurvesAndMont.lean`](Exact/CurvesAndMont.lean) | 659 | 23 | [`src/curves.zig`](../src/curves.zig), [`src/sparse_mont.zig`](../src/sparse_mont.zig) | `secp112_p_dvd_m`, `mulSecp112Fold_sound`, `reducePSecp112_exact`, `reduceCurve125_exact`, `sparseMont_cios_modEq`, `sparseMont_cios_canonical`, `sparseMont_unit_m0_carry_collapse` |
| [`Exact/CrandallRnsFwht.lean`](Exact/CrandallRnsFwht.lean) | 1,163 | 28 | [`src/crandall_rns_fwht.zig`](../src/crandall_rns_fwht.zig) | `primes_pairwise_coprime`, `primes_prod_gt_2pow1199`, `mulModCrandall50_exact`, `fwht_involution`, `fwht_xorConv`, `fwhtStaged_eq_fwht`, `garner_reconstructSigned_decomposeSigned` |
| [`Exact/LatticeAndEllipsoid.lean`](Exact/LatticeAndEllipsoid.lean) | 1,101 | 27 | [`src/lattice.zig`](../src/lattice.zig), [`src/ellipsoid.zig`](../src/ellipsoid.zig) | `gaussReduce2D_sound`, `gaussReduce2D_shortest_nonzero` (rank-1 & rank-2), `lll_sizeReduce_preserves_gso`, `lll_lovasz_swap_potential_decrease`, `ellipse2d_row_chord_iff`, `fincke_pohst_chord_iff` |
| [`Exact/Groupoid.lean`](Exact/Groupoid.lean) | 872 | 17 | [`src/groupoid.zig`](../src/groupoid.zig) | `find_parity_sound`, `addXor2_holonomy_conflict_unsat`, `addXor2_pin_conflict_unsat`, `pin_conflict_unsat`, `popLevel_restores_exact`, `popLevel_level0_noop` |
| [`Exact/BfuseAndSimd.lean`](Exact/BfuseAndSimd.lean) | 945 | 26 | [`src/bfuse.zig`](../src/bfuse.zig), [`src/simd_kernels.zig`](../src/simd_kernels.zig) | `bfuse_zero_false_negatives`, `bfuseLocations_disjoint_and_in_bounds`, `splitMix64_bijective`, `dotI8U8_64_no_overflow`, `dotI8U8_arm_sdot_split_exact`, `gf2Affine_zig_lut_eq`, `pext_spec` |
| [`Exact/DspCore.lean`](Exact/DspCore.lean) | 1,349 | 68 | [`src/dsp/types.zig`](../src/dsp/types.zig), [`vec.zig`](../src/dsp/vec.zig), [`convert.zig`](../src/dsp/convert.zig) | `q15Mul_bounds`, `q31Mul_bounds`, `smithComplexDiv_eq_exact`, `simdInterlace_deinterlace`, `simdPrefixScan_eq_seq`, `simdCumProd_eq_seq`, `pack12Le_unpack12Le`, `transpose_involutive` |
| [`Exact/DspFourier.lean`](Exact/DspFourier.lean) | 1,828 | 42 | [`src/dsp/fft.zig`](../src/dsp/fft.zig), [`advanced.zig`](../src/dsp/advanced.zig) | `idft_dft`, `parseval`, `cooleyTukey_radix_eq`, `bluestein_dft_eq`, `czt_bluestein_eq`, `rfft_hermitian`, `ifftShift_fftShift`, `goertzelOutput_eq_dft`, `slidingDft_damped_update`, `qmf_multilevel_perfect_recon` |
| [`Exact/DspSignalProcessing.lean`](Exact/DspSignalProcessing.lean) | 1,944 | 54 | [`src/dsp/filter.zig`](../src/dsp/filter.zig), [`osc.zig`](../src/dsp/osc.zig), [`resample.zig`](../src/dsp/resample.zig), [`corr.zig`](../src/dsp/corr.zig), [`demod.zig`](../src/dsp/demod.zig) | `firSymmetricFolded_eq_firDirect`, `overlapAdd_linearConv_sum`, `biquad_df2t_eq_df1`, `cic_bitvec64_wrap_around_soundness`, `cic_dc_gain`, `cic_interpolator_dc_gain`, `linearChirp_dechirp_matched`, `farrow_c1_slopes`, `pfb_idftUnscaled_frameEnd_eq_ddc_filterbank`, `oversampledPfb_left_shift_phase`, `normalized_corr_le_one`, `parabolicPeak_exact_vertex` |
| [`Exact/DspStatsCodingLinalg.lean`](Exact/DspStatsCodingLinalg.lean) | 3,618 | 113 | [`src/dsp/spectral.zig`](../src/dsp/spectral.zig), [`window.zig`](../src/dsp/window.zig), [`math.zig`](../src/dsp/math.zig), [`bits.zig`](../src/dsp/bits.zig), [`linalg.zig`](../src/dsp/linalg.zig), [`fused.zig`](../src/dsp/fused.zig) | `dual_partition_order_statistics`, `topK_sound`, `twoPassVariance_shift_invariant`, `papr_ge_one`, `window_enbw_ge_one`, `grayEncode_unit_hamming_distance`, `transposeBits8x8_getLsbD` (all $2^{64}$ inputs), `gf256Exp_log_add_eq_mul`, `crcBitsZeroInit_xor`, `rsSystematicCodeword_syndrome_zero`, `viterbiAcsSat_eq_exact_of_le`, `qr_least_squares_minimizer`, `jacobi_zig_cs_annihilates`, `fused_*_equiv` (all 10 fused kernels) |

---

## Axiom Audit & Soundness Policy

[`Exact/AxiomAudit.lean`](Exact/AxiomAudit.lean) is kept outside `Exact.lean` (so normal `lake build Exact` stays silent) and runs `#print axioms` on every audited theorem.

- **Allowed axioms** (standard Lean 4 / Mathlib classical foundations):
  - `propext`
  - `Classical.choice`
  - `Quot.sound`
- **Strictly forbidden** (causes immediate CI failure):
  - `sorryAx`: incomplete proofs
  - `Lean.ofReduceBool` / `Lean.trustCompiler`: introduced by `native_decide` or `bv_decide`, which trust the unverified compiler runtime rather than the Lean kernel
  - Any user-declared `axiom` or `unsafe` escape hatch

Every finite bitvector / field / constant check (e.g., `transposeBits8x8_getLsbD`, `gf256Pow2_255`, `primes_pairwise_coprime`, `splitMix64_zero_golden`) is proved inside the Lean kernel (`decide`, `ring`, `omega`, `norm_num`, or algebraic induction) without `native_decide` or `bv_decide`.

---

## Adding or Updating a Proof

1. Edit or add theorems in the corresponding `Exact/<Module>.lean` file, citing the matching Zig function (`src/...zig`) and primary literature URL/DOI in the module or theorem docstring.
2. Keep `import` statements above module doc comments (`/-! ... -/`) as required by Lean 4.37.
3. Register every new public theorem in [`Exact/AxiomAudit.lean`](Exact/AxiomAudit.lean) with `#print axioms Exact.<Module>.<theorem_name>`.
4. Verify locally before committing:
   ```console
   $ cd verification
   $ lake build Exact
   $ lake env lean Exact/AxiomAudit.lean | tee /tmp/axiom_audit.log
   $ ! grep -E 'sorryAx|ofReduceBool|trustCompiler|error:|warning:' /tmp/axiom_audit.log
   ```
5. Update the theorem count table above and in [`docs/architecture/overview.md`](../docs/architecture/overview.md) if counts change.

---

## Toolchain & Reference Files

- [`lean-toolchain`](lean-toolchain): pins `leanprover/lean4:v4.37.1`
- [`lakefile.toml`](lakefile.toml): pins `mathlib` at `v4.37.1` and defines library target `Exact`
- [`lake-manifest.json`](lake-manifest.json): exact locked dependency revisions (`mathlib`, `batteries`, `Qq`, `aesop`, etc.)
- [`Exact.lean`](Exact.lean): root umbrella module importing all 10 proof modules
- [`../docs/architecture/overview.md`](../docs/architecture/overview.md): full bibliography with direct DOIs and standards URLs
