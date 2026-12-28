import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Complex.Circle
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic

/-!
# Formal Verification of `libexact` Fourier & Wavelet Transforms (`fft.zig`, `advanced.zig`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying the exact spectral and
wavelet mathematics implemented in `src/dsp/fft.zig` and `src/dsp/advanced.zig`:
1. Exact `N`-point forward DFT and inverse IDFT (`Complex.exp`, `Finset.sum`),
   root-of-unity orthogonality, exact DFT/IDFT inversion, and Parseval-Plancherel
   energy conservation.
2. General Cooley-Tukey factorization (`N = r * m`) and exact Stockham auto-sort
   stage invariant (uniformly covering radix-2, radix-4, radix-8, and mixed-radix
   `{2, 3, 4, 5, 7, 8}` stages in `src/dsp/fft.zig`), plus explicit radix-4
   fast butterfly correctness.
3. Bluestein's Chirp-Z identity, length-`M ≥ 2N - 1` circular convolution
   equivalence for arbitrary-length DFT, and general Chirp-Z Transform (`czt`).
4. Real FFT Hermitian symmetry and half-length even-`N` real packing (`RfftPlan`).
5. Exact `fftShift` / `ifftShift` inversion for ALL `N : ℕ` (even and odd).
6. Goertzel 2nd-order recurrence exact equivalence (`src/dsp/advanced.zig`):
   verifies both the virtual zero-input step `y[N] = (cos(ω) s[N-1] - s[N-2]) +
   i (sin(ω) s[N-1]) = exp(i N ω) X(ω)` and derotation by `exp(-i N ω)` yielding
   the exact complex DFT/DTFT for ALL integer and fractional frequencies!
7. Stabilized (damped & undamped) Sliding DFT exact 1-sample update theorem.
8. Haar 2-tap and general periodic orthonormal 2-channel QMF wavelet DWT ↔ IDWT
   exact perfect reconstruction & energy conservation (`haar`, `db2`, `db4`, `sym4`),
   plus multi-level DWT/IDWT reconstruction.

## Authoritative References
- J. W. Cooley & J. W. Tukey (1965), "An algorithm for the machine calculation of
  complex Fourier series", *Mathematics of Computation* 19(90):297-301:
  <https://doi.org/10.1090/S0025-5718-1965-0178586-1>
- C. Van Loan (1992), *Computational Frameworks for the Fast Fourier Transform*,
  SIAM: <https://doi.org/10.1137/1.9781611970999>
- P. N. Swarztrauber (1984), "FFT algorithms for vector computers",
  *Parallel Computing* 1(1):45-63:
  <https://doi.org/10.1016/S0167-8191(84)90413-7>
- L. I. Bluestein (1970), "A linear filtering approach to the computation of
  discrete Fourier transform", *IEEE Trans. Audio Electroacoust.* 18(4):451-455:
  <https://doi.org/10.1109/TAU.1970.1162132>
- L. R. Rabiner, R. W. Schafer & C. M. Rader (1969), "The chirp z-transform
  algorithm", *IEEE Trans. Audio Electroacoust.* 17(2):86-92:
  <https://doi.org/10.1109/TAU.1969.1162034>
- H. V. Sorensen, D. L. Jones, M. T. Heideman & C. S. Burrus (1987),
  "Real-valued fast Fourier transform algorithms", *IEEE Trans. ASSP* 35(6):849-863:
  <https://doi.org/10.1109/TASSP.1987.1165220>
- G. Goertzel (1958), "An Algorithm for the Evaluation of Finite Trigonometric Series",
  *The American Mathematical Monthly* 65(1):34-35:
  <https://doi.org/10.2307/2308041>
- E. Jacobsen & R. Lyons (2003), "The sliding DFT",
  *IEEE Signal Processing Magazine* 20(2):74-80:
  <https://doi.org/10.1109/MSP.2003.1184347>
- E. Jacobsen & R. Lyons (2004), "An update to the sliding DFT",
  *IEEE Signal Processing Magazine* 21(1):110-111:
  <https://doi.org/10.1109/MSP.2004.1516381>
- A. Haar (1910), "Zur Theorie der orthogonalen Funktionensysteme",
  *Mathematische Annalen* 69(3):331-371:
  <https://doi.org/10.1007/BF01456326>
- I. Daubechies (1992), *Ten Lectures on Wavelets*, CBMS-NSF Regional Conference
  Series in Applied Mathematics 61, SIAM:
  <https://doi.org/10.1137/1.9781611970104>
- S. G. Mallat (1989), "A theory for multiresolution signal decomposition:
  the wavelet representation", *IEEE Trans. PAMI* 11(7):674-693:
  <https://doi.org/10.1109/34.192463>

All theorems depend solely on Lean 4's standard foundational axioms
(subset of `[propext, Classical.choice, Quot.sound]`), with zero `sorry`,
zero custom axioms, zero `native_decide`, and zero `bv_decide`.
-/

namespace Exact.DspFourier

open Complex BigOperators

/-!
## 1. Exact DFT, IDFT, Root-of-Unity Orthogonality, Inversion, and Parseval-Plancherel
(`src/dsp/fft.zig`)
-/

/-- Exact `N`-point forward Discrete Fourier Transform matching `FftPlan.forward` /
    `dftReference(..., .forward)` in `src/dsp/fft.zig`:
    `X[k] = ∑_{n=0}^{N-1} x[n] * exp(-2πi n k / N)`. -/
noncomputable def dft (N : ℕ) (x : Fin N → ℂ) (k : Fin N) : ℂ :=
  ∑ n : Fin N, x n * Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N)

/-- Exact `N`-point normalized inverse Discrete Fourier Transform matching
    `FftPlan.inverse` / `dftReference(..., .inverse)` in `src/dsp/fft.zig`:
    `x[n] = (1 / N) * ∑_{k=0}^{N-1} X[k] * exp(+2πi n k / N)`. -/
noncomputable def idft (N : ℕ) (X : Fin N → ℂ) (n : Fin N) : ℂ :=
  (1 / (N : ℂ)) * ∑ k : Fin N, X k * Complex.exp (2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N)

/-- Integer multiples of `2πi` have unit exponential: `exp(2πi * m) = 1`. -/
theorem exp_two_pi_I_mul_int (m : ℤ) :
    Complex.exp (2 * ↑Real.pi * I * (m : ℂ)) = 1 := by
  rw [mul_comm (2 * ↑Real.pi * I) (m : ℂ), Complex.exp_intCast_mul,
    Complex.exp_two_pi_mul_I, one_zpow]

/-- Natural multiples of `2πi` have unit exponential: `exp(2πi * m) = 1`. -/
theorem exp_two_pi_I_mul_nat (m : ℕ) :
    Complex.exp (2 * ↑Real.pi * I * (m : ℂ)) = 1 := by
  simpa using exp_two_pi_I_mul_int (m : ℤ)

/-- **Root-of-Unity Orthogonality**: for all `N ≥ 1` and `n, m : Fin N`,
    `∑ k : Fin N, exp(2πi k (n - m) / N) = if n = m then N else 0`. -/
theorem rootOfUnity_orthogonality (N : ℕ) (hN : 1 ≤ N) (n m : Fin N) :
    ∑ k : Fin N,
      Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) * ((n : ℂ) - (m : ℂ)) / ↑N) =
      if n = m then (N : ℂ) else 0 := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  by_cases hnm : n = m
  · subst hnm
    simp [Finset.sum_const, Finset.card_univ]
  · simp only [hnm, ↓reduceIte]
    set z : ℂ := Complex.exp (2 * ↑Real.pi * I * ((n : ℂ) - (m : ℂ)) / ↑N)
    have hterm : ∀ k : Fin N,
        Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) * ((n : ℂ) - (m : ℂ)) / ↑N) = z ^ (k : ℕ) := by
      intro k
      rw [← Complex.exp_natCast_mul]
      congr 1; ring
    simp_rw [hterm]
    rw [Fin.sum_univ_eq_sum_range (fun k => z ^ k) N]
    have hz_ne_one : z ≠ 1 := by
      intro h1
      rw [Complex.exp_eq_one_iff] at h1
      rcases h1 with ⟨q, hq⟩
      have hpi : (2 * ↑Real.pi * I : ℂ) ≠ 0 := by
        simp [Real.pi_ne_zero, Complex.I_ne_zero]
      have hfrac : ((n : ℂ) - (m : ℂ)) / (N : ℂ) = (q : ℂ) := by
        apply mul_left_cancel₀ hpi
        calc (2 * ↑Real.pi * I) * (((n : ℂ) - (m : ℂ)) / (N : ℂ))
            = 2 * ↑Real.pi * I * ((n : ℂ) - (m : ℂ)) / ↑N := by ring
          _ = ↑q * (2 * ↑Real.pi * I) := hq
          _ = (2 * ↑Real.pi * I) * ↑q := by ring
      have hmul : (n : ℂ) - (m : ℂ) = (q : ℂ) * (N : ℂ) := (div_eq_iff hN0).mp hfrac
      have hint_c : (((n.val : ℤ) - (m.val : ℤ) : ℤ) : ℂ) = ((q * (N : ℤ) : ℤ) : ℂ) := by
        push_cast
        exact hmul
      have hint : (n.val : ℤ) - (m.val : ℤ) = q * (N : ℤ) := Int.cast_injective hint_c
      have hn : (n.val : ℤ) < (N : ℤ) := by exact_mod_cast n.isLt
      have hm : (m.val : ℤ) < (N : ℤ) := by exact_mod_cast m.isLt
      have hn0 : (0 : ℤ) ≤ (n.val : ℤ) := Int.natCast_nonneg _
      have hm0 : (0 : ℤ) ≤ (m.val : ℤ) := Int.natCast_nonneg _
      have hne : (n.val : ℤ) ≠ (m.val : ℤ) := fun h => hnm (Fin.ext (by exact_mod_cast h))
      have hq0 : q = 0 := by nlinarith
      rw [hq0, zero_mul] at hint
      omega
    have hz_pow : z ^ N = 1 := by
      rw [← Complex.exp_natCast_mul]
      have harg : (N : ℂ) * (2 * ↑Real.pi * I * ((n : ℂ) - (m : ℂ)) / ↑N) =
          2 * ↑Real.pi * I * (((n.val : ℤ) - (m.val : ℤ) : ℤ) : ℂ) := by
        push_cast
        field_simp [hN0]
      rw [harg]
      exact exp_two_pi_I_mul_int ((n.val : ℤ) - (m.val : ℤ))
    have hgeom := geom_sum_mul z N
    rw [hz_pow, sub_self] at hgeom
    exact mul_eq_zero.mp hgeom |>.resolve_right (sub_ne_zero.mpr hz_ne_one)

/-- Conjugate/negated-exponent root-of-unity orthogonality:
    `∑ k : Fin N, exp(-2πi k (n - m) / N) = if n = m then N else 0`. -/
theorem rootOfUnity_orthogonality_neg (N : ℕ) (hN : 1 ≤ N) (n m : Fin N) :
    ∑ k : Fin N,
      Complex.exp (-2 * ↑Real.pi * I * ↑(k : ℕ) * ((n : ℂ) - (m : ℂ)) / ↑N) =
      if n = m then (N : ℂ) else 0 := by
  have h := rootOfUnity_orthogonality N hN m n
  have hcomm : (if m = n then (N : ℂ) else 0) = if n = m then (N : ℂ) else 0 := by
    by_cases hnm : n = m <;> simp [hnm, eq_comm]
  rw [← hcomm, ← h]
  refine Finset.sum_congr rfl fun k _ => ?_
  congr 1; ring

/-- **Exact DFT → IDFT Inversion Theorem**: for all `N ≥ 1` and `x : Fin N → ℂ`,
    `idft N (dft N x) = x`. -/
theorem idft_dft (N : ℕ) (hN : 1 ≤ N) (x : Fin N → ℂ) :
    idft N (dft N x) = x := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  funext n
  dsimp only [idft, dft]
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  have hinner : ∀ m : Fin N,
      ∑ k : Fin N,
        x m * Complex.exp (-2 * ↑Real.pi * I * ↑(m : ℕ) * ↑(k : ℕ) / ↑N) *
          Complex.exp (2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N) =
      x m * (if n = m then (N : ℂ) else 0) := by
    intro m
    rw [← rootOfUnity_orthogonality N hN n m, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    rw [mul_assoc, ← Complex.exp_add]
    congr 2; ring
  simp_rw [hinner]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, ↓reduceIte]
  field_simp [hN0]

/-- **Exact IDFT → DFT Inversion Theorem**: for all `N ≥ 1` and `X : Fin N → ℂ`,
    `dft N (idft N X) = X`. -/
theorem dft_idft (N : ℕ) (hN : 1 ≤ N) (X : Fin N → ℂ) :
    dft N (idft N X) = X := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  funext k
  dsimp only [dft, idft]
  have hfactor : ∀ n : Fin N,
      (1 / (N : ℂ)) * (∑ j : Fin N, X j * Complex.exp (2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(j : ℕ) / ↑N)) *
        Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N) =
      (1 / (N : ℂ)) * ∑ j : Fin N,
        X j * (Complex.exp (2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(j : ℕ) / ↑N) *
               Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N)) := by
    intro n
    rw [mul_assoc, Finset.sum_mul]
    congr 1
    refine Finset.sum_congr rfl fun j _ => by ring
  simp_rw [hfactor]
  rw [← Finset.mul_sum, Finset.sum_comm]
  have hinner : ∀ j : Fin N,
      ∑ n : Fin N,
        X j * (Complex.exp (2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(j : ℕ) / ↑N) *
               Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N)) =
      X j * (if j = k then (N : ℂ) else 0) := by
    intro j
    rw [← rootOfUnity_orthogonality N hN j k, Finset.mul_sum]
    refine Finset.sum_congr rfl fun n _ => ?_
    rw [← Complex.exp_add]
    congr 2; ring
  simp_rw [hinner]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  field_simp [hN0]

private lemma conj_dft_exp (N : ℕ) (n k : ℕ) :
    starRingEnd ℂ (Complex.exp (-2 * ↑Real.pi * I * (n : ℂ) * (k : ℂ) / ↑N)) =
      Complex.exp (2 * ↑Real.pi * I * (n : ℂ) * (k : ℂ) / ↑N) := by
  rw [← Complex.exp_conj]
  congr 1
  simp only [map_div₀, map_mul, map_neg, map_ofNat, Complex.conj_ofReal, Complex.conj_I,
    map_natCast]
  ring

/-- **Plancherel Inner-Product Conservation**: for all `N ≥ 1` and `x, y : Fin N → ℂ`,
    `∑ k, DFT(x)[k] * conj(DFT(y)[k]) = N * ∑ n, x[n] * conj(y[n])`. -/
theorem plancherel_dft (N : ℕ) (hN : 1 ≤ N) (x y : Fin N → ℂ) :
    ∑ k : Fin N, dft N x k * starRingEnd ℂ (dft N y k) =
      (N : ℂ) * ∑ n : Fin N, x n * starRingEnd ℂ (y n) := by
  dsimp only [dft]
  simp_rw [map_sum, map_mul, conj_dft_exp]
  simp_rw [Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm]
  have hswap : ∀ n : Fin N,
      ∑ k : Fin N, ∑ m : Fin N,
        x n * Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N) *
          (starRingEnd ℂ (y m) * Complex.exp (2 * ↑Real.pi * I * ↑(m : ℕ) * ↑(k : ℕ) / ↑N)) =
      ∑ m : Fin N, x n * starRingEnd ℂ (y m) * (if m = n then (N : ℂ) else 0) := by
    intro n
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun m _ => ?_
    rw [← rootOfUnity_orthogonality N hN m n, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hexp : Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N) *
        Complex.exp (2 * ↑Real.pi * I * ↑(m : ℕ) * ↑(k : ℕ) / ↑N) =
        Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) * ((m : ℂ) - (n : ℂ)) / ↑N) := by
      rw [← Complex.exp_add]
      congr 1; ring
    calc x n * Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N) *
          (starRingEnd ℂ (y m) * Complex.exp (2 * ↑Real.pi * I * ↑(m : ℕ) * ↑(k : ℕ) / ↑N))
        = x n * starRingEnd ℂ (y m) *
          (Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N) *
           Complex.exp (2 * ↑Real.pi * I * ↑(m : ℕ) * ↑(k : ℕ) / ↑N)) := by ring
      _ = x n * starRingEnd ℂ (y m) *
          Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) * ((m : ℂ) - (n : ℂ)) / ↑N) := by rw [hexp]
  simp_rw [hswap]
  simp only [mul_ite, mul_zero, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  refine Finset.sum_congr rfl fun n _ => by ring

/-- **Parseval Energy Conservation Theorem**: for all `N ≥ 1` and `x : Fin N → ℂ`,
    `∑ k : Fin N, ‖dft N x k‖ ^ 2 = N * ∑ n : Fin N, ‖x n‖ ^ 2`. -/
theorem parseval_dft (N : ℕ) (hN : 1 ≤ N) (x : Fin N → ℂ) :
    ∑ k : Fin N, ‖dft N x k‖ ^ 2 = (N : ℝ) * ∑ n : Fin N, ‖x n‖ ^ 2 := by
  have h := plancherel_dft N hN x x
  simp_rw [Complex.mul_conj'] at h
  have h_cast : ((∑ k : Fin N, ‖dft N x k‖ ^ 2 : ℝ) : ℂ) =
      (((N : ℝ) * ∑ n : Fin N, ‖x n‖ ^ 2 : ℝ) : ℂ) := by
    push_cast
    exact h
  exact Complex.ofReal_injective h_cast

/-!
## 2. General Cooley-Tukey & Stockham Auto-Sort Factorization (`src/dsp/fft.zig`)

Proves:
1. The general Cooley-Tukey factorization theorem (Cooley & Tukey 1965,
   <https://doi.org/10.1090/S0025-5718-1965-0178586-1>) for ANY composite length
   `N = r * m` (`r ≥ 1, m ≥ 1`), uniformly verifying radix-2, radix-4, radix-8,
   and mixed-radix `{2, 3, 4, 5, 7, 8}` decompositions.
2. The exact Stockham auto-sort stage invariant (Van Loan 1992,
   <https://doi.org/10.1137/1.9781611970999>; Swarztrauber 1984,
   <https://doi.org/10.1016/S0167-8191(84)90413-7>) matching `stockhamRadix{2,3,4,5,7,8}`
   in `src/dsp/fft.zig` line-for-line!
-/

/-- Length-`r` × length-`m` Cooley-Tukey DFT decomposition: `r` sub-DFTs of length `m`
    combined with twiddle factors `exp(-2πi a k' / (r * m))` and a radix-`r` butterfly. -/
noncomputable def cooleyTukeyDft (r m : ℕ) (x : Fin (r * m) → ℂ) (b : Fin r) (k' : Fin m) : ℂ :=
  ∑ a : Fin r,
    (dft m (fun t : Fin m => x ⟨a.val + r * t.val, by
      have ha : a.val < r := a.isLt
      have ht : t.val < m := t.isLt
      have h1 : r * t.val + r ≤ r * m := by
        calc r * t.val + r = r * (t.val + 1) := by ring
          _ ≤ r * m := Nat.mul_le_mul_left r ht
      omega⟩) k') *
    Complex.exp (-2 * ↑Real.pi * I * ↑(a : ℕ) * ↑(k' : ℕ) / ↑(r * m)) *
    Complex.exp (-2 * ↑Real.pi * I * ↑(a : ℕ) * ↑(b : ℕ) / ↑r)

/-- **General Cooley-Tukey Factorization Theorem**: for ANY factorization `N = r * m`
    (`r ≥ 1, m ≥ 1`), decomposing `dft (r * m) x` into `r` sub-DFTs of length `m`
    with twiddle factors and length-`r` butterflies computes the exact `(r * m)`-point DFT. -/
theorem cooleyTukey_eq_dft (r m : ℕ) (hr : 1 ≤ r) (hm : 1 ≤ m)
    (x : Fin (r * m) → ℂ) (b : Fin r) (k' : Fin m) :
    cooleyTukeyDft r m x b k' =
      dft (r * m) x ⟨b.val * m + k'.val, by
        have hb : b.val < r := b.isLt
        have hk : k'.val < m := k'.isLt
        have h1 : (b.val + 1) * m ≤ r * m := Nat.mul_le_mul_right m hb
        linarith⟩ := by
  have hr0 : (r : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hm0 : (m : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  dsimp only [cooleyTukeyDft, dft]
  simp_rw [Finset.sum_mul]
  rw [← Fintype.sum_prod_type']
  let e : Fin r × Fin m ≃ Fin (r * m) :=
    { toFun := fun p => ⟨p.1.val + r * p.2.val, by
        have ha := p.1.isLt; have ht := p.2.isLt
        have h1 : r * (p.2.val + 1) ≤ r * m := Nat.mul_le_mul_left r ht
        linarith⟩
      invFun := fun n =>
        (⟨n.val % r, Nat.mod_lt _ (by omega)⟩,
         ⟨n.val / r, (Nat.div_lt_iff_lt_mul (by omega : 0 < r)).mpr (by simp [Nat.mul_comm, n.isLt])⟩)
      left_inv := fun ⟨a, t⟩ => by
        ext <;> dsimp only
        · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt a.isLt]
        · rw [Nat.add_mul_div_left _ _ (by omega : 0 < r), Nat.div_eq_of_lt a.isLt, zero_add]
      right_inv := fun n => by
        apply Fin.ext; dsimp only
        rw [Nat.mod_add_div] }
  rw [← Equiv.sum_comp e]
  refine Finset.sum_congr rfl fun ⟨a, t⟩ _ => ?_
  simp only [e, Equiv.coe_fn_mk]
  rw [mul_assoc, mul_assoc, ← Complex.exp_add, ← Complex.exp_add]
  congr 1
  have hdiff :
      -2 * ↑Real.pi * I * ↑(t : ℕ) * ↑(k' : ℕ) / ↑m +
        (-2 * ↑Real.pi * I * ↑(a : ℕ) * ↑(k' : ℕ) / ↑(r * m) +
         -2 * ↑Real.pi * I * ↑(a : ℕ) * ↑(b : ℕ) / ↑r) =
      -2 * ↑Real.pi * I * ↑(a.val + r * t.val) * ↑(b.val * m + k'.val) / ↑(r * m) +
        2 * ↑Real.pi * I * ((t.val * b.val : ℕ) : ℂ) := by
    push_cast
    field_simp [hr0, hm0]
    ring
  rw [hdiff, Complex.exp_add, exp_two_pi_I_mul_nat, mul_one]

/-- Stockham auto-sort intermediate state holding `q` contiguous length-`s` sub-DFTs
    (matching the buffer layout between stages of `executeSmooth` in `src/dsp/fft.zig`).
    At index `i * s + j` (`0 ≤ i < q`, `0 ≤ j < s`), stores
    `∑_{t=0}^{s-1} x[t * q + i] * exp(-2πi t j / s)`. -/
noncomputable def stockhamState (s q : ℕ) (hs : 1 ≤ s) (x : Fin (s * q) → ℂ)
    (idx : Fin (s * q)) : ℂ :=
  let i := idx.val / s
  let j := idx.val % s
  ∑ t : Fin s,
    x ⟨t.val * q + i, by
      have hi : i < q := (Nat.div_lt_iff_lt_mul (by omega : 0 < s)).mpr
        (by simp [Nat.mul_comm, idx.isLt])
      have ht : t.val < s := t.isLt
      have h1 : (t.val + 1) * q ≤ s * q := Nat.mul_le_mul_right q ht
      linarith⟩ *
    Complex.exp (-2 * ↑Real.pi * I * ↑(t : ℕ) * ↑j / ↑s)

/-- One Stockham auto-sort radix-`r` stage (`N = r * p * s`), matching
    `stockhamRadix{2,3,4,5,7,8}` in `src/dsp/fft.zig` verbatim:
    reads `src[a * p * s + k * s + j]` (`a : Fin r`), multiplies by twiddle
    `exp(-2πi a j / (r * s))`, applies the length-`r` butterfly DFT over `a`,
    and writes to `dst[(r * k + b) * s + j]`. -/
noncomputable def stockhamStage (r s p : ℕ) (hr : 1 ≤ r) (hs : 1 ≤ s)
    (src : Fin (r * p * s) → ℂ) (outIdx : Fin (r * p * s)) : ℂ :=
  let j := outIdx.val % s
  let q := outIdx.val / s
  let k := q / r
  let b := q % r
  ∑ a : Fin r,
    src ⟨a.val * (p * s) + k * s + j, by
      have hq : q < r * p := (Nat.div_lt_iff_lt_mul (by omega : 0 < s)).mpr outIdx.isLt
      have hk : k < p := (Nat.div_lt_iff_lt_mul (by omega : 0 < r)).mpr (by simp [Nat.mul_comm, hq])
      have hj : j < s := Nat.mod_lt _ (by omega)
      have ha : a.val < r := a.isLt
      have h1 : k * s + j < p * s := by
        have : (k + 1) * s ≤ p * s := Nat.mul_le_mul_right s hk
        linarith
      have h2 : a.val * (p * s) + p * s ≤ r * (p * s) := by
        have : (a.val + 1) * (p * s) ≤ r * (p * s) := Nat.mul_le_mul_right (p * s) ha
        linarith
      have h3 : r * (p * s) = r * p * s := by ring
      linarith⟩ *
    Complex.exp (-2 * ↑Real.pi * I * ↑(a : ℕ) * ↑j / ↑(r * s)) *
    Complex.exp (-2 * ↑Real.pi * I * ↑(a : ℕ) * ↑b / ↑r)

/-- Base case of Stockham auto-sort: at `s = 1`, `stockhamState 1 N x` is the input `x`. -/
theorem stockhamState_init (N : ℕ) (x : Fin (1 * N) → ℂ) :
    stockhamState 1 N le_rfl x = x := by
  funext idx
  dsimp only [stockhamState]
  rw [Fin.sum_univ_one]
  simp only [Fin.val_zero, zero_mul, zero_add, Nat.div_one, Nat.mod_one,
    CharP.cast_eq_zero, mul_zero, zero_div, Complex.exp_zero, mul_one]

/-- Final case of Stockham auto-sort: at `q = 1`, `stockhamState N 1 x` equals `dft N x`. -/
theorem stockhamState_final (N : ℕ) (hN : 1 ≤ N) (x : Fin (N * 1) → ℂ) (k : Fin (N * 1)) :
    stockhamState N 1 hN x k = dft (N * 1) x k := by
  dsimp only [stockhamState, dft]
  have hk_lt : k.val < N := by simpa using k.isLt
  have hk_div : k.val / N = 0 := Nat.div_eq_of_lt hk_lt
  have hk_mod : k.val % N = k.val := Nat.mod_eq_of_lt hk_lt
  let e : Fin N ≃ Fin (N * 1) := finCongr (Nat.mul_one N).symm
  rw [← Equiv.sum_comp e]
  refine Finset.sum_congr rfl fun t _ => ?_
  simp only [e, finCongr, Equiv.coe_fn_mk, Fin.val_cast, hk_div, hk_mod, mul_one, add_zero]
  rfl

private lemma stockham_dim1 (r s p : ℕ) : s * (r * p) = r * p * s := by ring
private lemma stockham_dim2 (r s p : ℕ) : (r * s) * p = r * p * s := by ring

/-- **Exact Stockham Auto-Sort Stage Induction Theorem**:
    applying `stockhamStage r s p` advances the Stockham state from sub-DFT length `s`
    to `r * s` (`N = r * p * s`), uniformly verifying every radix-{2,3,4,5,7,8} stage
    in `src/dsp/fft.zig`! -/
theorem stockhamStage_step (r s p : ℕ) (hr : 1 ≤ r) (hs : 1 ≤ s)
    (x : Fin (r * p * s) → ℂ) (outIdx : Fin (r * p * s)) :
    stockhamStage r s p hr hs
      (fun idx => stockhamState s (r * p) hs
        (fun i => x (Fin.cast (stockham_dim1 r s p) i))
        (Fin.cast (stockham_dim1 r s p).symm idx))
      outIdx =
    stockhamState (r * s) p (Nat.mul_pos (by omega) (by omega))
      (fun i => x (Fin.cast (stockham_dim2 r s p) i))
      (Fin.cast (stockham_dim2 r s p).symm outIdx) := by
  have hr0 : (r : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hs0 : (s : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  dsimp only [stockhamStage, stockhamState]
  set j := outIdx.val % s
  set q := outIdx.val / s
  set k := q / r
  set b := q % r
  have hj : j < s := Nat.mod_lt _ (by omega)
  have hq : q < r * p := (Nat.div_lt_iff_lt_mul (by omega : 0 < s)).mpr outIdx.isLt
  have hb : b < r := Nat.mod_lt _ (by omega)
  have hout_div : outIdx.val / (r * s) = k := by
    rw [mul_comm r s, ← Nat.div_div_eq_div_mul]
  have hout_mod : outIdx.val % (r * s) = b * s + j := by
    have h1 : outIdx.val = q * s + j := (Nat.div_add_mod' outIdx.val s).symm
    have h2 : q = k * r + b := (Nat.div_add_mod' q r).symm
    have h3 : outIdx.val = k * (r * s) + (b * s + j) := by
      calc outIdx.val = (k * r + b) * s + j := by rw [h1, h2]
        _ = k * (r * s) + (b * s + j) := by ring
    have hlt : b * s + j < r * s := by
      have : (b + 1) * s ≤ r * s := Nat.mul_le_mul_right s hb
      linarith
    rw [h3, Nat.mul_comm k (r * s), Nat.mul_add_mod, Nat.mod_eq_of_lt hlt]
  have hsrc_div : ∀ a : Fin r, (a.val * (p * s) + k * s + j) / s = a.val * p + k := by
    intro a
    have hrewrite : a.val * (p * s) + k * s + j = s * (a.val * p + k) + j := by ring
    rw [hrewrite, Nat.mul_add_div (by omega : 0 < s), Nat.div_eq_of_lt hj, add_zero]
  have hsrc_mod : ∀ a : Fin r, (a.val * (p * s) + k * s + j) % s = j := by
    intro a
    have hrewrite : a.val * (p * s) + k * s + j = s * (a.val * p + k) + j := by ring
    rw [hrewrite, Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  simp_rw [Finset.sum_mul]
  rw [← Fintype.sum_prod_type']
  let e : Fin r × Fin s ≃ Fin (r * s) :=
    { toFun := fun u => ⟨u.2.val * r + u.1.val, by
        have ha := u.1.isLt; have ht := u.2.isLt
        have : (u.2.val + 1) * r ≤ s * r := Nat.mul_le_mul_right r ht
        linarith⟩
      invFun := fun m =>
        (⟨m.val % r, Nat.mod_lt _ (by omega)⟩,
         ⟨m.val / r, (Nat.div_lt_iff_lt_mul (by omega : 0 < r)).mpr (by simp [Nat.mul_comm, m.isLt])⟩)
      left_inv := fun ⟨a, t⟩ => by
        ext <;> dsimp only
        · rw [Nat.mul_comm t.val r, Nat.mul_add_mod, Nat.mod_eq_of_lt a.isLt]
        · rw [Nat.mul_comm t.val r, Nat.mul_add_div (by omega : 0 < r), Nat.div_eq_of_lt a.isLt, add_zero]
      right_inv := fun m => by
        apply Fin.ext; dsimp only
        exact Nat.div_add_mod' m.val r }
  rw [← Equiv.sum_comp e]
  refine Finset.sum_congr rfl fun ⟨a, t⟩ _ => ?_
  simp only [e, Equiv.coe_fn_mk, Fin.val_cast]
  rw [mul_assoc, mul_assoc, ← Complex.exp_add, ← Complex.exp_add]
  have hx_eq :
      x (Fin.cast (stockham_dim1 r s p)
        ⟨t.val * (r * p) + (a.val * (p * s) + k * s + j) / s, by
          have := hsrc_div a
          have hk : k < p := (Nat.div_lt_iff_lt_mul (by omega : 0 < r)).mpr (by simp [Nat.mul_comm, hq])
          have h1 : a.val * p + k < r * p := by
            have : (a.val + 1) * p ≤ r * p := Nat.mul_le_mul_right p a.isLt
            linarith
          have h2 : (t.val + 1) * (r * p) ≤ s * (r * p) := Nat.mul_le_mul_right (r * p) t.isLt
          linarith⟩) =
      x (Fin.cast (stockham_dim2 r s p)
        ⟨(t.val * r + a.val) * p + outIdx.val / (r * s), by
          have hk : k < p := (Nat.div_lt_iff_lt_mul (by omega : 0 < r)).mpr (by simp [Nat.mul_comm, hq])
          have h1 : t.val * r + a.val < r * s := by
            have ha := a.isLt
            have hsr : s * r = r * s := mul_comm s r
            have : (t.val + 1) * r ≤ s * r := Nat.mul_le_mul_right r t.isLt
            linarith
          have h2 : (t.val * r + a.val + 1) * p ≤ (r * s) * p := Nat.mul_le_mul_right p h1
          linarith⟩) := by
    congr 1
    apply Fin.ext
    simp only [Fin.val_cast]
    rw [hsrc_div a, hout_div]
    ring
  rw [hx_eq]
  congr 1
  rw [hsrc_mod a, hout_mod]
  have hdiff :
      -2 * ↑Real.pi * I * ↑(t : ℕ) * ↑j / ↑s +
        (-2 * ↑Real.pi * I * ↑(a : ℕ) * ↑j / ↑(r * s) +
         -2 * ↑Real.pi * I * ↑(a : ℕ) * ↑b / ↑r) =
      -2 * ↑Real.pi * I * ↑(t.val * r + a.val) * ↑(b * s + j) / ↑(r * s) +
        2 * ↑Real.pi * I * ((t.val * b : ℕ) : ℂ) := by
    push_cast
    field_simp [hr0, hs0]
    ring
  rw [hdiff, Complex.exp_add, exp_two_pi_I_mul_nat, mul_one]

/-- Explicit verification of the fast radix-4 butterfly in `stockhamRadix4` (`src/dsp/fft.zig`):
    uses exact quarter-turn rotation `W_4^1 = -I` without trig calls. -/
theorem radix4_butterfly_eq_dft4 (x : Fin 4 → ℂ) (k : Fin 4) :
    let t0 := x 0 + x 2
    let t1 := x 0 - x 2
    let t2 := x 1 + x 3
    let t3 := -I * (x 1 - x 3)
    (match k with
      | ⟨0, _⟩ => t0 + t2
      | ⟨1, _⟩ => t1 + t3
      | ⟨2, _⟩ => t0 - t2
      | ⟨3, _⟩ => t1 - t3) = dft 4 x k := by
  dsimp only [dft]
  rw [Fin.sum_univ_four]
  have h1 : Complex.exp (-2 * ↑Real.pi * I / 4) = -I := by
    have : (-2 * ↑Real.pi * I / 4 : ℂ) = -(↑Real.pi / 2 * I) := by ring
    rw [this, Complex.exp_neg, Complex.exp_pi_div_two_mul_I]
    simp
  have h2 : Complex.exp (-2 * ↑Real.pi * I * 2 / 4) = -1 := by
    have : (-2 * ↑Real.pi * I * 2 / 4 : ℂ) = -(↑Real.pi * I) := by ring
    rw [this, Complex.exp_neg, Complex.exp_pi_mul_I]
    simp
  have h3 : Complex.exp (-2 * ↑Real.pi * I * 3 / 4) = I := by
    have : (-2 * ↑Real.pi * I * 3 / 4 : ℂ) = -(↑Real.pi * I) + -(↑Real.pi / 2 * I) := by ring
    rw [this, Complex.exp_add, Complex.exp_neg, Complex.exp_neg,
      Complex.exp_pi_mul_I, Complex.exp_pi_div_two_mul_I]
    simp
  have h22 : Complex.exp (-2 * ↑Real.pi * I * 2 * 2 / 4) = 1 := by
    have : (-2 * ↑Real.pi * I * 2 * 2 / 4 : ℂ) = 2 * ↑Real.pi * I * (-1 : ℤ) := by push_cast; ring
    rw [this, exp_two_pi_I_mul_int]
  have h32 : Complex.exp (-2 * ↑Real.pi * I * 3 * 2 / 4) = -1 := by
    have : (-2 * ↑Real.pi * I * 3 * 2 / 4 : ℂ) = 2 * ↑Real.pi * I * (-1 : ℤ) + -(↑Real.pi * I) := by
      push_cast; ring
    rw [this, Complex.exp_add, exp_two_pi_I_mul_int, Complex.exp_neg, Complex.exp_pi_mul_I]
    simp
  have h23 : Complex.exp (-2 * ↑Real.pi * I * 2 * 3 / 4) = -1 := by
    convert h32 using 2; ring
  have h33 : Complex.exp (-2 * ↑Real.pi * I * 3 * 3 / 4) = -I := by
    have : (-2 * ↑Real.pi * I * 3 * 3 / 4 : ℂ) =
        2 * ↑Real.pi * I * (-2 : ℤ) + -(↑Real.pi / 2 * I) := by push_cast; ring
    rw [this, Complex.exp_add, exp_two_pi_I_mul_int, Complex.exp_neg, Complex.exp_pi_div_two_mul_I]
    simp
  have hv3 : ((3 : Fin 4) : ℕ) = 3 := rfl
  fin_cases k
  · simp; ring
  · simp only [Fin.val_zero, Fin.val_one, Fin.val_two, hv3, Fin.isValue, Nat.cast_zero,
      Nat.cast_one, Nat.cast_ofNat, mul_zero, zero_div, Complex.exp_zero, mul_one]
    rw [h1, h2, h3]; ring
  · simp only [Fin.val_zero, Fin.val_one, Fin.val_two, hv3, Fin.isValue, Nat.cast_zero,
      Nat.cast_one, Nat.cast_ofNat, mul_zero, zero_mul, zero_div, Complex.exp_zero, mul_one]
    rw [h2, h22, h32]; ring
  · simp only [Fin.val_zero, Fin.val_one, Fin.val_two, hv3, Fin.isValue, Nat.cast_zero,
      Nat.cast_one, Nat.cast_ofNat, mul_zero, zero_mul, zero_div, Complex.exp_zero, mul_one]
    rw [h3, h23, h33]; ring

/-!
## 3. Bluestein's Chirp-Z Identity & Arbitrary-Length DFT / CZT
(`src/dsp/fft.zig`, `src/dsp/advanced.zig`)

Verifies Leo I. Bluestein's 1970 chirp-convolution algorithm
(<https://doi.org/10.1109/TAU.1970.1162132>) and Rabiner-Schafer-Rader's 1969
Chirp-Z Transform (<https://doi.org/10.1109/TAU.1969.1162034>), including the
exact length-`M ≥ 2N - 1` circular convolution wrapping used in `FftPlan.executeRaw`
(`src/dsp/fft.zig`) and `czt` (`src/dsp/advanced.zig`).
-/

/-- Fundamental Bluestein algebraic chirp identity: `n * k = (n^2 + k^2 - (k - n)^2) / 2`. -/
theorem bluestein_exponent_identity (n k : ℝ) :
    n * k = (n ^ 2 + k ^ 2 - (k - n) ^ 2) / 2 := by
  ring

/-- **Bluestein's Exact DFT Theorem**: for all `N ≥ 1`, `x : Fin N → ℂ`, and `k : Fin N`,
    `dft N x k` equals the exact chirp-modulated convolution
    `exp(-πi k^2 / N) * ∑ n, (x[n] * exp(-πi n^2 / N)) * exp(+πi (k - n)^2 / N)`. -/
theorem bluestein_dft_eq (N : ℕ) (hN : 1 ≤ N) (x : Fin N → ℂ) (k : Fin N) :
    dft N x k =
      Complex.exp (-↑Real.pi * I * (k : ℂ) ^ 2 / ↑N) *
        ∑ n : Fin N,
          (x n * Complex.exp (-↑Real.pi * I * (n : ℂ) ^ 2 / ↑N)) *
            Complex.exp (↑Real.pi * I * ((k : ℂ) - (n : ℂ)) ^ 2 / ↑N) := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  dsimp only [dft]
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun n _ => ?_
  have harg : -2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N =
      -↑Real.pi * I * (k : ℂ) ^ 2 / ↑N +
        (-↑Real.pi * I * (n : ℂ) ^ 2 / ↑N +
         ↑Real.pi * I * ((k : ℂ) - (n : ℂ)) ^ 2 / ↑N) := by
    field_simp [hN0]; ring
  rw [harg, Complex.exp_add, Complex.exp_add]
  ring

/-- Exact verification of `FftPlan` Bluestein circular convolution of length `M ≥ 2N - 1`
    (`src/dsp/fft.zig` lines 202-228 & 333-369): zero-padding `a[n] = x[n] * chirp[n]`
    and mirroring `b[d] = b[M - d] = conj(chirp[d])` yields exact `dft N x k` for `k < N`. -/
theorem bluestein_circConv_eq_dft (N M : ℕ) (hN : 1 ≤ N) (hM : 2 * N - 1 ≤ M)
    (x : Fin N → ℂ) (k : Fin N) :
    let chirp : ℕ → ℂ := fun t => Complex.exp (-↑Real.pi * I * (t : ℂ) ^ 2 / ↑N)
    let a : Fin M → ℂ := fun n => if hn : n.val < N then x ⟨n.val, hn⟩ * chirp n.val else 0
    let b : Fin M → ℂ := fun d =>
      if d.val < N then Complex.exp (↑Real.pi * I * (d.val : ℂ) ^ 2 / ↑N)
      else if M - d.val < N then Complex.exp (↑Real.pi * I * ((M - d.val : ℕ) : ℂ) ^ 2 / ↑N)
      else 0
    chirp k.val *
      ∑ n : Fin M, a n * b ⟨(k.val + M - n.val) % M, Nat.mod_lt _ (by omega)⟩ =
      dft N x k := by
  intro chirp a b
  rw [bluestein_dft_eq N hN x k]
  congr 1
  have hNM : N ≤ M := by omega
  let f : ℕ → ℂ := fun n =>
    if hn : n < M then a ⟨n, hn⟩ * b ⟨(k.val + M - n) % M, Nat.mod_lt _ (by omega)⟩ else 0
  have hsplit : ∑ n : Fin M, a n * b ⟨(k.val + M - n.val) % M, Nat.mod_lt _ (by omega)⟩ =
      ∑ n : Fin N,
        a ⟨n.val, lt_of_lt_of_le n.isLt hNM⟩ *
          b ⟨(k.val + M - n.val) % M, Nat.mod_lt _ (by omega)⟩ := by
    have hL : ∑ n : Fin M, a n * b ⟨(k.val + M - n.val) % M, Nat.mod_lt _ (by omega)⟩ =
        ∑ n ∈ Finset.range M, f n := by
      rw [← Fin.sum_univ_eq_sum_range f M]
      refine Finset.sum_congr rfl fun n _ => ?_
      dsimp only [f]
      simp [n.isLt]
    have hR : ∑ n : Fin N,
        a ⟨n.val, lt_of_lt_of_le n.isLt hNM⟩ *
          b ⟨(k.val + M - n.val) % M, Nat.mod_lt _ (by omega)⟩ =
        ∑ n ∈ Finset.range N, f n := by
      rw [← Fin.sum_univ_eq_sum_range f N]
      refine Finset.sum_congr rfl fun n _ => ?_
      dsimp only [f]
      simp [lt_of_lt_of_le n.isLt hNM]
    rw [hL, hR]
    symm
    refine Finset.sum_subset (Finset.range_mono hNM) fun n _ hnN => ?_
    simp only [Finset.mem_range, not_lt] at hnN
    dsimp only [f]
    split_ifs with hnM
    · dsimp only [a]
      have hnot : ¬(n < N) := by omega
      simp [hnot]
    · rfl
  rw [hsplit]
  refine Finset.sum_congr rfl fun n _ => ?_
  dsimp only [a, b, chirp]
  simp only [n.isLt, ↓reduceDIte]
  apply congrArg ((x n * Complex.exp (-↑Real.pi * I * ↑(n : ℕ) ^ 2 / ↑N)) * ·)
  change (if (k.val + M - n.val) % M < N then
      Complex.exp (↑Real.pi * I * (((k.val + M - n.val) % M : ℕ) : ℂ) ^ 2 / ↑N)
    else if M - (k.val + M - n.val) % M < N then
      Complex.exp (↑Real.pi * I * ((M - (k.val + M - n.val) % M : ℕ) : ℂ) ^ 2 / ↑N)
    else 0) =
    Complex.exp (↑Real.pi * I * ((k : ℂ) - (n : ℂ)) ^ 2 / ↑N)
  by_cases hkn : n.val ≤ k.val
  · have hmod : (k.val + M - n.val) % M = k.val - n.val := by
      have h1 : k.val + M - n.val = (k.val - n.val) + M := by omega
      rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    have hlt : k.val - n.val < N := by omega
    rw [hmod]
    simp only [hlt, ↓reduceIte]
    have hsub : ((k.val - n.val : ℕ) : ℂ) = (k : ℂ) - (n : ℂ) := Nat.cast_sub hkn
    rw [hsub]
  · have hmod : (k.val + M - n.val) % M = M - (n.val - k.val) := by
      have h1 : k.val + M - n.val = M - (n.val - k.val) := by omega
      rw [h1, Nat.mod_eq_of_lt (by omega)]
    have hnotlt : ¬(M - (n.val - k.val) < N) := by omega
    have hmir_eq : M - (M - (n.val - k.val)) = n.val - k.val := by omega
    have hmir : n.val - k.val < N := by omega
    rw [hmod]
    simp only [hnotlt, ↓reduceIte, hmir_eq, hmir]
    have hsub : ((n.val - k.val : ℕ) : ℂ) = (n : ℂ) - (k : ℂ) := Nat.cast_sub (by omega)
    rw [hsub]
    congr 1; ring

/-- **General Chirp-Z Transform (`czt`) Bluestein Identity** (`src/dsp/advanced.zig`):
    for arbitrary log-polar contour parameters `aLog, wLog : ℂ`,
    `∑ n, x[n] * exp(-n * aLog) * exp(n * k * wLog)` equals the exact chirp convolution. -/
theorem czt_bluestein_eq (N : ℕ) (x : Fin N → ℂ) (aLog wLog : ℂ) (k : ℕ) :
    ∑ n : Fin N, x n * Complex.exp (-(n : ℂ) * aLog) * Complex.exp ((n : ℂ) * (k : ℂ) * wLog) =
      Complex.exp (((k : ℂ) ^ 2 / 2) * wLog) *
        ∑ n : Fin N,
          (x n * Complex.exp (-(n : ℂ) * aLog) * Complex.exp (((n : ℂ) ^ 2 / 2) * wLog)) *
            Complex.exp (-(((k : ℂ) - (n : ℂ)) ^ 2 / 2) * wLog) := by
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun n _ => ?_
  have harg : (n : ℂ) * (k : ℂ) * wLog =
      ((k : ℂ) ^ 2 / 2) * wLog + (((n : ℂ) ^ 2 / 2) * wLog + -(((k : ℂ) - (n : ℂ)) ^ 2 / 2) * wLog) := by
    ring
  rw [harg, Complex.exp_add, Complex.exp_add]
  ring

/-!
## 4. Real FFT Hermitian Symmetry & `fftShift` / `ifftShift` (`src/dsp/fft.zig`)

Verifies Hermitian conjugate symmetry of real-input DFTs (Sorensen et al. 1987,
<https://doi.org/10.1109/TASSP.1987.1165220>), the even-length `N/2` complex-packing
unpack identity in `RealFftPlan.forward`, and exact `fftShift` / `ifftShift` inversion
for ALL `N : ℕ` (both even and odd).
-/

/-- **Real FFT Hermitian Symmetry Theorem**: for any real signal `x : Fin N → ℝ` (`N ≥ 1`),
    `DFT(x)[(N - k) mod N] = conj(DFT(x)[k])`. -/
theorem dft_real_hermitian (N : ℕ) (hN : 1 ≤ N) (x : Fin N → ℝ) (k : Fin N) :
    dft N (fun n => (x n : ℂ)) ⟨(N - k.val) % N, Nat.mod_lt _ (by omega)⟩ =
      starRingEnd ℂ (dft N (fun n => (x n : ℂ)) k) := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  dsimp only [dft]
  rw [map_sum]
  refine Finset.sum_congr rfl fun n _ => ?_
  rw [map_mul, Complex.conj_ofReal, conj_dft_exp]
  apply congrArg ((x n : ℂ) * ·)
  change Complex.exp (-2 * ↑Real.pi * I * ↑(n : ℕ) * ↑((N - k.val) % N) / ↑N) =
    Complex.exp (2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N)
  by_cases hk0 : k.val = 0
  · simp only [hk0, Nat.sub_zero, Nat.mod_self, Nat.cast_zero, mul_zero, zero_div]
  · have hmod : (N - k.val) % N = N - k.val := Nat.mod_eq_of_lt (by omega)
    rw [hmod, Nat.cast_sub (le_of_lt k.isLt)]
    have harg : -2 * ↑Real.pi * I * ↑(n : ℕ) * ((N : ℂ) - (k : ℂ)) / ↑N =
        2 * ↑Real.pi * I * ↑(n : ℕ) * ↑(k : ℕ) / ↑N + 2 * ↑Real.pi * I * (-(n : ℤ) : ℂ) := by
      push_cast
      field_simp [hN0]
      ring
    rw [harg, Complex.exp_add, ← Int.cast_neg, exp_two_pi_I_mul_int, mul_one]

/-- Exact even-length `RealFftPlan` half-size complex packing identity (`src/dsp/fft.zig`
    lines 852-875): packing real `x : Fin (2*H) → ℝ` into `z[m] = x[2m] + i * x[2m+1]`
    and taking `Z = dft H z` recovers `dft (2*H) x k` via conjugate unpacking. -/
theorem realFft_even_unpack (H : ℕ) (hH : 1 ≤ H) (x : Fin (2 * H) → ℝ)
    (k : Fin (2 * H)) (hk : k.val < H) :
    let z : Fin H → ℂ := fun m =>
      (x ⟨2 * m.val, by omega⟩ : ℂ) + I * (x ⟨2 * m.val + 1, by omega⟩ : ℂ)
    let Z := dft H z
    let zk := Z ⟨k.val, hk⟩
    let zmk := starRingEnd ℂ (Z ⟨(H - k.val) % H, Nat.mod_lt _ (by omega)⟩)
    let even_k := (zk + zmk) / 2
    let odd_k := (-I / 2) * (zk - zmk)
    even_k + odd_k * Complex.exp (-2 * ↑Real.pi * I * ↑(k : ℕ) / ↑(2 * H)) =
      dft (2 * H) (fun n => (x n : ℂ)) k := by
  intro z Z zk zmk even_k odd_k
  let xe : Fin H → ℝ := fun m => x ⟨2 * m.val, by omega⟩
  let xo : Fin H → ℝ := fun m => x ⟨2 * m.val + 1, by omega⟩
  let E := dft H (fun m => (xe m : ℂ))
  let O := dft H (fun m => (xo m : ℂ))
  have hZ : ∀ j : Fin H, Z j = E j + I * O j := by
    intro j
    dsimp only [Z, E, O, dft, z, xe, xo]
    rw [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun m _ => by ring
  have hzk : zk = E ⟨k.val, hk⟩ + I * O ⟨k.val, hk⟩ := hZ ⟨k.val, hk⟩
  have hzmk : zmk = E ⟨k.val, hk⟩ - I * O ⟨k.val, hk⟩ := by
    dsimp only [zmk]
    rw [hZ, map_add, map_mul, Complex.conj_I]
    have hE := dft_real_hermitian H hH xe ⟨k.val, hk⟩
    have hO := dft_real_hermitian H hH xo ⟨k.val, hk⟩
    change starRingEnd ℂ (dft H (fun m => (xe m : ℂ)) ⟨(H - k.val) % H, _⟩) +
      -I * starRingEnd ℂ (dft H (fun m => (xo m : ℂ)) ⟨(H - k.val) % H, _⟩) =
      dft H (fun m => (xe m : ℂ)) ⟨k.val, hk⟩ - I * dft H (fun m => (xo m : ℂ)) ⟨k.val, hk⟩
    rw [hE, hO]
    simp only [starRingEnd_self_apply]
    ring
  have heven : even_k = E ⟨k.val, hk⟩ := by
    dsimp only [even_k]; rw [hzk, hzmk]; ring
  have hodd : odd_k = O ⟨k.val, hk⟩ := by
    dsimp only [odd_k]; rw [hzk, hzmk]
    have hI2 : I * I = -1 := Complex.I_mul_I
    linear_combination (-(O ⟨k.val, hk⟩)) * hI2
  rw [heven, hodd]
  have hct := cooleyTukey_eq_dft 2 H (by omega) hH (fun n => (x n : ℂ)) ⟨0, by omega⟩ ⟨k.val, hk⟩
  have hk_eq : (⟨0 * H + k.val, by omega⟩ : Fin (2 * H)) = k := Fin.ext (by simp)
  rw [hk_eq] at hct
  rw [← hct]
  dsimp only [cooleyTukeyDft, E, O, xe, xo]
  rw [Fin.sum_univ_two]
  simp only [Fin.val_zero, Fin.val_one, Nat.cast_zero, Nat.cast_one,
    mul_zero, zero_mul, zero_div, Complex.exp_zero, mul_one, zero_add]
  have h1 : (fun t : Fin H => (x ⟨2 * t.val, by omega⟩ : ℂ)) =
      (fun t : Fin H => (x ⟨0 + 2 * t.val, by omega⟩ : ℂ)) := by
    funext t; congr 2; apply Fin.ext; dsimp only; omega
  have h2 : (fun t : Fin H => (x ⟨2 * t.val + 1, by omega⟩ : ℂ)) =
      (fun t : Fin H => (x ⟨1 + 2 * t.val, by omega⟩ : ℂ)) := by
    funext t; congr 2; apply Fin.ext; dsimp only; omega
  rw [h1, h2]

/-- Exact `fftShift` matching `src/dsp/fft.zig` (`rotateLeft` by `(N + 1) / 2`):
    works identically for all `N : ℕ` (including `N = 0, 1`, even, and odd). -/
def fftShift {α : Type*} {N : ℕ} (a : Fin N → α) : Fin N → α :=
  fun i => a ⟨(i.val + (N + 1) / 2) % N,
    Nat.mod_lt _ (Nat.pos_of_ne_zero (by rintro rfl; exact Fin.elim0 i))⟩

/-- Exact `ifftShift` matching `src/dsp/fft.zig` (`rotateLeft` by `N / 2`):
    works identically for all `N : ℕ` (including `N = 0, 1`, even, and odd). -/
def ifftShift {α : Type*} {N : ℕ} (a : Fin N → α) : Fin N → α :=
  fun i => a ⟨(i.val + N / 2) % N,
    Nat.mod_lt _ (Nat.pos_of_ne_zero (by rintro rfl; exact Fin.elim0 i))⟩

/-- **`ifftShift (fftShift a) = a`** for ALL `N : ℕ` (even AND odd). -/
theorem ifftShift_fftShift {α : Type*} {N : ℕ} (a : Fin N → α) :
    ifftShift (fftShift a) = a := by
  funext i
  dsimp only [ifftShift, fftShift]
  congr 1
  apply Fin.ext
  dsimp only
  have hsum : N / 2 + (N + 1) / 2 = N := by omega
  rw [Nat.mod_add_mod, add_assoc, hsum, Nat.add_mod_right, Nat.mod_eq_of_lt i.isLt]

/-- **`fftShift (ifftShift a) = a`** for ALL `N : ℕ` (even AND odd). -/
theorem fftShift_ifftShift {α : Type*} {N : ℕ} (a : Fin N → α) :
    fftShift (ifftShift a) = a := by
  funext i
  dsimp only [fftShift, ifftShift]
  congr 1
  apply Fin.ext
  dsimp only
  have hsum : (N + 1) / 2 + N / 2 = N := by omega
  rw [Nat.mod_add_mod, add_assoc, hsum, Nat.add_mod_right, Nat.mod_eq_of_lt i.isLt]

/-!
## 5. Goertzel Recurrence Exact Equivalence (`src/dsp/advanced.zig`)

Verifies Gerald Goertzel's 1958 2nd-order IIR recurrence
(<https://doi.org/10.2307/2308041>) matching `goertzelReal` in `src/dsp/advanced.zig`:
1. Recurrence loop: `s[n] = x[n] + 2 cos(ω) * s[n-1] - s[n-2]` (`s[-1] = s[-2] = 0`).
2. Virtual zero-input step:
   `y[N] = s[N] - exp(-i ω) * s[N-1] = (cos(ω) * s[N-1] - s[N-2]) + i * (sin(ω) * s[N-1])`
   satisfies `y[N] = exp(i N ω) * ∑_{n=0}^{N-1} x[n] * exp(-i ω n)`.
3. Derotation by `exp(-i N ω)`:
   `y[N] * exp(-i N ω) = ∑_{n=0}^{N-1} x[n] * exp(-i ω n)`
   produces the EXACT complex DFT/DTFT (both magnitude AND phase) for ALL
   integer AND fractional normalized frequencies `ω : ℝ` and ALL `N : ℕ`!
4. We also prove the raw `(N - 1)`-step relation `s[N-1] - exp(-i ω) * s[N-2] =
   exp(i ω (N - 1)) * ∑_{n=0}^{N-1} x[n] * exp(-i ω n)` (exact magnitude for all `ω`,
   explaining why `goertzelPowerBatchReal` is phase-invariant).
-/

/-- 2nd-order Goertzel state `(s[N-1], s[N-2])` after processing `x[0], ..., x[N-1]`,
    matching the loop in `goertzelReal` (`src/dsp/advanced.zig` lines 63-69). -/
noncomputable def goertzelRec (x : ℕ → ℂ) (ω : ℝ) : ℕ → ℂ × ℂ
  | 0 => (0, 0)
  | n + 1 =>
    let (s1, s2) := goertzelRec x ω n
    (x n + (2 * Real.cos ω : ℂ) * s1 - s2, s1)

/-- Virtual zero-input step output `y[N] = (cos ω * s1 - s2) + I * (sin ω * s1)`
    matching `y_re, y_im` in `goertzelReal` (`src/dsp/advanced.zig` lines 74-75). -/
noncomputable def goertzelVirtualStep (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) : ℂ :=
  let (s1, s2) := goertzelRec x ω N
  ((Real.cos ω : ℂ) * s1 - s2) + I * ((Real.sin ω : ℂ) * s1)

/-- Exact model of `goertzelReal` in `src/dsp/advanced.zig` (lines 74-79):
    virtual zero-input step derotated by `exp(-I * ω * N)`. -/
noncomputable def goertzelOutput (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) : ℂ :=
  goertzelVirtualStep x ω N * Complex.exp (-I * ↑ω * ↑N)

private lemma goertzelVirtualStep_eq_exp (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) :
    goertzelVirtualStep x ω N =
      Complex.exp (I * ↑ω) * (goertzelRec x ω N).1 - (goertzelRec x ω N).2 := by
  dsimp only [goertzelVirtualStep]
  have heuler : Complex.exp (I * ↑ω) = (Real.cos ω : ℂ) + I * (Real.sin ω : ℂ) := by
    rw [mul_comm I ↑ω, Complex.exp_mul_I]
    simp only [Complex.ofReal_cos, Complex.ofReal_sin]
    ring
  rw [heuler]
  ring

/-- **Master Goertzel Recurrence Theorem** (holds for ALL `N : ℕ`, `ω : ℝ`, `x : ℕ → ℂ`):
    `y[N] = (cos ω * s[N-1] - s[N-2]) + I * (sin ω * s[N-1]) = exp(I * ω * N) * X(ω)`. -/
theorem goertzel_virtualStep_eq (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) :
    goertzelVirtualStep x ω N =
      Complex.exp (I * ↑ω * ↑N) * ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) := by
  rw [goertzelVirtualStep_eq_exp]
  induction N with
  | zero =>
    simp [goertzelRec]
  | succ N ih =>
    set s1 := (goertzelRec x ω N).1
    set s2 := (goertzelRec x ω N).2
    have hrec1 : (goertzelRec x ω (N + 1)).1 = x N + (2 * Real.cos ω : ℂ) * s1 - s2 := rfl
    have hrec2 : (goertzelRec x ω (N + 1)).2 = s1 := rfl
    rw [hrec1, hrec2]
    have hcos : (2 * Real.cos ω : ℂ) = Complex.exp (I * ↑ω) + Complex.exp (-(I * ↑ω)) := by
      have h := Complex.two_cos (ω : ℂ)
      rw [← Complex.ofReal_cos] at h
      have h1 : (ω : ℂ) * I = I * ↑ω := by ring
      have h2 : -(ω : ℂ) * I = -(I * ↑ω) := by ring
      rw [h1, h2] at h
      simpa using h
    have hinv : Complex.exp (I * ↑ω) * Complex.exp (-(I * ↑ω)) = 1 := by
      rw [← Complex.exp_add, add_neg_cancel, Complex.exp_zero]
    have hstep : Complex.exp (I * ↑ω) * (x N + (2 * Real.cos ω : ℂ) * s1 - s2) - s1 =
        Complex.exp (I * ↑ω) * (x N + (Complex.exp (I * ↑ω) * s1 - s2)) := by
      rw [hcos]
      calc Complex.exp (I * ↑ω) * (x N + (Complex.exp (I * ↑ω) + Complex.exp (-(I * ↑ω))) * s1 - s2) - s1
          = Complex.exp (I * ↑ω) * (x N + (Complex.exp (I * ↑ω) * s1 - s2)) +
              (Complex.exp (I * ↑ω) * Complex.exp (-(I * ↑ω)) - 1) * s1 := by ring
        _ = Complex.exp (I * ↑ω) * (x N + (Complex.exp (I * ↑ω) * s1 - s2)) := by
              rw [hinv, sub_self, zero_mul, add_zero]
    rw [hstep, ih, Fin.sum_univ_castSucc]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [mul_add, mul_add]
    have hterm1 : Complex.exp (I * ↑ω) * x N =
        Complex.exp (I * ↑ω * ↑(N + 1)) * (x N * Complex.exp (-I * ↑ω * ↑N)) := by
      have harg : I * ↑ω * ↑(N + 1) + -I * ↑ω * ↑N = I * ↑ω := by push_cast; ring
      calc Complex.exp (I * ↑ω) * x N
          = Complex.exp (I * ↑ω * ↑(N + 1) + -I * ↑ω * ↑N) * x N := by rw [harg]
        _ = Complex.exp (I * ↑ω * ↑(N + 1)) * Complex.exp (-I * ↑ω * ↑N) * x N := by
            rw [Complex.exp_add]
        _ = Complex.exp (I * ↑ω * ↑(N + 1)) * (x N * Complex.exp (-I * ↑ω * ↑N)) := by ring
    have hterm2 : Complex.exp (I * ↑ω) * (Complex.exp (I * ↑ω * ↑N) *
          ∑ i : Fin N, x i * Complex.exp (-I * ↑ω * ↑(i : ℕ))) =
        Complex.exp (I * ↑ω * ↑(N + 1)) *
          ∑ i : Fin N, x i * Complex.exp (-I * ↑ω * ↑(i : ℕ)) := by
      rw [← mul_assoc, ← Complex.exp_add]
      congr 2; push_cast; ring
    rw [hterm1, hterm2, add_comm]

/-- **Exact Goertzel DTFT Equivalence Theorem** (`goertzelReal` in `src/dsp/advanced.zig`):
    for ALL `N : ℕ`, ALL signals `x`, and ALL real frequencies `ω : ℝ` (both integer
    DFT bins AND arbitrary fractional frequencies), `goertzelOutput x ω N` equals the
    EXACT complex DTFT `∑ n : Fin N, x[n] * exp(-I * ω * n)`! -/
theorem goertzelOutput_eq_dtft (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) :
    goertzelOutput x ω N = ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) := by
  dsimp only [goertzelOutput]
  rw [goertzel_virtualStep_eq]
  have hcancel : Complex.exp (I * ↑ω * ↑N) * Complex.exp (-I * ↑ω * ↑N) = 1 := by
    rw [← Complex.exp_add]
    have h0 : I * ↑ω * ↑N + -I * ↑ω * ↑N = 0 := by ring
    rw [h0, Complex.exp_zero]
  calc Complex.exp (I * ↑ω * ↑N) * (∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ))) *
        Complex.exp (-I * ↑ω * ↑N)
      = (Complex.exp (I * ↑ω * ↑N) * Complex.exp (-I * ↑ω * ↑N)) *
        ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) := by ring
    _ = ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) := by rw [hcancel, one_mul]

/-- **Exact Integer-Bin Goertzel DFT Theorem**: at any DFT bin `ω = 2π k / N`, both
    `goertzelOutput` and the undederotated `goertzelVirtualStep` equal `dft N x k`! -/
theorem goertzelOutput_eq_dft (N : ℕ) (hN : 1 ≤ N) (x : Fin N → ℂ) (k : Fin N) :
    let ω : ℝ := 2 * Real.pi * (k : ℝ) / (N : ℝ)
    let xExt : ℕ → ℂ := fun n => if hn : n < N then x ⟨n, hn⟩ else 0
    goertzelOutput xExt ω N = dft N x k ∧ goertzelVirtualStep xExt ω N = dft N x k := by
  intro ω xExt
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  have hsum : ∑ n : Fin N, xExt n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) = dft N x k := by
    dsimp only [dft, xExt, ω]
    refine Finset.sum_congr rfl fun n _ => ?_
    simp only [n.isLt, ↓reduceDIte]
    congr 2; push_cast; field_simp [hN0]
  constructor
  · rw [goertzelOutput_eq_dtft, hsum]
  · rw [goertzel_virtualStep_eq, hsum]
    have hphase : Complex.exp (I * ↑ω * ↑N) = 1 := by
      have harg : I * (ω : ℂ) * (N : ℂ) = 2 * ↑Real.pi * I * (k : ℂ) := by
        dsimp only [ω]; push_cast; field_simp [hN0]
      rw [harg]
      exact exp_two_pi_I_mul_nat k.val
    rw [hphase, one_mul]

/-- Exact `(N - 1)`-step relation `s[N-1] - exp(-I * ω) * s[N-2] = exp(I * ω * (N - 1)) * X(ω)`
    (showing unit-modulus phase shift `exp(I * ω * (N - 1))` before the virtual zero step). -/
theorem goertzel_step_before_virtual (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) (hN : 1 ≤ N) :
    (goertzelRec x ω N).1 - Complex.exp (-I * ↑ω) * (goertzelRec x ω N).2 =
      Complex.exp (I * ↑ω * ↑(N - 1)) * ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) := by
  have hm := goertzel_virtualStep_eq x ω N
  rw [goertzelVirtualStep_eq_exp] at hm
  have hmul := congrArg (fun z => Complex.exp (-I * ↑ω) * z) hm
  have hlhs : Complex.exp (-I * ↑ω) *
      (Complex.exp (I * ↑ω) * (goertzelRec x ω N).1 - (goertzelRec x ω N).2) =
      (goertzelRec x ω N).1 - Complex.exp (-I * ↑ω) * (goertzelRec x ω N).2 := by
    rw [mul_sub, ← mul_assoc, ← Complex.exp_add]
    have h0 : -I * ↑ω + I * ↑ω = 0 := by ring
    rw [h0, Complex.exp_zero, one_mul]
  have hrhs : Complex.exp (-I * ↑ω) * (Complex.exp (I * ↑ω * ↑N) *
        ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ))) =
      Complex.exp (I * ↑ω * ↑(N - 1)) *
        ∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ)) := by
    rw [← mul_assoc, ← Complex.exp_add]
    congr 2
    have hsub : ((N - 1 : ℕ) : ℂ) = (N : ℂ) - 1 := Nat.cast_sub hN
    rw [hsub]; ring
  rw [hlhs, hrhs] at hmul
  exact hmul

/-- Magnitude invariance of `s[N-1] - exp(-I * ω) * s[N-2]`. -/
theorem goertzel_norm_eq (x : ℕ → ℂ) (ω : ℝ) (N : ℕ) (hN : 1 ≤ N) :
    ‖(goertzelRec x ω N).1 - Complex.exp (-I * ↑ω) * (goertzelRec x ω N).2‖ =
      ‖∑ n : Fin N, x n * Complex.exp (-I * ↑ω * ↑(n : ℕ))‖ := by
  rw [goertzel_step_before_virtual x ω N hN, norm_mul]
  have hunit : ‖Complex.exp (I * ↑ω * ↑(N - 1))‖ = 1 := by
    have harg : I * (ω : ℂ) * ((N - 1 : ℕ) : ℂ) = I * ↑(ω * ((N - 1 : ℕ) : ℝ)) := by
      push_cast; ring
    rw [harg, Complex.norm_exp_I_mul_ofReal]
  rw [hunit, one_mul]

/-!
## 6. Sliding DFT Exact Update Theorem (`src/dsp/advanced.zig`)

Verifies Jacobsen & Lyons's Sliding DFT update (2003,
<https://doi.org/10.1109/MSP.2003.1184347>; 2004,
<https://doi.org/10.1109/MSP.2004.1516381>) as implemented in `SlidingDft.step`
(`src/dsp/advanced.zig`), proving both the general damped recurrence for arbitrary
damping factor `r : ℂ` AND the undamped exact DFT specialization `r = 1`.
-/

/-- 1-sample shifted sliding window: drops `w[0]`, shifts `w[1..N-1]` left, appends `x_new`. -/
def shiftWindow {N : ℕ} (w : Fin N → ℂ) (x_new : ℂ) : Fin N → ℂ :=
  fun j => if h : j.val + 1 < N then w ⟨j.val + 1, h⟩ else x_new

/-- Exponentially damped DFT state maintained by `SlidingDft(T)` with damping factor `r`:
    `X_r[k] = ∑_{m=0}^{N-1} w[m] * r^(N - m) * exp(-2πi m k / N)`. -/
noncomputable def dampedDft (N : ℕ) (r : ℂ) (w : Fin N → ℂ) (k : Fin N) : ℂ :=
  ∑ m : Fin N,
    w m * r ^ (N - m.val) * Complex.exp (-2 * ↑Real.pi * I * ↑(m : ℕ) * ↑(k : ℕ) / ↑N)

/-- **General Damped Sliding DFT Exact Update Theorem** (`SlidingDft.step` in
    `src/dsp/advanced.zig`): holds identically for ANY `N ≥ 1` and ANY damping `r : ℂ`. -/
theorem slidingDft_damped_update (N : ℕ) (hN : 1 ≤ N) (r : ℂ) (w : Fin N → ℂ)
    (x_new : ℂ) (k : Fin N) :
    (dampedDft N r w k + (x_new - r ^ N * w ⟨0, by omega⟩)) *
      (r * Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) / ↑N)) =
      dampedDft N r (shiftWindow w x_new) k := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
  cases N with
  | zero => omega
  | succ M =>
    dsimp only [dampedDft]
    rw [Fin.sum_univ_succ, Fin.sum_univ_castSucc]
    simp only [Fin.val_zero, Nat.sub_zero, Nat.cast_zero, mul_zero, zero_mul, zero_div,
      Complex.exp_zero, mul_one, Fin.val_succ, Fin.val_castSucc, Fin.val_last]
    have hw0 : (⟨0, by omega⟩ : Fin (M + 1)) = 0 := rfl
    rw [hw0]
    have hcancel :
        w 0 * r ^ (M + 1) +
          (∑ i : Fin M,
            w i.succ * r ^ (M + 1 - (i.val + 1)) *
              Complex.exp (-2 * ↑Real.pi * I * ↑(i.val + 1) * ↑(k : ℕ) / ↑(M + 1))) +
          (x_new - r ^ (M + 1) * w 0) =
        (∑ i : Fin M,
          w i.succ * r ^ (M + 1 - (i.val + 1)) *
            Complex.exp (-2 * ↑Real.pi * I * ↑(i.val + 1) * ↑(k : ℕ) / ↑(M + 1))) + x_new := by
      ring
    rw [hcancel, add_mul, Finset.sum_mul]
    congr 1
    · refine Finset.sum_congr rfl fun i _ => ?_
      dsimp only [shiftWindow]
      have hilt : i.val + 1 < M + 1 := Nat.succ_lt_succ i.isLt
      simp only [Fin.val_castSucc, hilt, ↓reduceDIte]
      have hpow : r ^ (M + 1 - (i.val + 1)) * r = r ^ (M + 1 - i.val) := by
        have h1 : M + 1 - (i.val + 1) + 1 = M + 1 - i.val := by omega
        rw [← pow_succ, h1]
      have hexp :
          Complex.exp (-2 * ↑Real.pi * I * ↑(i.val + 1) * ↑(k : ℕ) / ↑(M + 1)) *
            Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) / ↑(M + 1)) =
          Complex.exp (-2 * ↑Real.pi * I * ↑(i : ℕ) * ↑(k : ℕ) / ↑(M + 1)) := by
        rw [← Complex.exp_add]
        congr 1; push_cast; field_simp [hN0]; ring
      have hwi : w i.succ = w ⟨i.val + 1, hilt⟩ := rfl
      rw [hwi]
      calc w ⟨i.val + 1, hilt⟩ * r ^ (M + 1 - (i.val + 1)) *
            Complex.exp (-2 * ↑Real.pi * I * ↑(i.val + 1) * ↑(k : ℕ) / ↑(M + 1)) *
            (r * Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) / ↑(M + 1)))
          = w ⟨i.val + 1, hilt⟩ * (r ^ (M + 1 - (i.val + 1)) * r) *
            (Complex.exp (-2 * ↑Real.pi * I * ↑(i.val + 1) * ↑(k : ℕ) / ↑(M + 1)) *
             Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) / ↑(M + 1))) := by ring
        _ = w ⟨i.val + 1, hilt⟩ * r ^ (M + 1 - i.val) *
            Complex.exp (-2 * ↑Real.pi * I * ↑(i : ℕ) * ↑(k : ℕ) / ↑(M + 1)) := by
            rw [hpow, hexp]
    · dsimp only [shiftWindow]
      have hnot : ¬(M + 1 < M + 1) := lt_irrefl _
      simp only [Fin.val_last, hnot, ↓reduceDIte]
      have hsub1 : M + 1 - M = 1 := by omega
      rw [hsub1, pow_one, ← mul_assoc]
      apply congrArg ((x_new * r) * ·)
      have harg : 2 * ↑Real.pi * I * ↑(k : ℕ) / ↑(M + 1) =
          -2 * ↑Real.pi * I * ↑M * ↑(k : ℕ) / ↑(M + 1) + 2 * ↑Real.pi * I * (k : ℂ) := by
        push_cast; field_simp [hN0]; ring
      rw [harg, Complex.exp_add, exp_two_pi_I_mul_nat, mul_one]

/-- **Exact Undamped Sliding DFT Update Theorem**: for all `N ≥ 1`,
    `exp(2πi k / N) * (X_prev - x_old + x_new)` equals the EXACT `N`-point DFT of the
    1-sample shifted window! -/
theorem slidingDft_update (N : ℕ) (hN : 1 ≤ N) (w : Fin N → ℂ) (x_new : ℂ) (k : Fin N) :
    Complex.exp (2 * ↑Real.pi * I * ↑(k : ℕ) / ↑N) * (dft N w k - w ⟨0, by omega⟩ + x_new) =
      dft N (shiftWindow w x_new) k := by
  have hd := slidingDft_damped_update N hN 1 w x_new k
  have h1 : ∀ u : Fin N → ℂ, dampedDft N 1 u k = dft N u k := by
    intro u; simp [dampedDft, dft]
  rw [h1, h1, one_pow, one_mul, one_mul] at hd
  rw [← hd]
  ring

/-!
## 7. Haar & General Orthonormal QMF Wavelet DWT ↔ IDWT Exact Perfect Reconstruction
(`src/dsp/advanced.zig`)

Verifies:
1. Direct Haar 2-tap exact reconstruction `idwtHaar (dwtHaar x) = x` and Parseval
   energy conservation (Haar 1910, <https://doi.org/10.1007/BF01456326>).
2. General periodic orthonormal 2-channel QMF wavelet exact reconstruction
   `idwt1d (dwt1d x) = x` and `dwt1d (idwt1d (a, d)) = (a, d)` for ANY even-length
   orthonormal scaling filter `h` with QMF highpass `g_k = (-1)^k h_{L-1-k}`
   (Daubechies 1992, <https://doi.org/10.1137/1.9781611970104>; Mallat 1989,
   <https://doi.org/10.1109/34.192463>), matching `dwt1d` & `idwt1d` in
   `src/dsp/advanced.zig` verbatim, including when filter length `L > N`!
3. Exact orthonormality verification of `HAAR_SCALING_FILTER` and exact-radical
   Daubechies `DB2_SCALING_FILTER`, plus inductive multi-level `dwtMultilevel` /
   `idwtMultilevel` exact reconstruction!
-/

-- 7.1 Direct Haar 2-tap DWT / IDWT

/-- Direct Haar 2-tap DWT (`HAAR_SCALING_FILTER = [1/√2, 1/√2]` in `src/dsp/advanced.zig`). -/
noncomputable def dwtHaar (H : ℕ) (x : Fin (2 * H) → ℝ) : (Fin H → ℝ) × (Fin H → ℝ) :=
  (fun i => (x ⟨2 * i.val, by omega⟩ + x ⟨2 * i.val + 1, by omega⟩) / Real.sqrt 2,
   fun i => (x ⟨2 * i.val, by omega⟩ - x ⟨2 * i.val + 1, by omega⟩) / Real.sqrt 2)

/-- Direct Haar 2-tap IDWT. -/
noncomputable def idwtHaar (H : ℕ) (a d : Fin H → ℝ) : Fin (2 * H) → ℝ :=
  fun n =>
    if n.val % 2 = 0 then (a ⟨n.val / 2, by omega⟩ + d ⟨n.val / 2, by omega⟩) / Real.sqrt 2
    else (a ⟨n.val / 2, by omega⟩ - d ⟨n.val / 2, by omega⟩) / Real.sqrt 2

/-- **Haar 2-Tap Exact Perfect Reconstruction**: `idwtHaar (dwtHaar x) = x`. -/
theorem idwtHaar_dwtHaar (H : ℕ) (x : Fin (2 * H) → ℝ) :
    let p := dwtHaar H x
    idwtHaar H p.1 p.2 = x := by
  have hsq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  have hne : Real.sqrt 2 ≠ 0 := by positivity
  funext n
  dsimp only [dwtHaar, idwtHaar]
  split_ifs with h
  · have hidx : (⟨2 * (n.val / 2), by omega⟩ : Fin (2 * H)) = n := Fin.ext (by dsimp only; omega)
    rw [hidx]
    field_simp [hne]
    rw [hsq]; ring
  · have hidx : (⟨2 * (n.val / 2) + 1, by omega⟩ : Fin (2 * H)) = n := Fin.ext (by dsimp only; omega)
    rw [hidx]
    field_simp [hne]
    rw [hsq]; ring

theorem dwtHaar_idwtHaar (H : ℕ) (a d : Fin H → ℝ) :
    dwtHaar H (idwtHaar H a d) = (a, d) := by
  have hsq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  have hne : Real.sqrt 2 ≠ 0 := by positivity
  ext i <;> dsimp only [dwtHaar, idwtHaar]
  · have h0 : (2 * i.val) % 2 = 0 := by omega
    have h1 : ¬((2 * i.val + 1) % 2 = 0) := by omega
    simp only [h0, h1, ↓reduceIte]
    have hi0 : (⟨2 * i.val / 2, by omega⟩ : Fin H) = i := Fin.ext (by dsimp only; omega)
    have hi1 : (⟨(2 * i.val + 1) / 2, by omega⟩ : Fin H) = i := Fin.ext (by dsimp only; omega)
    rw [hi0, hi1]
    field_simp [hne]
    rw [hsq]; ring
  · have h0 : (2 * i.val) % 2 = 0 := by omega
    have h1 : ¬((2 * i.val + 1) % 2 = 0) := by omega
    simp only [h0, h1, ↓reduceIte]
    have hi0 : (⟨2 * i.val / 2, by omega⟩ : Fin H) = i := Fin.ext (by dsimp only; omega)
    have hi1 : (⟨(2 * i.val + 1) / 2, by omega⟩ : Fin H) = i := Fin.ext (by dsimp only; omega)
    rw [hi0, hi1]
    field_simp [hne]
    rw [hsq]; ring

/-- Haar Parseval energy conservation: `‖a‖² + ‖d‖² = ‖x‖²`. -/
theorem dwtHaar_energy (H : ℕ) (x : Fin (2 * H) → ℝ) :
    let p := dwtHaar H x
    ∑ i : Fin H, p.1 i ^ 2 + ∑ i : Fin H, p.2 i ^ 2 = ∑ n : Fin (2 * H), x n ^ 2 := by
  have hsq : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  have hne : Real.sqrt 2 ≠ 0 := by positivity
  dsimp only [dwtHaar]
  rw [← Finset.sum_add_distrib]
  have hpair : ∀ i : Fin H,
      ((x ⟨2 * i.val, by omega⟩ + x ⟨2 * i.val + 1, by omega⟩) / Real.sqrt 2) ^ 2 +
      ((x ⟨2 * i.val, by omega⟩ - x ⟨2 * i.val + 1, by omega⟩) / Real.sqrt 2) ^ 2 =
      x ⟨2 * i.val, by omega⟩ ^ 2 + x ⟨2 * i.val + 1, by omega⟩ ^ 2 := by
    intro i
    field_simp [hne]
    rw [hsq]; ring
  simp_rw [hpair]
  let e : Fin H ⊕ Fin H ≃ Fin (2 * H) :=
    { toFun := fun s => match s with
        | Sum.inl i => ⟨2 * i.val, by omega⟩
        | Sum.inr i => ⟨2 * i.val + 1, by omega⟩
      invFun := fun n =>
        if n.val % 2 = 0 then Sum.inl ⟨n.val / 2, by omega⟩
        else Sum.inr ⟨n.val / 2, by omega⟩
      left_inv := fun s => by
        cases s with
        | inl i =>
          have h : (2 * i.val) % 2 = 0 := by omega
          simp only [h, ↓reduceIte]
          congr 1; apply Fin.ext; dsimp only; omega
        | inr i =>
          have h : ¬((2 * i.val + 1) % 2 = 0) := by omega
          simp only [h, ↓reduceIte]
          congr 1; apply Fin.ext; dsimp only; omega
      right_inv := fun n => by
        dsimp only
        split_ifs with h
        · apply Fin.ext; dsimp only; omega
        · apply Fin.ext; dsimp only; omega }
  rw [← Equiv.sum_comp e, Fintype.sum_sum_type, ← Finset.sum_add_distrib]
  rfl

-- 7.2 General Periodic Orthonormal 2-Channel QMF Wavelet DWT / IDWT (`dwt1d`, `idwt1d`)

/-- Orthogonal QMF highpass filter matching `src/dsp/advanced.zig` line 373:
    `g[k] = (-1)^k * h[2*M - 1 - k]`. -/
def qmfHighpass {M : ℕ} (h : Fin (2 * M) → ℝ) : Fin (2 * M) → ℝ :=
  fun k => (-1 : ℝ) ^ (k : ℕ) * h ⟨2 * M - 1 - k.val, by omega⟩

/-- Even-shift cross-correlation `∑_{k₁, k₂ : k₂ = k₁ + 2s} f₁[k₁] * f₂[k₂]`
    for even-length FIR filters `f₁, f₂ : Fin (2 * M) → ℝ`. -/
def evenShiftCorr {M : ℕ} (f₁ f₂ : Fin (2 * M) → ℝ) (s : ℤ) : ℝ :=
  ∑ k₁ : Fin (2 * M), ∑ k₂ : Fin (2 * M),
    if (k₂.val : ℤ) = (k₁.val : ℤ) + 2 * s then f₁ k₁ * f₂ k₂ else 0

/-- Orthonormal scaling filter predicate matching `assertOrthonormalScalingFilter` in
    `src/dsp/advanced.zig`: unit energy (`s = 0`) and vanishing even-shift autocorrelation
    (`s ≠ 0`). -/
def IsOrthonormalScalingFilter {M : ℕ} (h : Fin (2 * M) → ℝ) : Prop :=
  ∀ s : ℤ, evenShiftCorr h h s = if s = 0 then 1 else 0

/-- Symmetry of `evenShiftCorr`: reversing the two filters negates the shift `s`. -/
theorem evenShiftCorr_swap {M : ℕ} (f₁ f₂ : Fin (2 * M) → ℝ) (s : ℤ) :
    evenShiftCorr f₁ f₂ s = evenShiftCorr f₂ f₁ (-s) := by
  dsimp only [evenShiftCorr]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k₂ _ => Finset.sum_congr rfl fun k₁ _ => ?_
  split_ifs with h1 h2 h3
  · ring
  · exfalso; omega
  · exfalso; omega
  · rfl

/-- **QMF Highpass Orthonormality**: `qmfHighpass h` preserves even-shift autocorrelation
    (negating `s`), so it is orthonormal whenever `h` is. -/
theorem evenShiftCorr_qmfHighpass {M : ℕ} (h : Fin (2 * M) → ℝ) (s : ℤ) :
    evenShiftCorr (qmfHighpass h) (qmfHighpass h) s = evenShiftCorr h h (-s) := by
  dsimp only [evenShiftCorr, qmfHighpass]
  rw [← Equiv.sum_comp Fin.revPerm]
  refine Finset.sum_congr rfl fun k₁ _ => ?_
  rw [← Equiv.sum_comp Fin.revPerm]
  refine Finset.sum_congr rfl fun k₂ _ => ?_
  simp only [Fin.revPerm_apply, Fin.val_rev]
  have h1 : (⟨2 * M - 1 - (2 * M - (k₁.val + 1)), by omega⟩ : Fin (2 * M)) = k₁ :=
    Fin.ext (by dsimp only; omega)
  have h2 : (⟨2 * M - 1 - (2 * M - (k₂.val + 1)), by omega⟩ : Fin (2 * M)) = k₂ :=
    Fin.ext (by dsimp only; omega)
  rw [h1, h2]
  have hiff : ((2 * M - (k₂.val + 1) : ℕ) : ℤ) = ((2 * M - (k₁.val + 1) : ℕ) : ℤ) + 2 * s ↔
      (k₂.val : ℤ) = (k₁.val : ℤ) + 2 * (-s) := by
    have hk1 := k₁.isLt; have hk2 := k₂.isLt
    omega
  by_cases hc : ((2 * M - (k₂.val + 1) : ℕ) : ℤ) = ((2 * M - (k₁.val + 1) : ℕ) : ℤ) + 2 * s
  · have hc' := hiff.mp hc
    simp only [hc, hc', ↓reduceIte]
    have heven : Even ((2 * M - (k₁.val + 1)) + (2 * M - (k₂.val + 1))) := by
      have hk1 := k₁.isLt; have hk2 := k₂.isLt
      refine ⟨(2 * M - (k₁.val + 1) + (2 * M - (k₂.val + 1))) / 2, ?_⟩
      omega
    have hsign : (-1 : ℝ) ^ (2 * M - (k₁.val + 1)) * (-1 : ℝ) ^ (2 * M - (k₂.val + 1)) = 1 := by
      rw [← pow_add]
      exact Even.neg_one_pow heven
    calc (-1 : ℝ) ^ (2 * M - (k₁.val + 1)) * h k₁ * ((-1 : ℝ) ^ (2 * M - (k₂.val + 1)) * h k₂)
        = ((-1 : ℝ) ^ (2 * M - (k₁.val + 1)) * (-1 : ℝ) ^ (2 * M - (k₂.val + 1))) * (h k₁ * h k₂) := by
          ring
      _ = h k₁ * h k₂ := by rw [hsign, one_mul]
  · have hc' : ¬((k₂.val : ℤ) = (k₁.val : ℤ) + 2 * (-s)) := fun h' => hc (hiff.mpr h')
    simp only [hc, hc', ↓reduceIte]

/-- **QMF Lowpass-Highpass Orthogonality**: for ANY even-length filter `h : Fin (2 * M) → ℝ`
    and ANY integer shift `s : ℤ`, `evenShiftCorr h (qmfHighpass h) s = 0`! -/
theorem evenShiftCorr_low_high {M : ℕ} (h : Fin (2 * M) → ℝ) (s : ℤ) :
    evenShiftCorr h (qmfHighpass h) s = 0 := by
  have hneg : evenShiftCorr h (qmfHighpass h) s = -evenShiftCorr h (qmfHighpass h) s := by
    dsimp only [evenShiftCorr, qmfHighpass]
    conv_lhs => rw [Finset.sum_comm, ← Equiv.sum_comp Fin.revPerm]
    conv_rhs => rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k₁ _ => ?_
    conv_lhs => rw [← Equiv.sum_comp Fin.revPerm]
    conv_rhs => rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k₂ _ => ?_
    simp only [Fin.revPerm_apply, Fin.val_rev]
    have h1 : (⟨2 * M - 1 - (2 * M - (k₁.val + 1)), by omega⟩ : Fin (2 * M)) = k₁ :=
      Fin.ext (by dsimp only; omega)
    rw [h1]
    have hiff : ((2 * M - (k₁.val + 1) : ℕ) : ℤ) = ((2 * M - (k₂.val + 1) : ℕ) : ℤ) + 2 * s ↔
        (k₂.val : ℤ) = (k₁.val : ℤ) + 2 * s := by
      have hk1 := k₁.isLt; have hk2 := k₂.isLt
      omega
    by_cases hc : ((2 * M - (k₁.val + 1) : ℕ) : ℤ) = ((2 * M - (k₂.val + 1) : ℕ) : ℤ) + 2 * s
    · have hc' := hiff.mp hc
      simp only [hc, hc', ↓reduceIte]
      have hodd : Odd ((2 * M - (k₁.val + 1)) + k₂.val) := by
        have hk1 := k₁.isLt; have hk2 := k₂.isLt
        refine ⟨((2 * M - (k₁.val + 1)) + k₂.val) / 2, ?_⟩
        omega
      have hsign : (-1 : ℝ) ^ (2 * M - (k₁.val + 1)) = -((-1 : ℝ) ^ k₂.val) := by
        have hp : (-1 : ℝ) ^ (2 * M - (k₁.val + 1)) * (-1 : ℝ) ^ k₂.val = -1 := by
          rw [← pow_add]; exact Odd.neg_one_pow hodd
        have hsq : (-1 : ℝ) ^ k₂.val * (-1 : ℝ) ^ k₂.val = 1 := by
          rw [← pow_add]; exact Even.neg_one_pow ⟨k₂.val, by ring⟩
        calc (-1 : ℝ) ^ (2 * M - (k₁.val + 1))
            = (-1 : ℝ) ^ (2 * M - (k₁.val + 1)) * ((-1 : ℝ) ^ k₂.val * (-1 : ℝ) ^ k₂.val) := by
              rw [hsq, mul_one]
          _ = ((-1 : ℝ) ^ (2 * M - (k₁.val + 1)) * (-1 : ℝ) ^ k₂.val) * (-1 : ℝ) ^ k₂.val := by
              ring
          _ = -((-1 : ℝ) ^ k₂.val) := by rw [hp]; ring
      have hk2_rev : Fin.rev k₂ = ⟨2 * M - 1 - k₂.val, by omega⟩ := by
        apply Fin.ext; simp only [Fin.val_rev]; omega
      rw [hk2_rev, hsign]
      ring
    · have hc' : ¬((k₂.val : ℤ) = (k₁.val : ℤ) + 2 * s) := fun h' => hc (hiff.mpr h')
      simp only [hc, hc', ↓reduceIte, neg_zero]
  linarith

/-- Single-level periodic orthogonal DWT matching `dwt1d` in `src/dsp/advanced.zig`
    lines 360-381 verbatim. -/
def dwt1d {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ) (x : Fin (2 * H) → ℝ) :
    (Fin H → ℝ) × (Fin H → ℝ) :=
  (fun i => ∑ k : Fin (2 * M),
      x ⟨(2 * i.val + k.val) % (2 * H), Nat.mod_lt _ (by omega)⟩ * h k,
   fun i => ∑ k : Fin (2 * M),
      x ⟨(2 * i.val + k.val) % (2 * H), Nat.mod_lt _ (by omega)⟩ * qmfHighpass h k)

/-- Single-level periodic orthogonal IDWT matching `idwt1d` in `src/dsp/advanced.zig`
    lines 384-401 verbatim. -/
def idwt1d {M H : ℕ} (h : Fin (2 * M) → ℝ) (a d : Fin H → ℝ) :
    Fin (2 * H) → ℝ :=
  fun n =>
    ∑ i : Fin H, ∑ k : Fin (2 * M),
      if (2 * i.val + k.val) % (2 * H) = n.val then
        a i * h k + d i * qmfHighpass h k
      else 0

/-- Analysis matrix `W : Matrix (Fin H ⊕ Fin H) (Fin (2 * H)) ℝ` of `dwt1d`. -/
def dwtMatrix {M H : ℕ} (h : Fin (2 * M) → ℝ) :
    Matrix (Fin H ⊕ Fin H) (Fin (2 * H)) ℝ :=
  fun row n =>
    match row with
    | Sum.inl i => ∑ k : Fin (2 * M), if (2 * i.val + k.val) % (2 * H) = n.val then h k else 0
    | Sum.inr i =>
      ∑ k : Fin (2 * M), if (2 * i.val + k.val) % (2 * H) = n.val then qmfHighpass h k else 0

/-- Periodized inner product of two wrapped filter rows reduces to a finite sum of
    `evenShiftCorr` terms over wrap count `q ∈ [-(M + 1), M + 1]`. -/
private lemma wrapped_row_dot_eq_sum_evenShiftCorr {M H : ℕ} (hH : 1 ≤ H)
    (f₁ f₂ : Fin (2 * M) → ℝ) (i j : Fin H) :
    ∑ n : Fin (2 * H),
      (∑ k₁ : Fin (2 * M), if (2 * i.val + k₁.val) % (2 * H) = n.val then f₁ k₁ else 0) *
      (∑ k₂ : Fin (2 * M), if (2 * j.val + k₂.val) % (2 * H) = n.val then f₂ k₂ else 0) =
    ∑ q ∈ Finset.Icc (-(M : ℤ) - 1) ((M : ℤ) + 1),
      evenShiftCorr f₁ f₂ ((i.val : ℤ) - (j.val : ℤ) + q * (H : ℤ)) := by
  have hcollapse :
      ∑ n : Fin (2 * H),
        (∑ k₁ : Fin (2 * M), if (2 * i.val + k₁.val) % (2 * H) = n.val then f₁ k₁ else 0) *
        (∑ k₂ : Fin (2 * M), if (2 * j.val + k₂.val) % (2 * H) = n.val then f₂ k₂ else 0) =
      ∑ k₁ : Fin (2 * M), ∑ k₂ : Fin (2 * M),
        if (2 * i.val + k₁.val) % (2 * H) = (2 * j.val + k₂.val) % (2 * H) then f₁ k₁ * f₂ k₂
        else 0 := by
    simp_rw [Finset.sum_mul, Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k₁ _ => ?_
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun k₂ _ => ?_
    have hterm : ∀ n : Fin (2 * H),
        (if (2 * i.val + k₁.val) % (2 * H) = n.val then f₁ k₁ else 0) *
        (if (2 * j.val + k₂.val) % (2 * H) = n.val then f₂ k₂ else 0) =
        if n = ⟨(2 * i.val + k₁.val) % (2 * H), Nat.mod_lt _ (by omega)⟩ then
          if (2 * i.val + k₁.val) % (2 * H) = (2 * j.val + k₂.val) % (2 * H) then f₁ k₁ * f₂ k₂
          else 0
        else 0 := by
      intro n
      by_cases hn : n = ⟨(2 * i.val + k₁.val) % (2 * H), Nat.mod_lt _ (by omega)⟩
      · subst hn
        simp only [↓reduceIte]
        split_ifs with h1 h2 h3
        · rfl
        · exfalso; exact h2 h1.symm
        · exfalso; exact h1 h3.symm
        · rw [mul_zero]
      · have h1 : (2 * i.val + k₁.val) % (2 * H) ≠ n.val := fun h => hn (Fin.ext h.symm)
        simp only [hn, h1, ↓reduceIte, zero_mul]
    simp_rw [hterm]
    simp
  rw [hcollapse]
  dsimp only [evenShiftCorr]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k₁ _ => ?_
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k₂ _ => ?_
  by_cases hmod : (2 * i.val + k₁.val) % (2 * H) = (2 * j.val + k₂.val) % (2 * H)
  · simp only [hmod, ↓reduceIte]
    have hdiv : (2 * (H : ℤ)) ∣ ((2 * (i.val : ℤ) + (k₁.val : ℤ)) - (2 * (j.val : ℤ) + (k₂.val : ℤ))) := by
      have hm_z : (2 * (i.val : ℤ) + (k₁.val : ℤ)) % (2 * (H : ℤ)) =
          (2 * (j.val : ℤ) + (k₂.val : ℤ)) % (2 * (H : ℤ)) := by
        have h1 : (((2 * i.val + k₁.val) % (2 * H) : ℕ) : ℤ) =
            (((2 * j.val + k₂.val) % (2 * H) : ℕ) : ℤ) := by exact_mod_cast hmod
        rw [Int.natCast_emod, Int.natCast_emod] at h1
        simpa [Nat.cast_mul, Nat.cast_add] using h1
      have hd1 := Int.mul_ediv_add_emod (2 * (i.val : ℤ) + (k₁.val : ℤ)) (2 * (H : ℤ))
      have hd2 := Int.mul_ediv_add_emod (2 * (j.val : ℤ) + (k₂.val : ℤ)) (2 * (H : ℤ))
      refine ⟨(2 * (i.val : ℤ) + (k₁.val : ℤ)) / (2 * (H : ℤ)) -
              (2 * (j.val : ℤ) + (k₂.val : ℤ)) / (2 * (H : ℤ)), ?_⟩
      linarith
    rcases hdiv with ⟨q0, hq0⟩
    have hq_eq : (k₂.val : ℤ) = (k₁.val : ℤ) + 2 * ((i.val : ℤ) - (j.val : ℤ) + (-q0) * (H : ℤ)) := by
      linarith
    have hq_mem : -q0 ∈ Finset.Icc (-(M : ℤ) - 1) ((M : ℤ) + 1) := by
      rw [Finset.mem_Icc]
      have hk1 : (k₁.val : ℤ) < 2 * (M : ℤ) := by exact_mod_cast k₁.isLt
      have hk2 : (k₂.val : ℤ) < 2 * (M : ℤ) := by exact_mod_cast k₂.isLt
      have hi : (i.val : ℤ) < (H : ℤ) := by exact_mod_cast i.isLt
      have hj : (j.val : ℤ) < (H : ℤ) := by exact_mod_cast j.isLt
      have hH_ge : (1 : ℤ) ≤ (H : ℤ) := by exact_mod_cast hH
      have hbound1 : -(2 * (M : ℤ) + 2 * (H : ℤ)) < 2 * (-q0) * (H : ℤ) := by nlinarith
      have hbound2 : 2 * (-q0) * (H : ℤ) < 2 * (M : ℤ) + 2 * (H : ℤ) := by nlinarith
      constructor <;> nlinarith
    have huniq : ∀ q ∈ Finset.Icc (-(M : ℤ) - 1) ((M : ℤ) + 1),
        ((k₂.val : ℤ) = (k₁.val : ℤ) + 2 * ((i.val : ℤ) - (j.val : ℤ) + q * (H : ℤ))) ↔
          q = -q0 := by
      intro q _
      constructor
      · intro hq
        have hdiff : (q - (-q0)) * (H : ℤ) = 0 := by linarith
        have hH0 : (H : ℤ) ≠ 0 := by omega
        have := mul_eq_zero.mp hdiff |>.resolve_right hH0
        omega
      · rintro rfl; exact hq_eq
    symm
    rw [Finset.sum_eq_single (-q0)]
    · simp only [hq_eq, ↓reduceIte]
    · intro q hq hne
      have hnot : ¬((k₂.val : ℤ) = (k₁.val : ℤ) + 2 * ((i.val : ℤ) - (j.val : ℤ) + q * (H : ℤ))) :=
        fun hc => hne ((huniq q hq).mp hc)
      simp only [hnot, ↓reduceIte]
    · intro hnot; exact absurd hq_mem hnot
  · simp only [hmod, ↓reduceIte]
    symm
    refine Finset.sum_eq_zero fun q _ => ?_
    have hnot : ¬((k₂.val : ℤ) = (k₁.val : ℤ) + 2 * ((i.val : ℤ) - (j.val : ℤ) + q * (H : ℤ))) := by
      intro hq
      apply hmod
      have hdiff : (2 * (i.val : ℤ) + (k₁.val : ℤ)) = (2 * (j.val : ℤ) + (k₂.val : ℤ)) + (-q) * (2 * (H : ℤ)) := by
        linarith
      have hmod_z : (2 * (i.val : ℤ) + (k₁.val : ℤ)) % (2 * (H : ℤ)) =
          (2 * (j.val : ℤ) + (k₂.val : ℤ)) % (2 * (H : ℤ)) := by
        rw [hdiff, Int.add_mul_emod_self_right]
      have hnat : (((2 * i.val + k₁.val) % (2 * H) : ℕ) : ℤ) =
          (((2 * j.val + k₂.val) % (2 * H) : ℕ) : ℤ) := by
        rw [Int.natCast_emod, Int.natCast_emod]
        simpa [Nat.cast_mul, Nat.cast_add] using hmod_z
      exact Int.ofNat.inj hnat
    simp only [hnot, ↓reduceIte]

/-- **Orthogonality of the Periodic QMF DWT Matrix**: `W * Wᵀ = I`. -/
theorem dwtMatrix_mul_transpose {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ)
    (horth : IsOrthonormalScalingFilter h) :
    dwtMatrix (H := H) h * (dwtMatrix (H := H) h).transpose = 1 := by
  ext r1 r2
  rw [Matrix.mul_apply, Matrix.one_apply]
  have hsum_delta : ∀ i j : Fin H,
      ∑ q ∈ Finset.Icc (-(M : ℤ) - 1) ((M : ℤ) + 1),
        (if (i.val : ℤ) - (j.val : ℤ) + q * (H : ℤ) = 0 then (1 : ℝ) else 0) =
      if i = j then 1 else 0 := by
    intro i j
    have hi : (i.val : ℤ) < (H : ℤ) := by exact_mod_cast i.isLt
    have hj : (j.val : ℤ) < (H : ℤ) := by exact_mod_cast j.isLt
    have hi0 : (0 : ℤ) ≤ (i.val : ℤ) := Int.natCast_nonneg _
    have hj0 : (0 : ℤ) ≤ (j.val : ℤ) := Int.natCast_nonneg _
    by_cases hij : i = j
    · subst hij
      simp only [↓reduceIte, sub_self, zero_add]
      rw [Finset.sum_eq_single (0 : ℤ)]
      · simp
      · intro q _ hq0
        have hne : q * (H : ℤ) ≠ 0 := mul_ne_zero hq0 (by omega)
        simp only [hne, ↓reduceIte]
      · intro hnot
        exfalso; apply hnot
        rw [Finset.mem_Icc]; omega
    · simp only [hij, ↓reduceIte]
      refine Finset.sum_eq_zero fun q _ => ?_
      have hne : (i.val : ℤ) - (j.val : ℤ) + q * (H : ℤ) ≠ 0 := by
        intro heq
        have hne_ij : (i.val : ℤ) ≠ (j.val : ℤ) := fun h => hij (Fin.ext (by exact_mod_cast h))
        have hq0 : q = 0 := by nlinarith
        rw [hq0, zero_mul, add_zero] at heq
        omega
      simp only [hne, ↓reduceIte]
  cases r1 with
  | inl i =>
    cases r2 with
    | inl j =>
      simp only [Matrix.transpose_apply, dwtMatrix]
      rw [wrapped_row_dot_eq_sum_evenShiftCorr hH h h i j]
      simp_rw [horth _]
      rw [hsum_delta i j]
      by_cases hij : i = j <;> simp [hij]
    | inr j =>
      simp only [Matrix.transpose_apply, dwtMatrix]
      rw [wrapped_row_dot_eq_sum_evenShiftCorr hH h (qmfHighpass h) i j]
      simp [evenShiftCorr_low_high]
  | inr i =>
    cases r2 with
    | inl j =>
      simp only [Matrix.transpose_apply, dwtMatrix]
      rw [wrapped_row_dot_eq_sum_evenShiftCorr hH (qmfHighpass h) h i j]
      simp_rw [evenShiftCorr_swap (qmfHighpass h) h, evenShiftCorr_low_high]
      simp
    | inr j =>
      simp only [Matrix.transpose_apply, dwtMatrix]
      rw [wrapped_row_dot_eq_sum_evenShiftCorr hH (qmfHighpass h) (qmfHighpass h) i j]
      simp_rw [evenShiftCorr_qmfHighpass, horth _, neg_eq_zero]
      rw [hsum_delta i j]
      by_cases hij : i = j <;> simp [hij]

/-- **Reverse Orthogonality of the Periodic QMF DWT Matrix**: `Wᵀ * W = I`
    (immediately from `W * Wᵀ = I` since `|Fin H ⊕ Fin H| = |Fin (2 * H)|`). -/
theorem dwtMatrix_transpose_mul {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ)
    (horth : IsOrthonormalScalingFilter h) :
    (dwtMatrix (H := H) h).transpose * dwtMatrix (H := H) h = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq (Fin H ⊕ Fin H) (Fin (2 * H)) ℝ
    (by simp; omega)).mp (dwtMatrix_mul_transpose hH h horth)

private lemma sum_wrap_eq_dot {M H : ℕ} (hH : 1 ≤ H) (f : Fin (2 * M) → ℝ)
    (x : Fin (2 * H) → ℝ) (i : Fin H) :
    ∑ k : Fin (2 * M), x ⟨(2 * i.val + k.val) % (2 * H), Nat.mod_lt _ (by omega)⟩ * f k =
      ∑ n : Fin (2 * H),
        (∑ k : Fin (2 * M), if (2 * i.val + k.val) % (2 * H) = n.val then f k else 0) * x n := by
  simp_rw [Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  have hterm : ∀ n : Fin (2 * H),
      (if (2 * i.val + k.val) % (2 * H) = n.val then f k else 0) * x n =
      if n = ⟨(2 * i.val + k.val) % (2 * H), Nat.mod_lt _ (by omega)⟩ then
        x ⟨(2 * i.val + k.val) % (2 * H), Nat.mod_lt _ (by omega)⟩ * f k
      else 0 := by
    intro n
    split_ifs with hn heq hne
    · subst heq; ring
    · exfalso; exact heq (Fin.ext hn.symm)
    · exfalso; exact hn (congrArg Fin.val hne).symm
    · ring
  simp_rw [hterm]
  simp

private lemma dwt1d_eq_mulVec {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ) (x : Fin (2 * H) → ℝ) :
    (dwt1d hH h x).1 = (fun i => (dwtMatrix (H := H) h).mulVec x (Sum.inl i)) ∧
    (dwt1d hH h x).2 = (fun i => (dwtMatrix (H := H) h).mulVec x (Sum.inr i)) := by
  constructor
  · funext i
    exact sum_wrap_eq_dot hH h x i
  · funext i
    exact sum_wrap_eq_dot hH (qmfHighpass h) x i

private lemma idwt1d_eq_mulVec {M H : ℕ} (h : Fin (2 * M) → ℝ) (a d : Fin H → ℝ) :
    idwt1d h a d = (dwtMatrix (H := H) h).transpose.mulVec (Sum.elim a d) := by
  funext n
  dsimp only [idwt1d, Matrix.mulVec, dotProduct, Matrix.transpose_apply, dwtMatrix]
  rw [Fintype.sum_sum_type, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Sum.elim_inl, Sum.elim_inr]
  rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun k _ => ?_
  split_ifs <;> ring

/-- **General Orthonormal QMF Wavelet Perfect Reconstruction Theorem** (`src/dsp/advanced.zig`):
    for ANY even length `2 * H ≥ 2` and ANY orthonormal scaling filter `h` of ANY even
    length `2 * M` (covering `haar`, `db2`, `db4`, `sym4`), `idwt1d (dwt1d x) = x`! -/
theorem idwt1d_dwt1d {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ)
    (horth : IsOrthonormalScalingFilter h) (x : Fin (2 * H) → ℝ) :
    let p := dwt1d hH h x
    idwt1d h p.1 p.2 = x := by
  dsimp only
  have ⟨h1, h2⟩ := dwt1d_eq_mulVec hH h x
  rw [idwt1d_eq_mulVec, h1, h2]
  have helim : Sum.elim (fun i => (dwtMatrix (H := H) h).mulVec x (Sum.inl i))
      (fun i => (dwtMatrix (H := H) h).mulVec x (Sum.inr i)) = (dwtMatrix (H := H) h).mulVec x := by
    funext s; cases s <;> rfl
  rw [helim, Matrix.mulVec_mulVec, dwtMatrix_transpose_mul hH h horth, Matrix.one_mulVec]

/-- **General Orthonormal QMF Reverse Reconstruction Theorem**:
    `dwt1d (idwt1d (a, d)) = (a, d)` for any orthonormal scaling filter `h`. -/
theorem dwt1d_idwt1d {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ)
    (horth : IsOrthonormalScalingFilter h) (a d : Fin H → ℝ) :
    dwt1d hH h (idwt1d h a d) = (a, d) := by
  have ⟨h1, h2⟩ := dwt1d_eq_mulVec hH h (idwt1d h a d)
  ext i
  · rw [h1, idwt1d_eq_mulVec, Matrix.mulVec_mulVec, dwtMatrix_mul_transpose hH h horth,
      Matrix.one_mulVec]
    rfl
  · rw [h2, idwt1d_eq_mulVec, Matrix.mulVec_mulVec, dwtMatrix_mul_transpose hH h horth,
      Matrix.one_mulVec]
    rfl

/-- **General Orthonormal QMF Parseval Energy Conservation**:
    `∑ i, approx[i]^2 + ∑ i, detail[i]^2 = ∑ n, x[n]^2`. -/
theorem dwt1d_energy {M H : ℕ} (hH : 1 ≤ H) (h : Fin (2 * M) → ℝ)
    (horth : IsOrthonormalScalingFilter h) (x : Fin (2 * H) → ℝ) :
    let p := dwt1d hH h x
    ∑ i : Fin H, p.1 i ^ 2 + ∑ i : Fin H, p.2 i ^ 2 = ∑ n : Fin (2 * H), x n ^ 2 := by
  dsimp only
  have ⟨h1, h2⟩ := dwt1d_eq_mulVec hH h x
  rw [h1, h2]
  set y := (dwtMatrix (H := H) h).mulVec x
  have hsum_y : ∑ i : Fin H, y (Sum.inl i) ^ 2 + ∑ i : Fin H, y (Sum.inr i) ^ 2 =
      dotProduct y y := by
    dsimp only [dotProduct]
    rw [Fintype.sum_sum_type]
    congr 1 <;> refine Finset.sum_congr rfl fun i _ => by ring
  have hsum_x : ∑ n : Fin (2 * H), x n ^ 2 = dotProduct x x := by
    dsimp only [dotProduct]
    refine Finset.sum_congr rfl fun n _ => by ring
  rw [hsum_y, hsum_x]
  calc dotProduct ((dwtMatrix (H := H) h).mulVec x) ((dwtMatrix (H := H) h).mulVec x)
      = dotProduct (Matrix.vecMul ((dwtMatrix (H := H) h).mulVec x) (dwtMatrix (H := H) h)) x := by
        rw [Matrix.dotProduct_mulVec]
    _ = dotProduct ((dwtMatrix (H := H) h).transpose.mulVec ((dwtMatrix (H := H) h).mulVec x)) x := by
        rw [Matrix.mulVec_transpose]
    _ = dotProduct (((dwtMatrix (H := H) h).transpose * dwtMatrix (H := H) h).mulVec x) x := by
        rw [Matrix.mulVec_mulVec]
    _ = dotProduct x x := by
        rw [dwtMatrix_transpose_mul hH h horth, Matrix.one_mulVec]

-- 7.3 Exact Orthonormality Proofs for `HAAR_SCALING_FILTER` & Daubechies `DB2_SCALING_FILTER`

/-- Exact Haar scaling filter (`HAAR_SCALING_FILTER` in `src/dsp/advanced.zig`). -/
noncomputable def haarFilter : Fin 2 → ℝ :=
  ![1 / Real.sqrt 2, 1 / Real.sqrt 2]

/-- Exact Daubechies `db2` scaling filter in Zig's exact tap order
    (`DB2_SCALING_FILTER` in `src/dsp/advanced.zig`, Daubechies 1992 Table 6.1). -/
noncomputable def db2Filter : Fin 4 → ℝ :=
  ![(1 - Real.sqrt 3) / (4 * Real.sqrt 2),
    (3 - Real.sqrt 3) / (4 * Real.sqrt 2),
    (3 + Real.sqrt 3) / (4 * Real.sqrt 2),
    (1 + Real.sqrt 3) / (4 * Real.sqrt 2)]

/-- `haarFilter` satisfies `IsOrthonormalScalingFilter` (and `∑ h = √2`). -/
theorem haarFilter_orthonormal :
    IsOrthonormalScalingFilter (M := 1) haarFilter ∧
      ∑ k : Fin 2, haarFilter k = Real.sqrt 2 := by
  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  have hne2 : Real.sqrt 2 ≠ 0 := by positivity
  constructor
  · intro s
    change (∑ k₁ : Fin 2, ∑ k₂ : Fin 2,
      if (k₂.val : ℤ) = (k₁.val : ℤ) + 2 * s then haarFilter k₁ * haarFilter k₂ else 0) =
      if s = 0 then 1 else 0
    simp_rw [Fin.sum_univ_two]
    simp only [Fin.val_zero, Fin.val_one, Nat.cast_zero, Nat.cast_one]
    by_cases hs : s = 0
    · subst hs
      norm_num [haarFilter]
      field_simp [hne2]
      linarith [hsq2]
    · have h00 : ¬((0 : ℤ) = 0 + 2 * s) := by omega
      have h10 : ¬((1 : ℤ) = 0 + 2 * s) := by omega
      have h01 : ¬((0 : ℤ) = 1 + 2 * s) := by omega
      have h11 : ¬((1 : ℤ) = 1 + 2 * s) := by omega
      simp only [hs, h00, h10, h01, h11, ↓reduceIte, add_zero]
  · rw [Fin.sum_univ_two]
    simp only [haarFilter, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp [hne2]
    linarith [hsq2]

/-- Exact Daubechies `db2` scaling filter satisfies `IsOrthonormalScalingFilter` (and `∑ h = √2`),
    so `idwt1d_dwt1d` guarantees exact perfect reconstruction for `db2` at every even length! -/
theorem db2Filter_orthonormal :
    IsOrthonormalScalingFilter (M := 2) db2Filter ∧
      ∑ k : Fin 4, db2Filter k = Real.sqrt 2 := by
  have hsq2 : Real.sqrt 2 ^ 2 = 2 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)
  have hsq3 : Real.sqrt 3 ^ 2 = 3 := Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 3)
  have hne2 : Real.sqrt 2 ≠ 0 := by positivity
  have hv3 : ((3 : Fin 4) : ℕ) = 3 := rfl
  constructor
  · intro s
    change (∑ k₁ : Fin 4, ∑ k₂ : Fin 4,
      if (k₂.val : ℤ) = (k₁.val : ℤ) + 2 * s then db2Filter k₁ * db2Filter k₂ else 0) =
      if s = 0 then 1 else 0
    simp_rw [Fin.sum_univ_four]
    simp only [Fin.val_zero, Fin.val_one, Fin.val_two, hv3, Fin.isValue,
      Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat]
    by_cases hs0 : s = 0
    · subst hs0
      norm_num [db2Filter]
      field_simp [hne2]
      nlinarith [hsq2, hsq3]
    · by_cases hs1 : s = 1
      · subst hs1
        norm_num [db2Filter]
        field_simp [hne2]
        nlinarith [hsq2, hsq3]
      · by_cases hsm1 : s = -1
        · subst hsm1
          norm_num [db2Filter]
          field_simp [hne2]
          nlinarith [hsq2, hsq3]
        · have h00 : ¬((0 : ℤ) = 0 + 2 * s) := by omega
          have h10 : ¬((1 : ℤ) = 0 + 2 * s) := by omega
          have h20 : ¬((2 : ℤ) = 0 + 2 * s) := by omega
          have h30 : ¬((3 : ℤ) = 0 + 2 * s) := by omega
          have h01 : ¬((0 : ℤ) = 1 + 2 * s) := by omega
          have h11 : ¬((1 : ℤ) = 1 + 2 * s) := by omega
          have h21 : ¬((2 : ℤ) = 1 + 2 * s) := by omega
          have h31 : ¬((3 : ℤ) = 1 + 2 * s) := by omega
          have h02 : ¬((0 : ℤ) = 2 + 2 * s) := by omega
          have h12 : ¬((1 : ℤ) = 2 + 2 * s) := by omega
          have h22 : ¬((2 : ℤ) = 2 + 2 * s) := by omega
          have h32 : ¬((3 : ℤ) = 2 + 2 * s) := by omega
          have h03 : ¬((0 : ℤ) = 3 + 2 * s) := by omega
          have h13 : ¬((1 : ℤ) = 3 + 2 * s) := by omega
          have h23 : ¬((2 : ℤ) = 3 + 2 * s) := by omega
          have h33 : ¬((3 : ℤ) = 3 + 2 * s) := by omega
          simp only [hs0, h00, h10, h20, h30, h01, h11, h21, h31,
            h02, h12, h22, h32, h03, h13, h23, h33, ↓reduceIte, add_zero]
  · rw [Fin.sum_univ_four]
    simp only [db2Filter, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    field_simp [hne2]
    nlinarith [hsq2]

-- 7.4 Multi-Level DWT ↔ IDWT Exact Perfect Reconstruction (`dwtMultilevel`, `idwtMultilevel`)

/-- Exact multi-level packed DWT on length `2 ^ levels * base` (`base ≥ 1`), matching
    `dwtMultilevel` in `src/dsp/advanced.zig`. -/
def dwtMultilevel {M : ℕ} (h : Fin (2 * M) → ℝ) :
    (levels base : ℕ) → 1 ≤ base → (Fin (2 ^ levels * base) → ℝ) → Fin (2 ^ levels * base) → ℝ
  | 0, _, _, x => x
  | levels + 1, base, hbase, x =>
    let half := 2 ^ levels * base
    have hhalf : 1 ≤ half := Nat.mul_pos (Nat.two_pow_pos levels) (by omega)
    have hlen : 2 * half = 2 ^ (levels + 1) * base := by
      rw [pow_succ]; ring
    let x' : Fin (2 * half) → ℝ := fun i => x ⟨i.val, by omega⟩
    let (a, d) := dwt1d hhalf h x'
    let aRec := dwtMultilevel h levels base hbase a
    fun idx =>
      if hlt : idx.val < half then aRec ⟨idx.val, hlt⟩
      else d ⟨idx.val - half, by omega⟩

/-- Exact inverse multi-level packed DWT matching `idwtMultilevel` in `src/dsp/advanced.zig`. -/
def idwtMultilevel {M : ℕ} (h : Fin (2 * M) → ℝ) :
    (levels base : ℕ) → 1 ≤ base → (Fin (2 ^ levels * base) → ℝ) → Fin (2 ^ levels * base) → ℝ
  | 0, _, _, y => y
  | levels + 1, base, hbase, y =>
    let half := 2 ^ levels * base
    have hlen : 2 * half = 2 ^ (levels + 1) * base := by
      rw [pow_succ]; ring
    let aPacked : Fin half → ℝ := fun i => y ⟨i.val, by omega⟩
    let d : Fin half → ℝ := fun i => y ⟨half + i.val, by omega⟩
    let a := idwtMultilevel h levels base hbase aPacked
    let recon := idwt1d h a d
    fun idx => recon ⟨idx.val, by omega⟩

/-- **Multi-Level Wavelet Exact Perfect Reconstruction Theorem**:
    for ANY `levels : ℕ`, ANY `base ≥ 1`, and ANY orthonormal QMF scaling filter `h`,
    `idwtMultilevel h levels base (dwtMultilevel h levels base x) = x`! -/
theorem idwtMultilevel_dwtMultilevel {M : ℕ} (h : Fin (2 * M) → ℝ)
    (horth : IsOrthonormalScalingFilter h) (levels base : ℕ) (hbase : 1 ≤ base)
    (x : Fin (2 ^ levels * base) → ℝ) :
    idwtMultilevel h levels base hbase (dwtMultilevel h levels base hbase x) = x := by
  induction levels with
  | zero => rfl
  | succ levels ih =>
    funext idx
    dsimp only [idwtMultilevel, dwtMultilevel]
    set half := 2 ^ levels * base
    have hhalf : 1 ≤ half := Nat.mul_pos (Nat.two_pow_pos levels) (by omega)
    have hlen : 2 * half = 2 ^ (levels + 1) * base := by
      rw [pow_succ]; ring
    let x' : Fin (2 * half) → ℝ := fun i => x ⟨i.val, by omega⟩
    have ha_ext :
        (fun i : Fin half =>
          if hlt : i.val < half then
            dwtMultilevel h levels base hbase (dwt1d hhalf h x').1 ⟨i.val, hlt⟩
          else (dwt1d hhalf h x').2 ⟨i.val - half, by omega⟩) =
        dwtMultilevel h levels base hbase (dwt1d hhalf h x').1 := by
      funext i
      simp only [i.isLt, ↓reduceDIte]
      exact congrArg (dwtMultilevel h levels base hbase (dwt1d hhalf h x').1) (Fin.eta i i.isLt)
    have hd_ext :
        (fun i : Fin half =>
          if hlt : half + i.val < half then
            dwtMultilevel h levels base hbase (dwt1d hhalf h x').1 ⟨half + i.val, hlt⟩
          else (dwt1d hhalf h x').2 ⟨half + i.val - half, by omega⟩) =
        (dwt1d hhalf h x').2 := by
      funext i
      have hnot : ¬(half + i.val < half) := by omega
      simp only [hnot, ↓reduceDIte]
      exact congrArg (dwt1d hhalf h x').2 (Fin.ext (by dsimp only; omega))
    rw [ha_ext, hd_ext, ih (dwt1d hhalf h x').1]
    exact congrFun (idwt1d_dwt1d hhalf h horth x') ⟨idx.val, by omega⟩

end Exact.DspFourier
