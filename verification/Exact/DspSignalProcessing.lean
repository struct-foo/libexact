import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Intervals
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Complex.Arg
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Data.BitVec
import Mathlib.Data.ZMod.Basic
import Mathlib.Tactic

/-!
# Formal Verification of `libexact` DSP Signal Processing Primitives

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying the mathematical correctness
of `libexact`'s digital filtering, convolution, oscillator/chirp synthesis,
multirate resampling / polyphase FFT filter banks (PFB), correlation, sub-bin peak
interpolation, and FM phase discrimination modules:

- `src/dsp/filter.zig`: `FirFilter`, `SymmetricFir`, `HalfBandFir`, `convolveDirect`,
  `convolveFft`, `OverlapAddConvolver`, `OverlapSaveConvolver`, `Biquad`, `DcBlocker`,
  `MovingAverage`, `slidingWindowSum`, `CicDecimator`, `CicInterpolator`
- `src/dsp/osc.zig`: `Nco`, `RecursiveOsc`, `FrequencyOffsetCorrector`, `LinearChirp`
- `src/dsp/resample.zig`: `FARROW_CUBIC_WEIGHTS`, `interpCubicScalar`, `FarrowInterpolator`,
  `PfbChannelizer`, `OversampledPfb`
- `src/dsp/corr.zig`: `correlateValid`, `correlateFull`, `correlateFft`,
  `correlateNormalized`, `parabolicPeak`, `phaseDiff`, `instantaneousFreq`
- `src/dsp/demod.zig`: `FmDiscriminator`

## Authoritative References
- A. V. Oppenheim, R. W. Schafer, and J. R. Buck, *Discrete-Time Signal Processing*,
  3rd ed., Prentice Hall, 2009 (ISBN 978-0131988422).
- F. Mintzer, "On half-band, third-band, and Nth-band FIR filters and their design,"
  *IEEE Trans. ASSP*, vol. 30, no. 5, pp. 734-738, 1982.
  https://doi.org/10.1109/TASSP.1982.1163951
- J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex
  Fourier series," *Math. Comp.*, vol. 19, no. 90, pp. 297-301, 1965.
  https://doi.org/10.1090/S0025-5718-1965-0178586-1
- R. Bristow-Johnson, *Cookbook formulae for audio EQ biquad filter coefficients* (W3C),
  https://www.w3.org/TR/audio-eq-cookbook/
- J. O. Smith III, *Introduction to Digital Filters with Audio Applications*, "DC Blocker,"
  https://ccrma.stanford.edu/~jos/filters/DC_Blocker.html
- R. Yates and R. Lyons, "DC Blocker Algorithms," *IEEE Signal Processing Magazine*,
  vol. 25, no. 2, pp. 132-134, 2008. https://doi.org/10.1109/MSP.2007.914732
- E. B. Hogenauer, "An economical class of digital filters for decimation and
  interpolation," *IEEE Trans. ASSP*, vol. 29, no. 2, pp. 155-162, 1981.
  https://doi.org/10.1109/TASSP.1981.1163535
- J. R. Klauder, A. C. Price, S. Darlington, and W. J. Albersheim, "The theory and
  design of chirp radars," *Bell System Technical Journal*, vol. 39, no. 4, pp. 745-808, 1960.
  https://doi.org/10.1002/j.1538-7305.1960.tb03942.x
- C. W. Farrow, "A continuously variable digital delay element," *Proc. IEEE ISCAS*,
  pp. 2641-2645, 1988. https://doi.org/10.1109/ISCAS.1988.15483
- R. G. Keys, "Cubic convolution interpolation for digital image processing,"
  *IEEE Trans. ASSP*, vol. 29, no. 6, pp. 1153-1160, 1981.
  https://doi.org/10.1109/TASSP.1981.1163711
- E. Catmull and R. Rom, "A class of local interpolating splines," in *Computer Aided
  Geometric Design*, Academic Press, pp. 317-326, 1974.
  https://doi.org/10.1016/B978-0-12-079050-0.50020-5
- P. P. Vaidyanathan, *Multirate Systems and Filter Banks*, Prentice Hall, 1993
  (ISBN 978-0136057185).
- f. j. harris, *Multirate Signal Processing for Communication Systems*, Prentice Hall,
  2004 (ISBN 978-0131465114).
- J. O. Smith III, *Spectral Audio Signal Processing*, "Quadratic Interpolation of
  Spectral Peaks,"
  https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html
- R. G. Lyons, *Understanding Digital Signal Processing*, 3rd ed., Prentice Hall, 2010
  (ISBN 978-0137027415).

All theorems depend strictly on Lean 4 core's standard axioms
(`[propext, Classical.choice, Quot.sound]`) with zero `sorry`, zero `axiom`,
zero `native_decide`, and zero `bv_decide`.
-/

namespace Exact.DspSignalProcessing

open scoped BigOperators
open Finset

/-!
## Section 1: FIR, Symmetric FIR, Antisymmetric FIR & Half-Band FIR (`src/dsp/filter.zig`)

Models `FirFilter`, `SymmetricFir` (`TapSymmetry.symmetric` and
`TapSymmetry.antisymmetric`), and `HalfBandFir` from `src/dsp/filter.zig`.

References:
- Oppenheim, Schafer & Buck, *Discrete-Time Signal Processing* (3rd ed., 2009),
  Ch. 5 & Ch. 7 (Type I-IV generalized linear-phase FIR filters).
- Mintzer (1982), *On half-band, third-band, and Nth-band FIR filters and their design*,
  https://doi.org/10.1109/TASSP.1982.1163951.
-/

section FirFilters

/-- Direct `M`-tap causal FIR filter output at sample index `n : ℤ`:
`∑_{k=0}^{M-1} h[k] * x[n - k]`.
Matches `FirFilter.pushAndDot` in `src/dsp/filter.zig`. -/
def firDirect {R : Type*} [CommRing R] (M : ℕ) (h : ℕ → R) (x : ℤ → R) (n : ℤ) : R :=
  ∑ k ∈ range M, h k * x (n - k)

/-- Folded even-symmetric FIR evaluation matching `SymmetricFir.step`
with `TapSymmetry.symmetric` (`src/dsp/filter.zig`):
`∑_{k < M/2} h[k] * (x[n - k] + x[n - (M - 1 - k)]) + (if M odd then h[M/2] * x[n - M/2] else 0)`. -/
def firSymmetricFolded {R : Type*} [CommRing R] (M : ℕ) (h : ℕ → R) (x : ℤ → R) (n : ℤ) : R :=
  (∑ k ∈ range (M / 2), h k * (x (n - k) + x (n - (M - 1 - k : ℕ)))) +
    if M % 2 = 1 then h (M / 2) * x (n - (M / 2 : ℕ)) else 0

/-- Folded odd-symmetric (antisymmetric) FIR evaluation matching `SymmetricFir.step`
with `TapSymmetry.antisymmetric` (`src/dsp/filter.zig`):
`∑_{k < M/2} h[k] * (x[n - k] - x[n - (M - 1 - k)])` (center tap omitted when `M` is odd). -/
def firAntisymmetricFolded {R : Type*} [CommRing R] (M : ℕ) (h : ℕ → R) (x : ℤ → R) (n : ℤ) : R :=
  ∑ k ∈ range (M / 2), h k * (x (n - k) - x (n - (M - 1 - k : ℕ)))

/-- Sparse Half-Band FIR evaluation matching `HalfBandFir.evalCurrent` (`src/dsp/filter.zig`)
for filter length `N = 4*K - 1` (`K ≥ 1`, center `c = 2*K - 1`), evaluating only the
center tap and the `K` odd-offset symmetric pairs `c ± (2*i + 1)`. -/
def firHalfBand {R : Type*} [CommRing R] (K : ℕ) (h : ℕ → R) (x : ℤ → R) (n : ℤ) : R :=
  let c : ℕ := 2 * K - 1
  h c * x (n - c) +
    ∑ i ∈ range K,
      h (c - (2 * i + 1)) * (x (n - (c - (2 * i + 1) : ℕ)) + x (n - (c + (2 * i + 1) : ℕ)))

/-- Helper: folding any finite sum `∑_{k < M} f k` into outer pairs `(k, M - 1 - k)`
for `k < M / 2` plus the middle element `f (M / 2)` when `M` is odd. -/
lemma sum_range_pair_split {R : Type*} [AddCommMonoid R] (M : ℕ) (f : ℕ → R) :
    ∑ k ∈ range M, f k =
      (∑ k ∈ range (M / 2), (f k + f (M - 1 - k))) +
        if M % 2 = 1 then f (M / 2) else 0 := by
  have hsplit : ∀ m : ℕ,
      ∑ k ∈ range (2 * m), f k = ∑ k ∈ range m, (f k + f (2 * m - 1 - k)) := by
    intro m
    have h1 : ∑ k ∈ range (2 * m), f k =
        ∑ k ∈ range m, f k + ∑ k ∈ Ico m (2 * m), f k := by
      rw [← sum_range_add_sum_Ico f (show m ≤ 2 * m by omega)]
    rw [h1, sum_add_distrib]
    congr 1
    refine sum_nbij' (fun k => 2 * m - 1 - k) (fun j => 2 * m - 1 - j) ?_ ?_ ?_ ?_ ?_
    · intro k hk; simp only [mem_Ico, mem_range] at hk ⊢; omega
    · intro j hj; simp only [mem_range, mem_Ico] at hj ⊢; omega
    · intro k hk; simp only [mem_Ico] at hk; omega
    · intro j hj; simp only [mem_range] at hj; omega
    · intro k hk; simp only [mem_Ico] at hk; congr 1; omega
  rcases Nat.even_or_odd' M with ⟨m, rfl | rfl⟩
  · have hdiv : 2 * m / 2 = m := by omega
    have hmod : 2 * m % 2 ≠ 1 := by omega
    simp only [hdiv, hmod, ↓reduceIte, add_zero]
    exact hsplit m
  · have hdiv : (2 * m + 1) / 2 = m := by omega
    have hmod : (2 * m + 1) % 2 = 1 := by omega
    simp only [hdiv, hmod, ↓reduceIte]
    have h1 : ∑ k ∈ range (2 * m + 1), f k =
        (∑ k ∈ range m, f k + f m) + ∑ k ∈ Ico (m + 1) (2 * m + 1), f k := by
      have ha := sum_range_add_sum_Ico f (show m + 1 ≤ 2 * m + 1 by omega)
      rw [sum_range_succ] at ha
      exact ha.symm
    rw [h1, sum_add_distrib]
    have h2 : ∑ k ∈ Ico (m + 1) (2 * m + 1), f k = ∑ k ∈ range m, f (2 * m + 1 - 1 - k) := by
      refine sum_nbij' (fun k => 2 * m - k) (fun j => 2 * m - j) ?_ ?_ ?_ ?_ ?_
      · intro k hk; simp only [mem_Ico, mem_range] at hk ⊢; omega
      · intro j hj; simp only [mem_range, mem_Ico] at hj ⊢; omega
      · intro k hk; simp only [mem_Ico] at hk; omega
      · intro j hj; simp only [mem_range] at hj; omega
      · intro k hk; simp only [mem_Ico] at hk; congr 1; omega
    rw [h2]
    abel

/-- **Symmetric FIR Folding Equality** (`SymmetricFir` with `.symmetric` in `src/dsp/filter.zig`):
When `h[M - 1 - k] = h[k]` for all `k < M`, folding pairs halves the multiplications and
produces the exact same output as the direct `M`-tap FIR filter for both even and odd `M`. -/
theorem firSymmetricFolded_eq_firDirect {R : Type*} [CommRing R]
    (M : ℕ) (h : ℕ → R) (x : ℤ → R) (n : ℤ)
    (hsym : ∀ k < M, h (M - 1 - k) = h k) :
    firSymmetricFolded M h x n = firDirect M h x n := by
  unfold firSymmetricFolded firDirect
  rw [sum_range_pair_split M (fun k => h k * x (n - k))]
  congr 1
  refine sum_congr rfl fun k hk => ?_
  rw [mem_range] at hk
  have hkM : k < M := by omega
  rw [hsym k hkM, mul_add]

/-- **Antisymmetric FIR Folding Equality** (`SymmetricFir` with `.antisymmetric` in
`src/dsp/filter.zig`): When `h[M - 1 - k] = -h[k]` for all `k < M` and `h[M/2] = 0` for
odd `M`, folded pair-subtraction equals the exact direct `M`-tap FIR filter for both even
and odd `M`. -/
theorem firAntisymmetricFolded_eq_firDirect {R : Type*} [CommRing R]
    (M : ℕ) (h : ℕ → R) (x : ℤ → R) (n : ℤ)
    (hanti : ∀ k < M, h (M - 1 - k) = -h k)
    (hmid : M % 2 = 1 → h (M / 2) = 0) :
    firAntisymmetricFolded M h x n = firDirect M h x n := by
  unfold firAntisymmetricFolded firDirect
  rw [sum_range_pair_split M (fun k => h k * x (n - k))]
  have hmidTerm : (if M % 2 = 1 then h (M / 2) * x (n - (M / 2 : ℕ)) else 0) = 0 := by
    split_ifs with hodd
    · rw [hmid hodd, zero_mul]
    · rfl
  rw [hmidTerm, add_zero]
  refine sum_congr rfl fun k hk => ?_
  rw [mem_range] at hk
  have hkM : k < M := by omega
  rw [hanti k hkM]
  ring

/-- Over `ℝ`, odd-length antisymmetry `h[M - 1 - k] = -h[k]` automatically forces the
center tap `h[M / 2] = 0`. -/
theorem firAntisymmetricFolded_eq_firDirect_real
    (M : ℕ) (h : ℕ → ℝ) (x : ℤ → ℝ) (n : ℤ)
    (hanti : ∀ k < M, h (M - 1 - k) = -h k) :
    firAntisymmetricFolded M h x n = firDirect M h x n := by
  refine firAntisymmetricFolded_eq_firDirect M h x n hanti ?_
  intro hodd
  have hm : M / 2 < M := by omega
  have heq := hanti (M / 2) hm
  have hidx : M - 1 - M / 2 = M / 2 := by omega
  rw [hidx] at heq
  linarith

/-- **Half-Band FIR Zero-Tap Equivalence** (`HalfBandFir` in `src/dsp/filter.zig`):
For length `M = 4*K - 1` (`K ≥ 1`, center `c = 2*K - 1`), when `h` is symmetric
(`h[M - 1 - k] = h[k]`) and every nonzero even offset from the center vanishes
(`h[c ± 2*m] = 0` for `m ≥ 1`), evaluating only the center tap plus the `K` odd-offset
pairs equals the exact full `M`-tap direct FIR filter. -/
theorem firHalfBand_eq_firDirect {R : Type*} [CommRing R]
    (K : ℕ) (hK : 1 ≤ K) (h : ℕ → R) (x : ℤ → R) (n : ℤ)
    (hsym : ∀ k < 4 * K - 1, h (4 * K - 1 - 1 - k) = h k)
    (hzero : ∀ m, 1 ≤ m → 2 * m ≤ 2 * K - 1 →
      h (2 * K - 1 - 2 * m) = 0 ∧ h (2 * K - 1 + 2 * m) = 0) :
    firHalfBand K h x n = firDirect (4 * K - 1) h x n := by
  rw [← firSymmetricFolded_eq_firDirect (4 * K - 1) h x n hsym]
  unfold firHalfBand firSymmetricFolded
  have hdiv : (4 * K - 1) / 2 = 2 * K - 1 := by omega
  have hmod : (4 * K - 1) % 2 = 1 := by omega
  simp only [hdiv, hmod, ↓reduceIte]
  rw [add_comm]
  congr 1
  set g : ℕ → R := fun k => h k * (x (n - k) + x (n - (4 * K - 1 - 1 - k : ℕ)))
  have hg_odd : ∀ k ∈ range (2 * K - 1), k % 2 = 1 → g k = 0 := by
    intro k hk hodd
    rw [mem_range] at hk
    have hm1 : 1 ≤ (2 * K - 1 - k) / 2 := by omega
    have hm2 : 2 * ((2 * K - 1 - k) / 2) ≤ 2 * K - 1 := by omega
    have hidx : 2 * K - 1 - 2 * ((2 * K - 1 - k) / 2) = k := by omega
    have hk0 : h k = 0 := by
      have hz := (hzero ((2 * K - 1 - k) / 2) hm1 hm2).1
      rwa [hidx] at hz
    simp only [g, hk0, zero_mul]
  rw [show ∑ k ∈ range (2 * K - 1), g k =
      ∑ k ∈ (range (2 * K - 1)).filter (fun k => k % 2 = 0), g k by
    symm
    refine sum_subset (filter_subset _ _) fun k hk hnot => ?_
    simp only [mem_filter, not_and] at hnot
    exact hg_odd k hk (by have := hnot hk; omega)]
  symm
  refine sum_nbij' (fun k => K - 1 - k / 2) (fun i => 2 * (K - 1 - i)) ?_ ?_ ?_ ?_ ?_
  · intro k hk; simp only [mem_filter, mem_range] at hk ⊢; omega
  · intro i hi; simp only [mem_range, mem_filter] at hi ⊢; omega
  · intro k hk; simp only [mem_filter, mem_range] at hk; omega
  · intro i hi; simp only [mem_range] at hi; omega
  · intro k hk
    simp only [mem_filter, mem_range] at hk
    have h1 : 2 * K - 1 - (2 * (K - 1 - k / 2) + 1) = k := by omega
    have h2 : 2 * K - 1 + (2 * (K - 1 - k / 2) + 1) = 4 * K - 1 - 1 - k := by omega
    simp only [g, h1, h2]

end FirFilters

/-!
## Section 2: DFT, Circular Convolution Theorem, Linear = Circular, Overlap-Add & Overlap-Save
(`src/dsp/filter.zig`, `src/dsp/fft.zig`)

References:
- Oppenheim, Schafer & Buck, *Discrete-Time Signal Processing* (3rd ed., 2009),
  §8.6.5 (Circular Convolution) & §8.7.3 (Overlap-Add and Overlap-Save Methods).
- Cooley & Tukey (1965), https://doi.org/10.1090/S0025-5718-1965-0178586-1.
-/

section ConvolutionAndDft

/-- Forward `N`-point Discrete Fourier Transform matching `FftPlan.forward` (`src/dsp/fft.zig`):
`dft N x k = ∑_{n : Fin N} x n * exp(-2πi * k * n / N)`. -/
noncomputable def dft (N : ℕ) (x : Fin N → ℂ) (k : Fin N) : ℂ :=
  ∑ n : Fin N, x n * Complex.exp (-2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ))

/-- Normalized inverse `N`-point DFT matching `FftPlan.inverse` (`src/dsp/fft.zig`):
`idft N X n = (1 / N) * ∑_{k : Fin N} X k * exp(+2πi * k * n / N)`. -/
noncomputable def idft (N : ℕ) (X : Fin N → ℂ) (n : Fin N) : ℂ :=
  (N : ℂ)⁻¹ * ∑ k : Fin N, X k *
    Complex.exp (2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ))

/-- Unscaled inverse `N`-point DFT matching `FftPlan.executeUnscaled(..., .inverse)`
(`src/dsp/fft.zig`, used by `PfbChannelizer` and `OversampledPfb` in `src/dsp/resample.zig`). -/
noncomputable def idftUnscaled (N : ℕ) (X : Fin N → ℂ) (k : Fin N) : ℂ :=
  ∑ m : Fin N, X m * Complex.exp (2 * Real.pi * Complex.I * ((k.val * m.val : ℕ) : ℂ) / (N : ℂ))

/-- Modular addition on `Fin N`. -/
def finAdd {N : ℕ} (a b : Fin N) : Fin N :=
  ⟨(a.val + b.val) % N, Nat.mod_lt _ (Fin.pos a)⟩

/-- Modular subtraction on `Fin N`: `(a - b) mod N`. -/
def finSub {N : ℕ} (a b : Fin N) : Fin N :=
  ⟨(a.val + N - b.val) % N, Nat.mod_lt _ (Fin.pos a)⟩

lemma finAdd_comm {N : ℕ} (a b : Fin N) : finAdd a b = finAdd b a := by
  ext; simp [finAdd, add_comm]

lemma finSub_finAdd_cancel {N : ℕ} (a b : Fin N) : finSub (finAdd a b) b = a := by
  ext
  simp only [finSub, finAdd]
  have ha := a.isLt
  have hb := b.isLt
  by_cases hab : a.val + b.val < N
  · rw [Nat.mod_eq_of_lt hab]
    have h1 : a.val + b.val + N - b.val = a.val + N := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt ha]
  · have hsub : (a.val + b.val) % N = a.val + b.val - N := by
      rw [Nat.mod_eq_sub_mod (by omega), Nat.mod_eq_of_lt (by omega)]
    rw [hsub]
    have h1 : a.val + b.val - N + N - b.val = a.val := by omega
    rw [h1, Nat.mod_eq_of_lt ha]

lemma finAdd_finSub_cancel {N : ℕ} (a b : Fin N) : finAdd (finSub a b) b = a := by
  ext
  simp only [finAdd, finSub]
  have ha := a.isLt
  have hb := b.isLt
  have hle : b.val ≤ a.val + N := by omega
  calc
    ((a.val + N - b.val) % N + b.val) % N
      = (a.val + N - b.val + b.val) % N := by rw [Nat.mod_add_mod]
    _ = (a.val + N) % N := by rw [Nat.sub_add_cancel hle]
    _ = a.val % N := Nat.add_mod_right _ _
    _ = a.val := Nat.mod_eq_of_lt ha

lemma finSub_finSub_self {N : ℕ} (n m : Fin N) : finSub n (finSub n m) = m := by
  ext
  simp only [finSub]
  have hn := n.isLt
  have hm := m.isLt
  by_cases hmn : m.val ≤ n.val
  · have h1 : (n.val + N - m.val) % N = n.val - m.val := by
      rw [show n.val + N - m.val = (n.val - m.val) + N by omega,
          Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
    rw [h1]
    have h2 : n.val + N - (n.val - m.val) = m.val + N := by omega
    rw [h2, Nat.add_mod_right, Nat.mod_eq_of_lt hm]
  · have h1 : n.val + N - m.val < N := by omega
    rw [Nat.mod_eq_of_lt h1]
    have h2 : n.val + N - (n.val + N - m.val) = m.val := by omega
    rw [h2, Nat.mod_eq_of_lt hm]

/-- Periodicity of the DFT complex exponential modulo `N` for any integer sign `s : ℤ`:
if `a ≡ b (mod N)` then `exp(s * 2πi * k * a / N) = exp(s * 2πi * k * b / N)`. -/
lemma cexp_dft_int_mod (N : ℕ) (hN : 0 < N) (s : ℤ) (k a b : ℤ)
    (hab : (N : ℤ) ∣ (a - b)) :
    Complex.exp ((s : ℂ) * 2 * Real.pi * Complex.I * (k * a : ℂ) / (N : ℂ)) =
      Complex.exp ((s : ℂ) * 2 * Real.pi * Complex.I * (k * b : ℂ) / (N : ℂ)) := by
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  rcases hab with ⟨q, hq⟩
  have ha : (a : ℂ) = (b : ℂ) + (N : ℂ) * (q : ℂ) := by
    have : a = b + (N : ℤ) * q := by linarith
    exact_mod_cast this
  rw [ha]
  have harg :
      (s : ℂ) * 2 * Real.pi * Complex.I * ((k : ℂ) * ((b : ℂ) + (N : ℂ) * (q : ℂ))) / (N : ℂ) =
        (s : ℂ) * 2 * Real.pi * Complex.I * ((k : ℂ) * (b : ℂ)) / (N : ℂ) +
        ((s * k * q : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
    push_cast
    field_simp [hN0]
  rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- Natural-number specialization of `cexp_dft_int_mod` for the forward DFT kernel (`s = -1`). -/
lemma cexp_neg_dft_mod (N : ℕ) (hN : 0 < N) (k a b : ℕ) (hab : a % N = b % N) :
    Complex.exp (-2 * Real.pi * Complex.I * ((k * a : ℕ) : ℂ) / (N : ℂ)) =
      Complex.exp (-2 * Real.pi * Complex.I * ((k * b : ℕ) : ℂ) / (N : ℂ)) := by
  have hdiv : (N : ℤ) ∣ ((a : ℤ) - (b : ℤ)) := by
    rw [Int.dvd_iff_emod_eq_zero, Int.sub_emod]
    have ha : (a : ℤ) % (N : ℤ) = ((a % N : ℕ) : ℤ) := rfl
    have hb : (b : ℤ) % (N : ℤ) = ((b % N : ℕ) : ℤ) := rfl
    rw [ha, hb, hab, sub_self, Int.zero_emod]
  have h := cexp_dft_int_mod N hN (-1) (k : ℤ) (a : ℤ) (b : ℤ) hdiv
  have hl : ((-1 : ℤ) : ℂ) * 2 * Real.pi * Complex.I * ((k : ℤ) * (a : ℤ) : ℂ) / (N : ℂ) =
      -2 * Real.pi * Complex.I * ((k * a : ℕ) : ℂ) / (N : ℂ) := by push_cast; ring
  have hr : ((-1 : ℤ) : ℂ) * 2 * Real.pi * Complex.I * ((k : ℤ) * (b : ℤ) : ℂ) / (N : ℂ) =
      -2 * Real.pi * Complex.I * ((k * b : ℕ) : ℂ) / (N : ℂ) := by push_cast; ring
  simpa only [hl, hr] using h

/-- Length-`N` circular convolution:
`(circConv N x h) n = ∑_{m : Fin N} x m * h ((n - m) mod N)`. -/
def circConv (N : ℕ) (x h : Fin N → ℂ) (n : Fin N) : ℂ :=
  ∑ m : Fin N, x m * h (finSub n m)

/-- Causal linear convolution of sequences `x h : ℕ → R`:
`(linearConv x h) n = ∑_{m=0}^{n} x m * h (n - m)`.
Matches `convolveDirect(..., .full)` in `src/dsp/filter.zig`. -/
def linearConv {R : Type*} [CommRing R] (x h : ℕ → R) (n : ℕ) : R :=
  ∑ m ∈ range (n + 1), x m * h (n - m)

/-- **Circular Convolution Theorem** (`convolveFft`, `OverlapAddConvolver`, `OverlapSaveConvolver`
in `src/dsp/filter.zig`): The `N`-point DFT maps circular convolution to pointwise multiplication:
`dft N (circConv N x h) k = dft N x k * dft N h k`. -/
theorem dft_circConv (N : ℕ) (x h : Fin N → ℂ) (k : Fin N) :
    dft N (circConv N x h) k = dft N x k * dft N h k := by
  have hN : 0 < N := Fin.pos k
  set e : Fin N → ℂ := fun n =>
    Complex.exp (-2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ))
  change ∑ n : Fin N, (∑ m : Fin N, x m * h (finSub n m)) * e n =
    (∑ m : Fin N, x m * e m) * (∑ r : Fin N, h r * e r)
  calc
    ∑ n : Fin N, (∑ m : Fin N, x m * h (finSub n m)) * e n
        = ∑ n : Fin N, ∑ m : Fin N, x m * h (finSub n m) * e n := by
            simp_rw [sum_mul]
    _ = ∑ m : Fin N, ∑ n : Fin N, x m * h (finSub n m) * e n := sum_comm
    _ = ∑ m : Fin N, ∑ r : Fin N, x m * e m * (h r * e r) := by
          refine sum_congr rfl fun m _ => ?_
          refine sum_nbij' (fun n => finSub n m) (fun r => finAdd r m)
            (fun _ _ => mem_univ _) (fun _ _ => mem_univ _)
            (fun n _ => finAdd_finSub_cancel n m) (fun r _ => finSub_finAdd_cancel r m) ?_
          intro n _
          set r : Fin N := finSub n m
          have hmod : n.val % N = (m.val + r.val) % N := by
            have hre : finAdd r m = n := finAdd_finSub_cancel n m
            have hval : (r.val + m.val) % N = n.val := congrArg Fin.val hre
            rw [Nat.mod_eq_of_lt n.isLt, add_comm, hval]
          have hexp : e n = e m * e r := by
            simp only [e]
            rw [cexp_neg_dft_mod N hN k.val n.val (m.val + r.val) hmod, ← Complex.exp_add]
            congr 1; push_cast; ring
          rw [hexp]
          ring
    _ = (∑ m : Fin N, x m * e m) * (∑ r : Fin N, h r * e r) := by
          simp_rw [← mul_sum, ← sum_mul]

/-- **DFT Inversion Theorem** (`FftPlan.inverse ∘ FftPlan.forward = id` in `src/dsp/fft.zig`):
`idft N (dft N x) n = x n` for all `x : Fin N → ℂ` and `n : Fin N`. -/
theorem idft_dft (N : ℕ) (x : Fin N → ℂ) (n : Fin N) :
    idft N (dft N x) n = x n := by
  have hN : 0 < N := Fin.pos n
  have hN0 : (N : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hN.ne'
  unfold idft dft
  simp_rw [sum_mul]
  rw [sum_comm]
  have hinner : ∀ m : Fin N,
      ∑ k : Fin N,
        x m * Complex.exp (-2 * Real.pi * Complex.I * ((k.val * m.val : ℕ) : ℂ) / (N : ℂ)) *
          Complex.exp (2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ)) =
      if m = n then x m * (N : ℂ) else 0 := by
    intro m
    have hfactor : ∀ k : Fin N,
        x m * Complex.exp (-2 * Real.pi * Complex.I * ((k.val * m.val : ℕ) : ℂ) / (N : ℂ)) *
          Complex.exp (2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ)) =
        x m * (Complex.exp (2 * Real.pi * Complex.I * ((n.val : ℤ) - (m.val : ℤ) : ℂ) / (N : ℂ))) ^ k.val := by
      intro k
      rw [mul_assoc, ← Complex.exp_add, ← Complex.exp_natCast_mul]
      congr 2
      push_cast
      ring
    simp_rw [hfactor, ← mul_sum]
    set ω : ℂ := Complex.exp (2 * Real.pi * Complex.I * ((n.val : ℤ) - (m.val : ℤ) : ℂ) / (N : ℂ))
    have hsum_range : ∑ k : Fin N, ω ^ k.val = ∑ k ∈ range N, ω ^ k :=
      Fin.sum_univ_eq_sum_range (fun k => ω ^ k) N
    rw [hsum_range]
    split_ifs with hmn
    · subst hmn
      have hω1 : ω = 1 := by
        simp only [ω, sub_self, mul_zero, zero_div, Complex.exp_zero]
      simp [hω1]
    · have hωne : ω ≠ 1 := by
        intro h1
        rw [Complex.exp_eq_one_iff] at h1
        rcases h1 with ⟨j, hj⟩
        have h2pi : (2 * Real.pi * Complex.I : ℂ) ≠ 0 := by
          simp [Real.pi_ne_zero, Complex.I_ne_zero]
        have hrat : (((n.val : ℤ) - (m.val : ℤ) : ℤ) : ℂ) = (j : ℂ) * (N : ℂ) := by
          have hmul : (2 * Real.pi * Complex.I) * (((n.val : ℤ) - (m.val : ℤ) : ℂ)) =
              (j : ℂ) * (2 * Real.pi * Complex.I) * (N : ℂ) := by
            have := congrArg (fun z => z * (N : ℂ)) hj
            simpa [div_mul_cancel₀ _ hN0] using this
          have hmul2 : (2 * Real.pi * Complex.I) * (((n.val : ℤ) - (m.val : ℤ) : ℤ) : ℂ) =
              (2 * Real.pi * Complex.I) * ((j : ℂ) * (N : ℂ)) := by
            push_cast at hmul ⊢
            linear_combination hmul
          exact mul_left_cancel₀ h2pi hmul2
        have hint : (n.val : ℤ) - (m.val : ℤ) = j * (N : ℤ) := by
          exact_mod_cast hrat
        have hlt_n : (n.val : ℤ) < (N : ℤ) := by exact_mod_cast n.isLt
        have hlt_m : (m.val : ℤ) < (N : ℤ) := by exact_mod_cast m.isLt
        have hne_val : (n.val : ℤ) ≠ (m.val : ℤ) := fun h => hmn (Fin.ext (by omega)).symm
        rcases lt_trichotomy j 0 with hjneg | rfl | hjpos
        · nlinarith
        · omega
        · nlinarith
      have hωN : ω ^ N = 1 := by
        simp only [ω, ← Complex.exp_natCast_mul]
        have harg : (N : ℂ) * (2 * Real.pi * Complex.I * (((n.val : ℤ) - (m.val : ℤ) : ℂ)) / (N : ℂ)) =
            (((n.val : ℤ) - (m.val : ℤ) : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
          push_cast
          field_simp [hN0]
        rw [harg, Complex.exp_int_mul_two_pi_mul_I]
      rw [geom_sum_eq hωne, hωN, sub_self, zero_div, mul_zero]
  simp_rw [hinner]
  rw [sum_ite_eq' univ n (fun m => x m * (N : ℂ))]
  simp only [mem_univ, ite_true]
  field_simp [hN0]

/-- **FFT Convolution Equality**: `idft N (fun k => dft N x k * dft N h k) = circConv N x h`. -/
theorem idft_mul_dft_eq_circConv (N : ℕ) (x h : Fin N → ℂ) (n : Fin N) :
    idft N (fun k => dft N x k * dft N h k) n = circConv N x h n := by
  have hfun : (fun k => dft N x k * dft N h k) = dft N (circConv N x h) := by
    funext k
    exact (dft_circConv N x h k).symm
  rw [hfun, idft_dft]

/-- **Zero-Padded Linear = Circular Convolution** (`convolveFft` and `OverlapAddConvolver`
in `src/dsp/filter.zig`): When `x` is supported on `< L_x`, `h` is supported on `< L_h`,
and `N ≥ L_x + L_h - 1`, circular convolution of length `N` equals exact linear convolution
`∑_{m=0}^{n} x[m] * h[n - m]` at every index `n : Fin N`. -/
theorem circConv_eq_linearConv_of_zero_padded
    (N L_x L_h : ℕ) (hN : L_x + L_h - 1 ≤ N)
    (x h : ℕ → ℂ)
    (hx : ∀ m, L_x ≤ m → x m = 0)
    (hh : ∀ m, L_h ≤ m → h m = 0)
    (n : Fin N) :
    circConv N (fun m => x m.val) (fun m => h m.val) n = linearConv x h n.val := by
  unfold circConv linearConv
  dsimp only
  have htoRange :
      ∑ m : Fin N, x m.val * h (finSub n m).val =
        ∑ m ∈ range N, x m * h ((n.val + N - m) % N) := by
    simpa [finSub] using Fin.sum_univ_eq_sum_range (fun m => x m * h ((n.val + N - m) % N)) N
  rw [htoRange, ← sum_range_add_sum_Ico _ (show n.val + 1 ≤ N by omega)]
  have hhead :
      ∑ m ∈ range (n.val + 1), x m * h ((n.val + N - m) % N) =
        ∑ m ∈ range (n.val + 1), x m * h (n.val - m) := by
    refine sum_congr rfl fun m hm => ?_
    rw [mem_range] at hm
    have h1 : n.val + N - m = (n.val - m) + N := by omega
    rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]
  have htail : ∑ m ∈ Ico (n.val + 1) N, x m * h ((n.val + N - m) % N) = 0 := by
    refine sum_eq_zero fun m hm => ?_
    rw [mem_Ico] at hm
    have hmod : (n.val + N - m) % N = n.val + N - m := Nat.mod_eq_of_lt (by omega)
    rw [hmod]
    by_cases hmx : L_x ≤ m
    · rw [hx m hmx, zero_mul]
    · have hmh : L_h ≤ n.val + N - m := by omega
      rw [hh _ hmh, mul_zero]
  rw [hhead, htail, add_zero]

/-- **Overlap-Add Linearity Decomposition** (`OverlapAddConvolver` in `src/dsp/filter.zig`):
Decomposing an input stream `x = ∑_{b ∈ B} x_b` into blocks yields
`(∑_b x_b) * h = ∑_b (x_b * h)`. -/
theorem overlapAdd_linearConv_sum {R ι : Type*} [CommRing R]
    (B : Finset ι) (x_blk : ι → ℕ → R) (h : ℕ → R) (n : ℕ) :
    linearConv (fun m => ∑ b ∈ B, x_blk b m) h n =
      ∑ b ∈ B, linearConv (x_blk b) h n := by
  unfold linearConv
  simp_rw [sum_mul]
  rw [sum_comm]

/-- Non-overlapping length-`L` block indicator slice of a signal `x`. -/
def signalBlock {R : Type*} [Zero R] (x : ℕ → R) (L b m : ℕ) : R :=
  if b * L ≤ m ∧ m < (b + 1) * L then x m else 0

/-- Partitioning a signal on `[0, B*L)` into `B` disjoint blocks of length `L` and summing
the block linear convolutions reproduces the exact full linear convolution. -/
theorem overlapAdd_block_partition {R : Type*} [CommRing R]
    (B L : ℕ) (hL : 0 < L) (x h : ℕ → R) (n : ℕ) (hn : n < B * L) :
    linearConv x h n =
      ∑ b ∈ range B, linearConv (signalBlock x L b) h n := by
  rw [← overlapAdd_linearConv_sum]
  unfold linearConv
  refine sum_congr rfl fun m hm => ?_
  rw [mem_range] at hm
  congr 1
  dsimp only
  have hmBL : m < B * L := by omega
  have hdiv : m / L < B := Nat.div_lt_of_lt_mul (by rwa [mul_comm])
  have hsum : ∑ b ∈ range B, signalBlock x L b m = signalBlock x L (m / L) m := by
    rw [sum_eq_single (m / L)]
    · intro b _ hne
      unfold signalBlock
      have hnot : ¬(b * L ≤ m ∧ m < (b + 1) * L) := by
        rintro ⟨h1, h2⟩
        apply hne
        have := Nat.div_eq_of_lt_le h1 (by linarith)
        exact this.symm
      simp only [hnot, ↓reduceIte]
    · intro hnot
      exact absurd (mem_range.mpr hdiv) hnot
  rw [hsum]
  unfold signalBlock
  have hlo : (m / L) * L ≤ m := by
    have := Nat.div_add_mod m L
    rw [mul_comm] at this
    omega
  have hhi : m < (m / L + 1) * L := by
    have := Nat.div_add_mod m L
    have := Nat.mod_lt m hL
    rw [add_mul, one_mul, mul_comm (m / L) L]
    omega
  simp only [hlo, hhi, and_self, ↓reduceIte]

/-- **Overlap-Save Valid-Region Equivalence** (`OverlapSaveConvolver.processBlock` in
`src/dsp/filter.zig`): When `h` has support `< L_h` (`1 ≤ L_h ≤ N`) and `x_win : Fin N → ℂ`
is an arbitrary un-padded block, circular convolution of length `N` at every non-aliased
index `n ≥ L_h - 1` equals the exact causal FIR sum `∑_{k < L_h} h[k] * x_win[n - k]`. -/
theorem overlapSave_valid_region
    (N L_h : ℕ) (hLh : 1 ≤ L_h) (hLN : L_h ≤ N)
    (x_win : Fin N → ℂ) (h : ℕ → ℂ)
    (hh : ∀ k, L_h ≤ k → h k = 0)
    (n : Fin N) (hn : L_h - 1 ≤ n.val) :
    circConv N x_win (fun k => h k.val) n =
      ∑ k ∈ range L_h, h k * x_win ⟨n.val - k, by omega⟩ := by
  unfold circConv
  dsimp only
  have hswap :
      ∑ m : Fin N, x_win m * h (finSub n m).val =
        ∑ k : Fin N, h k.val * x_win (finSub n k) := by
    refine sum_nbij' (fun m => finSub n m) (fun k => finSub n k)
      (fun _ _ => mem_univ _) (fun _ _ => mem_univ _)
      (fun m _ => finSub_finSub_self n m) (fun k _ => finSub_finSub_self n k) ?_
    intro m _
    rw [finSub_finSub_self, mul_comm]
  rw [hswap]
  have htoRange :
      ∑ k : Fin N, h k.val * x_win (finSub n k) =
        ∑ k ∈ range N, if hk : k < N then h k * x_win (finSub n ⟨k, hk⟩) else 0 := by
    have h1 :
        ∑ k : Fin N, h k.val * x_win (finSub n k) =
          ∑ k : Fin N, if hk : k.val < N then h k.val * x_win (finSub n ⟨k.val, hk⟩) else 0 := by
      refine sum_congr rfl fun k _ => ?_
      simp [k.isLt]
    rw [h1]
    exact Fin.sum_univ_eq_sum_range
      (fun k => if hk : k < N then h k * x_win (finSub n ⟨k, hk⟩) else 0) N
  rw [htoRange, ← sum_range_add_sum_Ico _ hLN]
  have hzero : ∑ k ∈ Ico L_h N, (if hk : k < N then h k * x_win (finSub n ⟨k, hk⟩) else 0) = 0 := by
    refine sum_eq_zero fun k hk => ?_
    rw [mem_Ico] at hk
    simp only [hk.2, ↓reduceDIte, hh k hk.1, zero_mul]
  rw [hzero, add_zero]
  refine sum_congr rfl fun k hk => ?_
  rw [mem_range] at hk
  have hkN : k < N := by omega
  simp only [hkN, ↓reduceDIte]
  congr 1
  congr 1
  ext
  simp only [finSub]
  have h1 : n.val + N - k = (n.val - k) + N := by omega
  rw [h1, Nat.add_mod_right, Nat.mod_eq_of_lt (by omega)]

end ConvolutionAndDft

/-!
## Section 3: Biquad Direct Form II Transposed ↔ Direct Form I Equivalence (`src/dsp/filter.zig`)

Models the exact `Biquad.step` recurrence in `src/dsp/filter.zig`:
- `y[n] = b0 * x[n] + s1[n]`
- `s1[n + 1] = b1 * x[n] - a1 * y[n] + s2[n]`
- `s2[n + 1] = b2 * x[n] - a2 * y[n]`

References:
- Oppenheim, Schafer & Buck, *Discrete-Time Signal Processing* (3rd ed., 2009), §6.3-6.4.
- Bristow-Johnson, *Cookbook formulae for audio EQ biquad filter coefficients*,
  https://www.w3.org/TR/audio-eq-cookbook/.
-/

section BiquadEquivalence

/-- Normalized second-order section coefficients matching `BiquadCoeffs` (`src/dsp/filter.zig`). -/
structure BiquadCoeffs (R : Type*) where
  b0 : R
  b1 : R
  b2 : R
  a1 : R
  a2 : R

/-- Internal delay state `(z1, z2)` of `Biquad` (`src/dsp/filter.zig`). -/
structure BiquadState (R : Type*) where
  s1 : R
  s2 : R

/-- Single step of Direct Form II Transposed `Biquad.step` (`src/dsp/filter.zig`). -/
def biquadStep {R : Type*} [CommRing R] (c : BiquadCoeffs R) (st : BiquadState R) (x : R) :
    R × BiquadState R :=
  let y := c.b0 * x + st.s1
  let s1' := c.b1 * x - c.a1 * y + st.s2
  let s2' := c.b2 * x - c.a2 * y
  (y, ⟨s1', s2'⟩)

/-- State sequence `st[n]` of the DF-II-T biquad starting from `st0`. -/
def biquadStateTrace {R : Type*} [CommRing R] (c : BiquadCoeffs R) (st0 : BiquadState R)
    (x : ℕ → R) : ℕ → BiquadState R
  | 0 => st0
  | n + 1 => (biquadStep c (biquadStateTrace c st0 x n) (x n)).2

/-- Output sequence `y[n]` of the DF-II-T biquad starting from `st0`. -/
def biquadOut {R : Type*} [CommRing R] (c : BiquadCoeffs R) (st0 : BiquadState R)
    (x : ℕ → R) (n : ℕ) : R :=
  (biquadStep c (biquadStateTrace c st0 x n) (x n)).1

/-- **Biquad DF-II-T ↔ Direct Form I Equivalence (arbitrary initial state, `n ≥ 2`)**:
For all `n ≥ 2`, the Direct Form II Transposed output satisfies the canonical Direct Form I
second-order difference equation
`y[n] + a1*y[n-1] + a2*y[n-2] = b0*x[n] + b1*x[n-1] + b2*x[n-2]`. -/
theorem biquad_df2t_eq_df1_any_init {R : Type*} [CommRing R]
    (c : BiquadCoeffs R) (st0 : BiquadState R) (x : ℕ → R) (n : ℕ) (hn : 2 ≤ n) :
    biquadOut c st0 x n + c.a1 * biquadOut c st0 x (n - 1) + c.a2 * biquadOut c st0 x (n - 2) =
      c.b0 * x n + c.b1 * x (n - 1) + c.b2 * x (n - 2) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hn
  have h1 : m + 2 - 1 = m + 1 := by omega
  have h2 : m + 2 - 2 = m := by omega
  rw [h1, h2]
  simp only [biquadOut, biquadStateTrace, biquadStep]
  ring

/-- **Biquad DF-II-T ↔ Direct Form I Equivalence (zero initial state `s1[0] = s2[0] = 0`)**:
Matches `Biquad.init` / `Biquad.reset` in `src/dsp/filter.zig`. -/
theorem biquad_df2t_eq_df1 {R : Type*} [CommRing R]
    (c : BiquadCoeffs R) (x : ℕ → R) (n : ℕ) (hn : 2 ≤ n) :
    biquadOut c ⟨0, 0⟩ x n + c.a1 * biquadOut c ⟨0, 0⟩ x (n - 1) +
        c.a2 * biquadOut c ⟨0, 0⟩ x (n - 2) =
      c.b0 * x n + c.b1 * x (n - 1) + c.b2 * x (n - 2) :=
  biquad_df2t_eq_df1_any_init c ⟨0, 0⟩ x n hn

/-- Zero-initial-state boundary equations for `n = 0` and `n = 1` confirming causal DF-I
agreement from the very first sample. -/
theorem biquad_df2t_zero_init_boundary {R : Type*} [CommRing R]
    (c : BiquadCoeffs R) (x : ℕ → R) :
    biquadOut c ⟨0, 0⟩ x 0 = c.b0 * x 0 ∧
      biquadOut c ⟨0, 0⟩ x 1 + c.a1 * biquadOut c ⟨0, 0⟩ x 0 =
        c.b0 * x 1 + c.b1 * x 0 := by
  constructor
  · simp [biquadOut, biquadStateTrace, biquadStep]
  · simp only [biquadOut, biquadStateTrace, biquadStep]
    ring

end BiquadEquivalence

/-!
## Section 4: DC Blocker & Moving Average / Sliding Window Sum (`src/dsp/filter.zig`)

Models `DcBlocker`, `MovingAverage`, and `slidingWindowSum` in `src/dsp/filter.zig`.

References:
- J. O. Smith III, *Introduction to Digital Filters with Audio Applications*, "DC Blocker,"
  https://ccrma.stanford.edu/~jos/filters/DC_Blocker.html.
- R. Yates & R. Lyons (2008), *DC Blocker Algorithms*, IEEE SPM,
  https://doi.org/10.1109/MSP.2007.914732.
-/

section DcBlockerAndSlidingSum

/-- Exact recurrence of `DcBlocker.step` (`src/dsp/filter.zig`) starting from zero state
(`prev_x = 0, prev_y = 0`): `y[0] = x[0]`, `y[n + 1] = x[n + 1] - x[n] + r * y[n]`. -/
def dcBlockerOut (r : ℝ) (x : ℕ → ℝ) : ℕ → ℝ
  | 0 => x 0
  | n + 1 => x (n + 1) - x n + r * dcBlockerOut r x n

/-- Closed-form step response of `DcBlocker` to a constant DC signal `x[n] = c`:
`y[n] = r^n * c`. -/
theorem dcBlocker_const_response (r c : ℝ) (n : ℕ) :
    dcBlockerOut r (fun _ => c) n = r ^ n * c := by
  induction n with
  | zero => simp [dcBlockerOut]
  | succ k ih =>
    simp only [dcBlockerOut, ih, sub_self, zero_add, pow_succ']
    ring

/-- **DC Blocker Steady-State Convergence**: For any pole `|r| < 1` (enforced in
`src/dsp/filter.zig` via `0 ≤ r ≤ DC_BLOCKER_MAX_POLE = 0.999999 < 1`), the response to
any constant DC input `c` converges exponentially to `0`. -/
theorem dcBlocker_dc_tendsto_zero (r c : ℝ) (hr : |r| < 1) :
    Filter.Tendsto (fun n => dcBlockerOut r (fun _ => c) n) Filter.atTop (nhds 0) := by
  simp_rw [dcBlocker_const_response]
  have hpow : Filter.Tendsto (fun n : ℕ => r ^ n) Filter.atTop (nhds 0) :=
    tendsto_pow_atTop_nhds_zero_of_abs_lt_one hr
  simpa using hpow.mul_const c

/-- Complex transfer function `H(z) = (1 - z⁻¹) / (1 - r * z⁻¹)` of `DcBlocker`. -/
noncomputable def dcBlockerH (r : ℝ) (z : ℂ) : ℂ :=
  (1 - z⁻¹) / (1 - (r : ℂ) * z⁻¹)

/-- **DC Blocker Exact DC Null (`H(1) = 0`)**: At DC (`z = 1`),
`H(1) = (1 - 1) / (1 - r) = 0`. -/
theorem dcBlockerH_dc (r : ℝ) : dcBlockerH r 1 = 0 := by
  simp [dcBlockerH]

/-- **DC Blocker Exact Nyquist Gain (`|H(-1)| = 2 / (1 + r)`)**: For `|r| < 1`,
at Nyquist (`z = -1`), `‖H(-1)‖ = 2 / (1 + r)`. -/
theorem dcBlockerH_nyquist (r : ℝ) (hr : |r| < 1) :
    ‖dcBlockerH r (-1)‖ = 2 / (1 + r) := by
  have h1r : 0 < 1 + r := by linarith [(abs_lt.mp hr).1]
  have hval : dcBlockerH r (-1) = ((2 / (1 + r) : ℝ) : ℂ) := by
    unfold dcBlockerH
    have hne : (1 : ℂ) + (r : ℂ) ≠ 0 := by exact_mod_cast h1r.ne'
    push_cast
    field_simp [hne]
    ring
  rw [hval, Complex.norm_real, Real.norm_of_nonneg (by positivity)]

/-- Length-`W` sliding window sum at time `n : ℤ`: `∑_{k=0}^{W-1} x[n - k]`.
Matches `MovingAverage` and `slidingWindowSum` in `src/dsp/filter.zig`. -/
def slidingSum {R : Type*} [CommRing R] (W : ℕ) (x : ℤ → R) (n : ℤ) : R :=
  ∑ k ∈ range W, x (n - k)

/-- **Sliding Window Sum O(1) Update Identity** (`MovingAverage.step` & `slidingWindowSum`
in `src/dsp/filter.zig`):
`∑_{k=0}^{W-1} x[n + 1 - k] = (∑_{k=0}^{W-1} x[n - k]) + x[n + 1] - x[n + 1 - W]`. -/
theorem slidingSum_update {R : Type*} [CommRing R]
    (W : ℕ) (hW : 0 < W) (x : ℤ → R) (n : ℤ) :
    slidingSum W x (n + 1) = slidingSum W x n + x (n + 1) - x (n + 1 - W) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hW.ne'
  unfold slidingSum
  rw [sum_range_succ' (fun k => x (n + 1 - k)) m]
  rw [sum_range_succ (fun k => x (n - k)) m]
  have hshift :
      ∑ k ∈ range m, x (n + 1 - (k + 1 : ℕ)) = ∑ k ∈ range m, x (n - k) := by
    refine sum_congr rfl fun k _ => ?_
    congr 1
    push_cast
    ring
  rw [hshift]
  have hsub0 : x (n + 1 - (0 : ℕ)) = x (n + 1) := by simp
  have hsubm : x (n + 1 - (m + 1 : ℕ)) = x (n - m) := by
    congr 1
    push_cast
    ring
  rw [hsub0, hsubm]
  ring

end DcBlockerAndSlidingSum

/-!
## Section 5: CIC Filter Hogenauer Exactness & Modular Wrap-Around Soundness (`src/dsp/filter.zig`)

Models `CicDecimator` and `CicInterpolator` in `src/dsp/filter.zig`, proving exactness
over ANY commutative ring (including `ℤ`, `ZMod (2^64)`, and `BitVec 64`), exact
cancellation of intermediate two's-complement wrap-around overflows, and exact DC gain
`(R * M)^N`.

References:
- E. B. Hogenauer (1981), *An Economical Class of Digital Filters for Decimation and
  Interpolation*, IEEE Trans. ASSP 29(2):155-162,
  https://doi.org/10.1109/TASSP.1981.1163535.
- R. G. Lyons, *Understanding Digital Signal Processing* (3rd ed., 2010), §10.5.
-/

section CicFilters

/-- Causal running integrator over any additive commutative monoid:
`integrator x n = ∑_{j=0}^{n} x[j]`.
Models `integ.* +%= v` in `CicDecimator.process` (`src/dsp/filter.zig`). -/
def integrator {R : Type*} [AddCommMonoid R] (x : ℕ → R) (n : ℕ) : R :=
  ∑ j ∈ range (n + 1), x j

/-- Causal comb stage with delay `D` over any additive commutative group:
`comb D y n = y[n] - y[n - D]` (with zero-padded history `y[k] = 0` for `k < 0`).
Models `v -%= delayed` in `CicDecimator.process` (`src/dsp/filter.zig`, where `D = R * M`
at the input rate via the Noble identity). -/
def comb {R : Type*} [AddCommGroup R] (D : ℕ) (y : ℕ → R) (n : ℕ) : R :=
  y n - if D ≤ n then y (n - D) else 0

/-- Causal `D`-sample boxcar (moving sum) filter:
`boxcar D x n = ∑_{j = n + 1 - D}^{n} x[j]`. -/
def boxcar {R : Type*} [AddCommMonoid R] (D : ℕ) (x : ℕ → R) (n : ℕ) : R :=
  ∑ j ∈ Ico (n + 1 - D) (n + 1), x j

/-- `N`-stage Cascaded Integrator-Comb operator: `N` cascaded integrators followed by
`N` cascaded combs of delay `D`. -/
def cicStages {R : Type*} [AddCommGroup R] (N D : ℕ) (x : ℕ → R) : ℕ → R :=
  (comb D)^[N] (integrator^[N] x)

/-- **1-Stage CIC Integrator-Comb Boxcar Identity (over any `CommRing R`)**:
`comb D (integrator x) n = boxcar D x n` for all `n : ℕ` (including both the startup
transient `n < D` and steady state `D ≤ n`). -/
theorem cic_one_stage_eq_boxcar {R : Type*} [CommRing R] (D : ℕ) (x : ℕ → R) (n : ℕ) :
    comb D (integrator x) n = boxcar D x n := by
  unfold comb integrator boxcar
  split_ifs with hDn
  · have hle : n + 1 - D ≤ n + 1 := by omega
    have hidx : n - D + 1 = n + 1 - D := by omega
    rw [hidx, ← sum_range_add_sum_Ico x hle]
    abel
  · have hzero : n + 1 - D = 0 := by omega
    rw [sub_zero, hzero, Nat.Ico_zero_eq_range]

/-- Explicit steady-state form (`D ≤ n`): `I[n] - I[n - D] = ∑_{j = n - D + 1}^{n} x[j]`
over any commutative ring `R` (including `ℤ`, `ZMod (2^64)`, and `BitVec 64`). -/
theorem cic_integrator_diff_eq_boxcar {R : Type*} [CommRing R]
    (D : ℕ) (x : ℕ → R) (n : ℕ) (hDn : D ≤ n) :
    integrator x n - integrator x (n - D) = ∑ j ∈ Ico (n - D + 1) (n + 1), x j := by
  have h := cic_one_stage_eq_boxcar D x n
  unfold comb boxcar at h
  simp only [hDn, ↓reduceIte] at h
  have hidx : n + 1 - D = n - D + 1 := by omega
  rwa [hidx] at h

/-- Commutativity of causal integrator and causal comb over any `AddCommGroup R`. -/
lemma integrator_comb_comm {R : Type*} [AddCommGroup R] (D : ℕ) (x : ℕ → R) :
    integrator (comb D x) = comb D (integrator x) := by
  funext n
  unfold integrator comb
  rw [sum_sub_distrib]
  congr 1
  split_ifs with hDn
  · rw [← sum_range_add_sum_Ico _ (show D ≤ n + 1 by omega)]
    have hpre : ∑ j ∈ range D, (if D ≤ j then x (j - D) else 0) = 0 := by
      refine sum_eq_zero fun j hj => ?_
      rw [mem_range] at hj
      have hnot : ¬(D ≤ j) := by omega
      simp only [hnot, ↓reduceIte]
    rw [hpre, zero_add]
    refine sum_nbij' (fun j => j - D) (fun i => i + D) ?_ ?_ ?_ ?_ ?_
    · intro j hj; simp only [mem_Ico, mem_range] at hj ⊢; omega
    · intro i hi; simp only [mem_range, mem_Ico] at hi ⊢; omega
    · intro j hj; simp only [mem_Ico] at hj; omega
    · intro i hi; simp only [mem_range] at hi; omega
    · intro j hj
      rw [mem_Ico] at hj
      simp only [hj.1, ↓reduceIte]
  · refine sum_eq_zero fun j hj => ?_
    rw [mem_range] at hj
    have hnot : ¬(D ≤ j) := by omega
    simp only [hnot, ↓reduceIte]

/-- **`N`-Stage CIC Exactness (Hogenauer 1981) over ANY `CommRing R`**:
Cascading `N` integrators followed by `N` combs of delay `D` equals the `N`-fold
iterated `D`-sample boxcar filter `(boxcar D)^[N] x`. -/
theorem cicStages_eq_iterated_boxcar {R : Type*} [CommRing R] (N D : ℕ) (x : ℕ → R) :
    cicStages N D x = (boxcar D)^[N] x := by
  induction N generalizing x with
  | zero => rfl
  | succ k ih =>
    unfold cicStages
    rw [Function.iterate_succ_apply, Function.iterate_succ_apply]
    have hcomm : ∀ m (y : ℕ → R), comb D (integrator^[m] y) = integrator^[m] (comb D y) := by
      intro m
      induction m with
      | zero => intro _; rfl
      | succ j ihj =>
        intro y
        rw [Function.iterate_succ_apply', Function.iterate_succ_apply',
            ← integrator_comb_comm, ihj]
    rw [hcomm k (integrator x)]
    have hbox : comb D (integrator x) = boxcar D x := by
      funext n
      exact cic_one_stage_eq_boxcar D x n
    rw [hbox]
    simpa [cicStages, Function.iterate_succ_apply] using ih (boxcar D x)

/-- Ring homomorphisms commute with `boxcar` and `cicStages`. -/
lemma boxcar_map {R S : Type*} [CommRing R] [CommRing S] (f : R →+* S) (D : ℕ) (x : ℕ → R) :
    (fun n => f (boxcar D x n)) = boxcar D (fun n => f (x n)) := by
  funext n
  simp [boxcar, map_sum]

lemma iterated_boxcar_map {R S : Type*} [CommRing R] [CommRing S]
    (f : R →+* S) (N D : ℕ) (x : ℕ → R) :
    (fun n => f ((boxcar D)^[N] x n)) = (boxcar D)^[N] (fun n => f (x n)) := by
  induction N generalizing x with
  | zero => rfl
  | succ k ih =>
    simp only [Function.iterate_succ_apply]
    rw [ih (boxcar D x), boxcar_map]

/-- **Bit-Exact `ZMod (2^64)` CIC Congruence**: Evaluating an `N`-stage CIC in wrapping
modulo-`2^64` arithmetic equals the exact integer `N`-fold boxcar sum reduced modulo `2^64`,
regardless of how many times intermediate integrators overflow `2^64`. -/
theorem cic_zmod64_eq_int_boxcar_cast (N D : ℕ) (x : ℕ → ℤ) (n : ℕ) :
    cicStages N D (fun k => (x k : ZMod (2 ^ 64))) n =
      (((boxcar D)^[N] x n : ℤ) : ZMod (2 ^ 64)) := by
  rw [cicStages_eq_iterated_boxcar]
  have h := congrFun (iterated_boxcar_map (Int.castRingHom (ZMod (2 ^ 64))) N D x) n
  exact h.symm

/-- Signed two's-complement `i64` decoding from `ZMod (2^64)` into `[-2^63, 2^63 - 1]`. -/
def zmod64ToSigned (u : ZMod (2 ^ 64)) : ℤ :=
  if u.val < 2 ^ 63 then (u.val : ℤ) else (u.val : ℤ) - 2 ^ 64

/-- Decoding an integer `y ∈ [-2^63, 2^63 - 1]` cast to `ZMod (2^64)` recovers `y` exactly. -/
lemma zmod64ToSigned_intCast (y : ℤ) (hlo : -(2 ^ 63 : ℤ) ≤ y) (hhi : y ≤ 2 ^ 63 - 1) :
    zmod64ToSigned (y : ZMod (2 ^ 64)) = y := by
  unfold zmod64ToSigned
  have hval : ((y : ZMod (2 ^ 64)).val : ℤ) = y % (2 ^ 64 : ℤ) := by
    rw [ZMod.val_intCast]
    norm_cast
  by_cases hy : 0 ≤ y
  · have hmod : y % (2 ^ 64 : ℤ) = y := Int.emod_eq_of_lt hy (by omega)
    have hlt : (y : ZMod (2 ^ 64)).val < 2 ^ 63 := by omega
    simp only [hlt, ↓reduceIte, hval, hmod]
  · have hmod : y % (2 ^ 64 : ℤ) = y + 2 ^ 64 := by
      have h1 : (y + 2 ^ 64) % (2 ^ 64 : ℤ) = y + 2 ^ 64 :=
        Int.emod_eq_of_lt (by omega) (by omega)
      rw [← h1]
      exact (Int.add_emod_right y (2 ^ 64)).symm
    have hge : ¬((y : ZMod (2 ^ 64)).val < 2 ^ 63) := by omega
    simp only [hge, ↓reduceIte, hval, hmod]
    ring

/-- **Hogenauer Two's-Complement Wrap-Around Soundness (`ZMod (2^64)`, `CicDecimator` in
`src/dsp/filter.zig`)**: As long as the true integer `N`-fold boxcar output lies in the
signed `i64` range `[-2^63, 2^63 - 1]`, evaluating all `N` integrators and `N` combs in
wrapping 64-bit modular arithmetic (`ZMod (2^64)`) recovers the EXACT integer boxcar sum,
as intermediate integrator overflows cancel identically! -/
theorem cic_zmod64_wrap_around_soundness (N D : ℕ) (x : ℕ → ℤ) (n : ℕ)
    (hlo : -(2 ^ 63 : ℤ) ≤ (boxcar D)^[N] x n)
    (hhi : (boxcar D)^[N] x n ≤ 2 ^ 63 - 1) :
    zmod64ToSigned (cicStages N D (fun k => (x k : ZMod (2 ^ 64))) n) =
      (boxcar D)^[N] x n := by
  rw [cic_zmod64_eq_int_boxcar_cast]
  exact zmod64ToSigned_intCast _ hlo hhi

/-- **Hogenauer Two's-Complement Wrap-Around Soundness (`BitVec 64`)**: Same exactness
theorem stated directly over Lean 4's 64-bit two's-complement bitvector `BitVec 64`
(exact semantic model of Zig's wrapping `i64` operators `+%=` and `-%=`). -/
theorem cic_bitvec64_wrap_around_soundness (N D : ℕ) (x : ℕ → ℤ) (n : ℕ)
    (hlo : -(2 ^ 63 : ℤ) ≤ (boxcar D)^[N] x n)
    (hhi : (boxcar D)^[N] x n ≤ 2 ^ 63 - 1) :
    (cicStages N D (fun k => (x k : BitVec 64)) n).toInt = (boxcar D)^[N] x n := by
  rw [cicStages_eq_iterated_boxcar]
  have h := congrFun (iterated_boxcar_map (Int.castRingHom (BitVec 64)) N D x) n
  simp only [Int.coe_castRingHom] at h
  rw [← h]
  have hcast : ∀ y : ℤ, (y : BitVec 64) = BitVec.ofInt 64 y := fun y => rfl
  rw [hcast, BitVec.toInt_ofInt]
  exact Int.bmod_eq_of_le (by omega) (by omega)

/-- **CIC Steady-State DC Gain (`CicDecimator.gain()` in `src/dsp/filter.zig`)**:
For `D ≥ 1`, an `N`-stage CIC with delay `D = R * M` fed with constant unit input `1`
has steady-state output `D^N` for all `n ≥ N * (D - 1)`. -/
theorem cic_dc_gain (N D : ℕ) (hD : 1 ≤ D) (n : ℕ) (hn : N * (D - 1) ≤ n) :
    (boxcar D)^[N] (fun _ => (1 : ℤ)) n = (D : ℤ) ^ N := by
  have hgen : ∀ (k : ℕ) (c : ℤ) (x : ℕ → ℤ) (m : ℕ),
      (∀ j, m - k * (D - 1) ≤ j → j ≤ m → x j = c) →
      k * (D - 1) ≤ m →
      (boxcar D)^[k] x m = (D : ℤ) ^ k * c := by
    intro k
    induction k with
    | zero =>
      intro c x m hx _
      simp only [Function.iterate_zero, id_eq, pow_zero, one_mul]
      exact hx m (by omega) le_rfl
    | succ k ih =>
      intro c x m hx hm
      rw [Function.iterate_succ_apply']
      have hmul : (k + 1) * (D - 1) = k * (D - 1) + (D - 1) := by ring
      change ∑ j ∈ Ico (m + 1 - D) (m + 1), (boxcar D)^[k] x j = (D : ℤ) ^ (k + 1) * c
      have hterm : ∀ j ∈ Ico (m + 1 - D) (m + 1), (boxcar D)^[k] x j = (D : ℤ) ^ k * c := by
        intro j hj
        rw [mem_Ico] at hj
        refine ih c x j (fun i hi1 hi2 => hx i ?_ ?_) ?_
        · omega
        · omega
        · omega
      rw [sum_congr rfl hterm, sum_const, Nat.card_Ico]
      have hcard : m + 1 - (m + 1 - D) = D := by omega
      rw [hcard, nsmul_eq_mul, pow_succ']
      ring
  simpa using hgen N 1 (fun _ => (1 : ℤ)) n (fun _ _ _ => rfl) hn

/-- Zero-stuffed unit step stream of interpolation factor `R`: `1` at multiples of `R`, `0` elsewhere. -/
def zeroStuffUnit (R : ℕ) (n : ℕ) : ℤ :=
  if n % R = 0 then 1 else 0

/-- One boxcar of length `R * M` over `zeroStuffUnit R` equals constant `M` for all `n ≥ R * M - 1`. -/
lemma boxcar_zeroStuffUnit (R M n : ℕ) (hR : 1 ≤ R) (hM : 1 ≤ M) (hn : R * M - 1 ≤ n) :
    boxcar (R * M) (zeroStuffUnit R) n = (M : ℤ) := by
  have hRM : 1 ≤ R * M := Nat.mul_le_mul hR hM
  set lo := n + 1 - R * M
  have hlen : n + 1 = lo + R * M := by omega
  change ∑ j ∈ Ico lo (n + 1), zeroStuffUnit R j = (M : ℤ)
  rw [hlen]
  -- Decompose `[lo, lo + R*M)` into `M` contiguous blocks of length `R`, each containing
  -- exactly one multiple of `R`.
  have hblock : ∀ m : ℕ, ∑ j ∈ Ico lo (lo + R * m), zeroStuffUnit R j = (m : ℤ) := by
    intro m
    induction m with
    | zero => simp
    | succ m ih =>
      have hsplit : Ico lo (lo + R * (m + 1)) =
          Ico lo (lo + R * m) ∪ Ico (lo + R * m) (lo + R * m + R) := by
        ext j
        simp only [mem_Ico, mem_union]
        have : R * (m + 1) = R * m + R := by ring
        omega
      have hdisj : Disjoint (Ico lo (lo + R * m)) (Ico (lo + R * m) (lo + R * m + R)) :=
        Ico_disjoint_Ico_consecutive lo (lo + R * m) (lo + R * m + R)
      rw [hsplit, sum_union hdisj, ih]
      -- In any length-R block `[a, a + R)`, there is a unique `j` with `j % R = 0`.
      set a := lo + R * m
      have huniq : ∑ j ∈ Ico a (a + R), zeroStuffUnit R j = 1 := by
        let j0 : ℕ := a + (R - a % R) % R
        have hj0_mem : j0 ∈ Ico a (a + R) := by
          rw [mem_Ico]
          have hlt : (R - a % R) % R < R := Nat.mod_lt _ (by omega)
          omega
        have hj0_mod : j0 % R = 0 := by
          dsimp only [j0]
          by_cases ha0 : a % R = 0
          · rw [ha0, Nat.sub_zero, Nat.mod_self, add_zero]; exact ha0
          · have hlt : a % R < R := Nat.mod_lt _ (by omega)
            have hsub : (R - a % R) % R = R - a % R := Nat.mod_eq_of_lt (by omega)
            rw [hsub, Nat.add_mod, Nat.mod_eq_of_lt (by omega : R - a % R < R)]
            have : a % R + (R - a % R) = R := by omega
            rw [this, Nat.mod_self]
        rw [Finset.sum_eq_single j0]
        · simp [zeroStuffUnit, hj0_mod]
        · intro j hj hne
          rw [mem_Ico] at hj
          unfold zeroStuffUnit
          have hne0 : j % R ≠ 0 := by
            intro hj0
            have hdiff : j / R = j0 / R := by
              have h1 : j = R * (j / R) := by have := Nat.div_add_mod j R; omega
              have h2 : j0 = R * (j0 / R) := by have := Nat.div_add_mod j0 R; omega
              have hlo1 : a ≤ j := hj.1
              have hhi1 : j < a + R := hj.2
              have hlo2 : a ≤ j0 := (mem_Ico.mp hj0_mem).1
              have hhi2 : j0 < a + R := (mem_Ico.mp hj0_mem).2
              by_contra hneq
              rcases lt_or_gt_of_ne hneq with hlt | hgt
              · have : R * (j / R + 1) ≤ R * (j0 / R) := Nat.mul_le_mul_left R hlt
                nlinarith
              · have : R * (j0 / R + 1) ≤ R * (j / R) := Nat.mul_le_mul_left R hgt
                nlinarith
            have h1 : j = R * (j / R) := by have := Nat.div_add_mod j R; omega
            have h2 : j0 = R * (j0 / R) := by have := Nat.div_add_mod j0 R; omega
            exact hne (by rw [h1, h2, hdiff])
          simp [hne0]
        · intro hnot; exact absurd hj0_mem hnot
      rw [huniq]
      push_cast; ring
  exact hblock M

/-- **CIC Interpolator Multirate DC Gain (`CicInterpolator.gain()` in `src/dsp/filter.zig`)**:
For `N ≥ 1`, `R ≥ 1`, `M ≥ 1`, zero-stuffing a constant unit input by `R` and passing through
an `N`-stage CIC interpolator (`N` cascaded boxcars of length `R * M`) produces steady-state
DC gain `(R * M)^(N - 1) * M = (R * M)^N / R` for all `n ≥ N * (R * M - 1)`. -/
theorem cic_interpolator_dc_gain (N R M n : ℕ) (hN : 1 ≤ N) (hR : 1 ≤ R) (hM : 1 ≤ M)
    (hn : N * (R * M - 1) ≤ n) :
    (boxcar (R * M))^[N] (zeroStuffUnit R) n = ((R * M : ℤ) ^ (N - 1)) * (M : ℤ) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hN
  rw [Function.iterate_add_apply, Function.iterate_one]
  -- After 1 stage, `boxcar (R*M) (zeroStuffUnit R)` equals constant `M` on the entire
  -- stencil `[n - k*(R*M - 1), n]`, so the remaining `k` stages multiply by `(R*M)^k`.
  have hRM : 1 ≤ R * M := Nat.mul_le_mul hR hM
  have hgen : ∀ (t : ℕ) (x : ℕ → ℤ) (m : ℕ),
      (∀ j, m - t * (R * M - 1) ≤ j → j ≤ m → x j = (M : ℤ)) →
      t * (R * M - 1) ≤ m →
      (boxcar (R * M))^[t] x m = ((R * M : ℤ) ^ t) * (M : ℤ) := by
    intro t
    induction t with
    | zero =>
      intro x m hx _
      simp only [Function.iterate_zero, id_eq, pow_zero, one_mul]
      exact hx m (by omega) le_rfl
    | succ t ih =>
      intro x m hx hm
      rw [Function.iterate_succ_apply']
      change ∑ j ∈ Ico (m + 1 - R * M) (m + 1), (boxcar (R * M))^[t] x j =
        ((R * M : ℤ) ^ (t + 1)) * (M : ℤ)
      have hterm : ∀ j ∈ Ico (m + 1 - R * M) (m + 1),
          (boxcar (R * M))^[t] x j = ((R * M : ℤ) ^ t) * (M : ℤ) := by
        intro j hj
        rw [mem_Ico] at hj
        have hmul : (t + 1) * (R * M - 1) = t * (R * M - 1) + (R * M - 1) := by ring
        refine ih x j (fun i hi1 hi2 => hx i ?_ ?_) ?_ <;> omega
      rw [sum_congr rfl hterm, sum_const, Nat.card_Ico]
      have hcard : m + 1 - (m + 1 - R * M) = R * M := by
        have hmul : (t + 1) * (R * M - 1) = t * (R * M - 1) + (R * M - 1) := by ring
        omega
      rw [hcard, nsmul_eq_mul, pow_succ']
      push_cast; ring
  have hmul : (k + 1) * (R * M - 1) = k * (R * M - 1) + (R * M - 1) := by ring
  simpa [Nat.add_sub_cancel] using
    hgen k (boxcar (R * M) (zeroStuffUnit R)) n
      (fun j hj1 _ => boxcar_zeroStuffUnit R M j hR hM (by omega))
      (by omega)

end CicFilters

/-!
## Section 6: Oscillators, Phasor Recurrence & Linear Chirp Dechirping (`src/dsp/osc.zig`)

Models `Nco.generateComplex`, `RecursiveOsc`, `FrequencyOffsetCorrector`, and `LinearChirp`
in `src/dsp/osc.zig`.

References:
- R. G. Lyons, *Understanding Digital Signal Processing* (3rd ed., 2010), §13.14.
- J. R. Klauder, A. C. Price, S. Darlington, and W. J. Albersheim (1960),
  *The Theory and Design of Chirp Radars*, Bell System Technical Journal 39(4):745-808,
  https://doi.org/10.1002/j.1538-7305.1960.tb03942.x.
-/

section OscillatorsAndChirp

/-- Complex phasor recurrence matching `Nco.generateComplex` and `RecursiveOsc.step`
in `src/dsp/osc.zig`: `z_0 = exp(I * φ₀)`, `z_{n+1} = z_n * exp(I * ω)`. -/
noncomputable def phasorRecurrence (φ₀ ω : ℝ) : ℕ → ℂ
  | 0 => Complex.exp (Complex.I * φ₀)
  | n + 1 => phasorRecurrence φ₀ ω n * Complex.exp (Complex.I * ω)

/-- **Exact Phasor Recurrence Closed Form** (`Nco`, `RecursiveOsc` in `src/dsp/osc.zig`):
`z_n = exp(I * (φ₀ + n * ω))` for all `n : ℕ`. -/
theorem phasorRecurrence_eq (φ₀ ω : ℝ) (n : ℕ) :
    phasorRecurrence φ₀ ω n = Complex.exp (Complex.I * (φ₀ + (n : ℝ) * ω)) := by
  induction n with
  | zero => simp [phasorRecurrence]
  | succ k ih =>
    simp only [phasorRecurrence, ih, ← Complex.exp_add]
    congr 1
    push_cast
    ring

/-- **Unit-Circle Invariance of Phasor Recurrence**: `‖z_n‖ = 1` for all `n : ℕ`. -/
theorem phasorRecurrence_norm (φ₀ ω : ℝ) (n : ℕ) :
    ‖phasorRecurrence φ₀ ω n‖ = 1 := by
  rw [phasorRecurrence_eq]
  rw [show Complex.I * (↑φ₀ + ↑(n : ℝ) * ↑ω) = ((φ₀ + (n : ℝ) * ω : ℝ) : ℂ) * Complex.I by
    push_cast; ring]
  exact Complex.norm_exp_ofReal_mul_I (φ₀ + (n : ℝ) * ω)

/-- **Newton-Raphson Unit-Circle Renormalization Quadratic Error Law** (`RecursiveOsc.step`
in `src/dsp/osc.zig`): If `‖z‖^2 = 1 + ε`, then after `z' = ((3 - ‖z‖^2)/2) * z`,
`‖z'‖^2 = 1 - (3/4) * ε^2 + (1/4) * ε^3` (quadratic convergence with fixed point at `‖z‖ = 1`). -/
theorem recursiveOsc_newton_renorm_sq (z : ℂ) (ε : ℝ) (hε : ‖z‖ ^ 2 = 1 + ε) :
    ‖(((3 - ‖z‖ ^ 2) / 2 : ℝ) : ℂ) * z‖ ^ 2 = 1 - (3 / 4) * ε ^ 2 + (1 / 4) * ε ^ 3 := by
  rw [norm_mul, Complex.norm_real, mul_pow, Real.norm_eq_abs, sq_abs, hε]
  ring

/-- **Carrier Frequency Offset Cancellation** (`FrequencyOffsetCorrector` / `derotate` in
`src/dsp/osc.zig`): Multiplying `exp(I * (φ₀ + (start + n) * ω))` by the negated-phase
corrector `exp(I * (-φ₀ + (start + n) * (-ω)))` yields exact DC `1`. -/
theorem frequencyOffsetCorrector_cancels_tone (φ₀ ω : ℝ) (start n : ℕ) :
    Complex.exp (Complex.I * (φ₀ + ((start + n : ℕ) : ℝ) * ω)) *
      Complex.exp (Complex.I * (-φ₀ + ((start + n : ℕ) : ℝ) * (-ω))) = 1 := by
  rw [← Complex.exp_add]
  have h0 : Complex.I * ((φ₀ : ℂ) + (((start + n : ℕ) : ℝ) : ℂ) * (ω : ℂ)) +
      Complex.I * (-(φ₀ : ℂ) + (((start + n : ℕ) : ℝ) : ℂ) * -(ω : ℂ)) = 0 := by ring
  rw [h0, Complex.exp_zero]

/-- Linear-FM quadratic-phase chirp signal matching `LinearChirp.phaseAt` / `generate`
in `src/dsp/osc.zig`: `exp(I * (φ₀ + ω₀ * n + (μ / 2) * n^2))`. -/
noncomputable def linearChirp (φ₀ ω₀ μ : ℝ) (n : ℕ) : ℂ :=
  Complex.exp (Complex.I * (φ₀ + ω₀ * (n : ℝ) + (μ / 2) * (n : ℝ) ^ 2))

/-- **Linear Chirp Dechirp Cancellation** (`LinearChirp.dechirp` in `src/dsp/osc.zig`):
Multiplying a chirp of slope `μ` and start frequency `ω₀` by the conjugate of a reference
chirp of the same slope `μ` and start frequency `ω₁` cancels the quadratic phase term
identically, leaving a pure complex sinusoid at frequency `ω₀ - ω₁`. -/
theorem linearChirp_dechirp_cancellation (φ₀ ω₀ ω₁ μ : ℝ) (n : ℕ) :
    linearChirp φ₀ ω₀ μ n * starRingEnd ℂ (linearChirp 0 ω₁ μ n) =
      Complex.exp (Complex.I * (φ₀ + (ω₀ - ω₁) * (n : ℝ))) := by
  unfold linearChirp
  rw [← Complex.exp_conj, ← Complex.exp_add]
  congr 1
  simp only [map_mul, map_add, map_div₀, map_pow, map_zero, Complex.conj_I, Complex.conj_ofReal,
    map_ofNat, Complex.ofReal_zero]
  ring

/-- Matched-chirp dechirping (`ω₁ = ω₀`, same initial phase `φ₀`) yields constant unit DC `1`
(matching `osc.zig` test 5). -/
theorem linearChirp_dechirp_matched (φ₀ ω₀ μ : ℝ) (n : ℕ) :
    linearChirp φ₀ ω₀ μ n * starRingEnd ℂ (linearChirp φ₀ ω₀ μ n) = 1 := by
  unfold linearChirp
  rw [← Complex.exp_conj, ← Complex.exp_add]
  have h0 : Complex.I * (↑φ₀ + ↑ω₀ * ↑(n : ℝ) + ↑μ / 2 * ↑(n : ℝ) ^ 2) +
      starRingEnd ℂ (Complex.I * (↑φ₀ + ↑ω₀ * ↑(n : ℝ) + ↑μ / 2 * ↑(n : ℝ) ^ 2)) = 0 := by
    simp only [map_mul, map_add, map_div₀, map_pow, Complex.conj_I, Complex.conj_ofReal, map_ofNat]
    ring
  rw [h0, Complex.exp_zero]

end OscillatorsAndChirp

/-!
## Section 7: Resampling, Farrow Cubic Interpolation & Polyphase FFT Filter Bank (PFB)
(`src/dsp/resample.zig`)

Models `FARROW_CUBIC_WEIGHTS`, `interpCubicScalar`, `FarrowInterpolator`, `PfbChannelizer`,
and `OversampledPfb` in `src/dsp/resample.zig`.

References:
- C. W. Farrow (1988), *A Continuously Variable Digital Delay Element*, Proc. IEEE ISCAS,
  https://doi.org/10.1109/ISCAS.1988.15483.
- R. G. Keys (1981), *Cubic Convolution Interpolation for Digital Image Processing*,
  IEEE Trans. ASSP 29(6):1153-1160, https://doi.org/10.1109/TASSP.1981.1163711.
- E. Catmull & R. Rom (1974), *A Class of Local Interpolating Splines*,
  https://doi.org/10.1016/B978-0-12-079050-0.50020-5.
- P. P. Vaidyanathan (1993), *Multirate Systems and Filter Banks*, Prentice Hall, Ch. 4.
- f. j. harris (2004), *Multirate Signal Processing for Communication Systems*, Ch. 9.
-/

section ResamplingAndPfb

/-- Basis weight `w0(μ)` from `FARROW_CUBIC_WEIGHTS` (`src/dsp/resample.zig`). -/
noncomputable def farrowW0 (μ : ℝ) : ℝ := -(1 / 2) * μ + μ ^ 2 - (1 / 2) * μ ^ 3

/-- Basis weight `w1(μ)` from `FARROW_CUBIC_WEIGHTS` (`src/dsp/resample.zig`). -/
noncomputable def farrowW1 (μ : ℝ) : ℝ := 1 - (5 / 2) * μ ^ 2 + (3 / 2) * μ ^ 3

/-- Basis weight `w2(μ)` from `FARROW_CUBIC_WEIGHTS` (`src/dsp/resample.zig`). -/
noncomputable def farrowW2 (μ : ℝ) : ℝ := (1 / 2) * μ + 2 * μ ^ 2 - (3 / 2) * μ ^ 3

/-- Basis weight `w3(μ)` from `FARROW_CUBIC_WEIGHTS` (`src/dsp/resample.zig`). -/
noncomputable def farrowW3 (μ : ℝ) : ℝ := -(1 / 2) * μ ^ 2 + (1 / 2) * μ ^ 3

/-- Exact Horner-form Catmull-Rom / Keys cubic Farrow interpolation matching
`interpCubicScalar` in `src/dsp/resample.zig`. -/
noncomputable def interpCubicFarrow (y0 y1 y2 y3 μ : ℝ) : ℝ :=
  let c0 := y1
  let c1 := (1 / 2) * (y2 - y0)
  let c2 := y0 - (5 / 2) * y1 + 2 * y2 - (1 / 2) * y3
  let c3 := -(1 / 2) * y0 + (3 / 2) * y1 - (3 / 2) * y2 + (1 / 2) * y3
  ((c3 * μ + c2) * μ + c1) * μ + c0

/-- Horner evaluation in `interpCubicScalar` equals the exact basis-weight linear combination. -/
theorem interpCubicFarrow_eq_weighted_sum (y0 y1 y2 y3 μ : ℝ) :
    interpCubicFarrow y0 y1 y2 y3 μ =
      farrowW0 μ * y0 + farrowW1 μ * y1 + farrowW2 μ * y2 + farrowW3 μ * y3 := by
  unfold interpCubicFarrow farrowW0 farrowW1 farrowW2 farrowW3
  ring

/-- **Farrow Cubic Partition of Unity** (`FARROW_CUBIC_WEIGHTS` in `src/dsp/resample.zig`):
`w0(μ) + w1(μ) + w2(μ) + w3(μ) = 1` for ALL `μ : ℝ`. -/
theorem farrow_partition_of_unity (μ : ℝ) :
    farrowW0 μ + farrowW1 μ + farrowW2 μ + farrowW3 μ = 1 := by
  unfold farrowW0 farrowW1 farrowW2 farrowW3
  ring

/-- **Farrow Cubic Exact Linear Reproduction**: For any affine signal `y_k = a + b * k`,
`∑_{k=0}^{3} w_k(μ) * y_k = a + b * (1 + μ)` for ALL `μ : ℝ`. -/
theorem farrow_linear_reproduction (a b μ : ℝ) :
    let y : ℕ → ℝ := fun k => a + b * k
    farrowW0 μ * y 0 + farrowW1 μ * y 1 + farrowW2 μ * y 2 + farrowW3 μ * y 3 =
      a + b * (1 + μ) := by
  simp only [farrowW0, farrowW1, farrowW2, farrowW3, Nat.cast_zero, Nat.cast_one, Nat.cast_ofNat]
  ring

/-- **Farrow Cubic Exact Quadratic Reproduction**: Catmull-Rom / Keys (`a = -1/2`) cubic
interpolation reproduces every quadratic polynomial `f(k) = a + b*k + c*k^2` identically
as `f(1 + μ)`. -/
theorem farrow_quadratic_reproduction (a b c μ : ℝ) :
    let f : ℝ → ℝ := fun t => a + b * t + c * t ^ 2
    interpCubicFarrow (f 0) (f 1) (f 2) (f 3) μ = f (1 + μ) := by
  simp only [interpCubicFarrow]
  ring

/-- **Farrow Cubic Endpoint Interpolation**: At `μ = 0` it equals `y1`, and at `μ = 1` it
equals `y2` (matching `interpCubicScalar` in `src/dsp/resample.zig`). -/
theorem farrow_endpoint_zero (y0 y1 y2 y3 : ℝ) :
    interpCubicFarrow y0 y1 y2 y3 0 = y1 := by
  unfold interpCubicFarrow
  ring

theorem farrow_endpoint_one (y0 y1 y2 y3 : ℝ) :
    interpCubicFarrow y0 y1 y2 y3 1 = y2 := by
  unfold interpCubicFarrow
  ring

/-- **Farrow Cubic `C¹` Endpoint Slopes**: The derivative with respect to `μ` equals
`0.5 * (y2 - y0)` at `μ = 0` and `0.5 * (y3 - y1)` at `μ = 1`. -/
theorem farrow_c1_slopes (y0 y1 y2 y3 : ℝ) :
    HasDerivAt (fun μ => interpCubicFarrow y0 y1 y2 y3 μ) ((1 / 2) * (y2 - y0)) 0 ∧
      HasDerivAt (fun μ => interpCubicFarrow y0 y1 y2 y3 μ) ((1 / 2) * (y3 - y1)) 1 := by
  have hderiv : ∀ μ : ℝ,
      HasDerivAt (fun t => interpCubicFarrow y0 y1 y2 y3 t)
        (((1 / 2) * (y2 - y0)) +
          2 * (y0 - (5 / 2) * y1 + 2 * y2 - (1 / 2) * y3) * μ +
          3 * (-(1 / 2) * y0 + (3 / 2) * y1 - (3 / 2) * y2 + (1 / 2) * y3) * μ ^ 2) μ := by
    intro μ
    have hfun : (fun t => interpCubicFarrow y0 y1 y2 y3 t) =
        fun t => y1 + ((1 / 2) * (y2 - y0)) * t +
          (y0 - (5 / 2) * y1 + 2 * y2 - (1 / 2) * y3) * t ^ 2 +
          (-(1 / 2) * y0 + (3 / 2) * y1 - (3 / 2) * y2 + (1 / 2) * y3) * t ^ 3 := by
      funext t; unfold interpCubicFarrow; ring
    rw [hfun]
    have hd0 : HasDerivAt (fun _ : ℝ => y1) 0 μ := hasDerivAt_const μ y1
    have hd1 : HasDerivAt (fun t : ℝ => ((1 / 2) * (y2 - y0)) * t) ((1 / 2) * (y2 - y0)) μ := by
      simpa using (hasDerivAt_id μ).const_mul ((1 / 2) * (y2 - y0))
    have hd2 : HasDerivAt (fun t : ℝ => (y0 - (5 / 2) * y1 + 2 * y2 - (1 / 2) * y3) * t ^ 2)
        ((y0 - (5 / 2) * y1 + 2 * y2 - (1 / 2) * y3) * (2 * μ ^ 1)) μ :=
      (hasDerivAt_pow 2 μ).const_mul _
    have hd3 : HasDerivAt
        (fun t : ℝ => (-(1 / 2) * y0 + (3 / 2) * y1 - (3 / 2) * y2 + (1 / 2) * y3) * t ^ 3)
        ((-(1 / 2) * y0 + (3 / 2) * y1 - (3 / 2) * y2 + (1 / 2) * y3) * (3 * μ ^ 2)) μ :=
      (hasDerivAt_pow 3 μ).const_mul _
    convert ((hd0.add hd1).add hd2).add hd3 using 1
    ring
  constructor
  · convert hderiv 0 using 1; ring
  · convert hderiv 1 using 1; ring

/-- **First Noble Identity (Decimation)** (Vaidyanathan 1993, §4.2.1):
Filtering `x` with an `M`-fold upsampled filter `h_up[n] = e[n / M]` (if `M ∣ n`, else `0`)
and then decimating by `M` equals decimating `x` by `M` first and then filtering with `e`. -/
theorem noble_identity_decimation {R : Type*} [CommRing R]
    (M P : ℕ) (hM : 0 < M) (e : ℕ → R) (x : ℤ → R) (r : ℤ) :
    firDirect (P * M) (fun n => if M ∣ n then e (n / M) else 0) x (r * M) =
      firDirect P e (fun q => x (q * M)) r := by
  unfold firDirect
  rw [show ∑ k ∈ range (P * M), (if M ∣ k then e (k / M) else 0) * x (r * M - k) =
      ∑ k ∈ (range (P * M)).filter (fun k => M ∣ k), e (k / M) * x (r * M - k) by
    rw [sum_filter]
    refine sum_congr rfl fun k _ => ?_
    split_ifs <;> simp]
  refine sum_nbij' (fun k => k / M) (fun p => p * M) ?_ ?_ ?_ ?_ ?_
  · intro k hk
    simp only [mem_filter, mem_range] at hk ⊢
    exact Nat.div_lt_of_lt_mul (by rw [mul_comm]; exact hk.1)
  · intro p hp
    simp only [mem_range, mem_filter] at hp ⊢
    exact ⟨Nat.mul_lt_mul_of_pos_right hp hM, dvd_mul_left M p⟩
  · intro k hk
    simp only [mem_filter] at hk
    exact Nat.div_mul_cancel hk.2
  · intro p _
    exact Nat.mul_div_cancel p hM
  · intro k hk
    simp only [mem_filter] at hk
    rcases hk.2 with ⟨p, rfl⟩
    have hdiv : M * p / M = p := Nat.mul_div_cancel_left p hM
    rw [hdiv]
    congr 2
    push_cast
    ring

/-- Helper bijection decomposing `range (P * M)` into `Fin M × range P` via `n = p * M + m`. -/
lemma sum_range_mul_eq_polyphase {R : Type*} [AddCommMonoid R] (M P : ℕ) (hM : 0 < M) (f : ℕ → R) :
    ∑ n ∈ range (P * M), f n = ∑ m : Fin M, ∑ p ∈ range P, f (p * M + m.val) := by
  rw [← sum_product']
  refine sum_nbij'
    (fun n => (⟨n % M, Nat.mod_lt n hM⟩, n / M))
    (fun mp => mp.2 * M + mp.1.val) ?_ ?_ ?_ ?_ ?_
  · intro n hn
    rw [mem_range] at hn
    simp only [mem_product, mem_univ, mem_range, true_and]
    exact Nat.div_lt_of_lt_mul (by rwa [mul_comm])
  · intro ⟨m, p⟩ hmp
    simp only [mem_product, mem_univ, mem_range, true_and] at hmp
    dsimp only
    rw [mem_range]
    have h1 : p * M + m.val < p * M + M := Nat.add_lt_add_left m.isLt _
    have h2 : p * M + M = (p + 1) * M := by ring
    have h3 : (p + 1) * M ≤ P * M := Nat.mul_le_mul_right M hmp
    omega
  · intro n _
    dsimp only
    rw [mul_comm (n / M) M, Nat.div_add_mod]
  · intro ⟨m, p⟩ _
    dsimp only
    apply Prod.ext
    · ext
      simp [Nat.add_mod, Nat.mul_mod_left, Nat.mod_eq_of_lt m.isLt]
    · simp [Nat.add_div_of_dvd_right (dvd_mul_left M p),
            Nat.mul_div_cancel p hM, Nat.div_eq_of_lt m.isLt]
  · intro n _
    dsimp only
    congr 1
    rw [mul_comm (n / M) M, Nat.div_add_mod]

/-- Polyphase branch `m` output of a length-`P * M` prototype FIR `h`:
`e_m[p] = h[p*M + m]` applied to decimated stream `x_m[r] = x[r*M - m]`:
`pfbBranchOut M P h x r m = ∑_{p < P} h[p*M + m] * x[(r - p)*M - m]`. -/
def pfbBranchOut (M P : ℕ) (h : ℕ → ℂ) (x : ℤ → ℂ) (r : ℤ) (m : Fin M) : ℂ :=
  ∑ p ∈ range P, h (p * M + m.val) * x ((r - p) * M - m.val)

/-- **PFB Channelizer Exact Equivalence (DFT form)** (Vaidyanathan 1993, §4.3; harris 2004, Ch. 9):
Splitting a length-`P*M` prototype FIR `h` into `M` polyphase branches `e_m[p] = h[p*M + m]`,
filtering the decimated streams `x_m[r] = x[r*M - m]`, and applying an `M`-point DFT
produces the EXACT same channel outputs as filtering `x` with `M` frequency-shifted
bandpass filters `h[n] * exp(-2πi * k * n / M)` decimated by `M`. -/
theorem pfb_dft_eq_modulated_filterbank
    (M P : ℕ) (h : ℕ → ℂ) (x : ℤ → ℂ) (r : ℤ) (k : Fin M) :
    dft M (pfbBranchOut M P h x r) k =
      ∑ n ∈ range (P * M),
        (h n * Complex.exp (-2 * Real.pi * Complex.I * ((k.val * n : ℕ) : ℂ) / (M : ℂ))) *
          x (r * M - n) := by
  have hM : 0 < M := Fin.pos k
  rw [sum_range_mul_eq_polyphase M P hM]
  unfold dft pfbBranchOut
  refine sum_congr rfl fun m _ => ?_
  rw [sum_mul]
  refine sum_congr rfl fun p _ => ?_
  have hmod : m.val % M = (p * M + m.val) % M := by
    rw [Nat.add_mod, Nat.mul_mod_left, zero_add, Nat.mod_mod]
  have hper := cexp_neg_dft_mod M hM k.val m.val (p * M + m.val) hmod
  have hidx : (r - (p : ℤ)) * (M : ℤ) - (m.val : ℤ) = r * (M : ℤ) - ((p * M + m.val : ℕ) : ℤ) := by
    push_cast; ring
  rw [hper, hidx]
  ring

/-- Helper exponential identity for the unscaled-IFFT PFB ↔ DDC equivalence. -/
lemma cexp_pfb_ddc (M : ℕ) (hM : 0 < M) (k m p : ℕ) (r : ℤ) :
    Complex.exp (2 * Real.pi * Complex.I * ((k * m : ℕ) : ℂ) / (M : ℂ)) =
      Complex.exp (-2 * Real.pi * Complex.I *
        ((k : ℤ) * (r * (M : ℤ) - ((p * M + m : ℕ) : ℤ)) : ℂ) / (M : ℂ)) := by
  have hM0 : (M : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hM.ne'
  have harg :
      2 * Real.pi * Complex.I * ((k * m : ℕ) : ℂ) / (M : ℂ) =
        -2 * Real.pi * Complex.I *
          ((k : ℤ) * (r * (M : ℤ) - ((p * M + m : ℕ) : ℤ)) : ℂ) / (M : ℂ) +
        (((k : ℤ) * (r - (p : ℤ)) : ℤ) : ℂ) * (2 * Real.pi * Complex.I) := by
    push_cast
    field_simp [hM0]
    ring
  rw [harg, Complex.exp_add, Complex.exp_int_mul_two_pi_mul_I, mul_one]

/-- **PFB Channelizer Exact Equivalence (`PfbChannelizer.processFrame` unscaled-IFFT / DDC form,
`src/dsp/resample.zig`)**: Applying the unscaled `M`-point IFFT (`executeUnscaled(..., .inverse)`)
to the `M` polyphase branch outputs equals downconverting `x[t]` to baseband via
`x[t] * exp(-2πi * k * t / M)`, lowpass filtering with prototype `h`, and decimating by `M`. -/
theorem pfb_idftUnscaled_eq_ddc_filterbank
    (M P : ℕ) (h : ℕ → ℂ) (x : ℤ → ℂ) (r : ℤ) (k : Fin M) :
    idftUnscaled M (pfbBranchOut M P h x r) k =
      ∑ n ∈ range (P * M),
        h n * (x (r * M - n) *
          Complex.exp (-2 * Real.pi * Complex.I * ((k.val : ℤ) * (r * M - n) : ℂ) / (M : ℂ))) := by
  have hM : 0 < M := Fin.pos k
  rw [sum_range_mul_eq_polyphase M P hM]
  unfold idftUnscaled pfbBranchOut
  refine sum_congr rfl fun m _ => ?_
  rw [sum_mul]
  refine sum_congr rfl fun p _ => ?_
  have hidx : (r - (p : ℤ)) * (M : ℤ) - (m.val : ℤ) = r * (M : ℤ) - ((p * M + m.val : ℕ) : ℤ) := by
    push_cast; ring
  rw [cexp_pfb_ddc M hM k.val m.val p r, hidx]
  push_cast
  ring

/-- Frame-endpoint polyphase branch output matching `PfbChannelizer.processFrame` in
`src/dsp/resample.zig` verbatim: frame `r` ingests `x[r*M + 0 .. r*M + (M - 1)]`, sending
`x[r*M + (M - 1 - m)]` into branch `m`, so branch `m` evaluates
`∑_{p < P} h[p*M + m] * x[(r - p)*M + (M - 1 - m)] = ∑_{p < P} h[p*M + m] * x[((r + 1)*M - 1) - (p*M + m)]`. -/
def pfbBranchOutFrameEnd (M P : ℕ) (h : ℕ → ℂ) (x : ℤ → ℂ) (r : ℤ) (m : Fin M) : ℂ :=
  ∑ p ∈ range P, h (p * M + m.val) * x ((r - p) * M + ((M : ℤ) - 1 - m.val))

/-- **PFB Channelizer Exact Frame-Endpoint Equivalence (`PfbChannelizer.processFrame`,
`src/dsp/resample.zig`)**: Applying the unscaled `M`-point IFFT to `pfbBranchOutFrameEnd`
equals the constant unit-modulus channel phase `exp(2πi * k * (M - 1) / M)` times the exact
baseband DDC filterbank evaluated at frame endpoint `n_end = (r + 1) * M - 1`. -/
theorem pfb_idftUnscaled_frameEnd_eq_ddc_filterbank
    (M P : ℕ) (h : ℕ → ℂ) (x : ℤ → ℂ) (r : ℤ) (k : Fin M) :
    idftUnscaled M (pfbBranchOutFrameEnd M P h x r) k =
      Complex.exp (2 * Real.pi * Complex.I * ((k.val : ℤ) * ((M : ℤ) - 1) : ℂ) / (M : ℂ)) *
        ∑ n ∈ range (P * M),
          h n * (x (((r + 1) * M - 1) - n) *
            Complex.exp (-2 * Real.pi * Complex.I *
              ((k.val : ℤ) * (((r + 1) * M - 1) - n) : ℂ) / (M : ℂ))) := by
  have hM : 0 < M := Fin.pos k
  have hM0 : (M : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr hM.ne'
  -- Shift the input stream by `M - 1`: `x'(t) = x(t + M - 1)`.
  set x' : ℤ → ℂ := fun t => x (t + ((M : ℤ) - 1))
  have hbranch : pfbBranchOutFrameEnd M P h x r = pfbBranchOut M P h x' r := by
    funext m
    unfold pfbBranchOutFrameEnd pfbBranchOut x'
    refine sum_congr rfl fun p _ => ?_
    congr 2; ring
  rw [hbranch, pfb_idftUnscaled_eq_ddc_filterbank M P h x' r k, mul_sum]
  refine sum_congr rfl fun n _ => ?_
  have hidx : (r * (M : ℤ) - (n : ℤ)) + ((M : ℤ) - 1) = ((r + 1) * (M : ℤ) - 1) - (n : ℤ) := by
    ring
  have hexp :
      Complex.exp (2 * Real.pi * Complex.I * ((k.val : ℤ) * ((M : ℤ) - 1) : ℂ) / (M : ℂ)) *
        Complex.exp (-2 * Real.pi * Complex.I *
          ((k.val : ℤ) * (((r + 1) * M - 1) - n) : ℂ) / (M : ℂ)) =
        Complex.exp (-2 * Real.pi * Complex.I * ((k.val : ℤ) * (r * M - n) : ℂ) / (M : ℂ)) := by
    rw [← Complex.exp_add]
    congr 1
    push_cast
    field_simp [hM0]
    ring
  dsimp only [x']
  rw [hidx, ← hexp]
  ring

/-- **Oversampled PFB Phase-Continuity Rotation Law** (related to `OversampledPfb.processHop`
in `src/dsp/resample.zig`):
At hop index `f` with stride `hop` (`t = t₀ + f * hop`), a left circular shift
`rotated[j] = poly[(j + f * hop) mod M]` before the unscaled IFFT multiplies channel `k`
by `exp(-2πi * k * f * hop / M)`, cancelling the `exp(+2πi * k * f * hop / M)` phase
advance of a channel-`k` tone across hops. -/
theorem oversampledPfb_left_shift_phase
    (M : ℕ) (poly : Fin M → ℂ) (shift : ℕ) (k : Fin M) :
    idftUnscaled M (fun j => poly ⟨(j.val + shift) % M, Nat.mod_lt _ (Fin.pos j)⟩) k =
      Complex.exp (-2 * Real.pi * Complex.I * ((k.val * shift : ℕ) : ℂ) / (M : ℂ)) *
        idftUnscaled M poly k := by
  have hM : 0 < M := Fin.pos k
  unfold idftUnscaled
  rw [mul_sum]
  set s : Fin M := ⟨shift % M, Nat.mod_lt _ hM⟩
  refine sum_nbij' (fun j => finAdd j s) (fun r => finSub r s)
    (fun _ _ => mem_univ _) (fun _ _ => mem_univ _)
    (fun j _ => finSub_finAdd_cancel j s) (fun r _ => finAdd_finSub_cancel r s) ?_
  intro j _
  dsimp only
  have hidx : (⟨(j.val + shift) % M, Nat.mod_lt _ (Fin.pos j)⟩ : Fin M) = finAdd j s := by
    ext
    simp only [finAdd, s, Nat.add_mod_mod]
  rw [hidx]
  set r : Fin M := finAdd j s
  have hdiv : (M : ℤ) ∣ ((j.val : ℤ) - ((r.val : ℤ) - (shift : ℤ))) := by
    have hr : r.val = (j.val + shift) % M := by
      simp [r, finAdd, s, Nat.add_mod_mod]
    rw [hr]
    have hdm := Nat.div_add_mod (j.val + shift) M
    refine ⟨(((j.val + shift) / M : ℕ) : ℤ), ?_⟩
    have hz := congrArg (Nat.cast (R := ℤ)) hdm
    simp only [Nat.cast_add, Nat.cast_mul] at hz
    linarith
  have hper := cexp_dft_int_mod M hM 1 (k.val : ℤ) (j.val : ℤ) ((r.val : ℤ) - (shift : ℤ)) hdiv
  have hexp :
      Complex.exp (2 * Real.pi * Complex.I * ((k.val * j.val : ℕ) : ℂ) / (M : ℂ)) =
        Complex.exp (-2 * Real.pi * Complex.I * ((k.val * shift : ℕ) : ℂ) / (M : ℂ)) *
          Complex.exp (2 * Real.pi * Complex.I * ((k.val * r.val : ℕ) : ℂ) / (M : ℂ)) := by
    have h1 : Complex.exp ((1 : ℤ) * 2 * Real.pi * Complex.I *
        ((k.val : ℤ) * (j.val : ℤ) : ℂ) / (M : ℂ)) =
        Complex.exp (2 * Real.pi * Complex.I * ((k.val * j.val : ℕ) : ℂ) / (M : ℂ)) := by
      congr 1; push_cast; ring
    rw [← h1, hper, ← Complex.exp_add]
    congr 1
    push_cast
    ring
  rw [hexp]
  ring

end ResamplingAndPfb

/-!
## Section 8: Cross-Correlation via DFT, Cauchy-Schwarz Bound, Parabolic Peak & FM Discriminator
(`src/dsp/corr.zig`, `src/dsp/demod.zig`)

Models `correlateValid`, `correlateFull`, `correlateFft`, `correlateNormalized`,
`parabolicPeak`, `phaseDiff`, `instantaneousFreq` (`src/dsp/corr.zig`), and
`FmDiscriminator` (`src/dsp/demod.zig`).

References:
- Oppenheim, Schafer & Buck, *Discrete-Time Signal Processing* (3rd ed., 2009), §8.6.
- J. O. Smith III, *Spectral Audio Signal Processing*, "Quadratic Interpolation of
  Spectral Peaks,"
  https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html.
- R. G. Lyons, *Understanding Digital Signal Processing* (3rd ed., 2010), §13.22.
-/

section CorrelationAndDemod

/-- Length-`N` circular cross-correlation matching `corr.zig`'s lag convention
`r[m] = ∑_{n : Fin N} x[(n + m) mod N] * conj(y[n])`. -/
def circCorr (N : ℕ) (x y : Fin N → ℂ) (m : Fin N) : ℂ :=
  ∑ n : Fin N, x (finAdd n m) * starRingEnd ℂ (y n)

/-- **Cross-Correlation Theorem via DFT** (`correlateFft` / `correlateValid` in
`src/dsp/corr.zig`): `dft N (circCorr N x y) k = dft N x k * starRingEnd ℂ (dft N y k)`. -/
theorem dft_circCorr (N : ℕ) (x y : Fin N → ℂ) (k : Fin N) :
    dft N (circCorr N x y) k = dft N x k * starRingEnd ℂ (dft N y k) := by
  have hN : 0 < N := Fin.pos k
  set e : Fin N → ℂ := fun n =>
    Complex.exp (-2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ))
  change ∑ m : Fin N, (∑ n : Fin N, x (finAdd n m) * starRingEnd ℂ (y n)) * e m =
    (∑ u : Fin N, x u * e u) * starRingEnd ℂ (∑ n : Fin N, y n * e n)
  calc
    ∑ m : Fin N, (∑ n : Fin N, x (finAdd n m) * starRingEnd ℂ (y n)) * e m
        = ∑ m : Fin N, ∑ n : Fin N, x (finAdd n m) * starRingEnd ℂ (y n) * e m := by
            simp_rw [sum_mul]
    _ = ∑ n : Fin N, ∑ m : Fin N, x (finAdd n m) * starRingEnd ℂ (y n) * e m := sum_comm
    _ = ∑ n : Fin N, ∑ u : Fin N, (x u * e u) * starRingEnd ℂ (y n * e n) := by
          refine sum_congr rfl fun n _ => ?_
          refine sum_nbij' (fun m => finAdd n m) (fun u => finSub u n)
            (fun _ _ => mem_univ _) (fun _ _ => mem_univ _)
            (fun m _ => by rw [finAdd_comm, finSub_finAdd_cancel])
            (fun u _ => by rw [finAdd_comm, finAdd_finSub_cancel]) ?_
          intro m _
          set u : Fin N := finAdd n m
          have hdiv : (N : ℤ) ∣ ((m.val : ℤ) - ((u.val : ℤ) - (n.val : ℤ))) := by
            have hu : u.val = (n.val + m.val) % N := rfl
            rw [hu]
            have hdm := Nat.div_add_mod (n.val + m.val) N
            refine ⟨(((n.val + m.val) / N : ℕ) : ℤ), ?_⟩
            have hz := congrArg (Nat.cast (R := ℤ)) hdm
            simp only [Nat.cast_add, Nat.cast_mul] at hz
            linarith
          have hper := cexp_dft_int_mod N hN (-1) (k.val : ℤ) (m.val : ℤ) ((u.val : ℤ) - (n.val : ℤ)) hdiv
          have hconj_e : starRingEnd ℂ (e n) =
              Complex.exp (2 * Real.pi * Complex.I * ((k.val * n.val : ℕ) : ℂ) / (N : ℂ)) := by
            simp only [e, ← Complex.exp_conj]
            congr 1
            simp only [map_div₀, map_mul, map_neg, Complex.conj_I, Complex.conj_ofReal,
              map_ofNat, map_natCast]
            ring
          have hexp : e m = e u * starRingEnd ℂ (e n) := by
            rw [hconj_e]
            simp only [e]
            have h1 : Complex.exp ((-1 : ℤ) * 2 * Real.pi * Complex.I *
                ((k.val : ℤ) * (m.val : ℤ) : ℂ) / (N : ℂ)) =
                Complex.exp (-2 * Real.pi * Complex.I * ((k.val * m.val : ℕ) : ℂ) / (N : ℂ)) := by
              congr 1; push_cast; ring
            rw [← h1, hper, ← Complex.exp_add]
            congr 1; push_cast; ring
          rw [map_mul, hexp]
          ring
    _ = ∑ u : Fin N, ∑ n : Fin N, (x u * e u) * starRingEnd ℂ (y n * e n) := sum_comm
    _ = (∑ u : Fin N, x u * e u) * starRingEnd ℂ (∑ n : Fin N, y n * e n) := by
          rw [map_sum]
          simp_rw [← mul_sum, ← sum_mul]

/-- Signal energy `E_x = ∑_{n : Fin N} ‖x[n]‖^2` matching `vec.complexEnergy` /
`correlateNormalized` in `src/dsp/corr.zig`. -/
noncomputable def signalEnergy (N : ℕ) (x : Fin N → ℂ) : ℝ :=
  ∑ n : Fin N, ‖x n‖ ^ 2

/-- Algebraic Cauchy-Schwarz inequality over `Fin N → ℂ`:
`‖∑ n, x n * conj(y n)‖^2 ≤ (∑ n, ‖x n‖^2) * (∑ n, ‖y n‖^2)`. -/
lemma complex_cauchy_schwarz_sq (N : ℕ) (x y : Fin N → ℂ) :
    ‖∑ n : Fin N, x n * starRingEnd ℂ (y n)‖ ^ 2 ≤ signalEnergy N x * signalEnergy N y := by
  set s : ℂ := ∑ n : Fin N, x n * starRingEnd ℂ (y n)
  set Ex : ℝ := signalEnergy N x
  set Ey : ℝ := signalEnergy N y
  have hEy_nonneg : 0 ≤ Ey := sum_nonneg fun _ _ => sq_nonneg _
  by_cases hEy0 : Ey = 0
  · have hy0 : ∀ n : Fin N, y n = 0 := by
      intro n
      have hsq : ‖y n‖ ^ 2 = 0 :=
        (sum_eq_zero_iff_of_nonneg (fun i _ => sq_nonneg ‖y i‖)).mp hEy0 n (mem_univ n)
      exact norm_eq_zero.mp (sq_eq_zero_iff.mp hsq)
    have hs0 : s = 0 := by simp [s, hy0]
    simp [hs0, hEy0]
  · have hEy_pos : 0 < Ey := lt_of_le_of_ne hEy_nonneg (Ne.symm hEy0)
    set v : Fin N → ℂ := fun n => (Ey : ℂ) * x n - s * y n
    have hmul_conj_norm : ∀ z : ℂ, z * starRingEnd ℂ z = ((‖z‖ ^ 2 : ℝ) : ℂ) := by
      intro z
      rw [Complex.mul_conj']
      push_cast
      rfl
    have hsum_v : ((∑ n : Fin N, ‖v n‖ ^ 2 : ℝ) : ℂ) =
        ((Ey * (Ey * Ex - ‖s‖ ^ 2) : ℝ) : ℂ) := by
      calc
        ((∑ n : Fin N, ‖v n‖ ^ 2 : ℝ) : ℂ)
            = ∑ n : Fin N, ((‖v n‖ ^ 2 : ℝ) : ℂ) := by push_cast; rfl
        _ = ∑ n : Fin N, v n * starRingEnd ℂ (v n) := by
              refine sum_congr rfl fun n _ => (hmul_conj_norm (v n)).symm
        _ = ∑ n : Fin N,
              ((Ey : ℂ) ^ 2 * (x n * starRingEnd ℂ (x n))
               - (Ey : ℂ) * starRingEnd ℂ s * (x n * starRingEnd ℂ (y n))
               - (Ey : ℂ) * s * (starRingEnd ℂ (x n) * y n)
               + (s * starRingEnd ℂ s) * (y n * starRingEnd ℂ (y n))) := by
              refine sum_congr rfl fun n _ => ?_
              simp only [v, map_sub, map_mul, Complex.conj_ofReal]
              ring
        _ = (Ey : ℂ) ^ 2 * (∑ n : Fin N, x n * starRingEnd ℂ (x n))
            - (Ey : ℂ) * starRingEnd ℂ s * (∑ n : Fin N, x n * starRingEnd ℂ (y n))
            - (Ey : ℂ) * s * (∑ n : Fin N, starRingEnd ℂ (x n) * y n)
            + (s * starRingEnd ℂ s) * (∑ n : Fin N, y n * starRingEnd ℂ (y n)) := by
              simp only [sum_add_distrib, sum_sub_distrib, ← mul_sum]
        _ = ((Ey * (Ey * Ex - ‖s‖ ^ 2) : ℝ) : ℂ) := by
              have hEx_c : ∑ n : Fin N, x n * starRingEnd ℂ (x n) = (Ex : ℂ) := by
                simp only [hmul_conj_norm, Ex, signalEnergy]; push_cast; rfl
              have hEy_c : ∑ n : Fin N, y n * starRingEnd ℂ (y n) = (Ey : ℂ) := by
                simp only [hmul_conj_norm, Ey, signalEnergy]; push_cast; rfl
              have hconj_s : ∑ n : Fin N, starRingEnd ℂ (x n) * y n = starRingEnd ℂ s := by
                simp only [s, map_sum, map_mul, starRingEnd_self_apply]
              have hs_def : ∑ n : Fin N, x n * starRingEnd ℂ (y n) = s := rfl
              rw [hEx_c, hEy_c, hconj_s, hs_def]
              have hsc1 : s * starRingEnd ℂ s = ((‖s‖ ^ 2 : ℝ) : ℂ) := hmul_conj_norm s
              have hsc2 : starRingEnd ℂ s * s = ((‖s‖ ^ 2 : ℝ) : ℂ) := by rw [mul_comm, hsc1]
              rw [hsc1, show (Ey : ℂ) * starRingEnd ℂ s * s = (Ey : ℂ) * (starRingEnd ℂ s * s) by ring,
                  show (Ey : ℂ) * s * starRingEnd ℂ s = (Ey : ℂ) * (s * starRingEnd ℂ s) by ring,
                  hsc1, hsc2]
              push_cast
              ring
    have hreal : ∑ n : Fin N, ‖v n‖ ^ 2 = Ey * (Ey * Ex - ‖s‖ ^ 2) :=
      Complex.ofReal_injective hsum_v
    have hnonneg : 0 ≤ Ey * (Ey * Ex - ‖s‖ ^ 2) := by
      rw [← hreal]
      exact sum_nonneg fun _ _ => sq_nonneg _
    nlinarith

/-- **Normalized Cross-Correlation Cauchy-Schwarz Bound** (`correlateNormalized` in
`src/dsp/corr.zig`): For any `x, y : Fin N → ℂ` with positive energies `E_x > 0, E_y > 0`,
`‖∑ x_n * conj(y_n)‖ / √(E_x * E_y) ≤ 1`. -/
theorem normalized_corr_le_one (N : ℕ) (x y : Fin N → ℂ)
    (hx : 0 < signalEnergy N x) (hy : 0 < signalEnergy N y) :
    ‖∑ n : Fin N, x n * starRingEnd ℂ (y n)‖ /
        Real.sqrt (signalEnergy N x * signalEnergy N y) ≤ 1 := by
  have hsq := complex_cauchy_schwarz_sq N x y
  have hden_pos : 0 < Real.sqrt (signalEnergy N x * signalEnergy N y) :=
    Real.sqrt_pos.mpr (mul_pos hx hy)
  rw [div_le_one hden_pos]
  calc
    ‖∑ n : Fin N, x n * starRingEnd ℂ (y n)‖
        = Real.sqrt (‖∑ n : Fin N, x n * starRingEnd ℂ (y n)‖ ^ 2) :=
          (Real.sqrt_sq (norm_nonneg _)).symm
    _ ≤ Real.sqrt (signalEnergy N x * signalEnergy N y) := Real.sqrt_le_sqrt hsq

/-- **Normalized Cross-Correlation Equality for Scaled Copies**: When `y = c • x` (`c ≠ 0`)
and `E_x > 0`, the normalized correlation magnitude attains the exact upper bound `1`
(matching `corr.zig` test 2). -/
theorem normalized_corr_eq_one_of_smul (N : ℕ) (x : Fin N → ℂ) (c : ℂ)
    (hx : 0 < signalEnergy N x) (hc : c ≠ 0) :
    ‖∑ n : Fin N, x n * starRingEnd ℂ (c * x n)‖ /
        Real.sqrt (signalEnergy N x * signalEnergy N (fun n => c * x n)) = 1 := by
  have hnum : ∑ n : Fin N, x n * starRingEnd ℂ (c * x n) =
      starRingEnd ℂ c * (signalEnergy N x : ℂ) := by
    have hmul : ∀ n : Fin N, x n * starRingEnd ℂ (c * x n) =
        starRingEnd ℂ c * ((‖x n‖ ^ 2 : ℝ) : ℂ) := by
      intro n
      rw [map_mul]
      have h1 : x n * starRingEnd ℂ (x n) = ((‖x n‖ ^ 2 : ℝ) : ℂ) := by
        rw [Complex.mul_conj']; push_cast; rfl
      linear_combination starRingEnd ℂ c * h1
    simp_rw [hmul, ← mul_sum]
    congr 1
    unfold signalEnergy
    push_cast
    rfl
  have hEy : signalEnergy N (fun n => c * x n) = ‖c‖ ^ 2 * signalEnergy N x := by
    unfold signalEnergy
    simp_rw [norm_mul, mul_pow, ← mul_sum]
  rw [hnum, hEy, norm_mul, Complex.norm_conj, Complex.norm_real, Real.norm_of_nonneg hx.le]
  have hsqrt : Real.sqrt (signalEnergy N x * (‖c‖ ^ 2 * signalEnergy N x)) =
      ‖c‖ * signalEnergy N x := by
    rw [show signalEnergy N x * (‖c‖ ^ 2 * signalEnergy N x) = (‖c‖ * signalEnergy N x) ^ 2 by ring]
    exact Real.sqrt_sq (mul_nonneg (norm_nonneg c) hx.le)
  rw [hsqrt]
  have hpos : ‖c‖ * signalEnergy N x ≠ 0 := mul_ne_zero (norm_ne_zero_iff.mpr hc) hx.ne'
  exact div_self hpos

/-- Parabolic 3-point sub-bin offset `δ = (y_{-1} - y_{+1}) / (2 * (y_{-1} - 2*y_0 + y_{+1}))`
matching `parabolicPeak` in `src/dsp/corr.zig`. -/
noncomputable def parabolicDelta (y_minus y_zero y_plus : ℝ) : ℝ :=
  (y_minus - y_plus) / (2 * (y_minus - 2 * y_zero + y_plus))

/-- Parabolic 3-point interpolated peak amplitude `y_0 - (1/4) * (y_{-1} - y_{+1}) * δ`
matching `parabolicPeak` in `src/dsp/corr.zig`. -/
noncomputable def parabolicPeakVal (y_minus y_zero y_plus : ℝ) : ℝ :=
  y_zero - (1 / 4) * (y_minus - y_plus) * parabolicDelta y_minus y_zero y_plus

/-- **Parabolic Peak Interpolation Exact Vertex Theorem** (`parabolicPeak` in `src/dsp/corr.zig`,
Smith *Spectral Audio Signal Processing*): For any downward parabola `f(t) = a*t^2 + b*t + c`
(`a < 0`), `parabolicDelta (f (-1)) (f 0) (f 1) = -b / (2 * a)` recovers the exact continuous
vertex. -/
theorem parabolicPeak_exact_vertex (a b c : ℝ) (ha : a < 0) :
    let f : ℝ → ℝ := fun t => a * t ^ 2 + b * t + c
    parabolicDelta (f (-1)) (f 0) (f 1) = -b / (2 * a) := by
  intro f
  have ha0 : a ≠ 0 := ha.ne
  unfold parabolicDelta
  have hnum : f (-1) - f 1 = -2 * b := by simp only [f]; ring
  have hden : 2 * (f (-1) - 2 * f 0 + f 1) = 4 * a := by simp only [f]; ring
  rw [hnum, hden]
  field_simp [ha0]
  ring

/-- **Parabolic Peak Interpolation Exact Amplitude Theorem**: For any parabola
`f(t) = a*t^2 + b*t + c` (`a < 0`), the closed-form formula
`f(0) - (1/4) * (f(-1) - f(1)) * δ` equals the exact vertex value `f(δ)`. -/
theorem parabolicPeak_exact_value (a b c : ℝ) (ha : a < 0) :
    let f : ℝ → ℝ := fun t => a * t ^ 2 + b * t + c
    parabolicPeakVal (f (-1)) (f 0) (f 1) = f (parabolicDelta (f (-1)) (f 0) (f 1)) := by
  intro f
  have hδ : parabolicDelta (f (-1)) (f 0) (f 1) = -b / (2 * a) :=
    parabolicPeak_exact_vertex a b c ha
  have ha0 : a ≠ 0 := ha.ne
  unfold parabolicPeakVal
  rw [hδ]
  simp only [f]
  field_simp [ha0]
  ring

/-- **Parabolic Vertex Global Maximality**: For `a < 0`, `f(δ) ≥ f(t)` for all `t : ℝ`. -/
theorem parabolicPeak_is_global_max (a b c : ℝ) (ha : a < 0) (t : ℝ) :
    let f : ℝ → ℝ := fun u => a * u ^ 2 + b * u + c
    f t ≤ f (parabolicDelta (f (-1)) (f 0) (f 1)) := by
  intro f
  have hδ := parabolicPeak_exact_vertex a b c ha
  rw [hδ]
  have ha0 : a ≠ 0 := ha.ne
  have hdiff : f (-b / (2 * a)) - f t = -a * (t + b / (2 * a)) ^ 2 := by
    simp only [f]
    field_simp [ha0]
    ring
  have hnonneg : 0 ≤ -a * (t + b / (2 * a)) ^ 2 :=
    mul_nonneg (by linarith) (sq_nonneg _)
  linarith

/-- **Parabolic Offset Half-Bin Bound**: When `f(0)` is a discrete local maximum
(`f(-1) ≤ f(0)` and `f(1) ≤ f(0)` with `a < 0`), the recovered vertex offset satisfies
`δ ∈ [-1/2, 1/2]`, confirming `std.math.clamp(..., -0.5, 0.5)` in `src/dsp/corr.zig`
never clips valid peaks. -/
theorem parabolicPeak_delta_in_half_unit (a b c : ℝ) (ha : a < 0)
    (hl : a * (-1 : ℝ) ^ 2 + b * (-1) + c ≤ c)
    (hr : a * (1 : ℝ) ^ 2 + b * 1 + c ≤ c) :
    let f : ℝ → ℝ := fun u => a * u ^ 2 + b * u + c;
    -(1 / 2 : ℝ) ≤ parabolicDelta (f (-1)) (f 0) (f 1) ∧
      parabolicDelta (f (-1)) (f 0) (f 1) ≤ 1 / 2 := by
  intro f
  have hδ := parabolicPeak_exact_vertex a b c ha
  rw [hδ]
  have h2a_neg : 2 * a < 0 := by linarith
  have hb1 : a ≤ b := by linarith
  have hb2 : b ≤ -a := by linarith
  constructor
  · rw [le_div_iff_of_neg h2a_neg]; linarith
  · rw [div_le_iff_of_neg h2a_neg]; linarith

/-- **FM Discriminator Instantaneous Phase Difference** (`FmDiscriminator.step` in
`src/dsp/demod.zig`; `phaseDiff` & `instantaneousFreq` in `src/dsp/corr.zig`):
For complex envelope samples `z_n = A_n * exp(I * φ_n)` and `z_{n-1} = A_{n-1} * exp(I * φ_{n-1})`,
the lagged conjugate product equals `(A_n * A_{n-1}) * exp(I * (φ_n - φ_{n-1}))`. -/
theorem fmDiscriminator_mulConj (A_n A_prev φ_n φ_prev : ℝ) :
    ((A_n : ℂ) * Complex.exp (Complex.I * φ_n)) *
      starRingEnd ℂ ((A_prev : ℂ) * Complex.exp (Complex.I * φ_prev)) =
    ((A_n * A_prev : ℝ) : ℂ) * Complex.exp (Complex.I * (φ_n - φ_prev)) := by
  rw [map_mul, Complex.conj_ofReal, ← Complex.exp_conj]
  have hconj : starRingEnd ℂ (Complex.I * (φ_prev : ℂ)) = -(Complex.I * (φ_prev : ℂ)) := by
    simp [Complex.conj_I, Complex.conj_ofReal]
  rw [hconj]
  calc
    (A_n : ℂ) * Complex.exp (Complex.I * ↑φ_n) * ((A_prev : ℂ) * Complex.exp (-(Complex.I * ↑φ_prev)))
        = ((A_n : ℂ) * (A_prev : ℂ)) *
            (Complex.exp (Complex.I * ↑φ_n) * Complex.exp (-(Complex.I * ↑φ_prev))) := by ring
    _ = ((A_n * A_prev : ℝ) : ℂ) * Complex.exp (Complex.I * (φ_n - φ_prev)) := by
          rw [← Complex.exp_add]
          push_cast
          congr 2
          ring

/-- **FM Discriminator Exact Argument Recovery**: When `A_n > 0`, `A_{n-1} > 0`, and the
phase step lies in the principal branch `(-π, π]`, `arg(z_n * conj(z_{n-1})) = φ_n - φ_{n-1}`
identically (amplitude-independent FM demodulation). -/
theorem fmDiscriminator_arg (A_n A_prev φ_n φ_prev : ℝ)
    (hAn : 0 < A_n) (hAp : 0 < A_prev)
    (hlo : -Real.pi < φ_n - φ_prev) (hhi : φ_n - φ_prev ≤ Real.pi) :
    Complex.arg (((A_n : ℂ) * Complex.exp (Complex.I * φ_n)) *
      starRingEnd ℂ ((A_prev : ℂ) * Complex.exp (Complex.I * φ_prev))) =
    φ_n - φ_prev := by
  rw [fmDiscriminator_mulConj, Complex.arg_ofReal_mul (mul_pos hAn hAp)]
  rw [show Complex.I * (↑φ_n - ↑φ_prev) = ((φ_n - φ_prev : ℝ) : ℂ) * Complex.I by push_cast; ring]
  rw [Complex.exp_mul_I]
  exact Complex.arg_cos_add_sin_mul_I ⟨hlo, hhi⟩

end CorrelationAndDemod

end Exact.DspSignalProcessing
