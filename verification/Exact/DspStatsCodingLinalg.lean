import Mathlib.Analysis.SpecialFunctions.Trigonometric.Arctan
import Mathlib.Analysis.SpecialFunctions.Log.Base
import Mathlib.Analysis.Complex.Arg
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Algebra.Polynomial.Div
import Mathlib.Data.ZMod.Basic
import Mathlib.Data.List.Sort
import Mathlib.Tactic

/-!
# Formal Verification of `libexact` Spectral/Statistical DSP, Transcendentals, Windows, Coding, Linear Algebra, and All 10 Fused SDR Kernels

This module provides kernel-verified Lean 4.37.1 + Mathlib formal proofs covering:
1. **Spectral / Statistical Algorithms (`src/dsp/spectral.zig`)**:
   - Order-statistic partition soundness for O(N) Quickselect (`selectRange`, `selectKthInPlace`)
     and dual-stage percentile selection (`percentilesTwo`, including upper-neighbor min scan)
     (C. A. R. Hoare, *Algorithm 65: FIND*, Commun. ACM 4(7), 1961,
     `https://doi.org/10.1145/366622.366647`; R. W. Floyd & R. L. Rivest,
     *Expected Time Bounds for Selection*, Commun. ACM 18(3), 1975,
     `https://doi.org/10.1145/360680.360691`).
   - Top-K selection soundness (`topK`).
   - Two-pass variance non-negativity, shift invariance, scaling, and algebraic decomposition
     (T. F. Chan, G. H. Golub & R. J. LeVeque, *Algorithms for Computing the Sample Variance*,
     Amer. Stat. 37(3), 1983, `https://doi.org/10.1080/00031305.1983.10483115`).
   - Peak-to-Average Power Ratio bound `PAPR ≥ 1` (`paprLinear`, `paprDb`).
2. **Transcendental Range Reduction & Cosine Windows (`src/dsp/math.zig`, `src/dsp/window.zig`)**:
   - Cephes 3-region `arctan` identities and bounds (`https://www.netlib.org/cephes/`,
     NIST DLMF §4.23 `https://dlmf.nist.gov/4.23`), `tanh` exponential identity
     (NIST DLMF §4.28 `https://dlmf.nist.gov/4.28`), `exp2` integer/fractional split,
     and exact Power/Amplitude ↔ dB inverse identities (IEC 60027-3).
   - Mirror symmetry `w(N - 1 - k) = w(k)` for symmetric cosine-sum windows (Hann, Hamming,
     Blackman, Blackman-Harris, Flat-Top), Hann bounds `0 ≤ w ≤ 1` and exact endpoint zeros,
     and Cauchy-Schwarz ENBW lower bound `ENBW ≥ 1`
     (F. J. Harris, *On the Use of Windows for Harmonic Analysis with the DFT*, Proc. IEEE 66(1),
     1978, `https://doi.org/10.1109/PROC.1978.10837`; G. Heinzel et al. 2002 / ISO 18431-2,
     `https://holometer.fnal.gov/GH_FFT.pdf`).
3. **Bit Manipulation, Coding & Finite Fields (`src/dsp/bits.zig`)**:
   - 64-bit Gray code bijection and unit Hamming distance for all `2^64` inputs
     (F. Gray, *Pulse Code Communication*, US Patent 2,632,058, 1953,
     `https://patents.google.com/patent/US2632058A/en`).
   - Hacker's Delight 8×8 SWAR bit-matrix transpose (`transposeBits8x8`) exactness and involution
     for all `2^64` inputs (H. S. Warren, Jr., *Hacker's Delight*, 2nd ed., §7-3, 2012,
     `https://www.informit.com/store/hackers-delight-9780321842688`).
   - Exact `GF(256)` (`POLY_RS = 0x11D`, CCSDS 131.0-B `https://public.ccsds.org/Pubs/131x0b4.pdf`)
     field axioms, primitive generator `α = 2` of exact order 255, log/exp table soundness,
     multiplicative inverse, and 4-bit nibble lookup multiplication (`mulSlice`).
   - CRC XOR-linearity over both `GF(2)[X]` and bitwise shift-register updates
     (W. W. Peterson & D. T. Brown, *Cyclic Codes for Error Detection*, Proc. IRE 49(1), 1961,
     `https://doi.org/10.1109/JRPROC.1961.287814`).
   - Reed-Solomon systematic syndrome-zero and error-syndrome invariance over any field `F`
     (I. S. Reed & G. Solomon, J. SIAM 8(2), 1960, `https://doi.org/10.1137/0108018`;
     G. D. Forney, IEEE Trans. Inf. Theory 11(4), 1965, `https://doi.org/10.1109/TIT.1965.1053825`).
   - Viterbi Add-Compare-Select (ACS) survivor optimality
     (A. J. Viterbi, IEEE Trans. Inf. Theory 13(2), 1967, `https://doi.org/10.1109/TIT.1967.1054010`).
4. **Linear Algebra (`src/dsp/linalg.zig`)**:
   - Cholesky factorization Hermitian and positive semi-definite soundness, QR orthogonality
     and least-squares Pythagorean equivalence, Jacobi Givens rotation orthogonality /
     off-diagonal annihilation / trace & Frobenius norm invariants, and 2×2 matrix inverse exactness
     (G. H. Golub & C. F. Van Loan, *Matrix Computations*, 4th ed., Ch. 4, 5, 8, 2013,
     `https://www.press.jhu.edu/books/title/10678/matrix-computations`;
     C. G. J. Jacobi, J. Reine Angew. Math. 30, 1846, `https://doi.org/10.1515/crll.1846.30.51`).
5. **All 10 Fused SDR Kernels (`src/dsp/fused.zig`)**:
   - Exact mathematical equivalence of every fused kernel (`iqConvert`, `mixDecimate`, `channelize`,
     `spectrum`, `powerStats`, `correlateNormalizedSingle`, `dechirpFftPeak`, `fmDiscriminator`,
     `ResampleMix`, `thresholdRuns`) to its unfused DSP pipeline composition, plus structural
     invariants (Cauchy-Schwarz `|ρ| ≤ 1`, parabolic vertex optimality, Farrow Catmull-Rom
     interpolation, disjoint maximal cover with exact peaks).

All theorems depend strictly on Lean 4 core's standard axioms (`propext`, `Classical.choice`,
`Quot.sound`), with zero `sorry`, zero `axiom`, zero `native_decide`, and zero `bv_decide`.
-/

namespace Exact.DspStatsCodingLinalg

open scoped BigOperators Matrix Polynomial

/-! ============================================================================
SECTION 1: O(N) Quickselect, Dual Percentiles, Top-K, Variance & PAPR
Source: `src/dsp/spectral.zig`
============================================================================ -/

section SpectralAndStats

/-- Ascending mergeSort using the `LinearOrder` comparison `≤`.
Matches the full-sort reference order statistic specification in `src/dsp/spectral.zig`. -/
def sortAsc {α : Type*} [LinearOrder α] (l : List α) : List α :=
  l.mergeSort (fun a b => decide (a ≤ b))

theorem sortAsc_perm {α : Type*} [LinearOrder α] (l : List α) :
    (sortAsc l).Perm l :=
  List.mergeSort_perm l _

theorem sortAsc_length {α : Type*} [LinearOrder α] (l : List α) :
    (sortAsc l).length = l.length :=
  (sortAsc_perm l).length_eq

theorem sortAsc_pairwise {α : Type*} [LinearOrder α] (l : List α) :
    (sortAsc l).Pairwise (· ≤ ·) := by
  have hp := List.pairwise_mergeSort
    (le := fun a b : α => decide (a ≤ b))
    (fun a b c hab hbc => decide_eq_true (le_trans (of_decide_eq_true hab) (of_decide_eq_true hbc)))
    (fun a b => by
      rcases le_total a b with h | h
      · simp [h]
      · simp [h])
    l
  exact hp.imp (fun h => of_decide_eq_true h)

theorem pairwise_le_getElem {α : Type*} [LinearOrder α] {l : List α}
    (hs : l.Pairwise (· ≤ ·)) {i j : ℕ} (hi : i < l.length) (hj : j < l.length) (hij : i ≤ j) :
    l[i] ≤ l[j] := by
  rcases eq_or_lt_of_le hij with rfl | hlt
  · exact le_rfl
  · exact (List.pairwise_iff_getElem.mp hs) i j hi hj hlt

/-- Partition invariant established by Quickselect (`selectRange`, Hoare 1961
`https://doi.org/10.1145/366622.366647` / 3-way Dutch National Flag partition in
`src/dsp/spectral.zig`): element `p` separates elements `≤ l[p]` on the left from
elements `≥ l[p]` on the right. -/
def IsPartitionedAt {α : Type*} [LinearOrder α] (l : List α) (p : ℕ) : Prop :=
  ∃ hp : p < l.length,
    (∀ i (hi : i < l.length), i < p → l[i]'hi ≤ l[p]'hp) ∧
    (∀ j (hj : j < l.length), p < j → l[p]'hp ≤ l[j]'hj)

private theorem le_countP_of_forall_lt {α : Type*} (l : List α) (p : α → Bool) (k : ℕ)
    (hk : k ≤ l.length) (h : ∀ i (hi : i < l.length), i < k → p l[i] = true) :
    k ≤ l.countP p := by
  have hsplit := List.take_append_drop k l
  rw [← hsplit, List.countP_append]
  have htake : (l.take k).countP p = (l.take k).length := by
    rw [List.countP_eq_length]
    intro a ha
    rw [List.mem_iff_getElem] at ha
    rcases ha with ⟨i, hi, rfl⟩
    rw [List.getElem_take]
    have hik : i < k := by
      have := List.length_take_le k l
      omega
    exact h i (by omega) hik
  have hlen : (l.take k).length = k := List.length_take_of_le hk
  omega

private theorem countP_le_of_forall_ge {α : Type*} (l : List α) (p : α → Bool) (k : ℕ)
    (hk : k ≤ l.length) (h : ∀ i (hi : i < l.length), k ≤ i → p l[i] = false) :
    l.countP p ≤ k := by
  have hsplit := List.take_append_drop k l
  rw [← hsplit, List.countP_append]
  have hdrop : (l.drop k).countP p = 0 := by
    rw [List.countP_eq_zero]
    intro a ha
    rw [List.mem_iff_getElem] at ha
    rcases ha with ⟨i, hi, rfl⟩
    rw [List.getElem_drop]
    have := h (k + i) (by simp only [List.length_drop] at hi; omega) (by omega)
    simp [this]
  have htake : (l.take k).countP p ≤ (l.take k).length := List.countP_le_length
  have hlen : (l.take k).length = k := List.length_take_of_le hk
  omega

/-- Counting characterization of the `p`-th order statistic: any value `v` for which at least
`p + 1` elements of `l'` are `≤ v` and at most `p` elements are `< v` must equal `(sortAsc l)[p]`. -/
theorem eq_sortAsc_getElem_of_count_bounds {α : Type*} [LinearOrder α]
    {l l' : List α} (hperm : l'.Perm l) {p : ℕ} (hp : p < l.length) (v : α)
    (hle : p + 1 ≤ l'.countP (fun x => decide (x ≤ v)))
    (hlt : l'.countP (fun x => decide (x < v)) ≤ p) :
    v = (sortAsc l)[p]'(by rw [sortAsc_length]; exact hp) := by
  set s := sortAsc l
  have hs_len : s.length = l.length := sortAsc_length l
  have hs_perm : l'.Perm s := hperm.trans (sortAsc_perm l).symm
  have hs_pw : s.Pairwise (· ≤ ·) := sortAsc_pairwise l
  have hps : p < s.length := by omega
  apply le_antisymm
  · by_contra hnot
    push Not at hnot
    have hcnt_s : p + 1 ≤ s.countP (fun x => decide (x < v)) := by
      apply le_countP_of_forall_lt s _ (p + 1) (by omega)
      intro i hi hip
      have hsi : s[i] ≤ s[p] := pairwise_le_getElem hs_pw hi hps (by omega)
      exact decide_eq_true (lt_of_le_of_lt hsi hnot)
    rw [hs_perm.countP_eq] at hlt
    omega
  · by_contra hnot
    push Not at hnot
    have hcnt_s : s.countP (fun x => decide (x ≤ v)) ≤ p := by
      apply countP_le_of_forall_ge s _ p (by omega)
      intro j hj hpj
      have hsp : s[p] ≤ s[j] := pairwise_le_getElem hs_pw hps hj hpj
      exact decide_eq_false (not_le_of_gt (lt_of_lt_of_le hnot hsp))
    rw [hs_perm.countP_eq] at hle
    omega

/-- **Order-Statistic Partition Soundness (`selectRange` / `selectKthInPlace`)**:
If `l'` is a permutation of `l` partitioned at index `p`, then `l'[p]` equals the exact `p`-th
order statistic `(sortAsc l)[p]` from full merge-sorting.
Reference: C. A. R. Hoare, *Algorithm 65: FIND*, Commun. ACM 4(7), 1961
(`https://doi.org/10.1145/366622.366647`). -/
theorem partitioned_getElem_eq_mergeSort {α : Type*} [LinearOrder α]
    {l l' : List α} {p : ℕ} (hperm : l'.Perm l) (hpart : IsPartitionedAt l' p) :
    l'[p]'hpart.1 = (sortAsc l)[p]'(by rw [sortAsc_length, ← hperm.length_eq]; exact hpart.1) := by
  have hp_lt' : p < l'.length := hpart.1
  have hp_len : p < l.length := by rw [← hperm.length_eq]; exact hp_lt'
  have hle : p + 1 ≤ l'.countP (fun x => decide (x ≤ l'[p]'hpart.1)) := by
    apply le_countP_of_forall_lt l' _ (p + 1) (by omega)
    intro i hi hip
    rcases eq_or_lt_of_le (Nat.le_of_lt_succ hip) with rfl | hlt
    · exact decide_eq_true le_rfl
    · exact decide_eq_true (hpart.2.1 i hi hlt)
  have hlt : l'.countP (fun x => decide (x < l'[p]'hpart.1)) ≤ p := by
    apply countP_le_of_forall_ge l' _ p (by omega)
    intro j hj hpj
    rcases eq_or_lt_of_le hpj with rfl | hgt
    · exact decide_eq_false (lt_irrefl _)
    · exact decide_eq_false (not_lt_of_ge (hpart.2.2 j hj hgt))
  exact eq_sortAsc_getElem_of_count_bounds hperm hp_len (l'[p]'hpart.1) hle hlt

/-- **Dual-Stage Percentile Selection Soundness (`percentilesTwo` in `src/dsp/spectral.zig`)**:
First partitioning `l` at `il0` to obtain `l1`, then recursively partitioning ONLY the suffix
`l1.drop (il0 + 1)` at relative index `ih0 - (il0 + 1)` (for `il0 < ih0 < l.length`) yields
a combined list `l2 = l1.take (il0 + 1) ++ suffix2` that is simultaneously partitioned at BOTH
`il0` and `ih0`, hence `(l2[il0], l2[ih0]) = ((sortAsc l)[il0], (sortAsc l)[ih0])`!
Reference: R. W. Floyd & R. L. Rivest, *Expected Time Bounds for Selection*, Commun. ACM 18(3),
1975 (`https://doi.org/10.1145/360680.360691`). -/
theorem dual_partition_order_statistics {α : Type*} [LinearOrder α]
    {l l1 suffix2 : List α} {il0 ih0 : ℕ}
    (hperm1 : l1.Perm l)
    (hpart1 : IsPartitionedAt l1 il0)
    (hlt : il0 < ih0)
    (hih : ih0 < l.length)
    (hperm_suf : suffix2.Perm (l1.drop (il0 + 1)))
    (hpart_suf : IsPartitionedAt suffix2 (ih0 - (il0 + 1))) :
    let l2 := l1.take (il0 + 1) ++ suffix2
    have hl2_len : l2.length = l.length := by
      have h1 : l1.length = l.length := hperm1.length_eq
      have h2 : suffix2.length = (l1.drop (il0 + 1)).length := hperm_suf.length_eq
      simp only [l2, List.length_append, List.length_take]
      rw [h2, List.length_drop]
      omega
    l2.Perm l ∧
    IsPartitionedAt l2 il0 ∧
    IsPartitionedAt l2 ih0 ∧
    l2[il0]'(by omega) = (sortAsc l)[il0]'(by rw [sortAsc_length]; omega) ∧
    l2[ih0]'(by omega) = (sortAsc l)[ih0]'(by rw [sortAsc_length]; exact hih) := by
  intro l2 hl2_len
  have hl1_len : l1.length = l.length := hperm1.length_eq
  have htake_len : (l1.take (il0 + 1)).length = il0 + 1 :=
    List.length_take_of_le (by omega)
  have hsuf_len : suffix2.length = l.length - (il0 + 1) := by
    rw [hperm_suf.length_eq, List.length_drop, hl1_len]
  -- 1. l2 is a permutation of l
  have hperm2 : l2.Perm l := by
    have hsplit : l1.take (il0 + 1) ++ l1.drop (il0 + 1) = l1 := List.take_append_drop _ _
    have hp : (l1.take (il0 + 1) ++ suffix2).Perm (l1.take (il0 + 1) ++ l1.drop (il0 + 1)) :=
      List.Perm.append_left _ hperm_suf
    rw [hsplit] at hp
    exact hp.trans hperm1
  -- Every element of suffix2 is ≥ l1[il0]
  have hsuf_ge : ∀ x ∈ suffix2, l1[il0]'hpart1.1 ≤ x := by
    intro x hx
    rw [hperm_suf.mem_iff, List.mem_iff_getElem] at hx
    rcases hx with ⟨j, hj, rfl⟩
    rw [List.getElem_drop]
    exact hpart1.2.2 (il0 + 1 + j) (by simp only [List.length_drop] at hj; omega) (by omega)
  -- Helper access lemmas for l2
  have hl2_left : ∀ i (hi : i < il0 + 1),
      l2[i]'(by omega) = l1[i]'(by omega) := by
    intro i hi
    simp only [l2]
    rw [List.getElem_append_left (by rw [htake_len]; exact hi), List.getElem_take]
  have hl2_right : ∀ j (hj : il0 + 1 ≤ j) (hj2 : j < l2.length),
      l2[j]'hj2 = suffix2[j - (il0 + 1)]'(by omega) := by
    intro j hj hj2
    simp only [l2]
    rw [List.getElem_append_right (by rw [htake_len]; exact hj)]
    simp only [htake_len]
  -- 2. IsPartitionedAt l2 il0
  have hpart2_lo : IsPartitionedAt l2 il0 := by
    refine ⟨by omega, ?_, ?_⟩
    · intro i hi hilt
      rw [hl2_left i (by omega), hl2_left il0 (by omega)]
      exact hpart1.2.1 i (by omega) hilt
    · intro j hj hjgt
      rw [hl2_left il0 (by omega), hl2_right j (by omega) hj]
      exact hsuf_ge _ (List.getElem_mem _)
  -- 3. IsPartitionedAt l2 ih0
  have hpart2_hi : IsPartitionedAt l2 ih0 := by
    refine ⟨by omega, ?_, ?_⟩
    · intro i hi hilt
      rw [hl2_right ih0 (by omega) (by omega)]
      by_cases hile : i ≤ il0
      · rw [hl2_left i (by omega)]
        have h1 : l1[i]'(by omega) ≤ l1[il0]'hpart1.1 := by
          rcases eq_or_lt_of_le hile with rfl | hlt'
          · exact le_rfl
          · exact hpart1.2.1 i (by omega) hlt'
        exact le_trans h1 (hsuf_ge _ (List.getElem_mem _))
      · rw [hl2_right i (by omega) hi]
        exact hpart_suf.2.1 (i - (il0 + 1)) (by omega) (by omega)
    · intro j hj hjgt
      rw [hl2_right ih0 (by omega) (by omega), hl2_right j (by omega) hj]
      exact hpart_suf.2.2 (j - (il0 + 1)) (by omega) (by omega)
  -- 4 & 5. Both indices match mergeSort
  refine ⟨hperm2, hpart2_lo, hpart2_hi, ?_, ?_⟩
  · exact partitioned_getElem_eq_mergeSort hperm2 hpart2_lo
  · exact partitioned_getElem_eq_mergeSort hperm2 hpart2_hi

/-- **Upper-Neighbor Minimum Scan Soundness in `percentilesTwo` (`src/dsp/spectral.zig`)**:
After dual partitioning at `il0 < ih0`, the minimum over the subrange `l2[il0 + 1 .. ih0]`
(Zig's `work[il0 + 1 .. ih0 + 1]`) equals the exact `(il0 + 1)`-th order statistic `(sortAsc l)[il0 + 1]`. -/
theorem dual_partition_upper_neighbor_min {α : Type*} [LinearOrder α]
    {l l2 : List α} {il0 ih0 : ℕ}
    (hperm : l2.Perm l)
    (hpart_lo : IsPartitionedAt l2 il0)
    (hpart_hi : IsPartitionedAt l2 ih0)
    (hlt : il0 < ih0)
    {v : α}
    (hv_in : ∃ k, il0 + 1 ≤ k ∧ k ≤ ih0 ∧ ∃ hk : k < l2.length, l2[k]'hk = v)
    (hv_min : ∀ k (hk : k < l2.length), il0 + 1 ≤ k → k ≤ ih0 → v ≤ l2[k]'hk) :
    v = (sortAsc l)[il0 + 1]'(by rw [sortAsc_length, ← hperm.length_eq]; have := hpart_hi.1; omega) := by
  have hlen : l2.length = l.length := hperm.length_eq
  have hih_lt : ih0 < l2.length := hpart_hi.1
  rcases hv_in with ⟨kv, hkv_lo, hkv_hi, hkv_lt, rfl⟩
  -- Every index ≥ il0 + 1 has value ≥ l2[kv]
  have hge_all : ∀ j (hj : j < l2.length), il0 + 1 ≤ j → l2[kv]'hkv_lt ≤ l2[j]'hj := by
    intro j hj hjlo
    by_cases hjhi : j ≤ ih0
    · exact hv_min j hj hjlo hjhi
    · have h1 : l2[kv]'hkv_lt ≤ l2[ih0]'hih_lt := hv_min ih0 hih_lt (by omega) le_rfl
      have h2 : l2[ih0]'hih_lt ≤ l2[j]'hj := hpart_hi.2.2 j hj (by omega)
      exact le_trans h1 h2
  -- Every index ≤ il0 has value ≤ l2[kv]
  have hle_left : ∀ i (hi : i < l2.length), i ≤ il0 → l2[i]'hi ≤ l2[kv]'hkv_lt := by
    intro i hi hile
    have h1 : l2[i]'hi ≤ l2[il0]'hpart_lo.1 := by
      rcases eq_or_lt_of_le hile with rfl | hlt'
      · exact le_rfl
      · exact hpart_lo.2.1 i hi hlt'
    exact le_trans h1 (hpart_lo.2.2 kv hkv_lt (by omega))
  -- Count elements ≤ l2[kv]: all indices ≤ il0 (il0 + 1 of them) plus kv itself (at least il0 + 2)
  have hle_cnt : il0 + 2 ≤ l2.countP (fun x => decide (x ≤ l2[kv]'hkv_lt)) := by
    set v := l2[kv]'hkv_lt
    have hsplit := List.take_append_drop (il0 + 1) l2
    rw [← hsplit, List.countP_append]
    have htake : (l2.take (il0 + 1)).countP (fun x => decide (x ≤ v)) = il0 + 1 := by
      have hlen_t : (l2.take (il0 + 1)).length = il0 + 1 := List.length_take_of_le (by omega)
      have htake_eq : (l2.take (il0 + 1)).countP (fun x => decide (x ≤ v)) =
          (l2.take (il0 + 1)).length := by
        rw [List.countP_eq_length]
        intro a ha
        rw [List.mem_iff_getElem] at ha
        rcases ha with ⟨i, hi, rfl⟩
        rw [List.getElem_take]
        exact decide_eq_true (hle_left i (by omega) (by omega))
      rw [htake_eq, hlen_t]
    have hdrop_pos : 1 ≤ (l2.drop (il0 + 1)).countP (fun x => decide (x ≤ v)) := by
      have hmem : v ∈ l2.drop (il0 + 1) := by
        rw [List.mem_iff_getElem]
        refine ⟨kv - (il0 + 1), by rw [List.length_drop]; omega, ?_⟩
        rw [List.getElem_drop]
        dsimp only [v]
        congr 1
        omega
      have hpos := List.countP_pos_iff (p := fun x => decide (x ≤ v)).mpr ⟨v, hmem, by simp⟩
      omega
    omega
  -- Count elements < l2[kv]: no index ≥ il0 + 1 satisfies < l2[kv]
  have hlt_cnt : l2.countP (fun x => decide (x < l2[kv]'hkv_lt)) ≤ il0 + 1 := by
    apply countP_le_of_forall_ge l2 _ (il0 + 1) (by omega)
    intro j hj hjge
    exact decide_eq_false (not_lt_of_ge (hge_all j hj hjge))
  exact eq_sortAsc_getElem_of_count_bounds hperm (by omega) (l2[kv]'hkv_lt) hle_cnt hlt_cnt

/-- **Top-K Selection Soundness (`topK` in `src/dsp/spectral.zig`)**:
If `l` is a permutation of `top ++ rest`, every element in `top` dominates every element in `rest`,
and `top` is sorted descending, then `top` equals the top `top.length` elements of `l` sorted
descending (`(sortAsc l).reverse.take top.length`). -/
theorem topK_sound {α : Type*} [LinearOrder α]
    {l top rest : List α}
    (hperm : (top ++ rest).Perm l)
    (hdom : ∀ x ∈ top, ∀ y ∈ rest, y ≤ x)
    (hdesc : top.Pairwise (· ≥ ·)) :
    top = (sortAsc l).reverse.take top.length := by
  have hrev_len : (sortAsc l).reverse.length = l.length := by
    rw [List.length_reverse, sortAsc_length]
  have htop_le : top.length ≤ l.length := by
    have := hperm.length_eq
    simp only [List.length_append] at this
    omega
  apply List.ext_getElem
  · rw [List.length_take_of_le (by omega)]
  · intro i hi1 hi2
    rw [List.getElem_take, List.getElem_reverse]
    have hidx : (sortAsc l).length - 1 - i = l.length - 1 - i := by rw [sortAsc_length]
    -- Establish l' = rest ++ top.reverse is partitioned at index p = l.length - 1 - i
    set p := l.length - 1 - i
    have hrest_len : rest.length = l.length - top.length := by
      have := hperm.length_eq
      simp only [List.length_append] at this
      omega
    have hperm_rt' : (rest ++ top.reverse).Perm l := by
      have h1 : (rest ++ top.reverse).Perm (top.reverse ++ rest) := List.perm_append_comm
      have h2 : (top.reverse ++ rest).Perm (top ++ rest) := List.Perm.append_right rest (List.reverse_perm top)
      exact h1.trans (h2.trans hperm)
    have hp_lt : p < (rest ++ top.reverse).length := by
      rw [hperm_rt'.length_eq]; omega
    have hrev_idx : p - rest.length = top.length - 1 - i := by omega
    have hget_p : (rest ++ top.reverse)[p]'hp_lt = top[i]'hi1 := by
      rw [List.getElem_append_right (by omega)]
      rw [List.getElem_reverse]
      congr 1
      omega
    have hpart_p : IsPartitionedAt (rest ++ top.reverse) p := by
      refine ⟨hp_lt, ?_, ?_⟩
      · intro a ha halt
        rw [hget_p]
        by_cases har : a < rest.length
        · rw [List.getElem_append_left har]
          exact hdom _ (List.getElem_mem hi1) _ (List.getElem_mem har)
        · rw [List.getElem_append_right (by omega), List.getElem_reverse]
          have hidx_gt : i < top.length - 1 - (a - rest.length) := by omega
          exact (List.pairwise_iff_getElem.mp hdesc) i (top.length - 1 - (a - rest.length))
            hi1 (by omega) hidx_gt
      · intro b hb hbgt
        have hlen_rt : (rest ++ top.reverse).length = rest.length + top.length := by simp
        rw [hget_p, List.getElem_append_right (by omega), List.getElem_reverse]
        have hidx_lt : top.length - 1 - (b - rest.length) < i := by omega
        exact (List.pairwise_iff_getElem.mp hdesc) (top.length - 1 - (b - rest.length)) i
          (by omega) hi1 hidx_lt
    have heq := partitioned_getElem_eq_mergeSort hperm_rt' hpart_p
    rw [hget_p] at heq
    convert heq using 2

/-- Arithmetic mean over `Fin N` (`mean` in `src/dsp/spectral.zig`). -/
noncomputable def sampleMean {N : ℕ} (x : Fin N → ℝ) : ℝ :=
  if N = 0 then 0 else (∑ i : Fin N, x i) / (N : ℝ)

/-- Numerically stable two-pass variance with degrees-of-freedom offset `ddof`
(`variance` in `src/dsp/spectral.zig`).
Reference: T. F. Chan, G. H. Golub & R. J. LeVeque, *Algorithms for Computing the Sample Variance*,
Amer. Stat. 37(3), 1983 (`https://doi.org/10.1080/00031305.1983.10483115`). -/
noncomputable def twoPassVariance {N : ℕ} (x : Fin N → ℝ) (ddof : ℕ) : ℝ :=
  if N ≤ ddof then 0 else (∑ i : Fin N, (x i - sampleMean x) ^ 2) / ((N - ddof : ℕ) : ℝ)

/-- Two-pass variance is always non-negative (`var(x) ≥ 0`). -/
theorem twoPassVariance_nonneg {N : ℕ} (x : Fin N → ℝ) (ddof : ℕ) :
    0 ≤ twoPassVariance x ddof := by
  unfold twoPassVariance
  split_ifs with h
  · exact le_rfl
  · apply div_nonneg
    · exact Finset.sum_nonneg (fun i _ => sq_nonneg _)
    · exact Nat.cast_nonneg _

/-- Adding a constant `c` shifts the arithmetic mean by `c` (for `N > 0`). -/
theorem sampleMean_shift {N : ℕ} (hN : N ≠ 0) (x : Fin N → ℝ) (c : ℝ) :
    sampleMean (fun i => x i + c) = sampleMean x + c := by
  unfold sampleMean
  simp only [hN, ↓reduceIte]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hNr : (N : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hN
  field_simp [hNr]

/-- **Two-Pass Variance Shift Invariance**: adding any constant shift `c : ℝ` to all samples leaves
the two-pass variance identically unchanged (`var(x + c) = var(x)`). -/
theorem twoPassVariance_shift_invariant {N : ℕ} (x : Fin N → ℝ) (ddof : ℕ) (c : ℝ) :
    twoPassVariance (fun i => x i + c) ddof = twoPassVariance x ddof := by
  unfold twoPassVariance
  split_ifs with h
  · rfl
  · have hN : N ≠ 0 := by omega
    rw [sampleMean_shift hN x c]
    congr 1
    apply Finset.sum_congr rfl
    intro i _
    ring

/-- Scaling a signal by `s` scales its two-pass variance by `s²`. -/
theorem twoPassVariance_scale {N : ℕ} (x : Fin N → ℝ) (ddof : ℕ) (s : ℝ) :
    twoPassVariance (fun i => s * x i) ddof = s ^ 2 * twoPassVariance x ddof := by
  unfold twoPassVariance
  split_ifs with h
  · ring
  · have hN : N ≠ 0 := by omega
    have hm : sampleMean (fun i => s * x i) = s * sampleMean x := by
      unfold sampleMean
      simp only [hN, ↓reduceIte]
      rw [← Finset.mul_sum, mul_div_assoc]
    rw [hm]
    have hsum : ∑ i : Fin N, (s * x i - s * sampleMean x) ^ 2 =
        s ^ 2 * ∑ i : Fin N, (x i - sampleMean x) ^ 2 := by
      rw [Finset.mul_sum]
      apply Finset.sum_congr rfl
      intro i _
      ring
    rw [hsum, mul_div_assoc]

/-- Peak instantaneous power `max_i |x_i|²` of a nonempty complex signal (`paprLinear` in
`src/dsp/spectral.zig`). -/
noncomputable def peakPower {N : ℕ} (hN : 0 < N) (x : Fin N → ℂ) : ℝ :=
  Finset.univ.sup' ⟨⟨0, hN⟩, Finset.mem_univ _⟩ (fun i => Complex.normSq (x i))

/-- Average power `(1 / N) * ∑_i |x_i|²` of a complex signal (`paprLinear` in `src/dsp/spectral.zig`). -/
noncomputable def avgPower {N : ℕ} (x : Fin N → ℂ) : ℝ :=
  (∑ i : Fin N, Complex.normSq (x i)) / (N : ℝ)

/-- Peak-to-Average Power Ratio `PAPR = peakPower / avgPower` (`paprLinear` in `src/dsp/spectral.zig`). -/
noncomputable def papr {N : ℕ} (hN : 0 < N) (x : Fin N → ℂ) : ℝ :=
  peakPower hN x / avgPower x

/-- Peak power is always at least average power: `(1/N) * ∑_i |x_i|² ≤ max_i |x_i|²`. -/
theorem avgPower_le_peakPower {N : ℕ} (hN : 0 < N) (x : Fin N → ℂ) :
    avgPower x ≤ peakPower hN x := by
  unfold avgPower peakPower
  have hNr : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  rw [div_le_iff₀ hNr]
  calc
    ∑ i : Fin N, Complex.normSq (x i)
        ≤ ∑ _i : Fin N, Finset.univ.sup' ⟨⟨0, hN⟩, Finset.mem_univ _⟩ (fun j => Complex.normSq (x j)) := by
          apply Finset.sum_le_sum
          intro i _
          exact Finset.le_sup' (fun j => Complex.normSq (x j)) (Finset.mem_univ i)
    _ = Finset.univ.sup' ⟨⟨0, hN⟩, Finset.mem_univ _⟩ (fun j => Complex.normSq (x j)) * (N : ℝ) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]

/-- **PAPR Lower Bound (`paprLinear` / `paprDb` in `src/dsp/spectral.zig`)**:
For any non-zero finite complex signal `x : Fin N → ℂ` (`N ≥ 1`), average power is strictly
positive and `PAPR ≥ 1` (hence `paprDb = 10 log10(PAPR) ≥ 0`). -/
theorem papr_ge_one {N : ℕ} (hN : 0 < N) (x : Fin N → ℂ) (hnz : ∃ i : Fin N, x i ≠ 0) :
    0 < avgPower x ∧ 1 ≤ papr hN x := by
  rcases hnz with ⟨i0, hi0⟩
  have hsum_pos : 0 < ∑ i : Fin N, Complex.normSq (x i) := by
    have hpos0 : 0 < Complex.normSq (x i0) := Complex.normSq_pos.mpr hi0
    have hle : Complex.normSq (x i0) ≤ ∑ i : Fin N, Complex.normSq (x i) :=
      Finset.single_le_sum (fun i _ => Complex.normSq_nonneg (x i)) (Finset.mem_univ i0)
    linarith
  have havg_pos : 0 < avgPower x := div_pos hsum_pos (Nat.cast_pos.mpr hN)
  refine ⟨havg_pos, ?_⟩
  unfold papr
  rw [one_le_div havg_pos]
  exact avgPower_le_peakPower hN x

end SpectralAndStats

/-! ============================================================================
SECTION 2: Transcendental Range Reduction, Power/Amplitude ↔ dB & Windows
Source: `src/dsp/math.zig`, `src/dsp/window.zig`
============================================================================ -/

section TranscendentalsAndWindows

/-- **Exact `arctan` Reciprocal Range Reduction** (`fastAtanVec` high region in `src/dsp/math.zig`):
For all `x > 0`, `arctan(x) + arctan(1 / x) = π / 2` (NIST DLMF §4.23.27,
`https://dlmf.nist.gov/4.23`; Cephes `atan`, `https://www.netlib.org/cephes/`). -/
theorem arctan_add_arctan_inv {x : ℝ} (hx : 0 < x) :
    Real.arctan x + Real.arctan (1 / x) = Real.pi / 2 := by
  rw [one_div, Real.arctan_inv_of_pos hx]
  ring

/-- Equivalent bias form used directly in `fastAtanVec` (`src/dsp/math.zig`):
`arctan(x) = π / 2 + arctan(-1 / x)` for `x > 0`. -/
theorem arctan_hi_reduction {x : ℝ} (hx : 0 < x) :
    Real.arctan x = Real.pi / 2 + Real.arctan (-1 / x) := by
  have h := arctan_add_arctan_inv hx
  rw [neg_div, Real.arctan_neg]
  linarith

/-- **Exact `arctan` Middle-Region Range Reduction** (`fastAtanVec` mid region in `src/dsp/math.zig`):
For all `x > -1`, `arctan(x) = π / 4 + arctan((x - 1) / (x + 1))`
(Cephes 3-region reduction, `https://www.netlib.org/cephes/`). -/
theorem arctan_mid_reduction {x : ℝ} (hx : -1 < x) :
    Real.arctan x = Real.pi / 4 + Real.arctan ((x - 1) / (x + 1)) := by
  have hxp : 0 < x + 1 := by linarith
  have hlt : 1 * ((x - 1) / (x + 1)) < 1 := by
    rw [one_mul, div_lt_one hxp]
    linarith
  have hadd := Real.arctan_add hlt
  rw [Real.arctan_one] at hadd
  have hfrac : (1 + (x - 1) / (x + 1)) / (1 - 1 * ((x - 1) / (x + 1))) = x := by
    have hne : x + 1 ≠ 0 := ne_of_gt hxp
    field_simp [hne]
    ring
  rw [hfrac] at hadd
  exact hadd.symm

/-- Cephes 3-region reduced argument bound (`TAN_PI_OVER_8 = √2 - 1`, `TAN_3PI_OVER_8 = √2 + 1`
in `src/dsp/math.zig`): in the mid region `√2 - 1 < x ≤ √2 + 1`, the reduced argument satisfies
`|(x - 1) / (x + 1)| ≤ √2 - 1`. -/
theorem arctan_mid_arg_bound {x : ℝ}
    (hlo : Real.sqrt 2 - 1 ≤ x) (hhi : x ≤ Real.sqrt 2 + 1) :
    |(x - 1) / (x + 1)| ≤ Real.sqrt 2 - 1 := by
  have hs2 : 1 < Real.sqrt 2 := by
    rw [Real.lt_sqrt (by norm_num)]
    norm_num
  have hsq2 : Real.sqrt 2 * Real.sqrt 2 = 2 := Real.mul_self_sqrt (by norm_num)
  have hxp : 0 < x + 1 := by linarith
  rw [abs_le, le_div_iff₀ hxp, div_le_iff₀ hxp]
  constructor <;> nlinarith

/-- **Exact `tanh` Exponential Identity** (`fastTanhVec` in `src/dsp/math.zig`):
`tanh(x) = (1 - exp(-2x)) / (1 + exp(-2x))` for all `x : ℝ`
(NIST DLMF §4.28.4, `https://dlmf.nist.gov/4.28`). -/
theorem tanh_eq_one_sub_exp_div_one_add_exp (x : ℝ) :
    Real.tanh x = (1 - Real.exp (-2 * x)) / (1 + Real.exp (-2 * x)) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp x := Real.exp_pos x
  have hne : Real.exp x ≠ 0 := ne_of_gt hpos
  have hden : 1 + Real.exp (-2 * x) ≠ 0 := ne_of_gt (by positivity)
  have hcosh : Real.exp x + Real.exp (-x) ≠ 0 := ne_of_gt (by positivity)
  have hexp2 : Real.exp (-2 * x) = Real.exp (-x) / Real.exp x := by
    rw [← Real.exp_sub]
    ring_nf
  rw [hexp2]
  field_simp [hne, hcosh]

/-- Equivalence of `fastTanhVec`'s base-2 exponent scaling `TANH_NEG_2_LOG2E = -2 * log2(e)`
with `exp(-2x)` (`src/dsp/math.zig`). -/
theorem two_rpow_neg_two_log2e_eq_exp (x : ℝ) :
    (2 : ℝ) ^ (-2 * Real.logb 2 (Real.exp 1) * x) = Real.exp (-2 * x) := by
  have h2pos : (0 : ℝ) < 2 := by norm_num
  have hlog2 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  rw [Real.rpow_def_of_pos h2pos]
  congr 1
  rw [Real.logb, Real.log_exp]
  field_simp [hlog2]

/-- **Exact `exp2` Integer/Fractional Split** (`fastExp2Vec` in `src/dsp/math.zig`):
`2^(n + f) = 2^n * 2^f` for any integer `n : ℤ` and fractional part `f : ℝ`. -/
theorem exp2_int_frac_split (n : ℤ) (f : ℝ) :
    (2 : ℝ) ^ ((n : ℝ) + f) = (2 : ℝ) ^ n * (2 : ℝ) ^ f := by
  rw [Real.rpow_add (by norm_num : (0 : ℝ) < 2), Real.rpow_intCast]

/-- Linear power to decibels: `10 * log10(p)` (`powerToDbScalar` in `src/dsp/math.zig`,
IEC 60027-3). -/
noncomputable def powerToDb (p : ℝ) : ℝ := 10 * Real.logb 10 p

/-- Decibels to linear power: `10^(d / 10)` (`dbToPowerScalar` in `src/dsp/math.zig`). -/
noncomputable def dbToPower (d : ℝ) : ℝ := (10 : ℝ) ^ (d / 10)

/-- Linear amplitude to decibels: `20 * log10(a)` (`ampToDbScalar` in `src/dsp/math.zig`). -/
noncomputable def ampToDb (a : ℝ) : ℝ := 20 * Real.logb 10 a

/-- Decibels to linear amplitude: `10^(d / 20)` (`dbToAmpScalar` in `src/dsp/math.zig`). -/
noncomputable def dbToAmp (d : ℝ) : ℝ := (10 : ℝ) ^ (d / 20)

/-- Exact equivalence of Zig's `DB_POWER_TO_EXP2` implementation `2^(d * ln(10)/(10 * ln(2)))`
with `10^(d / 10)` (`dbToPowerScalar` in `src/dsp/math.zig`). -/
theorem dbToPower_eq_exp2 (d : ℝ) :
    (2 : ℝ) ^ (d * (Real.log 10 / (10 * Real.log 2))) = dbToPower d := by
  unfold dbToPower
  rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2),
      Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 10)]
  congr 1
  have hlog2 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  field_simp [hlog2]

/-- Exact equivalence of Zig's `DB_AMP_TO_EXP2` implementation `2^(d * ln(10)/(20 * ln(2)))`
with `10^(d / 20)` (`dbToAmpScalar` in `src/dsp/math.zig`). -/
theorem dbToAmp_eq_exp2 (d : ℝ) :
    (2 : ℝ) ^ (d * (Real.log 10 / (20 * Real.log 2))) = dbToAmp d := by
  unfold dbToAmp
  rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 2),
      Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 10)]
  congr 1
  have hlog2 : Real.log 2 ≠ 0 := ne_of_gt (Real.log_pos (by norm_num))
  field_simp [hlog2]

/-- **Power ↔ dB Exact Left Inverse**: `10 ^ ((10 * log10 p) / 10) = p` for `p > 0`. -/
theorem dbToPower_powerToDb {p : ℝ} (hp : 0 < p) :
    dbToPower (powerToDb p) = p := by
  unfold dbToPower powerToDb
  have hmul : 10 * Real.logb 10 p / 10 = Real.logb 10 p := by ring
  rw [hmul]
  exact Real.rpow_logb (by norm_num) (by norm_num) hp

/-- **Power ↔ dB Exact Right Inverse**: `10 * log10 (10 ^ (d / 10)) = d` for all `d : ℝ`. -/
theorem powerToDb_dbToPower (d : ℝ) :
    powerToDb (dbToPower d) = d := by
  unfold powerToDb dbToPower
  rw [Real.logb_rpow (by norm_num) (by norm_num)]
  ring

/-- **Amplitude ↔ dB Exact Left Inverse**: `10 ^ ((20 * log10 a) / 20) = a` for `a > 0`. -/
theorem dbToAmp_ampToDb {a : ℝ} (ha : 0 < a) :
    dbToAmp (ampToDb a) = a := by
  unfold dbToAmp ampToDb
  have hmul : 20 * Real.logb 10 a / 20 = Real.logb 10 a := by ring
  rw [hmul]
  exact Real.rpow_logb (by norm_num) (by norm_num) ha

/-- **Amplitude ↔ dB Exact Right Inverse**: `20 * log10 (10 ^ (d / 20)) = d` for all `d : ℝ`. -/
theorem ampToDb_dbToAmp (d : ℝ) :
    ampToDb (dbToAmp d) = d := by
  unfold ampToDb dbToAmp
  rw [Real.logb_rpow (by norm_num) (by norm_num)]
  ring

/-- Amplitude dB equals power dB of squared amplitude: `20 log10(a) = 10 log10(a²)` for `a > 0`. -/
theorem ampToDb_eq_powerToDb_sq {a : ℝ} (_ha : 0 < a) :
    ampToDb a = powerToDb (a ^ 2) := by
  unfold ampToDb powerToDb
  rw [Real.logb_pow]
  ring

/-- General symmetric cosine-sum window (`evalCosineWindow` with `.symmetric` in `src/dsp/window.zig`):
`w(k) = ∑_{m=0}^{M-1} (-1)^m a_m cos(2π m k / (N - 1))`.
Reference: F. J. Harris, *On the Use of Windows for Harmonic Analysis with the DFT*,
Proc. IEEE 66(1), 1978 (`https://doi.org/10.1109/PROC.1978.10837`). -/
noncomputable def cosineSumWindow {M : ℕ} (a : Fin M → ℝ) (N k : ℕ) : ℝ :=
  ∑ m : Fin M, ((-1 : ℝ) ^ m.val) * a m *
    Real.cos (2 * Real.pi * (m.val : ℝ) * (k : ℝ) / ((N - 1 : ℕ) : ℝ))

/-- **Exact Mirror Symmetry of Symmetric Cosine-Sum Windows** (`src/dsp/window.zig`):
For any coefficient vector `a`, window length `N ≥ 2`, and `k ≤ N - 1`,
`w(N - 1 - k) = w(k)`. -/
private theorem cos_mirror_angle (m k d : ℕ) (hd : 0 < d) (hk : k ≤ d) :
    Real.cos (2 * Real.pi * (m : ℝ) * ((d - k : ℕ) : ℝ) / (d : ℝ)) =
    Real.cos (2 * Real.pi * (m : ℝ) * (k : ℝ) / (d : ℝ)) := by
  have hD : (d : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (ne_of_gt hd)
  have hsub : ((d - k : ℕ) : ℝ) = (d : ℝ) - (k : ℝ) := Nat.cast_sub hk
  have hang : 2 * Real.pi * (m : ℝ) * ((d - k : ℕ) : ℝ) / (d : ℝ) =
      -(2 * Real.pi * (m : ℝ) * (k : ℝ) / (d : ℝ) - ((m : ℤ) : ℝ) * (2 * Real.pi)) := by
    rw [hsub, Int.cast_natCast]
    field_simp [hD]
    ring
  rw [hang, Real.cos_neg, Real.cos_sub_int_mul_two_pi]

theorem cosineSumWindow_symm {M : ℕ} (a : Fin M → ℝ) {N k : ℕ} (hN : 2 ≤ N) (hk : k ≤ N - 1) :
    cosineSumWindow a N (N - 1 - k) = cosineSumWindow a N k := by
  unfold cosineSumWindow
  apply Finset.sum_congr rfl
  intro m _
  rw [cos_mirror_angle m.val k (N - 1) (by omega) hk]

/-- Exact literature window coefficient tables matching `src/dsp/window.zig`:
- `HANN_COEFFS = {0.5, 0.5}`
- `HAMMING_COEFFS = {0.54, 0.46}` (Hamming 1977)
- `BLACKMAN_COEFFS = {0.42, 0.5, 0.08}` (Blackman & Tukey 1958)
- `BLACKMAN_HARRIS_COEFFS = {0.35875, 0.48829, 0.14128, 0.01168}` (Harris 1978,
  `https://doi.org/10.1109/PROC.1978.10837`)
- `FLAT_TOP_COEFFS = {0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368}`
  (ISO 18431-2 / Heinzel 2002, `https://holometer.fnal.gov/GH_FFT.pdf`) -/
def hannCoeffs : Fin 2 → ℝ := ![0.5, 0.5]
def hammingCoeffs : Fin 2 → ℝ := ![0.54, 0.46]
def blackmanCoeffs : Fin 3 → ℝ := ![0.42, 0.5, 0.08]
def blackmanHarrisCoeffs : Fin 4 → ℝ := ![0.35875, 0.48829, 0.14128, 0.01168]
def flatTopCoeffs : Fin 5 → ℝ := ![0.21557895, 0.41663158, 0.277263158, 0.083578947, 0.006947368]

noncomputable def hannWindow (N k : ℕ) : ℝ := cosineSumWindow hannCoeffs N k
noncomputable def hammingWindow (N k : ℕ) : ℝ := cosineSumWindow hammingCoeffs N k
noncomputable def blackmanWindow (N k : ℕ) : ℝ := cosineSumWindow blackmanCoeffs N k
noncomputable def blackmanHarrisWindow (N k : ℕ) : ℝ := cosineSumWindow blackmanHarrisCoeffs N k
noncomputable def flatTopWindow (N k : ℕ) : ℝ := cosineSumWindow flatTopCoeffs N k

theorem hannWindow_symm {N k : ℕ} (hN : 2 ≤ N) (hk : k ≤ N - 1) :
    hannWindow N (N - 1 - k) = hannWindow N k :=
  cosineSumWindow_symm hannCoeffs hN hk

theorem hammingWindow_symm {N k : ℕ} (hN : 2 ≤ N) (hk : k ≤ N - 1) :
    hammingWindow N (N - 1 - k) = hammingWindow N k :=
  cosineSumWindow_symm hammingCoeffs hN hk

theorem blackmanWindow_symm {N k : ℕ} (hN : 2 ≤ N) (hk : k ≤ N - 1) :
    blackmanWindow N (N - 1 - k) = blackmanWindow N k :=
  cosineSumWindow_symm blackmanCoeffs hN hk

theorem blackmanHarrisWindow_symm {N k : ℕ} (hN : 2 ≤ N) (hk : k ≤ N - 1) :
    blackmanHarrisWindow N (N - 1 - k) = blackmanHarrisWindow N k :=
  cosineSumWindow_symm blackmanHarrisCoeffs hN hk

theorem flatTopWindow_symm {N k : ℕ} (hN : 2 ≤ N) (hk : k ≤ N - 1) :
    flatTopWindow N (N - 1 - k) = flatTopWindow N k :=
  cosineSumWindow_symm flatTopCoeffs hN hk

/-- Explicit closed form of the Hann window: `0.5 - 0.5 * cos(2π k / (N - 1))`. -/
theorem hannWindow_eq (N k : ℕ) :
    hannWindow N k = 0.5 - 0.5 * Real.cos (2 * Real.pi * (k : ℝ) / ((N - 1 : ℕ) : ℝ)) := by
  unfold hannWindow cosineSumWindow hannCoeffs
  simp [Fin.sum_univ_two]
  ring

/-- **Hann Window Exact Bounds**: `0 ≤ 0.5 - 0.5 cos θ ≤ 1` for all `θ : ℝ`. -/
theorem hann_bounds (θ : ℝ) :
    0 ≤ (0.5 : ℝ) - 0.5 * Real.cos θ ∧ (0.5 : ℝ) - 0.5 * Real.cos θ ≤ 1 := by
  have h1 := Real.neg_one_le_cos θ
  have h2 := Real.cos_le_one θ
  constructor <;> linarith

/-- Hann window samples always lie in `[0, 1]`. -/
theorem hannWindow_bounds (N k : ℕ) :
    0 ≤ hannWindow N k ∧ hannWindow N k ≤ 1 := by
  rw [hannWindow_eq]
  exact hann_bounds _

/-- **Hann Window Exact Endpoint Zeros**: `w(0) = 0` and `w(N - 1) = 0` for all `N ≥ 2`. -/
theorem hannWindow_endpoints {N : ℕ} (hN : 2 ≤ N) :
    hannWindow N 0 = 0 ∧ hannWindow N (N - 1) = 0 := by
  have h0 : hannWindow N 0 = 0 := by
    rw [hannWindow_eq]
    simp
  refine ⟨h0, ?_⟩
  have hsym := hannWindow_symm hN (Nat.zero_le (N - 1))
  simp only [Nat.sub_zero] at hsym
  rw [hsym, h0]

/-- **Blackman Window Exact Endpoint Zeros**: `0.42 - 0.5 + 0.08 = 0` at `k = 0` and `k = N - 1`. -/
theorem blackmanWindow_endpoints {N : ℕ} (hN : 2 ≤ N) :
    blackmanWindow N 0 = 0 ∧ blackmanWindow N (N - 1) = 0 := by
  have h0 : blackmanWindow N 0 = 0 := by
    unfold blackmanWindow cosineSumWindow blackmanCoeffs
    simp [Fin.sum_univ_three]
    norm_num
  refine ⟨h0, ?_⟩
  have hsym := blackmanWindow_symm hN (Nat.zero_le (N - 1))
  simp only [Nat.sub_zero] at hsym
  rw [hsym, h0]

/-- **Equivalent Noise Bandwidth (ENBW) Lower Bound** (`windowMetrics` in `src/dsp/window.zig`):
For any real window `w : Fin N → ℝ` (`N ≥ 1`) with non-zero coherent sum,
`ENBW = N * (∑ w_i²) / (∑ w_i)² ≥ 1` (minimum achieved by the rectangular window).
Reference: F. J. Harris (1978), `https://doi.org/10.1109/PROC.1978.10837`. -/
theorem window_enbw_ge_one {N : ℕ} (w : Fin N → ℝ) (hsum : ∑ i : Fin N, w i ≠ 0) :
    1 ≤ (N : ℝ) * (∑ i : Fin N, (w i) ^ 2) / (∑ i : Fin N, w i) ^ 2 := by
  have hsq_pos : 0 < (∑ i : Fin N, w i) ^ 2 := sq_pos_of_ne_zero hsum
  rw [one_le_div hsq_pos]
  -- Algebraic identity: N * ∑ w_i² - (∑ w_i)² = (1/2) ∑_i ∑_j (w_i - w_j)² ≥ 0
  have hnonneg : 0 ≤ ∑ i : Fin N, ∑ j : Fin N, (w i - w j) ^ 2 :=
    Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => sq_nonneg _))
  have hexpand : ∑ i : Fin N, ∑ j : Fin N, (w i - w j) ^ 2 =
      2 * ((N : ℝ) * ∑ i : Fin N, (w i) ^ 2 - (∑ i : Fin N, w i) ^ 2) := by
    have h1 : ∀ i : Fin N, ∑ j : Fin N, (w i - w j) ^ 2 =
        (N : ℝ) * (w i) ^ 2 - (2 * ∑ j : Fin N, w j) * w i + ∑ j : Fin N, (w j) ^ 2 := by
      intro i
      have hsub : ∑ j : Fin N, (w i - w j) ^ 2 =
          ∑ j : Fin N, ((w i) ^ 2 - 2 * w i * w j + (w j) ^ 2) :=
        Finset.sum_congr rfl (fun j _ => by ring)
      rw [hsub, Finset.sum_add_distrib, Finset.sum_sub_distrib,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
          ← Finset.mul_sum]
      ring
    simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib,
             ← Finset.mul_sum,
             Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    ring
  linarith

end TranscendentalsAndWindows

/-! ============================================================================
SECTION 3: Gray Code, 8×8 SWAR Transpose, GF(256), CRC, Reed-Solomon & Viterbi
Source: `src/dsp/bits.zig`
============================================================================ -/

section BitManipAndCoding

/-- Binary-to-Gray code (`grayEncodeScalar(u64, x)` in `src/dsp/bits.zig`).
Reference: F. Gray, *Pulse Code Communication*, US Patent 2,632,058 (1953),
`https://patents.google.com/patent/US2632058A/en`. -/
def grayEncode (x : BitVec 64) : BitVec 64 := x ^^^ (x >>> 1)

/-- 6-step parallel-prefix Gray-to-binary decoder (`grayDecodeScalar(u64, g)` in `src/dsp/bits.zig`). -/
def grayDecode (g : BitVec 64) : BitVec 64 :=
  let v1 := g ^^^ (g >>> 1)
  let v2 := v1 ^^^ (v1 >>> 2)
  let v3 := v2 ^^^ (v2 >>> 4)
  let v4 := v3 ^^^ (v3 >>> 8)
  let v5 := v4 ^^^ (v4 >>> 16)
  v5 ^^^ (v5 >>> 32)

private theorem bv_ushiftRight_xor {w : ℕ} (a b : BitVec w) (k : ℕ) :
    (a ^^^ b) >>> k = (a >>> k) ^^^ (b >>> k) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_xor]

private theorem bv_ushiftRight_add {w : ℕ} (a : BitVec w) (m n : ℕ) :
    (a >>> m) >>> n = a >>> (m + n) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_ushiftRight]
  congr 1
  omega

private theorem bv_getLsbD_of_ge {w : ℕ} (a : BitVec w) {i : ℕ} (hi : w ≤ i) :
    a.getLsbD i = false := by
  simp only [BitVec.getLsbD, Nat.testBit, Nat.shiftRight_eq_div_pow]
  rw [Nat.div_eq_of_lt (lt_of_lt_of_le a.isLt (Nat.pow_le_pow_right (by omega) hi))]
  rfl

private theorem bv_ushiftRight_eq_zero {w : ℕ} (a : BitVec w) {k : ℕ} (hk : w ≤ k) :
    a >>> k = 0#w := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_ushiftRight, BitVec.getLsbD_zero]
  exact bv_getLsbD_of_ge a (by omega)

private theorem bv_shiftLeft_xor_distrib {w : ℕ} (a b : BitVec w) (k : ℕ) :
    (a ^^^ b) <<< k = (a <<< k) ^^^ (b <<< k) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_shiftLeft, BitVec.getLsbD_xor]
  cases decide (i < w) <;> cases decide (i < k) <;>
    cases a.getLsbD (i - k) <;> cases b.getLsbD (i - k) <;> rfl

private theorem gray_step_double {w : ℕ} (x : BitVec w) (k : ℕ) :
    let y := x ^^^ (x >>> k)
    y ^^^ (y >>> k) = x ^^^ (x >>> (2 * k)) := by
  intro y
  change (x ^^^ (x >>> k)) ^^^ ((x ^^^ (x >>> k)) >>> k) = x ^^^ (x >>> (2 * k))
  rw [bv_ushiftRight_xor, bv_ushiftRight_add, ← Nat.two_mul]
  rw [← BitVec.xor_assoc, BitVec.xor_assoc x (x >>> k) (x >>> k), BitVec.xor_self, BitVec.xor_zero]

/-- **Gray Code Left Inverse**: `grayDecode (grayEncode x) = x` for ALL `x : BitVec 64`
(pure bitwise telescoping over all `2^64` words, zero `bv_decide`). -/
theorem grayDecode_grayEncode (x : BitVec 64) :
    grayDecode (grayEncode x) = x := by
  unfold grayDecode grayEncode
  dsimp only
  have h1 := gray_step_double x 1
  dsimp only at h1
  rw [h1]
  have h2 := gray_step_double x 2
  dsimp only at h2
  rw [show (2 * 1 : ℕ) = 2 by rfl, h2]
  have h4 := gray_step_double x 4
  dsimp only at h4
  rw [show (2 * 2 : ℕ) = 4 by rfl, h4]
  have h8 := gray_step_double x 8
  dsimp only at h8
  rw [show (2 * 4 : ℕ) = 8 by rfl, h8]
  have h16 := gray_step_double x 16
  dsimp only at h16
  rw [show (2 * 8 : ℕ) = 16 by rfl, h16]
  have h32 := gray_step_double x 32
  dsimp only at h32
  rw [show (2 * 16 : ℕ) = 32 by rfl, h32, show (2 * 32 : ℕ) = 64 by rfl]
  rw [bv_ushiftRight_eq_zero x le_rfl, BitVec.xor_zero]

private theorem xor_shift_comm {w : ℕ} (v : BitVec w) (k : ℕ) :
    (v ^^^ (v >>> k)) ^^^ ((v ^^^ (v >>> k)) >>> 1) =
    (v ^^^ (v >>> 1)) ^^^ ((v ^^^ (v >>> 1)) >>> k) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]
  have heq : k + (1 + i) = 1 + (k + i) := by omega
  rw [heq]
  cases v.getLsbD i <;> cases v.getLsbD (k + i) <;>
    cases v.getLsbD (1 + i) <;> cases v.getLsbD (1 + (k + i)) <;> rfl

/-- **Gray Code Right Inverse**: `grayEncode (grayDecode y) = y` for ALL `y : BitVec 64`. -/
theorem grayEncode_grayDecode (y : BitVec 64) :
    grayEncode (grayDecode y) = y := by
  have hcomm : grayEncode (grayDecode y) = grayDecode (grayEncode y) := by
    unfold grayEncode grayDecode
    dsimp only
    rw [xor_shift_comm _ 32, xor_shift_comm _ 16, xor_shift_comm _ 8,
        xor_shift_comm _ 4, xor_shift_comm _ 2, xor_shift_comm _ 1]
  rw [hcomm, grayDecode_grayEncode]

/-- Population count (Hamming weight) of a `w`-bit vector (`@popCount` in `src/dsp/bits.zig`). -/
def bvPopcount {w : ℕ} (x : BitVec w) : ℕ :=
  (List.range w).countP (fun i => x.getLsbD i)

/-- Number of trailing 1-bits of a natural number `n`. -/
def trailingOnes (n : ℕ) : ℕ :=
  if n % 2 = 0 then 0 else 1 + trailingOnes (n / 2)
termination_by n
decreasing_by omega

private theorem testBit_succ_of_trailingOnes (n : ℕ) :
    ∀ i, (n + 1).testBit i =
      if i ≤ trailingOnes n then !(n.testBit i) else n.testBit i := by
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro i
    by_cases hmod : n % 2 = 0
    · have htr : trailingOnes n = 0 := by conv_lhs => unfold trailingOnes; simp [hmod]
      rw [htr]
      cases i with
      | zero =>
        simp [Nat.testBit_zero, Nat.add_mod, hmod]
      | succ j =>
        have hfalse : ¬(j + 1 ≤ 0) := by omega
        simp only [Nat.testBit_succ, hfalse, ↓reduceIte]
        have hdiv : (n + 1) / 2 = n / 2 := by omega
        rw [hdiv]
    · have htr : trailingOnes n = 1 + trailingOnes (n / 2) := by
        conv_lhs => unfold trailingOnes
        simp [hmod]
      rw [htr]
      cases i with
      | zero =>
        simp only [Nat.zero_le, ↓reduceIte, Nat.testBit_zero]
        have hm1 : n % 2 = 1 := by omega
        simp [Nat.add_mod, hm1]
      | succ j =>
        have hlt : n / 2 < n := by omega
        have hdiv : (n + 1) / 2 = n / 2 + 1 := by omega
        simp only [Nat.testBit_succ, hdiv, ih (n / 2) hlt j]
        have hiff : j + 1 ≤ 1 + trailingOnes (n / 2) ↔ j ≤ trailingOnes (n / 2) := by omega
        by_cases hj : j ≤ trailingOnes (n / 2)
        · simp [hiff.mpr hj, hj]
        · simp [mt hiff.mp hj, hj]

/-- **Gray Code Single-Bit Difference**: for ALL `x : BitVec 64` (including `0xFFFF_FFFF_FFFF_FFFF`
wraparound), `grayEncode x ^^^ grayEncode (x + 1)` has exactly ONE bit set (`1 <<< k` for
`k = min (trailingOnes x.toNat) 63`). -/
theorem grayEncode_succ_xor_eq_single_bit (x : BitVec 64) :
    ∃ k : Fin 64, grayEncode x ^^^ grayEncode (x + 1#64) = 1#64 <<< k.val := by
  let t := trailingOnes x.toNat
  refine ⟨⟨min t 63, by omega⟩, ?_⟩
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  have hdiff : ∀ j < 64, (x ^^^ (x + 1#64)).getLsbD j = decide (j ≤ t) := by
    intro j hj
    rw [BitVec.getLsbD_xor]
    have h1 : (x + 1#64).getLsbD j = (x.toNat + 1).testBit j := by
      rw [BitVec.getLsbD, BitVec.toNat_add, BitVec.toNat_ofNat,
          Nat.mod_eq_of_lt (by omega : 1 < 2 ^ 64), Nat.testBit_mod_two_pow]
      simp [hj]
    rw [h1, BitVec.getLsbD, testBit_succ_of_trailingOnes x.toNat j]
    dsimp only [t]
    by_cases hjt : j ≤ trailingOnes x.toNat
    · simp [hjt]
    · simp [hjt]
  -- Simplify LHS: grayEncode x ^^^ grayEncode (x + 1) = (x ^^^ (x + 1)) ^^^ ((x ^^^ (x + 1)) >>> 1)
  have hgx : grayEncode x ^^^ grayEncode (x + 1#64) =
      (x ^^^ (x + 1#64)) ^^^ ((x ^^^ (x + 1#64)) >>> 1) := by
    unfold grayEncode
    rw [bv_ushiftRight_xor]
    apply BitVec.eq_of_getLsbD_eq
    intro j _
    simp only [BitVec.getLsbD_xor]
    cases x.getLsbD j <;> cases (x >>> 1).getLsbD j <;>
      cases (x + 1#64).getLsbD j <;> cases ((x + 1#64) >>> 1).getLsbD j <;> rfl
  rw [hgx, BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight, hdiff i hi]
  -- Compute RHS: (1#64 <<< min t 63).getLsbD i = decide (i = min t 63)
  have hrhs : (1#64 <<< min t 63).getLsbD i = decide (i = min t 63) := by
    rw [BitVec.getLsbD_shiftLeft]
    by_cases heq : i = min t 63
    · subst heq
      simp [hi]
    · by_cases hlt : i < min t 63
      · simp [hi, hlt, heq]
      · have hbit : (1#64).getLsbD (i - min t 63) = false := by
          have h1 : (1#64).toNat = 1 := rfl
          rw [BitVec.getLsbD, h1]
          exact Bool.eq_false_iff.mpr (by rw [ne_eq, Nat.testBit_one_eq_true_iff_self_eq_zero]; omega)
        simp [hi, hlt, heq, hbit]
  rw [hrhs]
  have hmin : min t 63 = if t ≤ 63 then t else 63 := rfl
  by_cases hi1 : 1 + i < 64
  · rw [hdiff (1 + i) hi1]
    by_cases h1 : i ≤ t
    · by_cases h2 : 1 + i ≤ t
      · have h3 : decide (i = min t 63) = false := decide_eq_false (by rw [hmin]; split_ifs <;> omega)
        simp only [h1, h2, h3, decide_true, Bool.xor_self]
      · have h3 : decide (i = min t 63) = true := decide_eq_true (by rw [hmin]; split_ifs <;> omega)
        simp only [h1, h2, h3, decide_true, decide_false, Bool.xor_false]
    · have h2 : ¬(1 + i ≤ t) := by omega
      have h3 : decide (i = min t 63) = false := decide_eq_false (by rw [hmin]; split_ifs <;> omega)
      simp only [h1, h2, h3, decide_false, Bool.xor_false]
  · have hi63 : i = 63 := by omega
    rw [bv_getLsbD_of_ge _ (by omega)]
    subst hi63
    by_cases h1 : 63 ≤ t
    · have h3 : decide (63 = min t 63) = true := decide_eq_true (by rw [hmin]; split_ifs <;> omega)
      simp only [h1, decide_true, Bool.xor_false, h3]
    · have h3 : decide (63 = min t 63) = false := decide_eq_false (by rw [hmin]; split_ifs <;> omega)
      simp only [h1, decide_false, Bool.xor_false, h3]

private theorem bvPopcount_single_bit (k : Fin 64) :
    bvPopcount (1#64 <<< k.val) = 1 := by
  unfold bvPopcount
  have hbit : ∀ i ∈ List.range 64, (1#64 <<< k.val).getLsbD i = decide (i = k.val) := by
    intro i hi
    rw [List.mem_range] at hi
    rw [BitVec.getLsbD_shiftLeft]
    by_cases heq : i = k.val
    · subst heq; simp [hi]
    · by_cases hlt : i < k.val
      · simp [hi, hlt, heq]
      · have hbit0 : (1#64).getLsbD (i - k.val) = false := by
          have h1 : (1#64).toNat = 1 := rfl
          rw [BitVec.getLsbD, h1]
          exact Bool.eq_false_iff.mpr (by rw [ne_eq, Nat.testBit_one_eq_true_iff_self_eq_zero]; omega)
        simp [hi, hlt, heq, hbit0]
  rw [List.countP_congr (fun i hi => by rw [hbit i hi])]
  have hcount : ∀ n m : ℕ, m < n → (List.range n).countP (fun i => decide (i = m)) = 1 := by
    intro n
    induction n with
    | zero => intro m hm; omega
    | succ n ih =>
      intro m hm
      rw [List.range_succ, List.countP_append, List.countP_singleton]
      by_cases hmn : m = n
      · subst hmn
        have hz : (List.range m).countP (fun i => decide (i = m)) = 0 := by
          rw [List.countP_eq_zero]
          intro a ha
          rw [List.mem_range] at ha
          simp [Nat.ne_of_lt ha]
        simp [hz]
      · simp [Ne.symm hmn, ih m (by omega)]
  exact hcount 64 k.val k.isLt

/-- **Gray Code Unit Hamming Distance**: consecutive Gray codewords differ in EXACTLY 1 bit
for ALL `x : BitVec 64` (including wraparound). -/
theorem grayEncode_unit_hamming_distance (x : BitVec 64) :
    bvPopcount (grayEncode x ^^^ grayEncode (x + 1#64)) = 1 := by
  rcases grayEncode_succ_xor_eq_single_bit x with ⟨k, hk⟩
  rw [hk]
  exact bvPopcount_single_bit k

/-! ### Hacker's Delight 8×8 SWAR Bit-Matrix Transpose (`transposeBits8x8`) -/

/-- Exact Hacker's Delight §7-3 three-stage delta-swap masks from `src/dsp/bits.zig`
(H. S. Warren, Jr., *Hacker's Delight*, 2nd ed., §7-3, 2012,
`https://www.informit.com/store/hackers-delight-9780321842688`). -/
def SWAR_SWAP_1X1_MASK : BitVec 64 := 0x00AA_00AA_00AA_00AA#64
def SWAR_SWAP_2X2_MASK : BitVec 64 := 0x0000_CCCC_0000_CCCC#64
def SWAR_SWAP_4X4_MASK : BitVec 64 := 0x0000_0000_F0F0_F0F0#64

/-- Single Hacker's Delight delta-swap stage: `t = (m ^ (m >> delta)) & mask; m ^ t ^ (t << delta)`. -/
def swarStage (m : BitVec 64) (delta : ℕ) (mask : BitVec 64) : BitVec 64 :=
  let t := (m ^^^ (m >>> delta)) &&& mask
  m ^^^ t ^^^ (t <<< delta)

/-- Branchless 3-stage 8×8 SWAR bit-matrix transpose matching `transposeBits8x8` in `src/dsp/bits.zig`. -/
def transposeBits8x8 (m : BitVec 64) : BitVec 64 :=
  let m1 := swarStage m 7 SWAR_SWAP_1X1_MASK
  let m2 := swarStage m1 14 SWAR_SWAP_2X2_MASK
  swarStage m2 28 SWAR_SWAP_4X4_MASK

/-- Bitwise semantics of one disjoint delta-swap stage: if `mask` and `mask << delta` are disjoint,
then each index `i` with `mask[i] = true` swaps with `i + delta`, each `i ≥ delta` with
`mask[i - delta] = true` swaps with `i - delta`, and all other bits stay fixed. -/
private theorem swarStage_getLsbD (m mask : BitVec 64) (delta i : ℕ) (hi : i < 64)
    (hdisj : ∀ j < 64, !(mask.getLsbD j && (mask <<< delta).getLsbD j)) :
    (swarStage m delta mask).getLsbD i =
      if mask.getLsbD i then m.getLsbD (i + delta)
      else if delta ≤ i ∧ mask.getLsbD (i - delta) then m.getLsbD (i - delta)
      else m.getLsbD i := by
  have hd := hdisj i hi
  unfold swarStage
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_ushiftRight,
             BitVec.getLsbD_shiftLeft, hi, decide_true, Bool.true_and] at hd ⊢
  by_cases hm1 : mask.getLsbD i = true
  · simp only [hm1, Bool.true_and, Bool.not_eq_true'] at hd
    have hnot_lo : (!decide (i < delta) && mask.getLsbD (i - delta)) = false := hd
    simp only [hm1, Bool.and_true, ↓reduceIte]
    have hzero : (!decide (i < delta) &&
        ((m.getLsbD (i - delta) ^^ m.getLsbD (delta + (i - delta))) && mask.getLsbD (i - delta))) = false := by
      cases hlt : decide (i < delta) <;> cases hm2 : mask.getLsbD (i - delta) <;> simp_all
    rw [hzero, Bool.xor_false, Nat.add_comm delta i]
    cases m.getLsbD i <;> cases m.getLsbD (i + delta) <;> rfl
  · have hm1f : mask.getLsbD i = false := Bool.eq_false_iff.mpr hm1
    simp only [hm1f, Bool.and_false, Bool.xor_false, Bool.false_eq_true, ↓reduceIte]
    by_cases hdi : delta ≤ i
    · have hnotlt : decide (i < delta) = false := decide_eq_false (by omega)
      simp only [hdi, true_and, hnotlt, Bool.not_false, Bool.true_and]
      have hsubadd : delta + (i - delta) = i := by omega
      rw [hsubadd]
      by_cases hm2 : mask.getLsbD (i - delta) = true
      · simp only [hm2, Bool.and_true, ↓reduceIte]
        cases m.getLsbD i <;> cases m.getLsbD (i - delta) <;> rfl
      · have hm2f : mask.getLsbD (i - delta) = false := Bool.eq_false_iff.mpr hm2
        simp [hm2f]
    · have hlt : decide (i < delta) = true := decide_eq_true (by omega)
      simp [hdi, hlt]

private theorem swar1_mask_disj :
    ∀ j < 64, !(SWAR_SWAP_1X1_MASK.getLsbD j && (SWAR_SWAP_1X1_MASK <<< 7).getLsbD j) := by
  decide

private theorem swar2_mask_disj :
    ∀ j < 64, !(SWAR_SWAP_2X2_MASK.getLsbD j && (SWAR_SWAP_2X2_MASK <<< 14).getLsbD j) := by
  decide

private theorem swar3_mask_disj :
    ∀ j < 64, !(SWAR_SWAP_4X4_MASK.getLsbD j && (SWAR_SWAP_4X4_MASK <<< 28).getLsbD j) := by
  decide

/-- Index permutation realized by one stage of `swarStage`. -/
private def swarIdx (mask : BitVec 64) (delta i : ℕ) : ℕ :=
  if mask.getLsbD i then i + delta
  else if delta ≤ i ∧ mask.getLsbD (i - delta) then i - delta
  else i

private theorem swarStage_eq_swarIdx (m mask : BitVec 64) (delta i : ℕ) (hi : i < 64)
    (hdisj : ∀ j < 64, !(mask.getLsbD j && (mask <<< delta).getLsbD j)) :
    (swarStage m delta mask).getLsbD i = m.getLsbD (swarIdx mask delta i) := by
  rw [swarStage_getLsbD m mask delta i hi hdisj]
  unfold swarIdx
  split_ifs <;> rfl

private theorem swar_indices_transpose :
    ∀ r c : Fin 8,
      let i3 := r.val * 8 + c.val
      let i2 := swarIdx SWAR_SWAP_4X4_MASK 28 i3
      let i1 := swarIdx SWAR_SWAP_2X2_MASK 14 i2
      let i0 := swarIdx SWAR_SWAP_1X1_MASK 7 i1
      i2 < 64 ∧ i1 < 64 ∧ i0 = c.val * 8 + r.val := by
  decide

/-- **Hacker's Delight 8×8 SWAR Transpose Exactness (`transposeBits8x8`)**:
For ALL `m : BitVec 64` (all `2^64` bit matrices!) and ALL `(r, c) : Fin 8 × Fin 8`,
bit `(r, c)` of `transposeBits8x8 m` equals bit `(c, r)` of `m`.
Zero `bv_decide`, zero `native_decide`. -/
theorem transposeBits8x8_getLsbD (m : BitVec 64) (r c : Fin 8) :
    (transposeBits8x8 m).getLsbD (r.val * 8 + c.val) = m.getLsbD (c.val * 8 + r.val) := by
  have hrc := swar_indices_transpose r c
  dsimp only at hrc
  rcases hrc with ⟨hi2, hi1, hi0⟩
  unfold transposeBits8x8
  dsimp only
  rw [swarStage_eq_swarIdx _ _ 28 (r.val * 8 + c.val) (by omega) swar3_mask_disj]
  rw [swarStage_eq_swarIdx _ _ 14 _ hi2 swar2_mask_disj]
  rw [swarStage_eq_swarIdx _ _ 7 _ hi1 swar1_mask_disj]
  rw [hi0]

/-- **8×8 SWAR Transpose Involution**: `transposeBits8x8 (transposeBits8x8 m) = m` for ALL `m : BitVec 64`. -/
theorem transposeBits8x8_involutive (m : BitVec 64) :
    transposeBits8x8 (transposeBits8x8 m) = m := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let r : Fin 8 := ⟨i / 8, by omega⟩
  let c : Fin 8 := ⟨i % 8, Nat.mod_lt _ (by omega)⟩
  have hrc : r.val * 8 + c.val = i := by
    change (i / 8) * 8 + i % 8 = i
    omega
  rw [← hrc, transposeBits8x8_getLsbD, transposeBits8x8_getLsbD]

/-! ### GF(256) (`POLY_RS = 0x11D`) Exact Field Verification (`src/dsp/bits.zig`) -/

/-- Exact multiplication by `x` (`2`) modulo `POLY_RS = 0x11D` (`x^8 + x^4 + x^3 + x^2 + 1`,
CCSDS 131.0-B `https://public.ccsds.org/Pubs/131x0b4.pdf`, `Gf256.POLY_RS` in `src/dsp/bits.zig`). -/
def gf256Xtime (a : BitVec 8) : BitVec 8 :=
  if a.getLsbD 7 then (a <<< 1) ^^^ 0x1D#8 else a <<< 1

/-- 8-iteration Russian-peasant carryless multiplication modulo `0x11D`
(`Gf256.mulCarryless` in `src/dsp/bits.zig`). -/
def gf256MulLoop : ℕ → BitVec 8 → BitVec 8 → BitVec 8 → BitVec 8
  | 0, _, _, p => p
  | n + 1, a, b, p =>
    let p' := if b.getLsbD 0 then p ^^^ a else p
    gf256MulLoop n (gf256Xtime a) (b >>> 1) p'

/-- Exact `GF(256)` multiplication modulo `POLY_RS = 0x11D`. -/
def gf256Mul (a b : BitVec 8) : BitVec 8 := gf256MulLoop 8 a b 0#8

/-- 4-bit nibble lookup multiplication (`Gf256.mulSlice` in `src/dsp/bits.zig`):
`lo[a & 0x0F] ^ hi[a >> 4]` where `lo[nib] = mul(nib, c)` and `hi[nib] = mul(nib << 4, c)`. -/
def gf256NibbleMul (a c : BitVec 8) : BitVec 8 :=
  gf256Mul (a &&& 0x0F#8) c ^^^ gf256Mul ((a >>> 4) <<< 4) c

/-- Linear-recursive power `2^k` in `GF(256)` (matching `Gf256.init` table generation). -/
def gf256Pow2 : ℕ → BitVec 8
  | 0 => 1#8
  | k + 1 => gf256Xtime (gf256Pow2 k)

/-- Exact binary exponentiation `a^e` in `GF(256)` via structural fuel recursion
(depth 9 covers all `e < 512`, reducing instantly in the Lean kernel). -/
def gf256PowAux : ℕ → BitVec 8 → ℕ → BitVec 8
  | 0, _, _ => 1#8
  | fuel + 1, a, e =>
    if e = 0 then 1#8
    else
      let half := gf256PowAux fuel a (e / 2)
      let sq := gf256Mul half half
      if e % 2 = 0 then sq else gf256Mul sq a

def gf256Pow (a : BitVec 8) (e : ℕ) : BitVec 8 := gf256PowAux 9 a e

/-- Exact `Gf256.init` generator loop building the 255-entry `exp_tbl`. -/
def gf256ExpListAux : ℕ → BitVec 8 → List (BitVec 8)
  | 0, _ => []
  | n + 1, cur => cur :: gf256ExpListAux n (gf256Xtime cur)

theorem gf256Xtime_xor (a b : BitVec 8) :
    gf256Xtime (a ^^^ b) = gf256Xtime a ^^^ gf256Xtime b := by
  unfold gf256Xtime
  rw [BitVec.getLsbD_xor, bv_shiftLeft_xor_distrib]
  cases a.getLsbD 7 <;> cases b.getLsbD 7 <;>
    simp only [Bool.xor_false, Bool.xor_true, Bool.not_false, Bool.not_true,
               Bool.false_eq_true, ↓reduceIte] <;>
    (apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor];
     cases (a <<< 1).getLsbD i <;> cases (b <<< 1).getLsbD i <;> cases (0x1D#8).getLsbD i <;> rfl)

theorem gf256Xtime_zero : gf256Xtime 0#8 = 0#8 := by decide

private theorem gf256MulLoop_acc (n : ℕ) (a b p q : BitVec 8) :
    gf256MulLoop n a b (p ^^^ q) = gf256MulLoop n a b p ^^^ q := by
  induction n generalizing a b p with
  | zero => rfl
  | succ n ih =>
    unfold gf256MulLoop
    split_ifs
    · have h1 : (p ^^^ q) ^^^ a = (p ^^^ a) ^^^ q := by
        rw [BitVec.xor_assoc, BitVec.xor_comm q a, ← BitVec.xor_assoc]
      rw [h1, ih]
    · exact ih _ _ _

private theorem gf256MulLoop_xor_left (n : ℕ) (a1 a2 b p1 p2 : BitVec 8) :
    gf256MulLoop n (a1 ^^^ a2) b (p1 ^^^ p2) =
    gf256MulLoop n a1 b p1 ^^^ gf256MulLoop n a2 b p2 := by
  induction n generalizing a1 a2 b p1 p2 with
  | zero => rfl
  | succ n ih =>
    unfold gf256MulLoop
    rw [gf256Xtime_xor]
    split_ifs
    · have h1 : (p1 ^^^ p2) ^^^ (a1 ^^^ a2) = (p1 ^^^ a1) ^^^ (p2 ^^^ a2) := by
        apply BitVec.eq_of_getLsbD_eq; intro i _
        simp only [BitVec.getLsbD_xor]
        cases p1.getLsbD i <;> cases p2.getLsbD i <;> cases a1.getLsbD i <;> cases a2.getLsbD i <;> rfl
      rw [h1, ih]
    · exact ih _ _ _ _ _

private theorem gf256MulLoop_xor_right (n : ℕ) (a b1 b2 p1 p2 : BitVec 8) :
    gf256MulLoop n a (b1 ^^^ b2) (p1 ^^^ p2) =
    gf256MulLoop n a b1 p1 ^^^ gf256MulLoop n a b2 p2 := by
  induction n generalizing a b1 b2 p1 p2 with
  | zero => rfl
  | succ n ih =>
    unfold gf256MulLoop
    rw [BitVec.getLsbD_xor, bv_ushiftRight_xor]
    cases hb1 : b1.getLsbD 0 <;> cases hb2 : b2.getLsbD 0 <;>
      simp only [Bool.xor_false, Bool.xor_true, Bool.not_false, Bool.not_true,
                 Bool.false_eq_true, ↓reduceIte]
    · exact ih _ _ _ _ _
    · rw [BitVec.xor_assoc]
      exact ih _ _ _ _ _
    · have h1 : (p1 ^^^ p2) ^^^ a = (p1 ^^^ a) ^^^ p2 := by
        rw [BitVec.xor_assoc, BitVec.xor_comm p2 a, ← BitVec.xor_assoc]
      rw [h1]
      exact ih _ _ _ _ _
    · have h1 : (p1 ^^^ a) ^^^ (p2 ^^^ a) = p1 ^^^ p2 := by
        apply BitVec.eq_of_getLsbD_eq; intro i _
        simp only [BitVec.getLsbD_xor]
        cases p1.getLsbD i <;> cases p2.getLsbD i <;> cases a.getLsbD i <;> rfl
      rw [← h1]
      exact ih _ _ _ _ _

/-- **GF(256) Left Distributivity over XOR**: `(a ⊕ b) * c = (a * c) ⊕ (b * c)`. -/
theorem gf256Mul_xor_left (a b c : BitVec 8) :
    gf256Mul (a ^^^ b) c = gf256Mul a c ^^^ gf256Mul b c := by
  unfold gf256Mul
  have h := gf256MulLoop_xor_left 8 a b c 0#8 0#8
  simpa using h

/-- **GF(256) Right Distributivity over XOR**: `a * (b ⊕ c) = (a * b) ⊕ (a * c)`. -/
theorem gf256Mul_xor_right (a b c : BitVec 8) :
    gf256Mul a (b ^^^ c) = gf256Mul a b ^^^ gf256Mul a c := by
  unfold gf256Mul
  have h := gf256MulLoop_xor_right 8 a b c 0#8 0#8
  simpa using h

theorem gf256Mul_zero_right (a : BitVec 8) : gf256Mul a 0#8 = 0#8 := by
  have h := gf256Mul_xor_right a 0#8 0#8
  rw [BitVec.xor_self, BitVec.xor_self] at h
  exact h

theorem gf256Mul_zero_left (b : BitVec 8) : gf256Mul 0#8 b = 0#8 := by
  have h := gf256Mul_xor_left 0#8 0#8 b
  rw [BitVec.xor_self, BitVec.xor_self] at h
  exact h

/-- Basis decomposition of any `BitVec 8` over the 8 standard `GF(2)` basis vectors `1 <<< i`. -/
private def bv8BasisDecomp (a : BitVec 8) : BitVec 8 :=
  (if a.getLsbD 0 then 1#8 <<< 0 else 0#8) ^^^
  (if a.getLsbD 1 then 1#8 <<< 1 else 0#8) ^^^
  (if a.getLsbD 2 then 1#8 <<< 2 else 0#8) ^^^
  (if a.getLsbD 3 then 1#8 <<< 3 else 0#8) ^^^
  (if a.getLsbD 4 then 1#8 <<< 4 else 0#8) ^^^
  (if a.getLsbD 5 then 1#8 <<< 5 else 0#8) ^^^
  (if a.getLsbD 6 then 1#8 <<< 6 else 0#8) ^^^
  (if a.getLsbD 7 then 1#8 <<< 7 else 0#8)

private theorem bv8_basis_bit (b : Bool) (k i : ℕ) (hk : k < 8) (hi : i < 8) :
    (if b then 1#8 <<< k else 0#8).getLsbD i = (b && decide (i = k)) := by
  cases b with
  | false => simp
  | true =>
    simp only [↓reduceIte, Bool.true_and, BitVec.getLsbD_shiftLeft, hi, decide_true, Bool.true_and]
    by_cases heq : i = k
    · subst heq; simp
    · by_cases hlt : i < k
      · simp [hlt, heq]
      · have h1 : (1#8).toNat = 1 := rfl
        have hbit : (1#8).getLsbD (i - k) = false := by
          rw [BitVec.getLsbD, h1]
          exact Bool.eq_false_iff.mpr (by rw [ne_eq, Nat.testBit_one_eq_true_iff_self_eq_zero]; omega)
        simp [hlt, heq, hbit]

private theorem bv8_eq_basisDecomp (a : BitVec 8) : a = bv8BasisDecomp a := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold bv8BasisDecomp
  simp only [BitVec.getLsbD_xor,
    bv8_basis_bit _ 0 i (by omega) hi, bv8_basis_bit _ 1 i (by omega) hi,
    bv8_basis_bit _ 2 i (by omega) hi, bv8_basis_bit _ 3 i (by omega) hi,
    bv8_basis_bit _ 4 i (by omega) hi, bv8_basis_bit _ 5 i (by omega) hi,
    bv8_basis_bit _ 6 i (by omega) hi, bv8_basis_bit _ 7 i (by omega) hi]
  interval_cases i <;> simp

/-- Linear helper: any `GF(2)`-linear predicate on `BitVec 8` holds universally iff it holds on
the 8 basis vectors `1#8 <<< i`. -/
private theorem bv8_of_basis {P : BitVec 8 → Prop}
    (h0 : P 0#8)
    (hxor : ∀ x y, P x → P y → P (x ^^^ y))
    (hbasis : ∀ i : Fin 8, P (1#8 <<< i.val)) :
    ∀ a : BitVec 8, P a := by
  intro a
  rw [bv8_eq_basisDecomp a]
  unfold bv8BasisDecomp
  have hbit : ∀ i : Fin 8, P (if a.getLsbD i.val then 1#8 <<< i.val else 0#8) := by
    intro i; split_ifs; exact hbasis i; exact h0
  exact hxor _ _ (hxor _ _ (hxor _ _ (hxor _ _ (hxor _ _ (hxor _ _ (hxor _ _
    (hbit 0) (hbit 1)) (hbit 2)) (hbit 3)) (hbit 4)) (hbit 5)) (hbit 6)) (hbit 7)

private theorem gf256Mul_basis_one_right : ∀ i : Fin 8, gf256Mul (1#8 <<< i.val) 1#8 = 1#8 <<< i.val := by
  decide

private theorem gf256Mul_basis_one_left : ∀ i : Fin 8, gf256Mul 1#8 (1#8 <<< i.val) = 1#8 <<< i.val := by
  decide

private theorem gf256Mul_basis_xtime : ∀ i : Fin 8, gf256Mul (1#8 <<< i.val) 2#8 = gf256Xtime (1#8 <<< i.val) := by
  decide

private theorem gf256Mul_basis_comm :
    ∀ i j : Fin 8, gf256Mul (1#8 <<< i.val) (1#8 <<< j.val) = gf256Mul (1#8 <<< j.val) (1#8 <<< i.val) := by
  decide

private theorem gf256Mul_basis_assoc :
    ∀ i j k : Fin 8,
      gf256Mul (gf256Mul (1#8 <<< i.val) (1#8 <<< j.val)) (1#8 <<< k.val) =
      gf256Mul (1#8 <<< i.val) (gf256Mul (1#8 <<< j.val) (1#8 <<< k.val)) := by
  decide

/-- **GF(256) Multiplicative Identity (Right)**: `a * 1 = a`. -/
theorem gf256Mul_one_right (a : BitVec 8) : gf256Mul a 1#8 = a := by
  refine bv8_of_basis (P := fun x => gf256Mul x 1#8 = x) ?_ ?_ gf256Mul_basis_one_right a
  · exact gf256Mul_zero_left 1#8
  · intro x y hx hy; rw [gf256Mul_xor_left, hx, hy]

/-- **GF(256) Multiplicative Identity (Left)**: `1 * b = b`. -/
theorem gf256Mul_one_left (b : BitVec 8) : gf256Mul 1#8 b = b := by
  refine bv8_of_basis (P := fun y => gf256Mul 1#8 y = y) ?_ ?_ gf256Mul_basis_one_left b
  · exact gf256Mul_zero_right 1#8
  · intro x y hx hy; rw [gf256Mul_xor_right, hx, hy]

/-- `gf256Xtime a` equals `gf256Mul a 2#8` (multiplication by primitive element `α = 2`). -/
theorem gf256Xtime_eq_mul_two (a : BitVec 8) : gf256Xtime a = gf256Mul a 2#8 := by
  symm
  refine bv8_of_basis (P := fun x => gf256Mul x 2#8 = gf256Xtime x) ?_ ?_ gf256Mul_basis_xtime a
  · rw [gf256Mul_zero_left, gf256Xtime_zero]
  · intro x y hx hy; rw [gf256Mul_xor_left, gf256Xtime_xor, hx, hy]

/-- **GF(256) Commutativity**: `a * b = b * a` for all `a, b : BitVec 8`
(proved via `GF(2)` bilinearity from 64 basis pairs). -/
theorem gf256Mul_comm (a b : BitVec 8) : gf256Mul a b = gf256Mul b a := by
  refine bv8_of_basis (P := fun x => ∀ y, gf256Mul x y = gf256Mul y x) ?_ ?_ ?_ a b
  · intro y; rw [gf256Mul_zero_left, gf256Mul_zero_right]
  · intro x1 x2 h1 h2 y; rw [gf256Mul_xor_left, gf256Mul_xor_right, h1, h2]
  · intro i y
    refine bv8_of_basis (P := fun z => gf256Mul (1#8 <<< i.val) z = gf256Mul z (1#8 <<< i.val))
      ?_ ?_ (fun j => gf256Mul_basis_comm i j) y
    · rw [gf256Mul_zero_right, gf256Mul_zero_left]
    · intro y1 y2 h1 h2; rw [gf256Mul_xor_right, gf256Mul_xor_left, h1, h2]

/-- **GF(256) Associativity**: `(a * b) * c = a * (b * c)` for all `a, b, c : BitVec 8`
(proved via `GF(2)` trilinearity from 512 basis triples). -/
theorem gf256Mul_assoc (a b c : BitVec 8) :
    gf256Mul (gf256Mul a b) c = gf256Mul a (gf256Mul b c) := by
  refine bv8_of_basis (P := fun x => ∀ y z, gf256Mul (gf256Mul x y) z = gf256Mul x (gf256Mul y z))
    ?_ ?_ ?_ a b c
  · intro y z; simp [gf256Mul_zero_left]
  · intro x1 x2 h1 h2 y z; simp only [gf256Mul_xor_left, h1, h2]
  · intro i y z
    refine bv8_of_basis (P := fun u => ∀ v, gf256Mul (gf256Mul (1#8 <<< i.val) u) v =
        gf256Mul (1#8 <<< i.val) (gf256Mul u v)) ?_ ?_ ?_ y z
    · intro v; simp [gf256Mul_zero_right, gf256Mul_zero_left]
    · intro u1 u2 h1 h2 v; simp only [gf256Mul_xor_right, gf256Mul_xor_left, h1, h2]
    · intro j v
      refine bv8_of_basis (P := fun w => gf256Mul (gf256Mul (1#8 <<< i.val) (1#8 <<< j.val)) w =
          gf256Mul (1#8 <<< i.val) (gf256Mul (1#8 <<< j.val) w))
        ?_ ?_ (fun k => gf256Mul_basis_assoc i j k) v
      · simp [gf256Mul_zero_right]
      · intro w1 w2 h1 h2; simp only [gf256Mul_xor_right, h1, h2]

/-- **Nibble Lookup Table Multiplication Soundness (`Gf256.mulSlice` in `src/dsp/bits.zig`)**:
`lo[a & 0x0F] ^ hi[a >> 4] = gf256Mul a c` for all `a, c : BitVec 8`. -/
theorem gf256NibbleMul_eq_mul (a c : BitVec 8) :
    gf256NibbleMul a c = gf256Mul a c := by
  unfold gf256NibbleMul
  rw [← gf256Mul_xor_left]
  congr 1
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  interval_cases i <;> simp

theorem gf256Pow2_add (m n : ℕ) :
    gf256Pow2 (m + n) = gf256Mul (gf256Pow2 m) (gf256Pow2 n) := by
  induction n with
  | zero =>
    simp [gf256Pow2, gf256Mul_one_right]
  | succ n ih =>
    rw [← Nat.add_assoc, gf256Pow2, gf256Xtime_eq_mul_two, ih, gf256Mul_assoc,
        ← gf256Xtime_eq_mul_two, ← gf256Pow2]

private theorem gf256PowAux_two_eq_pow2 (fuel : ℕ) :
    ∀ e : ℕ, e < 2 ^ fuel → gf256PowAux fuel 2#8 e = gf256Pow2 e := by
  induction fuel with
  | zero =>
    intro e he
    have he0 : e = 0 := by omega
    subst he0; rfl
  | succ fuel ih =>
    intro e he
    unfold gf256PowAux
    by_cases he0 : e = 0
    · subst he0; rfl
    · simp only [he0, ↓reduceIte]
      have hhalf : e / 2 < 2 ^ fuel := by
        have : 2 ^ (fuel + 1) = 2 * 2 ^ fuel := by ring
        omega
      rw [ih (e / 2) hhalf, ← gf256Pow2_add]
      split_ifs with heven
      · congr 1; omega
      · rw [← gf256Xtime_eq_mul_two, ← gf256Pow2]
        congr 1; omega

theorem gf256Pow_two_eq_pow2 {e : ℕ} (he : e < 512) :
    gf256Pow 2#8 e = gf256Pow2 e :=
  gf256PowAux_two_eq_pow2 9 e he

/-- Single-multiply kernel witnesses for the repeated-squaring tower of `α = 2` mod `0x11D`
(each `decide` evaluates a single `gf256Mul` call, zero `native_decide`, zero recursion limits):
`2^1=0x02, 2^2=0x04, 2^4=0x10, 2^8=0x1D, 2^16=0x4C, 2^32=0x9D, 2^64=0x5F, 2^128=0x85`,
yielding `2^15=0x26 ≠ 1`, `2^51=0x0A ≠ 1`, `2^85=0xD6 ≠ 1`, and `2^255=0x01 = 1`. -/
private theorem gf256_p1 : gf256Pow2 1 = 0x02#8 := by decide
private theorem gf256_p2 : gf256Pow2 2 = 0x04#8 := by
  rw [show (2 : ℕ) = 1 + 1 by rfl, gf256Pow2_add, gf256_p1]; decide
private theorem gf256_p4 : gf256Pow2 4 = 0x10#8 := by
  rw [show (4 : ℕ) = 2 + 2 by rfl, gf256Pow2_add, gf256_p2]; decide
private theorem gf256_p8 : gf256Pow2 8 = 0x1D#8 := by
  conv_lhs => rw [show (8 : ℕ) = 4 + 4 by rfl]
  rw [gf256Pow2_add, gf256_p4]; decide
private theorem gf256_p16 : gf256Pow2 16 = 0x4C#8 := by
  rw [show (16 : ℕ) = 8 + 8 by rfl, gf256Pow2_add, gf256_p8]; decide
private theorem gf256_p32 : gf256Pow2 32 = 0x9D#8 := by
  rw [show (32 : ℕ) = 16 + 16 by rfl, gf256Pow2_add, gf256_p16]; decide
private theorem gf256_p64 : gf256Pow2 64 = 0x5F#8 := by
  rw [show (64 : ℕ) = 32 + 32 by rfl, gf256Pow2_add, gf256_p32]; decide
private theorem gf256_p128 : gf256Pow2 128 = 0x85#8 := by
  rw [show (128 : ℕ) = 64 + 64 by rfl, gf256Pow2_add, gf256_p64]; decide

private theorem gf256_p3 : gf256Pow2 3 = 0x08#8 := by
  rw [show (3 : ℕ) = 1 + 2 by rfl, gf256Pow2_add, gf256_p1, gf256_p2]; decide
private theorem gf256_p12 : gf256Pow2 12 = 0xCD#8 := by
  rw [show (12 : ℕ) = 4 + 8 by rfl, gf256Pow2_add, gf256_p4, gf256_p8]; decide
private theorem gf256_p15 : gf256Pow2 15 = 0x26#8 := by
  rw [show (15 : ℕ) = 3 + 12 by rfl, gf256Pow2_add, gf256_p3, gf256_p12]; decide
private theorem gf256_p48 : gf256Pow2 48 = 0x46#8 := by
  rw [show (48 : ℕ) = 16 + 32 by rfl, gf256Pow2_add, gf256_p16, gf256_p32]; decide
private theorem gf256_p51 : gf256Pow2 51 = 0x0A#8 := by
  rw [show (51 : ℕ) = 3 + 48 by rfl, gf256Pow2_add, gf256_p3, gf256_p48]; decide
private theorem gf256_p5 : gf256Pow2 5 = 0x20#8 := by
  rw [show (5 : ℕ) = 1 + 4 by rfl, gf256Pow2_add, gf256_p1, gf256_p4]; decide
private theorem gf256_p80 : gf256Pow2 80 = 0xFD#8 := by
  rw [show (80 : ℕ) = 16 + 64 by rfl, gf256Pow2_add, gf256_p16, gf256_p64]; decide
private theorem gf256_p85 : gf256Pow2 85 = 0xD6#8 := by
  rw [show (85 : ℕ) = 5 + 80 by rfl, gf256Pow2_add, gf256_p5, gf256_p80]; decide
private theorem gf256_p63 : gf256Pow2 63 = 0xA1#8 := by
  rw [show (63 : ℕ) = 15 + 48 by rfl, gf256Pow2_add, gf256_p15, gf256_p48]; decide
private theorem gf256_p192 : gf256Pow2 192 = 0x82#8 := by
  rw [show (192 : ℕ) = 64 + 128 by rfl, gf256Pow2_add, gf256_p64, gf256_p128]; decide

theorem gf256Pow2_255 : gf256Pow2 255 = 1#8 := by
  rw [show (255 : ℕ) = 63 + 192 by rfl, gf256Pow2_add, gf256_p63, gf256_p192]; decide

theorem gf256Pow2_mul_period (d k : ℕ) (hd : gf256Pow2 d = 1#8) :
    gf256Pow2 (d * k) = 1#8 := by
  induction k with
  | zero => simp [gf256Pow2]
  | succ k ih =>
    rw [Nat.mul_succ, gf256Pow2_add, ih, hd, gf256Mul_one_right]

private theorem gf256Pow2_gcd {a b : ℕ} (ha : gf256Pow2 a = 1#8) (hb : gf256Pow2 b = 1#8) :
    gf256Pow2 (Nat.gcd a b) = 1#8 := by
  induction a, b using Nat.gcd.induction with
  | H0 b => simpa using hb
  | H1 a b ha_pos ih =>
    rw [Nat.gcd_rec]
    apply ih _ ha
    have hdiv := Nat.div_add_mod b a
    have h1 : gf256Pow2 (a * (b / a) + b % a) = 1#8 := by rwa [hdiv]
    rw [gf256Pow2_add, gf256Pow2_mul_period a (b / a) ha, gf256Mul_one_left] at h1
    exact h1

private theorem proper_div_255_dvd {d : ℕ} (hlt : d < 255) (hdvd : d ∣ 255) :
    d ∣ 85 ∨ d ∣ 51 ∨ d ∣ 15 := by
  rcases hdvd with ⟨q, hq⟩
  have hq2 : 2 ≤ q := by nlinarith
  have hdiv : q ∣ 255 := ⟨d, by linarith⟩
  obtain ⟨p, hp_prime, hp_dvd⟩ := Nat.exists_prime_and_dvd (by omega : q ≠ 1)
  have hp255 : p ∣ 3 * 5 * 17 := dvd_trans hp_dvd hdiv
  have hp_cases : p = 3 ∨ p = 5 ∨ p = 17 := by
    rcases hp_prime.dvd_mul.mp hp255 with h35 | h17
    · rcases hp_prime.dvd_mul.mp h35 with h3 | h5
      · left; exact (Nat.prime_dvd_prime_iff_eq hp_prime (by norm_num)).mp h3
      · right; left; exact (Nat.prime_dvd_prime_iff_eq hp_prime (by norm_num)).mp h5
    · right; right; exact (Nat.prime_dvd_prime_iff_eq hp_prime (by norm_num)).mp h17
  rcases hp_cases with rfl | rfl | rfl
  · left
    rcases hp_dvd with ⟨r, hr⟩
    exact ⟨r, by nlinarith⟩
  · right; left
    rcases hp_dvd with ⟨r, hr⟩
    exact ⟨r, by nlinarith⟩
  · right; right
    rcases hp_dvd with ⟨r, hr⟩
    exact ⟨r, by nlinarith⟩

/-- **Primitive Generator `α = 2` Exact Multiplicative Order 255** (`POLY_RS = 0x11D`):
`2^255 = 1` AND `2^k ≠ 1` for EVERY `0 < k < 255`! -/
theorem gf256_generator_order_255 :
    gf256Pow2 255 = 1#8 ∧ ∀ k : ℕ, 0 < k → k < 255 → gf256Pow2 k ≠ 1#8 := by
  refine ⟨gf256Pow2_255, ?_⟩
  intro k hk0 hk255 heq
  set d := Nat.gcd k 255
  have hd_lt : d < 255 := lt_of_le_of_lt (Nat.gcd_le_left 255 hk0) hk255
  have hd_dvd : d ∣ 255 := Nat.gcd_dvd_right k 255
  have hd_pow : gf256Pow2 d = 1#8 := gf256Pow2_gcd heq gf256Pow2_255
  rcases proper_div_255_dvd hd_lt hd_dvd with ⟨q, hq⟩ | ⟨q, hq⟩ | ⟨q, hq⟩
  · have h85 : gf256Pow2 85 = 1#8 := by rw [hq]; exact gf256Pow2_mul_period d q hd_pow
    rw [gf256_p85] at h85; exact absurd h85 (by decide)
  · have h51 : gf256Pow2 51 = 1#8 := by rw [hq]; exact gf256Pow2_mul_period d q hd_pow
    rw [gf256_p51] at h51; exact absurd h51 (by decide)
  · have h15 : gf256Pow2 15 = 1#8 := by rw [hq]; exact gf256Pow2_mul_period d q hd_pow
    rw [gf256_p15] at h15; exact absurd h15 (by decide)

theorem gf256Pow2_mod_255 (k : ℕ) : gf256Pow2 (k % 255) = gf256Pow2 k := by
  have h := Nat.div_add_mod k 255
  conv_rhs => rw [← h]
  rw [gf256Pow2_add, gf256Pow2_mul_period 255 (k / 255) gf256Pow2_255, gf256Mul_one_left]

theorem gf256Pow2_ne_zero (k : ℕ) : gf256Pow2 k ≠ 0#8 := by
  intro hz
  have h1 : gf256Pow2 (k % 255) = 0#8 := by rw [gf256Pow2_mod_255, hz]
  have h255 : gf256Pow2 255 = gf256Mul (gf256Pow2 (k % 255)) (gf256Pow2 (255 - k % 255)) := by
    rw [← gf256Pow2_add]
    have hlt : k % 255 < 255 := Nat.mod_lt _ (by omega)
    congr 1; omega
  rw [gf256Pow2_255, h1, gf256Mul_zero_left] at h255
  exact absurd h255 (by decide)

/-- The exponential table `k : Fin 255 ↦ 2^k` (`Gf256.exp_tbl` in `src/dsp/bits.zig`). -/
def gf256Exp (k : Fin 255) : BitVec 8 := gf256Pow2 k.val

/-- Zig's `Gf256.init` iterative loop matches `gf256Pow2` at every index `k < 255`. -/
theorem gf256ExpListAux_getElem (n : ℕ) (start : BitVec 8) (k : ℕ) (hk : k < n) :
    (gf256ExpListAux n start)[k]'(by
      have hlen : ∀ m s, (gf256ExpListAux m s).length = m := by
        intro m; induction m with
        | zero => intro _; rfl
        | succ m ih => intro s; simp [gf256ExpListAux, ih]
      rw [hlen]; exact hk) = gf256Mul start (gf256Pow2 k) := by
  induction n generalizing start k with
  | zero => omega
  | succ n ih =>
    cases k with
    | zero =>
      simp [gf256ExpListAux, gf256Pow2, gf256Mul_one_right]
    | succ k =>
      simp only [gf256ExpListAux, List.getElem_cons_succ]
      rw [ih (gf256Xtime start) k (by omega)]
      rw [gf256Xtime_eq_mul_two, gf256Mul_assoc, gf256Mul_comm 2#8,
          ← gf256Xtime_eq_mul_two, ← gf256Pow2]

/-- `gf256Exp` maps `Fin 255` bijectively onto the 255 nonzero elements of `BitVec 8`. -/
theorem gf256Exp_bijective :
    Function.Bijective (fun k : Fin 255 => (⟨gf256Exp k, gf256Pow2_ne_zero k.val⟩ : {a : BitVec 8 // a ≠ 0#8})) := by
  have hpos : ∀ k : Fin 255, 0 < (gf256Exp k).toNat := by
    intro k
    by_contra h0
    have hto0 : (gf256Exp k).toNat = 0 := by omega
    exact gf256Pow2_ne_zero k.val (BitVec.eq_of_toNat_eq hto0)
  have hinj_exp : Function.Injective gf256Exp := by
    intro i j heq
    by_contra hne
    have hlt_or : i.val < j.val ∨ j.val < i.val := Nat.lt_or_gt_of_ne (fun h => hne (Fin.ext h))
    have hcontra : ∀ a b : Fin 255, a.val < b.val → gf256Pow2 a.val = gf256Pow2 b.val → False := by
      intro a b hab heq'
      have hmul : gf256Mul (gf256Pow2 a.val) (gf256Pow2 (255 - a.val)) =
                  gf256Mul (gf256Pow2 b.val) (gf256Pow2 (255 - a.val)) := by rw [heq']
      rw [← gf256Pow2_add, ← gf256Pow2_add] at hmul
      have h1 : a.val + (255 - a.val) = 255 := by omega
      have h2 : b.val + (255 - a.val) = 255 + (b.val - a.val) := by omega
      rw [h1, h2, gf256Pow2_255, gf256Pow2_add, gf256Pow2_255, gf256Mul_one_left] at hmul
      exact gf256_generator_order_255.2 (b.val - a.val) (by omega) (by omega) hmul.symm
    rcases hlt_or with h | h
    · exact hcontra i j h heq
    · exact hcontra j i h heq.symm
  -- Map Fin 255 → Fin 255 via `k ↦ (gf256Exp k).toNat - 1`, which is injective hence bijective!
  let f : Fin 255 → Fin 255 := fun k =>
    ⟨(gf256Exp k).toNat - 1, by
      have hlt : (gf256Exp k).toNat < 256 := (gf256Exp k).isLt
      have hgt := hpos k
      omega⟩
  have hf_inj : Function.Injective f := by
    intro i j hij
    have hval : (gf256Exp i).toNat - 1 = (gf256Exp j).toNat - 1 := congrArg Fin.val hij
    have h1 := hpos i
    have h2 := hpos j
    exact hinj_exp (BitVec.eq_of_toNat_eq (by omega))
  have hf_bij : Function.Bijective f := (Fintype.bijective_iff_injective_and_card f).mpr ⟨hf_inj, rfl⟩
  refine ⟨fun i j hij => hinj_exp (congrArg Subtype.val hij), ?_⟩
  rintro ⟨a, ha⟩
  have ha_pos : 0 < a.toNat := by
    by_contra h0
    have hto0 : a.toNat = (0#8).toNat := by simp; omega
    exact ha (BitVec.eq_of_toNat_eq hto0)
  have ha_lt : a.toNat < 256 := a.isLt
  obtain ⟨k, hk⟩ := hf_bij.2 ⟨a.toNat - 1, by omega⟩
  refine ⟨k, Subtype.ext ?_⟩
  have hval : (gf256Exp k).toNat - 1 = a.toNat - 1 := congrArg Fin.val hk
  have hkp := hpos k
  have heq_nat : (gf256Exp k).toNat = a.toNat := by omega
  exact BitVec.eq_of_toNat_eq heq_nat

/-- Exact discrete logarithm table `log_tbl` (`Gf256.log_tbl` in `src/dsp/bits.zig`),
defined as the unique inverse of `gf256Exp` on nonzero bytes (and `0` at `0`). -/
noncomputable def gf256Log (a : BitVec 8) : Fin 255 :=
  if ha : a = 0#8 then ⟨0, by omega⟩
  else Classical.choose (gf256Exp_bijective.2 ⟨a, ha⟩)

theorem gf256Exp_gf256Log {a : BitVec 8} (ha : a ≠ 0#8) :
    gf256Exp (gf256Log a) = a := by
  unfold gf256Log
  simp only [ha, ↓reduceDIte]
  exact congrArg Subtype.val (Classical.choose_spec (gf256Exp_bijective.2 ⟨a, ha⟩))

theorem gf256Log_gf256Exp (k : Fin 255) :
    gf256Log (gf256Exp k) = k := by
  have hne : gf256Exp k ≠ 0#8 := gf256Pow2_ne_zero k.val
  have heq : (⟨gf256Exp (gf256Log (gf256Exp k)), gf256Pow2_ne_zero _⟩ : {a : BitVec 8 // a ≠ 0#8}) =
      ⟨gf256Exp k, hne⟩ := Subtype.ext (gf256Exp_gf256Log hne)
  exact gf256Exp_bijective.1 heq

/-- **GF(256) Log/Exp Multiplication Table Soundness (`Gf256.mul` in `src/dsp/bits.zig`)**:
For ALL nonzero `a, b : BitVec 8`, `exp[(log[a] + log[b]) % 255] = gf256Mul a b`! -/
theorem gf256Exp_log_add_eq_mul {a b : BitVec 8} (ha : a ≠ 0#8) (hb : b ≠ 0#8) :
    gf256Exp ⟨((gf256Log a).val + (gf256Log b).val) % 255, Nat.mod_lt _ (by omega)⟩ =
    gf256Mul a b := by
  unfold gf256Exp
  dsimp only
  rw [gf256Pow2_mod_255, gf256Pow2_add]
  change gf256Mul (gf256Exp (gf256Log a)) (gf256Exp (gf256Log b)) = gf256Mul a b
  rw [gf256Exp_gf256Log ha, gf256Exp_gf256Log hb]

/-- Multiplicative inverse matching `Gf256.inv` (`exp_tbl[255 - log_tbl[a]]` in `src/dsp/bits.zig`). -/
noncomputable def gf256Inv (a : BitVec 8) : BitVec 8 :=
  if a = 0#8 then 0#8
  else gf256Exp ⟨(255 - (gf256Log a).val) % 255, Nat.mod_lt _ (by omega)⟩

/-- **GF(256) Multiplicative Inverse Soundness**: every nonzero `a : BitVec 8` satisfies
`gf256Mul a (gf256Inv a) = 1#8` and `gf256Mul (gf256Inv a) a = 1#8`! -/
theorem gf256Mul_inv {a : BitVec 8} (ha : a ≠ 0#8) :
    gf256Mul a (gf256Inv a) = 1#8 := by
  unfold gf256Inv
  simp only [ha, ↓reduceIte]
  conv_lhs => arg 1; rw [← gf256Exp_gf256Log ha]
  unfold gf256Exp
  dsimp only
  rw [← gf256Pow2_add, ← gf256Pow2_mod_255]
  have hlt : (gf256Log a).val < 255 := (gf256Log a).isLt
  have hmod : ((gf256Log a).val + (255 - (gf256Log a).val) % 255) % 255 = 0 := by
    by_cases hz : (gf256Log a).val = 0
    · simp [hz]
    · have h1 : (255 - (gf256Log a).val) % 255 = 255 - (gf256Log a).val :=
        Nat.mod_eq_of_lt (by omega)
      rw [h1]
      have h2 : (gf256Log a).val + (255 - (gf256Log a).val) = 255 := by omega
      rw [h2]
  rw [hmod]; rfl

theorem gf256Inv_mul {a : BitVec 8} (ha : a ≠ 0#8) :
    gf256Mul (gf256Inv a) a = 1#8 := by
  rw [gf256Mul_comm, gf256Mul_inv ha]

/-! ### CRC Linearity over `GF(2)[X]` and Bitwise Shift-Register Updates (`src/dsp/bits.zig`) -/

/-- Algebraic polynomial CRC remainder over `GF(2) = ZMod 2` for monic generator `G`
(W. W. Peterson & D. T. Brown, *Cyclic Codes for Error Detection*, Proc. IRE 49(1), 1961,
`https://doi.org/10.1109/JRPROC.1961.287814`). -/
noncomputable def crcPoly (G M : Polynomial (ZMod 2)) : Polynomial (ZMod 2) :=
  (M * Polynomial.X ^ G.natDegree) %ₘ G

/-- **Algebraic CRC Linearity over `GF(2)`**: `crc(A ⊕ B) = crc(A) ⊕ crc(B)` for zero-init,
zero-xorout polynomial CRC modulo any generator polynomial `G`. -/
theorem crcPoly_linear (G A B : Polynomial (ZMod 2)) :
    crcPoly G (A + B) = crcPoly G A + crcPoly G B := by
  unfold crcPoly
  rw [add_mul, Polynomial.add_modByMonic]

/-- Bitwise CRC shift-register step matching `CrcRuntime.update` (`!reflect_in`, `init = 0`,
`xor_out = 0` in `src/dsp/bits.zig`). -/
def crcBitStep (poly mask : BitVec 64) (topBit : ℕ) (state : BitVec 64) (inBit : Bool) : BitVec 64 :=
  let fb := state.getLsbD topBit ^^ inBit
  let shifted := (state <<< 1) &&& mask
  if fb then shifted ^^^ (poly &&& mask) else shifted

/-- Multi-bit zero-init CRC computation folding `crcBitStep` over a bit stream. -/
def crcBitsZeroInit (poly mask : BitVec 64) (topBit : ℕ) (bits : List Bool) : BitVec 64 :=
  bits.foldl (crcBitStep poly mask topBit) 0#64

private theorem bv_and_xor_distrib {w : ℕ} (a b m : BitVec w) :
    (a ^^^ b) &&& m = (a &&& m) ^^^ (b &&& m) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases m.getLsbD i <;> rfl

theorem crcBitStep_xor (poly mask : BitVec 64) (topBit : ℕ)
    (s1 s2 : BitVec 64) (b1 b2 : Bool) :
    crcBitStep poly mask topBit (s1 ^^^ s2) (b1 ^^ b2) =
    crcBitStep poly mask topBit s1 b1 ^^^ crcBitStep poly mask topBit s2 b2 := by
  unfold crcBitStep
  rw [BitVec.getLsbD_xor, bv_shiftLeft_xor_distrib, bv_and_xor_distrib]
  set p := poly &&& mask
  set x1 := (s1 <<< 1) &&& mask
  set x2 := (s2 <<< 1) &&& mask
  have hfb : ((s1.getLsbD topBit ^^ s2.getLsbD topBit) ^^ (b1 ^^ b2)) =
      ((s1.getLsbD topBit ^^ b1) ^^ (s2.getLsbD topBit ^^ b2)) := by
    cases s1.getLsbD topBit <;> cases s2.getLsbD topBit <;> cases b1 <;> cases b2 <;> rfl
  rw [hfb]
  cases (s1.getLsbD topBit ^^ b1) <;> cases (s2.getLsbD topBit ^^ b2) <;>
    simp only [Bool.xor_false, Bool.xor_true, Bool.not_false, Bool.not_true,
               Bool.false_eq_true, ↓reduceIte] <;>
    (apply BitVec.eq_of_getLsbD_eq; intro i _; simp only [BitVec.getLsbD_xor];
     cases x1.getLsbD i <;> cases x2.getLsbD i <;> cases p.getLsbD i <;> rfl)

/-- **Bit-Stream CRC Linearity (`CrcRuntime` with zero init & zero xor_out)**:
`crc(a ⊕ b) = crc(a) ⊕ crc(b)` for any equal-length bitstreams `a, b`. -/
theorem crcBitsZeroInit_xor (poly mask : BitVec 64) (topBit : ℕ) (a b : List Bool)
    (hlen : a.length = b.length) :
    crcBitsZeroInit poly mask topBit (List.zipWith (· ^^ ·) a b) =
    crcBitsZeroInit poly mask topBit a ^^^ crcBitsZeroInit poly mask topBit b := by
  unfold crcBitsZeroInit
  have hgen : ∀ (s1 s2 : BitVec 64) (xs ys : List Bool), xs.length = ys.length →
      (List.zipWith (· ^^ ·) xs ys).foldl (crcBitStep poly mask topBit) (s1 ^^^ s2) =
      xs.foldl (crcBitStep poly mask topBit) s1 ^^^ ys.foldl (crcBitStep poly mask topBit) s2 := by
    intro s1 s2 xs
    induction xs generalizing s1 s2 with
    | nil =>
      intro ys hy
      cases ys with
      | nil => rfl
      | cons _ _ => simp at hy
    | cons x xs ih =>
      intro ys hy
      cases ys with
      | nil => simp at hy
      | cons y ys =>
        simp only [List.zipWith_cons_cons, List.foldl_cons]
        rw [crcBitStep_xor]
        exact ih _ _ ys (Nat.succ.inj hy)
  have h0 := hgen 0#64 0#64 a b hlen
  simpa using h0

/-! ### Reed-Solomon Systematic Syndrome-Zero & Error-Syndrome Linearity (`src/dsp/bits.zig`) -/

/-- Reed-Solomon generator polynomial `g(X) = ∏_{i=0}^{nsym-1} (X - α^{fcr + i})` over any field `F`
(`rsGeneratorPoly` in `src/dsp/bits.zig`).
Reference: I. S. Reed & G. Solomon, *Polynomial Codes over Certain Finite Fields*, J. SIAM 8(2),
1960 (`https://doi.org/10.1137/0108018`). -/
noncomputable def rsGenerator {F : Type*} [Field F] (α : F) (fcr nsym : ℕ) : Polynomial F :=
  ∏ i ∈ Finset.range nsym, (Polynomial.X - Polynomial.C (α ^ (fcr + i)))

theorem rsGenerator_monic {F : Type*} [Field F] (α : F) (fcr nsym : ℕ) :
    (rsGenerator α fcr nsym).Monic := by
  unfold rsGenerator
  exact Polynomial.monic_prod_of_monic _ _ (fun i _ => Polynomial.monic_X_sub_C _)

theorem rsGenerator_eval_root {F : Type*} [Field F] (α : F) (fcr nsym : ℕ)
    {i : ℕ} (hi : i < nsym) :
    (rsGenerator α fcr nsym).eval (α ^ (fcr + i)) = 0 := by
  unfold rsGenerator
  rw [Polynomial.eval_prod]
  exact Finset.prod_eq_zero (Finset.mem_range.mpr hi) (by simp)

/-- Systematic Reed-Solomon codeword polynomial
`c(X) = X^{nsym} m(X) - (X^{nsym} m(X) mod g(X))` (`rsEncode` in `src/dsp/bits.zig`;
in characteristic 2 such as `GF(256)`, `-` equals `+` / XOR). -/
noncomputable def rsSystematicCodeword {F : Type*} [Field F]
    (α : F) (fcr nsym : ℕ) (m : Polynomial F) : Polynomial F :=
  Polynomial.X ^ nsym * m - (Polynomial.X ^ nsym * m) %ₘ (rsGenerator α fcr nsym)

/-- **Reed-Solomon Systematic Syndrome-Zero Theorem (`rsEncode` + `rsSyndromes`)**:
Every systematically encoded codeword vanishes at ALL `nsym` generator roots `α^{fcr + i}`
(`0 ≤ i < nsym`). -/
theorem rsSystematicCodeword_syndrome_zero {F : Type*} [Field F]
    (α : F) (fcr nsym : ℕ) (m : Polynomial F) {i : ℕ} (hi : i < nsym) :
    (rsSystematicCodeword α fcr nsym m).eval (α ^ (fcr + i)) = 0 := by
  unfold rsSystematicCodeword
  set g := rsGenerator α fcr nsym
  set p := Polynomial.X ^ nsym * m
  have hdiv := Polynomial.modByMonic_add_div p g
  have hsub : p - p %ₘ g = g * (p /ₘ g) := (eq_sub_of_add_eq' hdiv).symm
  rw [hsub, Polynomial.eval_mul, rsGenerator_eval_root α fcr nsym hi, zero_mul]

/-- **Reed-Solomon Error-Syndrome Invariance (`rsSyndromes` + `rsDecodeInPlace`)**:
For any corrupted codeword `r(X) = c(X) + e(X)` where `c(X)` is a systematic codeword,
every syndrome `S_i = r(α^{fcr + i})` equals `e(α^{fcr + i})`, depending ONLY on the error
polynomial `e(X)` (G. D. Forney, *On Decoding BCH Codes*, IEEE Trans. Inf. Theory 11(4), 1965,
`https://doi.org/10.1109/TIT.1965.1053825`). -/
theorem rs_error_syndrome_invariance {F : Type*} [Field F]
    (α : F) (fcr nsym : ℕ) (m e : Polynomial F) {i : ℕ} (hi : i < nsym) :
    (rsSystematicCodeword α fcr nsym m + e).eval (α ^ (fcr + i)) = e.eval (α ^ (fcr + i)) := by
  rw [Polynomial.eval_add, rsSystematicCodeword_syndrome_zero α fcr nsym m hi, zero_add]

/-- Syndrome evaluation is linear in the error polynomial. -/
theorem rs_syndrome_linear {F : Type*} [Field F] (α : F) (fcr i : ℕ) (e1 e2 : Polynomial F) :
    (e1 + e2).eval (α ^ (fcr + i)) = e1.eval (α ^ (fcr + i)) + e2.eval (α ^ (fcr + i)) :=
  Polynomial.eval_add

/-! ### Viterbi Add-Compare-Select (ACS) Optimality (`src/dsp/bits.zig`) -/

/-- Exact Viterbi Add-Compare-Select (ACS) butterfly step (`viterbiAcsStep` in `src/dsp/bits.zig`).
Returns `(survivorMetric, decisionBit)` where `true` selects branch 1 (`m1 + b1 < m0 + b0`)
and `false` selects branch 0 (`m0 + b0 ≤ m1 + b1`).
Reference: A. J. Viterbi, *Error Bounds for Convolutional Codes and an Asymptotically Optimum
Decoding Algorithm*, IEEE Trans. Inf. Theory 13(2), 1967
(`https://doi.org/10.1109/TIT.1967.1054010`). -/
def viterbiAcs {α : Type*} [LinearOrder α] [Add α] (m0 b0 m1 b1 : α) : α × Bool :=
  let t0 := m0 + b0
  let t1 := m1 + b1
  if t1 < t0 then (t1, true) else (t0, false)

/-- **Viterbi ACS Optimality**: the survivor metric equals `min(m0 + b0, m1 + b1)`, is `≤` both
branch totals, and equals the branch selected by the decision bit. -/
theorem viterbiAcs_optimal {α : Type*} [LinearOrder α] [Add α] (m0 b0 m1 b1 : α) :
    (viterbiAcs m0 b0 m1 b1).1 = min (m0 + b0) (m1 + b1) ∧
    (viterbiAcs m0 b0 m1 b1).1 ≤ m0 + b0 ∧
    (viterbiAcs m0 b0 m1 b1).1 ≤ m1 + b1 ∧
    (viterbiAcs m0 b0 m1 b1).1 =
      if (viterbiAcs m0 b0 m1 b1).2 then m1 + b1 else m0 + b0 := by
  by_cases h : m1 + b1 < m0 + b0
  · simp only [viterbiAcs, h, ↓reduceIte]
    exact ⟨(min_eq_right (le_of_lt h)).symm, le_of_lt h, le_rfl, trivial⟩
  · have hle : m0 + b0 ≤ m1 + b1 := not_lt.mp h
    simp only [viterbiAcs, h, Bool.false_eq_true, ↓reduceIte]
    exact ⟨(min_eq_left hle).symm, le_rfl, hle, trivial⟩

/-- Full rate-1/N trellis ACS butterfly step over `2 * H` states (`viterbiAcsStep` in `src/dsp/bits.zig`). -/
def viterbiAcsStep {α : Type*} [LinearOrder α] [Add α] {H : ℕ}
    (prevPm bm0 bm1 : Fin (2 * H) → α) (s : Fin (2 * H)) : α × Bool :=
  let p0 : Fin (2 * H) := ⟨s.val / 2, by omega⟩
  let p1 : Fin (2 * H) := ⟨s.val / 2 + H, by omega⟩
  viterbiAcs (prevPm p0) (bm0 s) (prevPm p1) (bm1 s)

theorem viterbiAcsStep_optimal {α : Type*} [LinearOrder α] [Add α] {H : ℕ}
    (prevPm bm0 bm1 : Fin (2 * H) → α) (s : Fin (2 * H)) :
    let p0 : Fin (2 * H) := ⟨s.val / 2, by omega⟩
    let p1 : Fin (2 * H) := ⟨s.val / 2 + H, by omega⟩
    (viterbiAcsStep prevPm bm0 bm1 s).1 = min (prevPm p0 + bm0 s) (prevPm p1 + bm1 s) :=
  (viterbiAcs_optimal _ _ _ _).1

/-- Saturating Viterbi ACS step (`+|` in `src/dsp/bits.zig` with saturation ceiling `cap`,
    e.g., `maxInt(u16) = 65535` or `maxInt(u32)`). -/
def viterbiAcsSat (cap m0 b0 m1 b1 : ℕ) : ℕ × Bool :=
  let t0 := min (m0 + b0) cap
  let t1 := min (m1 + b1) cap
  if t1 < t0 then (t1, true) else (t0, false)

/-- **Saturating Viterbi ACS Exactness Envelope**: Whenever both candidate branch totals stay
    within the saturation ceiling (`m0 + b0 ≤ cap` and `m1 + b1 ≤ cap`), the saturating ACS
    step (`+|`) produces the EXACT same survivor metric and decision bit as unbounded `viterbiAcs`. -/
theorem viterbiAcsSat_eq_exact_of_le (cap m0 b0 m1 b1 : ℕ)
    (h0 : m0 + b0 ≤ cap) (h1 : m1 + b1 ≤ cap) :
    viterbiAcsSat cap m0 b0 m1 b1 = viterbiAcs m0 b0 m1 b1 := by
  simp [viterbiAcsSat, viterbiAcs, Nat.min_eq_left h0, Nat.min_eq_left h1]

end BitManipAndCoding

/-! ============================================================================
SECTION 4: Linear Algebra: Cholesky, QR, Jacobi Givens & 2×2 Inverse
Source: `src/dsp/linalg.zig`
============================================================================ -/

section LinearAlgebra

/-- Squared Euclidean norm `‖v‖² = ∑_i |v_i|²` on `ℂ^k`. -/
noncomputable def cVecNormSq {k : ℕ} (v : Fin k → ℂ) : ℝ :=
  ∑ i : Fin k, Complex.normSq (v i)

private theorem cDot_self_eq_normSq {k : ℕ} (v : Fin k → ℂ) :
    star v ⬝ᵥ v = ((cVecNormSq v : ℝ) : ℂ) := by
  unfold cVecNormSq dotProduct
  push_cast
  apply Finset.sum_congr rfl
  intro i _
  rw [Pi.star_apply, RCLike.star_def, Complex.conj_mul']
  rw [← Complex.ofReal_pow, Complex.normSq_eq_norm_sq]

private theorem cDot_self_re_eq_normSq {k : ℕ} (v : Fin k → ℂ) :
    (star v ⬝ᵥ v).re = cVecNormSq v := by
  rw [cDot_self_eq_normSq, Complex.ofReal_re]

/-- **Cholesky Factorization Hermitian Soundness (`cholesky` in `src/dsp/linalg.zig`)**:
If `A = L * Lᴴ`, then `A` is Hermitian (`Aᴴ = A`).
Reference: G. H. Golub & C. F. Van Loan, *Matrix Computations*, 4th ed., §4.2.3 (2013),
`https://www.press.jhu.edu/books/title/10678/matrix-computations`. -/
theorem cholesky_isHermitian {n : ℕ} {A L : Matrix (Fin n) (Fin n) ℂ}
    (h : A = L * Lᴴ) : Aᴴ = A := by
  rw [h, Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose]

/-- **Cholesky Quadratic Form & Positive Semi-Definiteness**:
If `A = L * Lᴴ`, then for EVERY `x : Fin n → ℂ`,
`Re(xᴴ A x) = ‖Lᴴ x‖² ≥ 0` (and `xᴴ A x = (‖Lᴴ x‖² : ℂ)`). -/
theorem cholesky_posSemidef {n : ℕ} {A L : Matrix (Fin n) (Fin n) ℂ}
    (h : A = L * Lᴴ) (x : Fin n → ℂ) :
    (star x ⬝ᵥ (A *ᵥ x)).re = cVecNormSq (Lᴴ *ᵥ x) ∧ 0 ≤ (star x ⬝ᵥ (A *ᵥ x)).re := by
  have hquad : star x ⬝ᵥ (A *ᵥ x) = star (Lᴴ *ᵥ x) ⬝ᵥ (Lᴴ *ᵥ x) := by
    rw [h, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
        Matrix.star_mulVec, Matrix.conjTranspose_conjTranspose]
  rw [hquad, cDot_self_re_eq_normSq]
  refine ⟨rfl, Finset.sum_nonneg (fun i _ => Complex.normSq_nonneg _)⟩

/-- **QR Orthogonality & Least-Squares Pythagorean Identity (`qrDecompose` + `leastSquares` in
`src/dsp/linalg.zig`)**:
If `Qᴴ Q = I` and `A = Q * R`, then for ALL `x : Fin n → ℂ` and `b : Fin m → ℂ`,
`‖A x - b‖² = ‖R x - Qᴴ b‖² + ‖(I - Q Qᴴ) b‖²`.
Reference: G. H. Golub & C. F. Van Loan, *Matrix Computations*, 4th ed., §5.3 (2013),
`https://www.press.jhu.edu/books/title/10678/matrix-computations`. -/
theorem qr_least_squares_pythagorean {m n : ℕ}
    {A Q : Matrix (Fin m) (Fin n) ℂ} {R : Matrix (Fin n) (Fin n) ℂ}
    (hQR : A = Q * R) (hQ : Qᴴ * Q = 1) (x : Fin n → ℂ) (b : Fin m → ℂ) :
    cVecNormSq (A *ᵥ x - b) =
    cVecNormSq (R *ᵥ x - Qᴴ *ᵥ b) + cVecNormSq ((1 - Q * Qᴴ) *ᵥ b) := by
  set u : Fin n → ℂ := R *ᵥ x - Qᴴ *ᵥ b
  set r : Fin m → ℂ := (1 - Q * Qᴴ) *ᵥ b
  -- 1. Decompose A x - b = Q u - r
  have hdecomp : A *ᵥ x - b = Q *ᵥ u - r := by
    simp only [u, r, hQR, Matrix.mulVec_sub, Matrix.sub_mulVec, Matrix.one_mulVec,
               Matrix.mulVec_mulVec]
    abel
  -- 2. Qᴴ r = 0
  have hQr : Qᴴ *ᵥ r = 0 := by
    simp only [r, Matrix.mulVec_mulVec, Matrix.mul_sub, Matrix.mul_one, ← Matrix.mul_assoc, hQ,
               Matrix.one_mul, sub_self, Matrix.zero_mulVec]
  -- 3. Orthogonality: (Q u)ᴴ r = 0 and rᴴ (Q u) = 0
  have horth1 : star (Q *ᵥ u) ⬝ᵥ r = 0 := by
    rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, hQr, dotProduct_zero]
  have horth2 : star r ⬝ᵥ (Q *ᵥ u) = 0 := by
    have hconj : star (star (Q *ᵥ u) ⬝ᵥ r) = star r ⬝ᵥ (Q *ᵥ u) := by
      unfold dotProduct
      rw [star_sum]
      apply Finset.sum_congr rfl
      intro i _
      simp [mul_comm]
    rw [← hconj, horth1, star_zero]
  -- 4. Isometry: (Q u)ᴴ (Q u) = uᴴ u
  have hiso : star (Q *ᵥ u) ⬝ᵥ (Q *ᵥ u) = star u ⬝ᵥ u := by
    rw [Matrix.star_mulVec, ← Matrix.dotProduct_mulVec, Matrix.mulVec_mulVec, hQ, Matrix.one_mulVec]
  -- 5. Expand ‖Q u - r‖² = ‖u‖² + ‖r‖²
  have hdot : star (A *ᵥ x - b) ⬝ᵥ (A *ᵥ x - b) = star u ⬝ᵥ u + star r ⬝ᵥ r := by
    rw [hdecomp, star_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub,
        hiso, horth1, horth2]
    ring
  rw [← cDot_self_re_eq_normSq (A *ᵥ x - b), hdot, Complex.add_re,
      cDot_self_re_eq_normSq u, cDot_self_re_eq_normSq r]

/-- **QR Least-Squares Minimality Corollary**: any solution `xStar` of `R x = Qᴴ b`
globally minimizes `‖A x - b‖²` over all `x : Fin n → ℂ`. -/
theorem qr_least_squares_minimizer {m n : ℕ}
    {A Q : Matrix (Fin m) (Fin n) ℂ} {R : Matrix (Fin n) (Fin n) ℂ}
    (hQR : A = Q * R) (hQ : Qᴴ * Q = 1) (b : Fin m → ℂ) {xStar : Fin n → ℂ}
    (hsol : R *ᵥ xStar = Qᴴ *ᵥ b) (x : Fin n → ℂ) :
    cVecNormSq (A *ᵥ xStar - b) ≤ cVecNormSq (A *ᵥ x - b) := by
  rw [qr_least_squares_pythagorean hQR hQ xStar b,
      qr_least_squares_pythagorean hQR hQ x b, hsol, sub_self]
  have h0 : cVecNormSq (0 : Fin n → ℂ) = 0 := by
    unfold cVecNormSq
    simp
  rw [h0, zero_add]
  have hnn : 0 ≤ cVecNormSq (R *ᵥ x - Qᴴ *ᵥ b) :=
    Finset.sum_nonneg (fun i _ => Complex.normSq_nonneg _)
  linarith

/-- 2×2 Jacobi Givens rotation matrix `G(θ) = [[cos θ, sin θ], [-sin θ, cos θ]]`
matching the real symmetric case of `hermitianEigen` in `src/dsp/linalg.zig`.
Reference: C. G. J. Jacobi (1846), `https://doi.org/10.1515/crll.1846.30.51`;
G. H. Golub & C. F. Van Loan, *Matrix Computations*, 4th ed., §8.5 (2013),
`https://www.press.jhu.edu/books/title/10678/matrix-computations`. -/
noncomputable def givens (θ : ℝ) : Matrix (Fin 2) (Fin 2) ℝ :=
  !![Real.cos θ, Real.sin θ; -Real.sin θ, Real.cos θ]

/-- **Givens Rotation Orthogonality**: `G(θ)ᵀ G(θ) = I` and `G(θ) G(θ)ᵀ = I`. -/
theorem givens_orthogonal (θ : ℝ) :
    (givens θ)ᵀ * givens θ = 1 ∧ givens θ * (givens θ)ᵀ = 1 := by
  have hsc : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  constructor <;>
  · ext i j
    fin_cases i <;> fin_cases j <;>
      simp [givens, Matrix.mul_apply, Fin.sum_univ_two] <;> nlinarith

/-- **Givens Rotation Unit Determinant**: `det(G(θ)) = 1`. -/
theorem givens_det (θ : ℝ) : (givens θ).det = 1 := by
  rw [givens, Matrix.det_fin_two]
  simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
  have hsc := Real.cos_sq_add_sin_sq θ
  nlinarith

/-- Explicit `(0, 1)` entry of `G(θ)ᵀ A G(θ)` for symmetric `A = !![a, b; b, d]`. -/
theorem givens_symm_offdiag (a b d θ : ℝ) :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![a, b; b, d]
    ((givens θ)ᵀ * A * givens θ) 0 1 =
      b * Real.cos (2 * θ) + ((a - d) / 2) * Real.sin (2 * θ) := by
  intro A
  simp only [A, givens, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
             Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
  rw [Real.sin_two_mul, Real.cos_two_mul]
  have hsin2 : Real.sin θ ^ 2 = 1 - Real.cos θ ^ 2 := by
    have := Real.cos_sq_add_sin_sq θ; linarith
  have hgoal : (Real.cos θ * a + -Real.sin θ * b) * Real.sin θ +
      (Real.cos θ * b + -Real.sin θ * d) * Real.cos θ =
      b * (Real.cos θ ^ 2 - Real.sin θ ^ 2) +
      (a - d) / 2 * (2 * Real.sin θ * Real.cos θ) := by ring
  rw [hgoal, hsin2]
  ring

/-- **Jacobi Givens Off-Diagonal Annihilation**:
Choosing `tan(2θ) = 2b / (d - a)` annihilates BOTH off-diagonal entries of `G(θ)ᵀ A G(θ)`. -/
theorem givens_annihilates_offdiag {a b d θ : ℝ}
    (hda : d ≠ a) (hcos : Real.cos (2 * θ) ≠ 0)
    (htan : Real.tan (2 * θ) = 2 * b / (d - a)) :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![a, b; b, d]
    ((givens θ)ᵀ * A * givens θ) 0 1 = 0 ∧ ((givens θ)ᵀ * A * givens θ) 1 0 = 0 := by
  intro A
  have hda' : d - a ≠ 0 := sub_ne_zero.mpr hda
  have hsin : Real.sin (2 * θ) * (d - a) = 2 * b * Real.cos (2 * θ) := by
    rw [Real.tan_eq_sin_div_cos] at htan
    have h1 := (div_eq_div_iff hcos hda').mp htan
    linarith
  have h01 : ((givens θ)ᵀ * A * givens θ) 0 1 = 0 := by
    rw [givens_symm_offdiag]
    linarith
  have hsymm : ((givens θ)ᵀ * A * givens θ) 1 0 = ((givens θ)ᵀ * A * givens θ) 0 1 := by
    simp only [A, givens, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
               Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
    ring
  exact ⟨h01, by rw [hsymm, h01]⟩

/-- **Exact Zig `tau`/`t`/`c`/`s` Jacobi Parameterization Soundness (`hermitianEigen` in
`src/dsp/linalg.zig`)**: even when `a = d`, choosing `tau = (d - a)/(2b)`,
`t = sign(tau) / (|tau| + √(1 + tau²))`, `c = 1 / √(1 + t²)`, `s = t * c` satisfies
`c² + s² = 1` and annihilates `(Gᵀ A G)_{01} = 0`! -/
theorem jacobi_zig_cs_annihilates {a b d : ℝ} (hb : b ≠ 0) :
    let tau := (d - a) / (2 * b)
    let t := if 0 ≤ tau then 1 / (tau + Real.sqrt (1 + tau ^ 2))
             else -1 / (-tau + Real.sqrt (1 + tau ^ 2))
    let c := 1 / Real.sqrt (1 + t ^ 2)
    let s := t * c
    let G : Matrix (Fin 2) (Fin 2) ℝ := !![c, s; -s, c]
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![a, b; b, d]
    c ^ 2 + s ^ 2 = 1 ∧ (Gᵀ * A * G) 0 1 = 0 := by
  intro tau t c s G A
  have hrad_pos : 0 < 1 + tau ^ 2 := by positivity
  have hsq_rad : Real.sqrt (1 + tau ^ 2) ^ 2 = 1 + tau ^ 2 := Real.sq_sqrt (le_of_lt hrad_pos)
  -- Key quadratic equation: t^2 + 2 * tau * t - 1 = 0
  have ht_quad : t ^ 2 + 2 * tau * t - 1 = 0 := by
    dsimp only [t]
    split_ifs with htau
    · have hden : 0 < tau + Real.sqrt (1 + tau ^ 2) := by
        have := Real.sqrt_pos.mpr hrad_pos; linarith
      have hne : tau + Real.sqrt (1 + tau ^ 2) ≠ 0 := ne_of_gt hden
      field_simp [hne]
      nlinarith [hsq_rad]
    · have hden : 0 < -tau + Real.sqrt (1 + tau ^ 2) := by
        have := Real.sqrt_pos.mpr hrad_pos; linarith
      have hne : -tau + Real.sqrt (1 + tau ^ 2) ≠ 0 := ne_of_gt hden
      field_simp [hne]
      nlinarith [hsq_rad]
  have h1t2_pos : 0 < 1 + t ^ 2 := by positivity
  have hsq_c : Real.sqrt (1 + t ^ 2) ^ 2 = 1 + t ^ 2 := Real.sq_sqrt (le_of_lt h1t2_pos)
  have hcs : c ^ 2 + s ^ 2 = 1 := by
    dsimp only [s, c]
    have hne : Real.sqrt (1 + t ^ 2) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr h1t2_pos)
    field_simp [hne]
    nlinarith [hsq_c]
  refine ⟨hcs, ?_⟩
  simp only [G, A, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
             Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
  -- (Gᵀ A G)_{01} = c*s*(a - d) + (c^2 - s^2)*b = c^2 * (t*(a - d) + (1 - t^2)*b)
  have htau_def : d - a = 2 * b * tau := by
    dsimp only [tau]; field_simp [hb]
  have hinner : t * (a - d) + (1 - t ^ 2) * b = 0 := by
    linear_combination -t * htau_def - b * ht_quad
  have hfac : (c * a + -s * b) * s + (c * b + -s * d) * c =
      c ^ 2 * (t * (a - d) + (1 - t ^ 2) * b) := by
    dsimp only [s]; ring
  rw [hfac, hinner, mul_zero]

/-- **Jacobi Givens Trace & Frobenius Norm Preservation**:
For ANY angle `θ`, `G(θ)ᵀ A G(θ)` preserves trace (`a' + d' = a + d`) and total Frobenius norm
squared (`a'² + 2b'² + d'² = a² + 2b² + d²`). In particular, when the off-diagonal is annihilated
(`b' = 0`), `a'² + d'² = a² + 2b² + d²`, proving strict off-diagonal Frobenius norm reduction
whenever `b ≠ 0`! -/
theorem givens_preserves_trace_and_frobenius (a b d θ : ℝ) :
    let A : Matrix (Fin 2) (Fin 2) ℝ := !![a, b; b, d]
    let A' := (givens θ)ᵀ * A * givens θ
    A' 0 0 + A' 1 1 = a + d ∧
    (A' 0 0) ^ 2 + (A' 0 1) ^ 2 + (A' 1 0) ^ 2 + (A' 1 1) ^ 2 = a ^ 2 + 2 * b ^ 2 + d ^ 2 := by
  intro A A'
  have hsc := Real.cos_sq_add_sin_sq θ
  have hsimp :
      A' 0 0 = Real.cos θ ^ 2 * a - 2 * Real.cos θ * Real.sin θ * b + Real.sin θ ^ 2 * d ∧
      A' 0 1 = Real.cos θ * Real.sin θ * (a - d) + (Real.cos θ ^ 2 - Real.sin θ ^ 2) * b ∧
      A' 1 0 = Real.cos θ * Real.sin θ * (a - d) + (Real.cos θ ^ 2 - Real.sin θ ^ 2) * b ∧
      A' 1 1 = Real.sin θ ^ 2 * a + 2 * Real.cos θ * Real.sin θ * b + Real.cos θ ^ 2 * d := by
    refine ⟨?_, ?_, ?_, ?_⟩ <;>
    · simp only [A', A, givens, Matrix.mul_apply, Matrix.transpose_apply, Fin.sum_univ_two,
                 Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one]
      ring
  rcases hsimp with ⟨h00, h01, h10, h11⟩
  rw [h00, h01, h10, h11]
  have hsin2 : Real.sin θ ^ 2 = 1 - Real.cos θ ^ 2 := by linarith
  constructor
  · linear_combination (a + d) * hsc
  · have h1 : (Real.cos θ ^ 2 * a - 2 * Real.cos θ * Real.sin θ * b + Real.sin θ ^ 2 * d) ^ 2 +
        (Real.cos θ * Real.sin θ * (a - d) + (Real.cos θ ^ 2 - Real.sin θ ^ 2) * b) ^ 2 +
        (Real.cos θ * Real.sin θ * (a - d) + (Real.cos θ ^ 2 - Real.sin θ ^ 2) * b) ^ 2 +
        (Real.sin θ ^ 2 * a + 2 * Real.cos θ * Real.sin θ * b + Real.cos θ ^ 2 * d) ^ 2 =
        (Real.cos θ ^ 2 + Real.sin θ ^ 2) ^ 2 * (a ^ 2 + 2 * b ^ 2 + d ^ 2) := by ring
    rw [h1, hsc]; ring

/-- Corollary: when `A' 0 1 = 0` and `A' 1 0 = 0`, diagonal energy gains `2 * b²`! -/
theorem givens_annihilated_diag_frobenius {a b d θ : ℝ}
    (h01 : ((givens θ)ᵀ * !![a, b; b, d] * givens θ) 0 1 = 0)
    (h10 : ((givens θ)ᵀ * !![a, b; b, d] * givens θ) 1 0 = 0) :
    let A' := (givens θ)ᵀ * !![a, b; b, d] * givens θ
    (A' 0 0) ^ 2 + (A' 1 1) ^ 2 = a ^ 2 + 2 * b ^ 2 + d ^ 2 := by
  intro A'
  have hf := (givens_preserves_trace_and_frobenius a b d θ).2
  change (A' 0 0) ^ 2 + (A' 0 1) ^ 2 + (A' 1 0) ^ 2 + (A' 1 1) ^ 2 = a ^ 2 + 2 * b ^ 2 + d ^ 2 at hf
  have h01' : A' 0 1 = 0 := h01
  have h10' : A' 1 0 = 0 := h10
  rw [h01', h10'] at hf
  linarith

/-- Closed-form 2×2 matrix inverse matching `invert` (`n == 2` fast path in `src/dsp/linalg.zig`)
over any field `F` (covering both `ℝ` and `ℂ`). -/
def mat2Inv {F : Type*} [Field F] (a b c d : F) : Matrix (Fin 2) (Fin 2) F :=
  let invD := (a * d - b * c)⁻¹
  !![d * invD, -b * invD; -c * invD, a * invD]

/-- **2×2 Matrix Inverse Exactness**: for `det = a*d - b*c ≠ 0`, `A * A⁻¹ = I` and `A⁻¹ * A = I`. -/
theorem mat2_mul_inv {F : Type*} [Field F] {a b c d : F} (hdet : a * d - b * c ≠ 0) :
    !![a, b; c, d] * mat2Inv a b c d = 1 ∧ mat2Inv a b c d * !![a, b; c, d] = 1 := by
  set invD := (a * d - b * c)⁻¹
  have hmat : mat2Inv a b c d = !![d * invD, -b * invD; -c * invD, a * invD] := rfl
  have hmul : (a * d - b * c) * invD = 1 := mul_inv_cancel₀ hdet
  rw [hmat]
  constructor
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
    · linear_combination hmul
    · ring
    · ring
    · linear_combination hmul
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [Matrix.mul_apply, Fin.sum_univ_two]
    · linear_combination hmul
    · ring
    · ring
    · linear_combination hmul

end LinearAlgebra

/-! ============================================================================
SECTION 5: ALL 10 Fused SDR Kernels Exact Equivalence Proofs
Source: `src/dsp/fused.zig` (and referenced components in `convert.zig`,
`resample.zig`, `corr.zig`, `spectral.zig`, `osc.zig`, `math.zig`)
============================================================================ -/

section FusedSdrKernels

/-! ### Kernel 1: `iqConvert` = `dcRemove ∘ scale ∘ unpack` -/

/-- Exact ADC IQ wire formats supported by `iqConvert` (`src/dsp/fused.zig`). -/
inductive IqFormat where
  | u8_interleaved
  | i8_interleaved
  | i16_le_interleaved
  | packed_12bit_le
  deriving DecidableEq, Repr

/-- Exact normalization constants from `src/dsp/fused.zig` (`U8_CENTER_OFFSET = 127.5`,
`I8_INV_SCALE = 1/128`, `I16_INV_SCALE = 1/32768`, `I12_INV_SCALE = 1/2048`). -/
noncomputable def iqUnpackSample (fmt : IqFormat) (rawI rawQ : ℤ) : ℂ :=
  match fmt with
  | .u8_interleaved =>
      ⟨((rawI : ℝ) - 127.5) * (1 / 127.5), ((rawQ : ℝ) - 127.5) * (1 / 127.5)⟩
  | .i8_interleaved =>
      ⟨(rawI : ℝ) * (1 / 128), (rawQ : ℝ) * (1 / 128)⟩
  | .i16_le_interleaved =>
      ⟨(rawI : ℝ) * (1 / 32768), (rawQ : ℝ) * (1 / 32768)⟩
  | .packed_12bit_le =>
      ⟨(rawI : ℝ) * (1 / 2048), (rawQ : ℝ) * (1 / 2048)⟩

/-- Unfused stage 1: unpack raw integer IQ pairs to normalized complex samples. -/
noncomputable def iqUnpackStream (fmt : IqFormat) (raw : List (ℤ × ℤ)) : List ℂ :=
  raw.map (fun p => iqUnpackSample fmt p.1 p.2)

/-- Unfused stage 2: scale complex stream by real `extra_gain`. -/
noncomputable def iqScaleStream (gain : ℝ) (xs : List ℂ) : List ℂ :=
  xs.map (fun z => ⟨z.re * gain, z.im * gain⟩)

/-- Unfused stage 3: streaming EMA DC offset remover (`dc' = (1 - α)*dc + α*z`, `out = z - dc'`). -/
noncomputable def iqDcRemoveStream (alpha : ℝ) : ℂ → List ℂ → List ℂ × ℂ
  | dc, [] => ([], dc)
  | dc, z :: zs =>
      let dc' : ℂ := ⟨(1 - alpha) * dc.re + alpha * z.re, (1 - alpha) * dc.im + alpha * z.im⟩
      let out : ℂ := ⟨z.re - dc'.re, z.im - dc'.im⟩
      let (rest, dcFinal) := iqDcRemoveStream alpha dc' zs
      (out :: rest, dcFinal)

/-- Single-pass fused `iqConvert` kernel matching `src/dsp/fused.zig` lines 60-143. -/
noncomputable def fusedIqConvert (fmt : IqFormat) (gain alpha : ℝ) :
    ℂ → List (ℤ × ℤ) → List ℂ × ℂ
  | dc, [] => ([], dc)
  | dc, p :: ps =>
      let u := iqUnpackSample fmt p.1 p.2
      let re := u.re * gain
      let im := u.im * gain
      let dcr := (1 - alpha) * dc.re + alpha * re
      let dci := (1 - alpha) * dc.im + alpha * im
      let out : ℂ := ⟨re - dcr, im - dci⟩
      let (rest, dcFinal) := fusedIqConvert fmt gain alpha ⟨dcr, dci⟩ ps
      (out :: rest, dcFinal)

/-- **Fused Kernel 1 Equivalence (`iqConvert = dcRemove ∘ scale ∘ unpack`)**:
The single-pass fused `iqConvert` produces the EXACT same output sample stream AND final EMA DC
state as the 3-stage unfused pipeline `dcRemove ∘ scale ∘ unpack`. -/
theorem fused_iqConvert_equiv (fmt : IqFormat) (gain alpha : ℝ) (dc : ℂ) (raw : List (ℤ × ℤ)) :
    fusedIqConvert fmt gain alpha dc raw =
    iqDcRemoveStream alpha dc (iqScaleStream gain (iqUnpackStream fmt raw)) := by
  induction raw generalizing dc with
  | nil => rfl
  | cons p ps ih =>
    simp only [fusedIqConvert, iqUnpackStream, iqScaleStream, List.map_cons, iqDcRemoveStream]
    rw [ih]
    rfl

/-! ### Kernel 2: `mixDecimate` = `decimate ∘ fir ∘ mix(NCO)` -/

/-- Complex exponential `cis(θ) = exp(i θ)` (`Complex.cis` / `Nco.stepComplex` in `src/dsp/osc.zig`). -/
noncomputable def cis (θ : ℝ) : ℂ := Complex.exp (θ * Complex.I)

/-- Unfused NCO mixer: multiplies sample `n` by `cis(φ0 + n * ω)`. -/
noncomputable def ncoMix (ω φ0 : ℝ) (x : ℕ → ℂ) (n : ℕ) : ℂ :=
  x n * cis (φ0 + (n : ℝ) * ω)

/-- Unfused causal `L`-tap Complex×Real FIR filter with zero initial history. -/
noncomputable def firCausal {L : ℕ} (h : Fin L → ℝ) (x : ℕ → ℂ) (n : ℕ) : ℂ :=
  ∑ k : Fin L, (h k : ℂ) * (if k.val ≤ n then x (n - k.val) else 0)

/-- Unfused integer decimator by factor `M`. -/
def decimate (M : ℕ) (y : ℕ → ℂ) (m : ℕ) : ℂ := y (m * M)

/-- Fused `mixDecimate` (`Ddc.process` in `src/dsp/resample.zig` & `src/dsp/fused.zig`):
computes the FIR dot product ONLY at decimated indices `n = m * M` directly over mixed samples
(zero intermediate mixed buffer; zero wasted FIR evaluations on discarded phases!).
Reference: f. j. harris, *Multirate Signal Processing for Communication Systems*, 2nd ed.
(`https://doi.org/10.1017/9781009026413`). -/
noncomputable def fusedMixDecimate {L : ℕ} (M : ℕ) (ω φ0 : ℝ) (h : Fin L → ℝ)
    (x : ℕ → ℂ) (m : ℕ) : ℂ :=
  ∑ k : Fin L,
    (if k.val ≤ m * M then x (m * M - k.val) * cis (φ0 + ((m * M - k.val : ℕ) : ℝ) * ω) else 0) *
    (h k : ℂ)

/-- **Fused Kernel 2 Equivalence (`mixDecimate = decimate ∘ fir ∘ mix(NCO)`)**:
For every output sample `m`, `fusedMixDecimate` equals `(decimate M ∘ firCausal h ∘ ncoMix ω φ0) x m`. -/
theorem fused_mixDecimate_equiv {L : ℕ} (M : ℕ) (ω φ0 : ℝ) (h : Fin L → ℝ)
    (x : ℕ → ℂ) (m : ℕ) :
    fusedMixDecimate M ω φ0 h x m = decimate M (firCausal h (ncoMix ω φ0 x)) m := by
  unfold fusedMixDecimate decimate firCausal ncoMix
  apply Finset.sum_congr rfl
  intro k _
  split_ifs <;> ring

/-! ### Kernel 3: `channelize` = `extractChannels ∘ batchedFft ∘ polyphaseFir` -/

/-- Unfused Stage 1: `M`-branch polyphase FIR analysis filter bank (`PfbChannelizer.processFrame`
in `src/dsp/resample.zig`, commutator feeds `x[f*M + (M - 1 - b)]` into branch `b`).
Reference: f. j. harris, *Multirate Signal Processing for Communication Systems*, 2nd ed.
(`https://doi.org/10.1017/9781009026413`). -/
noncomputable def polyphaseFir (M P : ℕ) (h : Fin M → Fin P → ℝ) (x : ℕ → ℂ)
    (frame : ℕ) (b : Fin M) : ℂ :=
  ∑ k : Fin P,
    (h b k : ℂ) * (if k.val ≤ frame then x ((frame - k.val) * M + (M - 1 - b.val)) else 0)

/-- Unfused Stage 2: batched unscaled `M`-point IFFT across frames (exact transform in
`PfbChannelizer.processFrame`: `executeUnscaled(..., .inverse)`). -/
noncomputable def batchedIfft (M : ℕ) (polyFrames : ℕ → Fin M → ℂ) (frame : ℕ) (ch : Fin M) : ℂ :=
  ∑ b : Fin M,
    polyFrames frame b * Complex.exp (2 * Real.pi * Complex.I * (ch.val * b.val : ℝ) / (M : ℝ))

/-- Unfused Stage 3: selective channel extraction into row-major `(selected × frames)` layout. -/
def extractChannels {M K : ℕ} (selected : Fin K → Fin M) (allCh : ℕ → Fin M → ℂ)
    (ci : Fin K) (frame : ℕ) : ℂ :=
  allCh frame (selected ci)

/-- Fused `channelize` kernel (`src/dsp/fused.zig` lines 167-194): executes polyphase FIR and
unscaled IFFT frame-by-frame and writes only `selected` channels directly into row-major output. -/
noncomputable def fusedChannelize {M P K : ℕ} (h : Fin M → Fin P → ℝ)
    (x : ℕ → ℂ) (selected : Fin K → Fin M) (ci : Fin K) (frame : ℕ) : ℂ :=
  let ch := selected ci
  ∑ b : Fin M,
    (∑ k : Fin P,
      (if k.val ≤ frame then x ((frame - k.val) * M + (M - 1 - b.val)) else 0) * (h b k : ℂ)) *
    Complex.exp (2 * Real.pi * Complex.I * (ch.val * b.val : ℝ) / (M : ℝ))

/-- **Fused Kernel 3 Equivalence (`channelize = extractChannels ∘ batchedFft ∘ polyphaseFir`)**:
Exact equality for every selected channel slot `ci` and every frame index `frame`. -/
theorem fused_channelize_equiv {M P K : ℕ} (h : Fin M → Fin P → ℝ)
    (x : ℕ → ℂ) (selected : Fin K → Fin M) (ci : Fin K) (frame : ℕ) :
    fusedChannelize h x selected ci frame =
    extractChannels selected (batchedIfft M (polyphaseFir M P h x)) ci frame := by
  unfold fusedChannelize extractChannels batchedIfft polyphaseFir
  apply Finset.sum_congr rfl
  intro b _
  congr 1
  apply Finset.sum_congr rfl
  intro k _
  ring

/-! ### Kernel 4: `spectrum` = `powerToDb ∘ shift ∘ magSq ∘ fft ∘ window` -/

/-- Frequency-bin ordering matching `SpectrumOrder` in `src/dsp/fused.zig`. -/
inductive SpectrumOrder where
  | standard
  | centered
  deriving DecidableEq, Repr

/-- Unfused windowing stage (`realComplexMul` if window present, else identity). -/
noncomputable def applyWindowOpt {N : ℕ} (wOpt : Option (Fin N → ℝ)) (x : Fin N → ℂ) (i : Fin N) : ℂ :=
  match wOpt with
  | none => x i
  | some w => x i * (w i : ℂ)

/-- Exact `N`-point forward DFT (`FftPlan.forward`). -/
noncomputable def dft {N : ℕ} (x : Fin N → ℂ) (k : Fin N) : ℂ :=
  ∑ n : Fin N,
    x n * Complex.exp (-2 * Real.pi * Complex.I * (k.val * n.val : ℝ) / (N : ℝ))

/-- Unfused magnitude-squared + linear power scaling stage. -/
noncomputable def magSqScaled {N : ℕ} (scalePower : ℝ) (X : Fin N → ℂ) (k : Fin N) : ℝ :=
  Complex.normSq (X k) * scalePower

/-- Unfused circular FFT shift (`fftShift`, DC moved to bin `N / 2`, matching `split = (N + 1) / 2`
in `src/dsp/fused.zig` lines 261-268). -/
def fftShift {N : ℕ} (hN : 0 < N) (v : Fin N → ℝ) (i : Fin N) : ℝ :=
  v ⟨(i.val + (N + 1) / 2) % N, Nat.mod_lt _ hN⟩

/-- Unfused floored power-to-dB stage: `10 * log10(max(p[i], floor_power))`. -/
noncomputable def powerToDbVec {N : ℕ} (floorPower : ℝ) (p : Fin N → ℝ) (i : Fin N) : ℝ :=
  powerToDb (max (p i) floorPower)

/-- Fused `spectrum` kernel matching `src/dsp/fused.zig` lines 231-277: fuses `magSq * scalePower`
directly into the two-piece centered shift (`[0 .. n - split)` and `[n - split .. n)`). -/
noncomputable def fusedSpectrum {N : ℕ} (_hN : 0 < N) (wOpt : Option (Fin N → ℝ))
    (scalePower floorPower : ℝ) (order : SpectrumOrder) (x : Fin N → ℂ) (i : Fin N) : ℝ :=
  let X := dft (applyWindowOpt wOpt x)
  let split := (N + 1) / 2
  let rightLen := N - split
  let linPower :=
    match order with
    | .standard => Complex.normSq (X i) * scalePower
    | .centered =>
        if hi : i.val < rightLen then
          Complex.normSq (X ⟨split + i.val, by omega⟩) * scalePower
        else
          Complex.normSq (X ⟨i.val - rightLen, by omega⟩) * scalePower
  powerToDb (max linPower floorPower)

/-- **Fused Kernel 4 Equivalence (Centered `spectrum = powerToDb ∘ shift ∘ magSq ∘ fft ∘ window`)**:
The two-loop fused centered spectrum equals the exact 5-stage unfused composition. -/
theorem fused_spectrum_centered_equiv {N : ℕ} (hN : 0 < N) (wOpt : Option (Fin N → ℝ))
    (scalePower floorPower : ℝ) (x : Fin N → ℂ) :
    fusedSpectrum hN wOpt scalePower floorPower .centered x =
    powerToDbVec floorPower (fftShift hN (magSqScaled scalePower (dft (applyWindowOpt wOpt x)))) := by
  funext i
  unfold fusedSpectrum powerToDbVec fftShift magSqScaled
  dsimp only
  set split := (N + 1) / 2
  set rightLen := N - split
  split_ifs with hi
  · have hidx : (⟨(N + 1) / 2 + i.val, by omega⟩ : Fin N) =
        ⟨(i.val + (N + 1) / 2) % N, Nat.mod_lt _ hN⟩ := by
      apply Fin.ext
      change (N + 1) / 2 + i.val = (i.val + (N + 1) / 2) % N
      have hlt : i.val + (N + 1) / 2 < N := by omega
      rw [Nat.mod_eq_of_lt hlt, Nat.add_comm]
    rw [hidx]
  · have hidx : (⟨i.val - (N - (N + 1) / 2), by omega⟩ : Fin N) =
        ⟨(i.val + (N + 1) / 2) % N, Nat.mod_lt _ hN⟩ := by
      apply Fin.ext
      change i.val - (N - (N + 1) / 2) = (i.val + (N + 1) / 2) % N
      have hge : N ≤ i.val + (N + 1) / 2 := by omega
      have hlt : i.val + (N + 1) / 2 - N < N := by omega
      rw [Nat.mod_eq_sub_mod hge, Nat.mod_eq_of_lt hlt]
      omega
    rw [hidx]

/-- **Fused Kernel 4 Equivalence (Standard `spectrum = powerToDb ∘ magSq ∘ fft ∘ window`)**. -/
theorem fused_spectrum_standard_equiv {N : ℕ} (hN : 0 < N) (wOpt : Option (Fin N → ℝ))
    (scalePower floorPower : ℝ) (x : Fin N → ℂ) :
    fusedSpectrum hN wOpt scalePower floorPower .standard x =
    powerToDbVec floorPower (magSqScaled scalePower (dft (applyWindowOpt wOpt x))) := by
  funext i
  rfl

/-! ### Kernel 5: `powerStats` = `(sum(magSq), mean(magSq), max(magSq), argmax(magSq))` -/

/-- Result record matching `PowerStatsResult` in `src/dsp/fused.zig`. -/
structure PowerStatsRes where
  totalPower : ℝ
  meanPower : ℝ
  maxPower : ℝ
  argmax : ℕ

/-- Single-pass accumulator matching `powerStats` in `src/dsp/fused.zig` lines 294-345:
simultaneously maintains `(sum_p, best_p, best_idx)` with strict `>` tie-breaking (first maximum). -/
noncomputable def powerStatsLoop (xs : List ℂ) (idx : ℕ) (sumP bestP : ℝ) (bestIdx : ℕ) :
    ℝ × ℝ × ℕ :=
  match xs with
  | [] => (sumP, bestP, bestIdx)
  | z :: zs =>
      let m2 := Complex.normSq z
      let (bestP', bestIdx') := if m2 > bestP then (m2, idx) else (bestP, bestIdx)
      powerStatsLoop zs (idx + 1) (sumP + m2) bestP' bestIdx'

noncomputable def fusedPowerStats (xs : List ℂ) : PowerStatsRes :=
  if xs.isEmpty then ⟨0, 0, 0, 0⟩
  else
    let (sumP, bestP, bestIdx) := powerStatsLoop xs 0 0 (-1) 0
    ⟨sumP, sumP / (xs.length : ℝ), bestP, bestIdx⟩

/-- Unfused reference stages for `powerStats`. -/
noncomputable def unfusedSumMagSq (xs : List ℂ) : ℝ :=
  (xs.map Complex.normSq).sum

noncomputable def unfusedMeanMagSq (xs : List ℂ) : ℝ :=
  if xs.isEmpty then 0 else unfusedSumMagSq xs / (xs.length : ℝ)

noncomputable def unfusedMaxMagSqAux (xs : List ℝ) (best : ℝ) : ℝ :=
  xs.foldl (fun b v => if v > b then v else b) best

noncomputable def unfusedArgmaxMagSqAux (xs : List ℝ) (idx : ℕ) (best : ℝ) (bestIdx : ℕ) : ℕ :=
  match xs with
  | [] => bestIdx
  | v :: vs =>
      if v > best then unfusedArgmaxMagSqAux vs (idx + 1) v idx
      else unfusedArgmaxMagSqAux vs (idx + 1) best bestIdx

private theorem powerStatsLoop_spec (xs : List ℂ) (idx : ℕ) (sumP bestP : ℝ) (bestIdx : ℕ) :
    let res := powerStatsLoop xs idx sumP bestP bestIdx
    res.1 = sumP + unfusedSumMagSq xs ∧
    res.2.1 = unfusedMaxMagSqAux (xs.map Complex.normSq) bestP ∧
    res.2.2 = unfusedArgmaxMagSqAux (xs.map Complex.normSq) idx bestP bestIdx := by
  induction xs generalizing idx sumP bestP bestIdx with
  | nil =>
    simp [powerStatsLoop, unfusedSumMagSq, unfusedMaxMagSqAux, unfusedArgmaxMagSqAux]
  | cons z zs ih =>
    simp only [powerStatsLoop, unfusedSumMagSq, unfusedMaxMagSqAux, unfusedArgmaxMagSqAux,
               List.map_cons, List.sum_cons, List.foldl_cons]
    split_ifs with h <;> dsimp only
    · rcases ih (idx + 1) (sumP + Complex.normSq z) (Complex.normSq z) idx with ⟨h1, h2, h3⟩
      unfold unfusedSumMagSq at h1
      refine ⟨by linarith, h2, h3⟩
    · rcases ih (idx + 1) (sumP + Complex.normSq z) bestP bestIdx with ⟨h1, h2, h3⟩
      unfold unfusedSumMagSq at h1
      refine ⟨by linarith, h2, h3⟩

private theorem powerStatsLoop_bounds (xs : List ℂ) (idx : ℕ) (sumP bestP : ℝ) (bestIdx : ℕ) :
    let res := powerStatsLoop xs idx sumP bestP bestIdx
    (∀ z ∈ xs, Complex.normSq z ≤ res.2.1) ∧
    (xs ≠ [] → bestP < 0 →
      idx ≤ res.2.2 ∧ res.2.2 < idx + xs.length ∧
      ∃ hlt : res.2.2 - idx < xs.length, Complex.normSq (xs[res.2.2 - idx]'hlt) = res.2.1) := by
  have hmono : ∀ (l : List ℂ) (i : ℕ) (s b : ℝ) (bi : ℕ),
      b ≤ (powerStatsLoop l i s b bi).2.1 ∧
      (∀ w ∈ l, Complex.normSq w ≤ (powerStatsLoop l i s b bi).2.1) := by
    intro l
    induction l with
    | nil => intro i s b bi; simp [powerStatsLoop]
    | cons w ws ihw =>
      intro i s b bi
      simp only [powerStatsLoop]
      split_ifs with hw <;> dsimp only
      · have ⟨h1, h2⟩ := ihw (i + 1) (s + Complex.normSq w) (Complex.normSq w) i
        refine ⟨le_trans (le_of_lt hw) h1, ?_⟩
        intro u hu
        rcases List.mem_cons.mp hu with rfl | hmem
        · exact h1
        · exact h2 u hmem
      · have ⟨h1, h2⟩ := ihw (i + 1) (s + Complex.normSq w) b bi
        refine ⟨h1, ?_⟩
        intro u hu
        rcases List.mem_cons.mp hu with rfl | hmem
        · exact le_trans (not_lt.mp hw) h1
        · exact h2 u hmem
  have hwin : ∀ (l : List ℂ) (i : ℕ) (s b : ℝ) (bi : ℕ),
      ((powerStatsLoop l i s b bi).2.1 = b ∧ (powerStatsLoop l i s b bi).2.2 = bi) ∨
      (i ≤ (powerStatsLoop l i s b bi).2.2 ∧
       (powerStatsLoop l i s b bi).2.2 < i + l.length ∧
       ∃ hlt : (powerStatsLoop l i s b bi).2.2 - i < l.length,
         Complex.normSq (l[(powerStatsLoop l i s b bi).2.2 - i]'hlt) =
         (powerStatsLoop l i s b bi).2.1) := by
    intro l
    induction l with
    | nil => intro i s b bi; left; simp [powerStatsLoop]
    | cons w ws ihw =>
      intro i s b bi
      simp only [powerStatsLoop]
      split_ifs with hw <;> dsimp only
      · rcases ihw (i + 1) (s + Complex.normSq w) (Complex.normSq w) i with ⟨h1, h2⟩ | ⟨h1, h2, hlt, heq⟩
        · right
          refine ⟨by omega, by simp; omega, by simp [h2], ?_⟩
          simp [h2, h1]
        · right
          refine ⟨by omega, by simp; omega, by simp; omega, ?_⟩
          have hsub : (powerStatsLoop ws (i + 1) (s + Complex.normSq w) (Complex.normSq w) i).2.2 - i =
              ((powerStatsLoop ws (i + 1) (s + Complex.normSq w) (Complex.normSq w) i).2.2 - (i + 1)) + 1 := by
            omega
          simp only [hsub, List.getElem_cons_succ]
          exact heq
      · rcases ihw (i + 1) (s + Complex.normSq w) b bi with ⟨h1, h2⟩ | ⟨h1, h2, hlt, heq⟩
        · left; exact ⟨h1, h2⟩
        · right
          refine ⟨by omega, by simp; omega, by simp; omega, ?_⟩
          have hsub : (powerStatsLoop ws (i + 1) (s + Complex.normSq w) b bi).2.2 - i =
              ((powerStatsLoop ws (i + 1) (s + Complex.normSq w) b bi).2.2 - (i + 1)) + 1 := by
            omega
          simp only [hsub, List.getElem_cons_succ]
          exact heq
  refine ⟨fun w hw => (hmono xs idx sumP bestP bestIdx).2 w hw, ?_⟩
  intro hne hneg
  cases xs with
  | nil => contradiction
  | cons z zs =>
    have hm2_nn : 0 ≤ Complex.normSq z := Complex.normSq_nonneg z
    rcases hwin (z :: zs) idx sumP bestP bestIdx with ⟨h1, _⟩ | hgood
    · have hle := (hmono (z :: zs) idx sumP bestP bestIdx).2 z (List.mem_cons_self ..)
      rw [h1] at hle
      linarith
    · exact hgood

/-- **Fused Kernel 5 Equivalence (`powerStats = (sum, mean, max, argmax)`) & `max_power ≥ mean_power`**:
For any nonempty complex buffer `xs`:
1. All four fields (`totalPower`, `meanPower`, `maxPower`, `argmax`) exactly equal their unfused
   definitions.
2. `argmax < xs.length`, `|xs[argmax]|² = maxPower`, and `meanPower ≤ maxPower`! -/
theorem fused_powerStats_equiv (xs : List ℂ) (hne : xs ≠ []) :
    let st := fusedPowerStats xs
    st.totalPower = unfusedSumMagSq xs ∧
    st.meanPower = unfusedMeanMagSq xs ∧
    st.maxPower = unfusedMaxMagSqAux (xs.map Complex.normSq) (-1) ∧
    st.argmax = unfusedArgmaxMagSqAux (xs.map Complex.normSq) 0 (-1) 0 ∧
    st.meanPower ≤ st.maxPower ∧
    ∃ hlt : st.argmax < xs.length, Complex.normSq (xs[st.argmax]'hlt) = st.maxPower := by
  have hempty : xs.isEmpty = false := by cases xs with | nil => contradiction | cons _ _ => rfl
  intro st
  have hspec := powerStatsLoop_spec xs 0 0 (-1) 0
  have hbnd := powerStatsLoop_bounds xs 0 0 (-1) 0
  dsimp only [st, fusedPowerStats, unfusedMeanMagSq] at *
  rw [hempty] at *
  simp only [Bool.false_eq_true, ↓reduceIte, zero_add] at *
  rcases hspec with ⟨hs, hmax, harg⟩
  rcases hbnd with ⟨hall, hidx⟩
  rcases hidx hne (by norm_num) with ⟨_, hlt, hlt', heq⟩
  have hsum_le : unfusedSumMagSq xs ≤ (xs.length : ℝ) * (powerStatsLoop xs 0 0 (-1) 0).2.1 := by
    unfold unfusedSumMagSq
    have haux : ∀ (l : List ℂ) (M : ℝ), (∀ z ∈ l, Complex.normSq z ≤ M) →
        (l.map Complex.normSq).sum ≤ (l.length : ℝ) * M := by
      intro l M hl
      induction l with
      | nil => simp
      | cons a as iha =>
        simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
        have ha := hl a (List.mem_cons_self ..)
        have has := iha (fun w hw => hl w (List.mem_cons_of_mem _ hw))
        linarith
    exact haux xs _ hall
  have hlen_pos : (0 : ℝ) < (xs.length : ℝ) := by
    have : 0 < xs.length := List.length_pos_of_ne_nil hne
    exact Nat.cast_pos.mpr this
  have hmean_le : (powerStatsLoop xs 0 0 (-1) 0).1 / (xs.length : ℝ) ≤
      (powerStatsLoop xs 0 0 (-1) 0).2.1 := by
    rw [hs, div_le_iff₀ hlen_pos, mul_comm]
    exact hsum_le
  refine ⟨hs, by rw [hs], hmax, harg, hmean_le, hlt, ?_⟩
  simpa using heq

/-! ### Kernel 6: `correlateNormalizedSingle` = `⟨x, y⟩ / √(‖x‖² ‖y‖²)` with `|value| ≤ 1` -/

/-- Exact complex inner product `⟨x, y⟩ = ∑_k x_k * conj(y_k)` (`complexDotConj`). -/
noncomputable def complexInnerProd {N : ℕ} (x y : Fin N → ℂ) : ℂ :=
  ∑ k : Fin N, x k * star (y k)

/-- Fused single-pass normalized complex correlation matching `correlateNormalizedSingle` in
`src/dsp/fused.zig` lines 362-391. -/
noncomputable def fusedCorrelateNormalized {N : ℕ} (x y : Fin N → ℂ) (minEnergy : ℝ) : ℂ :=
  let dotRe : ℝ := ∑ k : Fin N, ((x k).re * (y k).re + (x k).im * (y k).im)
  let dotIm : ℝ := ∑ k : Fin N, ((x k).im * (y k).re - (x k).re * (y k).im)
  let ex : ℝ := ∑ k : Fin N, ((x k).re * (x k).re + (x k).im * (x k).im)
  let ey : ℝ := ∑ k : Fin N, ((y k).re * (y k).re + (y k).im * (y k).im)
  if ex * ey > minEnergy * minEnergy then
    let invD := 1 / Real.sqrt (ex * ey)
    ⟨dotRe * invD, dotIm * invD⟩
  else
    0

/-- Unfused normalized complex correlation `⟨x, y⟩ / √(‖x‖² ‖y‖²)`. -/
noncomputable def unfusedCorrelateNormalized {N : ℕ} (x y : Fin N → ℂ) (minEnergy : ℝ) : ℂ :=
  let ex := cVecNormSq x
  let ey := cVecNormSq y
  if ex * ey > minEnergy * minEnergy then
    complexInnerProd x y / ((Real.sqrt (ex * ey) : ℝ) : ℂ)
  else
    0

/-- Complex Cauchy-Schwarz inequality over `ℂ^N` (proved via Lagrange's identity
`∑_i ∑_j |x_i y_j - x_j y_i|² ≥ 0`). -/
theorem complex_cauchy_schwarz {N : ℕ} (x y : Fin N → ℂ) :
    Complex.normSq (complexInnerProd x y) ≤ cVecNormSq x * cVecNormSq y := by
  unfold complexInnerProd cVecNormSq
  -- Lagrange identity: (∑ |x_i|²)(∑ |y_j|²) - |∑ x_i y_i*|² = (1/2) ∑_i ∑_j |x_i y_j - x_j y_i|² ≥ 0
  have hnonneg : 0 ≤ ∑ i : Fin N, ∑ j : Fin N, Complex.normSq (x i * y j - x j * y i) :=
    Finset.sum_nonneg (fun i _ => Finset.sum_nonneg (fun j _ => Complex.normSq_nonneg _))
  -- Compute in ℂ via star-inner-product expansion and take real parts
  have hterm : ∀ i j : Fin N,
      Complex.normSq (x i * y j - x j * y i) =
      Complex.normSq (x i) * Complex.normSq (y j) +
      Complex.normSq (x j) * Complex.normSq (y i) -
      2 * ((x i * star (y i)) * star (x j * star (y j))).re := by
    intro i j
    simp only [Complex.normSq_apply, Complex.sub_re, Complex.sub_im, Complex.mul_re, Complex.mul_im,
               RCLike.star_def, Complex.conj_re, Complex.conj_im]
    ring
  have hsum_id :
      ∑ i : Fin N, ∑ j : Fin N, Complex.normSq (x i * y j - x j * y i) =
      2 * ((∑ i : Fin N, Complex.normSq (x i)) * (∑ j : Fin N, Complex.normSq (y j)) -
           Complex.normSq (∑ i : Fin N, x i * star (y i))) := by
    simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_add_distrib]
    have h1 : ∑ i : Fin N, ∑ j : Fin N, Complex.normSq (x i) * Complex.normSq (y j) =
        (∑ i : Fin N, Complex.normSq (x i)) * (∑ j : Fin N, Complex.normSq (y j)) := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl; intro i _; rw [Finset.mul_sum]
    have h2 : ∑ i : Fin N, ∑ j : Fin N, Complex.normSq (x j) * Complex.normSq (y i) =
        (∑ i : Fin N, Complex.normSq (x i)) * (∑ j : Fin N, Complex.normSq (y j)) := by
      rw [Finset.sum_comm, Finset.sum_mul]
      apply Finset.sum_congr rfl; intro i _; rw [Finset.mul_sum]
    have h3 : ∑ i : Fin N, ∑ j : Fin N,
        2 * ((x i * star (y i)) * star (x j * star (y j))).re =
        2 * Complex.normSq (∑ i : Fin N, x i * star (y i)) := by
      have hre : ∀ z : ℂ, (z * star z).re = Complex.normSq z := by
        intro z; simp [Complex.normSq_apply, RCLike.star_def]
      rw [← hre (∑ i : Fin N, x i * star (y i))]
      rw [star_sum, Finset.sum_mul, Complex.re_sum]
      simp_rw [Finset.mul_sum, Complex.re_sum, ← Finset.mul_sum]
    rw [h1, h2, h3]
    ring
  linarith

/-- **Fused Kernel 6 Equivalence (`correlateNormalizedSingle = ⟨x, y⟩ / √(‖x‖² ‖y‖²)`)**:
Single-pass component accumulation exactly matches `⟨x, y⟩ / √(‖x‖² ‖y‖²)`. -/
theorem fused_correlateNormalized_equiv {N : ℕ} (x y : Fin N → ℂ) (minEnergy : ℝ) :
    fusedCorrelateNormalized x y minEnergy = unfusedCorrelateNormalized x y minEnergy := by
  unfold fusedCorrelateNormalized unfusedCorrelateNormalized complexInnerProd cVecNormSq
  have hex : (∑ k : Fin N, ((x k).re * (x k).re + (x k).im * (x k).im)) =
      ∑ k : Fin N, Complex.normSq (x k) :=
    Finset.sum_congr rfl (fun k _ => (Complex.normSq_apply (x k)).symm)
  have hey : (∑ k : Fin N, ((y k).re * (y k).re + (y k).im * (y k).im)) =
      ∑ k : Fin N, Complex.normSq (y k) :=
    Finset.sum_congr rfl (fun k _ => (Complex.normSq_apply (y k)).symm)
  have hre : (∑ k : Fin N, ((x k).re * (y k).re + (x k).im * (y k).im)) =
      (∑ k : Fin N, x k * star (y k)).re := by
    rw [Complex.re_sum]
    apply Finset.sum_congr rfl
    intro k _
    simp [RCLike.star_def, Complex.mul_re]
  have him : (∑ k : Fin N, ((x k).im * (y k).re - (x k).re * (y k).im)) =
      (∑ k : Fin N, x k * star (y k)).im := by
    rw [Complex.im_sum]
    apply Finset.sum_congr rfl
    intro k _
    simp [RCLike.star_def, Complex.mul_im]
    ring
  rw [hex, hey, hre, him]
  dsimp only
  split_ifs with h
  · apply Complex.ext
    · rw [Complex.div_ofReal_re, div_eq_mul_inv, div_eq_mul_inv, one_mul]
    · rw [Complex.div_ofReal_im, div_eq_mul_inv, div_eq_mul_inv, one_mul]
  · rfl

/-- **Fused Kernel 6 Cauchy-Schwarz Bound (`|value| ≤ 1`)**:
For ALL `x, y : Fin N → ℂ` and ALL `minEnergy : ℝ`, the normalized correlation magnitude
satisfies `‖value‖ ≤ 1` (equivalently `|value|² ≤ 1`). -/
theorem fused_correlateNormalized_norm_le_one {N : ℕ} (x y : Fin N → ℂ) (minEnergy : ℝ) :
    ‖fusedCorrelateNormalized x y minEnergy‖ ≤ 1 := by
  rw [fused_correlateNormalized_equiv]
  unfold unfusedCorrelateNormalized
  dsimp only
  split_ifs with h
  · have hpos : 0 < cVecNormSq x * cVecNormSq y := lt_of_le_of_lt (mul_self_nonneg minEnergy) h
    have hsqrt_pos : 0 < Real.sqrt (cVecNormSq x * cVecNormSq y) := Real.sqrt_pos.mpr hpos
    rw [norm_div, Complex.norm_real, Real.norm_of_nonneg (le_of_lt hsqrt_pos),
        div_le_one hsqrt_pos]
    have hcs := complex_cauchy_schwarz x y
    rw [Complex.normSq_eq_norm_sq] at hcs
    exact Real.le_sqrt_of_sq_le hcs
  · simp

/-! ### Kernel 7: `dechirpFftPeak` = `parabolicPeak ∘ argmax ∘ magSq ∘ fft ∘ (sig * conj(ref))` -/

/-- Parabolic (3-point quadratic) sub-bin peak interpolator matching `parabolicPeak` in
`src/dsp/corr.zig` lines 421-429.
Reference: J. O. Smith, *Spectral Audio Signal Processing*,
`https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html`. -/
structure ParabolicPeakRes where
  delta : ℝ
  peakValue : ℝ

noncomputable def parabolicPeak (ym y0 yp : ℝ) : ParabolicPeakRes :=
  let denom := ym - 2 * y0 + yp
  if denom = 0 then ⟨0, y0⟩
  else
    let raw := 0.5 * (ym - yp) / denom
    let delta := max (-0.5) (min 0.5 raw)
    ⟨delta, y0 - 0.25 * (ym - yp) * delta⟩

/-- Parabolic peak offset always lies in `[-0.5, 0.5]`. -/
theorem parabolicPeak_delta_bounds (ym y0 yp : ℝ) :
    -0.5 ≤ (parabolicPeak ym y0 yp).delta ∧ (parabolicPeak ym y0 yp).delta ≤ 0.5 := by
  unfold parabolicPeak
  dsimp only
  split_ifs
  · constructor <;> norm_num
  · constructor
    · exact le_max_left _ _
    · exact max_le (by norm_num) (min_le_left _ _)

/-- **Parabolic Peak Exact Vertex Theorem**: for any strict discrete local maximum `ym ≤ y0`,
`yp ≤ y0` with `denom = ym - 2*y0 + yp < 0`, the raw offset `δ = 0.5*(ym - yp)/denom` lies in
`[-0.5, 0.5]` without clipping, and `peakValue` is the exact global maximum of the interpolating
quadratic `q(t)` passing through `(-1, ym)`, `(0, y0)`, `(1, yp)`. -/
theorem parabolicPeak_exact_vertex {ym y0 yp : ℝ}
    (hm : ym ≤ y0) (hp : yp ≤ y0) (hden : ym - 2 * y0 + yp < 0) :
    let q : ℝ → ℝ := fun t => y0 + 0.5 * (yp - ym) * t + 0.5 * (ym - 2 * y0 + yp) * t ^ 2
    let res := parabolicPeak ym y0 yp
    q (-1) = ym ∧ q 0 = y0 ∧ q 1 = yp ∧
    q res.delta = res.peakValue ∧ ∀ t : ℝ, q t ≤ res.peakValue := by
  intro q res
  have hne : ym - 2 * y0 + yp ≠ 0 := ne_of_lt hden
  set raw := 0.5 * (ym - yp) / (ym - 2 * y0 + yp)
  have hlo : -0.5 ≤ raw := by
    dsimp only [raw]
    rw [le_div_iff_of_neg hden]
    linarith
  have hhi : raw ≤ 0.5 := by
    dsimp only [raw]
    rw [div_le_iff_of_neg hden]
    linarith
  have hdelta : res.delta = raw := by
    dsimp only [res, parabolicPeak]
    simp only [hne, ↓reduceIte, min_eq_right hhi, max_eq_right hlo, raw]
  have hval : res.peakValue = y0 - 0.25 * (ym - yp) * raw := by
    dsimp only [res, parabolicPeak]
    simp only [hne, ↓reduceIte, min_eq_right hhi, max_eq_right hlo, raw]
  have hraw_eq : (ym - 2 * y0 + yp) * raw = 0.5 * (ym - yp) := by
    dsimp only [raw]; field_simp [hne]
  refine ⟨by dsimp [q]; ring, by dsimp [q]; ring, by dsimp [q]; ring, ?_, ?_⟩
  · rw [hdelta, hval]
    dsimp only [q]
    linear_combination 0.5 * raw * hraw_eq
  · intro t
    rw [hval]
    have hsq : 0 ≤ (t - raw) ^ 2 := sq_nonneg _
    have hident : q t - (y0 - 0.25 * (ym - yp) * raw) =
        0.5 * (ym - 2 * y0 + yp) * (t - raw) ^ 2 := by
      dsimp only [q]
      linear_combination (t - 0.5 * raw) * hraw_eq
    nlinarith

/-- Fused `dechirpFftPeak` kernel matching `src/dsp/fused.zig` lines 408-436. -/
noncomputable def fusedDechirpFftPeak {N : ℕ} (hN : 0 < N)
    (sig ref : Fin N → ℂ) : ℕ × ℝ × ℝ × ℝ :=
  let X := dft (fun k => sig k * star (ref k))
  let st := fusedPowerStats (List.ofFn X)
  let pk := st.argmax
  let prevIdx : Fin N := ⟨if pk = 0 then N - 1 else (pk - 1) % N, by split_ifs <;> [omega; exact Nat.mod_lt _ hN]⟩
  let nextIdx : Fin N := ⟨if pk + 1 = N then 0 else (pk + 1) % N, by split_ifs <;> [exact hN; exact Nat.mod_lt _ hN]⟩
  let par := parabolicPeak (Complex.normSq (X prevIdx)) st.maxPower (Complex.normSq (X nextIdx))
  (pk, par.delta, st.maxPower, st.meanPower)

/-- Unfused `parabolicPeak ∘ argmax ∘ magSq ∘ fft ∘ (sig * conj(ref))` pipeline. -/
noncomputable def unfusedDechirpFftPeak {N : ℕ} (hN : 0 < N)
    (sig ref : Fin N → ℂ) : ℕ × ℝ × ℝ × ℝ :=
  let dechirped : Fin N → ℂ := fun k => sig k * star (ref k)
  let spec : Fin N → ℂ := dft dechirped
  let powers : List ℝ := (List.ofFn spec).map Complex.normSq
  let pk := unfusedArgmaxMagSqAux powers 0 (-1) 0
  let pkPow := unfusedMaxMagSqAux powers (-1)
  let meanPow := unfusedMeanMagSq (List.ofFn spec)
  let prevIdx : Fin N := ⟨(pk + N - 1) % N, Nat.mod_lt _ hN⟩
  let nextIdx : Fin N := ⟨(pk + 1) % N, Nat.mod_lt _ hN⟩
  let par := parabolicPeak (Complex.normSq (spec prevIdx)) pkPow (Complex.normSq (spec nextIdx))
  (pk, par.delta, pkPow, meanPow)

/-- **Fused Kernel 7 Equivalence (`dechirpFftPeak = parabolicPeak ∘ argmax ∘ magSq ∘ fft ∘ (sig * conj(ref))`)**:
Exact equality of all 4 output fields (`peak_bin`, `sub_bin_delta`, `peak_power`, `mean_power`). -/
theorem fused_dechirpFftPeak_equiv {N : ℕ} (hN : 0 < N) (sig ref : Fin N → ℂ) :
    fusedDechirpFftPeak hN sig ref = unfusedDechirpFftPeak hN sig ref := by
  unfold fusedDechirpFftPeak unfusedDechirpFftPeak
  dsimp only
  set X := dft (fun k => sig k * star (ref k))
  have hne : List.ofFn X ≠ [] := by
    intro h
    have := congrArg List.length h
    simp at this
    omega
  rcases fused_powerStats_equiv (List.ofFn X) hne with ⟨_, hmean, hmax, harg, _, hlt, _⟩
  rw [List.length_ofFn] at hlt
  set pk := (fusedPowerStats (List.ofFn X)).argmax
  have hprev : (if pk = 0 then N - 1 else (pk - 1) % N) = (pk + N - 1) % N := by
    split_ifs with h0
    · rw [h0]; simp [Nat.mod_eq_of_lt (by omega : N - 1 < N)]
    · have h1 : pk + N - 1 = (pk - 1) + N := by omega
      rw [h1, Nat.add_mod_right]
  have hnext : (if pk + 1 = N then 0 else (pk + 1) % N) = (pk + 1) % N := by
    split_ifs with h1
    · rw [h1, Nat.mod_self]
    · rfl
  have hprevF : (⟨if pk = 0 then N - 1 else (pk - 1) % N, by split_ifs <;> [omega; exact Nat.mod_lt _ hN]⟩ : Fin N) =
      ⟨(unfusedArgmaxMagSqAux ((List.ofFn X).map Complex.normSq) 0 (-1) 0 + N - 1) % N, Nat.mod_lt _ hN⟩ := by
    apply Fin.ext; dsimp only; rw [hprev, harg]
  have hnextF : (⟨if pk + 1 = N then 0 else (pk + 1) % N, by split_ifs <;> [exact hN; exact Nat.mod_lt _ hN]⟩ : Fin N) =
      ⟨(unfusedArgmaxMagSqAux ((List.ofFn X).map Complex.normSq) 0 (-1) 0 + 1) % N, Nat.mod_lt _ hN⟩ := by
    apply Fin.ext; dsimp only; rw [hnext, harg]
  change (pk, (parabolicPeak (Complex.normSq (X ⟨if pk = 0 then N - 1 else (pk - 1) % N, _⟩))
      (fusedPowerStats (List.ofFn X)).maxPower
      (Complex.normSq (X ⟨if pk + 1 = N then 0 else (pk + 1) % N, _⟩))).delta,
      (fusedPowerStats (List.ofFn X)).maxPower, (fusedPowerStats (List.ofFn X)).meanPower) = _
  rw [hprevF, hnextF, harg, hmax, hmean]

/-! ### Kernel 8: `fmDiscriminator` = `gain * atan2(im(z_n * conj(z_{n-1})), re(z_n * conj(z_{n-1})))` -/

/-- Exact stateful fused quadrature FM discriminator matching `fmDiscriminator` in
`src/dsp/fused.zig` lines 443-471 (`Complex.arg` equals `atan2(im, re)` with `arg 0 = 0`).
Reference: R. G. Lyons, *Understanding Digital Signal Processing*, 3rd ed., §13.22. -/
noncomputable def fusedFmDiscriminator (gain : ℝ) : ℂ → List ℂ → List ℝ × ℂ
  | prev, [] => ([], prev)
  | prev, x :: xs =>
      let p := x * star prev
      let y := gain * Complex.arg p
      let (rest, last) := fusedFmDiscriminator gain x xs
      (y :: rest, last)

/-- Unfused `scale(gain) ∘ arg ∘ mulConj ∘ delay1` pipeline. -/
noncomputable def unfusedFmDiscriminator (gain : ℝ) (prev0 : ℂ) (src : List ℂ) : List ℝ :=
  (src.zip (prev0 :: src)).map (fun (x, prev) => gain * Complex.arg (x * star prev))

/-- **Fused Kernel 8 Equivalence (`fmDiscriminator = scale ∘ atan2 ∘ mulConj ∘ delay`)**:
The stateful fused discriminator matches the unfused delayed-conjugate-product pipeline at every
sample AND leaves `prev_state` equal to the last sample (or `prev0` if empty). -/
theorem fused_fmDiscriminator_equiv (gain : ℝ) (prev0 : ℂ) (src : List ℂ) :
    (fusedFmDiscriminator gain prev0 src).1 = unfusedFmDiscriminator gain prev0 src ∧
    (fusedFmDiscriminator gain prev0 src).2 = src.getLastD prev0 := by
  induction src generalizing prev0 with
  | nil =>
    simp [fusedFmDiscriminator, unfusedFmDiscriminator]
  | cons x xs ih =>
    simp only [fusedFmDiscriminator, unfusedFmDiscriminator, List.zip_cons_cons, List.map_cons]
    rcases ih x with ⟨h1, h2⟩
    refine ⟨?_, ?_⟩
    · rw [h1]; rfl
    · rw [h2, List.getLastD_cons]

/-- Exact instantaneous frequency recovery of `fmDiscriminator` on a constant-amplitude complex
tone `z_n = A * exp(i (φ_0 + ω n))` with `A > 0` and `-π < ω ≤ π`. -/
theorem fmDiscriminator_pure_tone {A φ0 ω gain : ℝ} (hA : 0 < A)
    (hlo : -Real.pi < ω) (hhi : ω ≤ Real.pi) (n : ℕ) :
    let z : ℕ → ℂ := fun k => (A : ℂ) * cis (φ0 + (k : ℝ) * ω)
    gain * Complex.arg (z (n + 1) * star (z n)) = gain * ω := by
  intro z
  have hprod : z (n + 1) * star (z n) = ((A ^ 2 : ℝ) : ℂ) * Complex.exp ((ω : ℂ) * Complex.I) := by
    simp only [z, cis, star_mul', Complex.star_def, Complex.conj_ofReal, ← Complex.exp_conj]
    simp only [map_mul, Complex.conj_I, Complex.conj_ofReal]
    have hpow : (A : ℂ) * (A : ℂ) = ((A ^ 2 : ℝ) : ℂ) := by push_cast; ring
    calc
      (A : ℂ) * Complex.exp ((↑(φ0 + (↑(n + 1) : ℝ) * ω)) * Complex.I) *
          ((A : ℂ) * Complex.exp ((↑(φ0 + (↑n : ℝ) * ω)) * -Complex.I))
          = ((A : ℂ) * (A : ℂ)) *
            (Complex.exp ((↑(φ0 + (↑(n + 1) : ℝ) * ω)) * Complex.I) *
             Complex.exp ((↑(φ0 + (↑n : ℝ) * ω)) * -Complex.I)) := by ring
      _ = ((A ^ 2 : ℝ) : ℂ) * Complex.exp ((ω : ℂ) * Complex.I) := by
          rw [hpow, ← Complex.exp_add]
          congr 2
          push_cast
          ring
  rw [hprod, Complex.arg_ofReal_mul (sq_pos_of_pos hA), Complex.arg_exp_mul_I,
      (toIocMod_eq_self Real.two_pi_pos).mpr ⟨hlo, by linarith⟩]

/-! ### Kernel 9: `ResampleMix` = `mix(NCO) ∘ farrowCubicInterp` -/

/-- Exact 4-point Catmull-Rom / Keys cubic Farrow interpolator matching `FARROW_CUBIC_WEIGHTS` and
`interpCubicScalar` in `src/dsp/resample.zig` lines 34-103.
Reference: C. W. Farrow, *A Continuously Variable Digital Delay Element*, IEEE ISCAS 1988
(`https://doi.org/10.1109/ISCAS.1988.15483`); R. G. Keys, *Cubic Convolution Interpolation for
Digital Image Processing*, IEEE TASSP 29(6), 1981 (`https://doi.org/10.1109/TASSP.1981.1163711`). -/
noncomputable def farrowEval (y0 y1 y2 y3 : ℂ) (μ : ℝ) : ℂ :=
  let c0 := y1
  let c1 := (1 / 2 : ℂ) * (y2 - y0)
  let c2 := (1 : ℂ) * y0 + (-5 / 2 : ℂ) * y1 + (2 : ℂ) * y2 + (-1 / 2 : ℂ) * y3
  let c3 := (-1 / 2 : ℂ) * y0 + (3 / 2 : ℂ) * y1 + (-3 / 2 : ℂ) * y2 + (1 / 2 : ℂ) * y3
  ((c3 * (μ : ℂ) + c2) * (μ : ℂ) + c1) * (μ : ℂ) + c0

/-- Farrow cubic interpolation passes exactly through interior knots `y1` at `μ = 0` and `y2` at
`μ = 1`, and reproduces constant signals identically for ALL `μ : ℝ` (partition of unity). -/
theorem farrowEval_properties (y0 y1 y2 y3 c : ℂ) (μ : ℝ) :
    farrowEval y0 y1 y2 y3 0 = y1 ∧
    farrowEval y0 y1 y2 y3 1 = y2 ∧
    farrowEval c c c c μ = c := by
  refine ⟨?_, ?_, ?_⟩ <;> (unfold farrowEval; push_cast; ring)

/-- Streaming Farrow 4-sample shift register state (`FarrowInterpolator` in `src/dsp/resample.zig`). -/
structure FarrowBuf where
  b0 : ℂ
  b1 : ℂ
  b2 : ℂ
  b3 : ℂ

def FarrowBuf.push (fb : FarrowBuf) (x : ℂ) : FarrowBuf :=
  ⟨fb.b1, fb.b2, fb.b3, x⟩

noncomputable def FarrowBuf.eval (fb : FarrowBuf) (μ : ℝ) : ℂ :=
  farrowEval fb.b0 fb.b1 fb.b2 fb.b3 μ

/-- Inner `while (mu >= 1.0)` input-advance loop shared identically by `ArbitraryResampler.process`
(`src/dsp/resample.zig`) and `ResampleMix.process` (`src/dsp/fused.zig`). -/
noncomputable def advanceFarrow (fb : FarrowBuf) (μ : ℝ) : List ℂ → Option (FarrowBuf × ℝ × List ℂ)
  | [] => if μ < 1 then some (fb, μ, []) else none
  | x :: xs =>
      if μ < 1 then some (fb, μ, x :: xs)
      else advanceFarrow (fb.push x) (μ - 1) xs

/-- Unfused Stage 1: `ArbitraryResampler.process` producing up to `dstLen` resampled outputs. -/
noncomputable def arbitraryResamplerProcess (stepIn : ℝ) :
    ℕ → FarrowBuf → ℝ → List ℂ → List ℂ × FarrowBuf × ℝ × List ℂ
  | 0, fb, μ, src => ([], fb, μ, src)
  | n + 1, fb, μ, src =>
      match advanceFarrow fb μ src with
      | none => ([], fb, μ, [])
      | some (fb', μ', src') =>
          let y := fb'.eval μ'
          let (rest, fbF, μF, srcF) := arbitraryResamplerProcess stepIn n fb' (μ' + stepIn) src'
          (y :: rest, fbF, μF, srcF)

/-- Unfused Stage 2: streaming NCO mixer multiplying output sample `k` by `cis(phase + k * ω)`. -/
noncomputable def ncoMixList (ω : ℝ) : ℝ → List ℂ → List ℂ × ℝ
  | phase, [] => ([], phase)
  | phase, y :: ys =>
      let (rest, pF) := ncoMixList ω (phase + ω) ys
      (y * cis phase :: rest, pF)

/-- Fused `ResampleMix.process` matching `src/dsp/fused.zig` lines 505-522: eliminates the
intermediate resampled buffer by multiplying `farrow.eval(mu)` with `nco.stepComplex()` on the fly. -/
noncomputable def fusedResampleMixProcess (stepIn ω : ℝ) :
    ℕ → FarrowBuf → ℝ → ℝ → List ℂ → List ℂ × FarrowBuf × ℝ × ℝ × List ℂ
  | 0, fb, μ, phase, src => ([], fb, μ, phase, src)
  | n + 1, fb, μ, phase, src =>
      match advanceFarrow fb μ src with
      | none => ([], fb, μ, phase, [])
      | some (fb', μ', src') =>
          let y := fb'.eval μ' * cis phase
          let (rest, fbF, μF, pF, srcF) :=
            fusedResampleMixProcess stepIn ω n fb' (μ' + stepIn) (phase + ω) src'
          (y :: rest, fbF, μF, pF, srcF)

/-- **Fused Kernel 9 Equivalence (`ResampleMix = mix(NCO) ∘ farrowCubicInterp`)**:
Exact equality of output samples AND all final streaming states `(farrowBuf, mu, ncoPhase, remainingSrc)`! -/
theorem fused_resampleMix_equiv (stepIn ω : ℝ) (dstLen : ℕ)
    (fb : FarrowBuf) (μ phase : ℝ) (src : List ℂ) :
    let fused := fusedResampleMixProcess stepIn ω dstLen fb μ phase src
    let res := arbitraryResamplerProcess stepIn dstLen fb μ src
    let mixed := ncoMixList ω phase res.1
    fused.1 = mixed.1 ∧
    fused.2.1 = res.2.1 ∧
    fused.2.2.1 = res.2.2.1 ∧
    fused.2.2.2.1 = mixed.2 ∧
    fused.2.2.2.2 = res.2.2.2 := by
  induction dstLen generalizing fb μ phase src with
  | zero =>
    simp [fusedResampleMixProcess, arbitraryResamplerProcess, ncoMixList]
  | succ n ih =>
    simp only [fusedResampleMixProcess, arbitraryResamplerProcess]
    cases hadv : advanceFarrow fb μ src with
    | none =>
      simp [ncoMixList]
    | some st =>
      rcases st with ⟨fb', μ', src'⟩
      simp only [ncoMixList]
      rcases ih fb' (μ' + stepIn) (phase + ω) src' with ⟨h1, h2, h3, h4, h5⟩
      exact ⟨by rw [h1], h2, h3, h4, h5⟩

/-! ### Kernel 10: `thresholdRuns` = Contiguous Maximal Span Extraction + Mask + Exact Peak -/

/-- Threshold run descriptor matching `spectral.ThresholdRun` used by `fused.thresholdRuns`
(`src/dsp/fused.zig` lines 532-574 and `src/dsp/spectral.zig` lines 421-445).
Note: Zig uses strict `src[i] > threshold` consistently across `spectral.thresholdMask`,
`spectral.thresholdRuns`, and `fused.thresholdRuns`. -/
structure ThresholdRun where
  start : ℕ
  len : ℕ
  peakIndex : ℕ
  peakValue : ℝ

/-- Inner contiguous run scanner matching the inner `while (i < src.len and src[i] > threshold)` loop
of `fused.thresholdRuns` (`src/dsp/fused.zig` lines 555-562). -/
noncomputable def scanRun (thr : ℝ) : ℕ → ℕ → ℝ → List ℝ → (ℕ × ℕ × ℝ × List Bool × List ℝ)
  | idx, pkIdx, pkVal, [] => (idx, pkIdx, pkVal, [], [])
  | idx, pkIdx, pkVal, v :: vs =>
      if v > thr then
        let pkIdx' := if v > pkVal then idx else pkIdx
        let pkVal' := if v > pkVal then v else pkVal
        let r := scanRun thr (idx + 1) pkIdx' pkVal' vs
        (r.1, r.2.1, r.2.2.1, true :: r.2.2.2.1, r.2.2.2.2)
      else
        (idx, pkIdx, pkVal, [], v :: vs)

private theorem scanRun_length_le (thr : ℝ) (idx pkIdx : ℕ) (pkVal : ℝ) (xs : List ℝ) :
    (scanRun thr idx pkIdx pkVal xs).2.2.2.2.length ≤ xs.length := by
  induction xs generalizing idx pkIdx pkVal with
  | nil => simp [scanRun]
  | cons v vs ih =>
    unfold scanRun
    by_cases hv : v > thr
    · simp only [hv, ↓reduceIte]
      have hle := ih (idx + 1) (if v > pkVal then idx else pkIdx) (if v > pkVal then v else pkVal)
      simp only [List.length_cons]
      omega
    · simp [hv]

/-- Single-pass fused `thresholdRuns` kernel matching `src/dsp/fused.zig` lines 532-574:
produces `(mask, maskCount, runs)` in one pass over `src`. -/
noncomputable def fusedThresholdRunsAux (thr : ℝ) (idx : ℕ) (xs : List ℝ) :
    List Bool × ℕ × List ThresholdRun :=
  match xs with
  | [] => ([], 0, [])
  | v :: vs =>
      if v > thr then
        let r := scanRun thr (idx + 1) idx v vs
        let run : ThresholdRun := ⟨idx, r.1 - idx, r.2.1, r.2.2.1⟩
        let restRes := fusedThresholdRunsAux thr r.1 r.2.2.2.2
        (true :: r.2.2.2.1 ++ restRes.1, (r.1 - idx) + restRes.2.1, run :: restRes.2.2)
      else
        let restRes := fusedThresholdRunsAux thr (idx + 1) vs
        (false :: restRes.1, restRes.2.1, restRes.2.2)
termination_by xs.length
decreasing_by
  · have hle := scanRun_length_le thr (idx + 1) idx v vs
    simp only [List.length_cons]
    omega
  · simp

noncomputable def fusedThresholdRuns (src : List ℝ) (thr : ℝ) :
    List Bool × ℕ × List ThresholdRun :=
  fusedThresholdRunsAux thr 0 src

/-- Structural specification of `scanRun`: returns the maximal contiguous prefix of elements
`> thr`, tracking exact `peakIndex` and `peakValue`, plus the remaining tail starting with a
non-exceeding element (or empty). -/
private theorem scanRun_spec (thr : ℝ) (idx pkIdx : ℕ) (pkVal : ℝ) (xs : List ℝ)
    (hpk_le : pkIdx < idx) :
    let r := scanRun thr idx pkIdx pkVal xs
    let k := r.1 - idx
    idx ≤ r.1 ∧
    r.1 ≤ idx + xs.length ∧
    r.2.2.2.1 = List.replicate k true ∧
    r.2.2.2.2 = xs.drop k ∧
    (∀ j (hj : j < xs.length), j < k → xs[j]'hj > thr) ∧
    (∀ hk : k < xs.length, ¬(xs[k]'hk > thr)) ∧
    pkVal ≤ r.2.2.1 ∧
    (∀ j (hj : j < xs.length), j < k → xs[j]'hj ≤ r.2.2.1) ∧
    ((r.2.1 = pkIdx ∧ r.2.2.1 = pkVal) ∨
     (idx ≤ r.2.1 ∧ r.2.1 < r.1 ∧
      ∃ hlt : r.2.1 - idx < xs.length, xs[r.2.1 - idx]'hlt = r.2.2.1)) := by
  induction xs generalizing idx pkIdx pkVal with
  | nil =>
    simp [scanRun]
  | cons v vs ih =>
    unfold scanRun
    by_cases hv : v > thr
    · simp only [hv, ↓reduceIte]
      set pkIdx' := if v > pkVal then idx else pkIdx
      set pkVal' := if v > pkVal then v else pkVal
      have hpk'_lt : pkIdx' < idx + 1 := by
        dsimp only [pkIdx']; split_ifs <;> omega
      have hpk_le' : pkVal ≤ pkVal' := by
        dsimp only [pkVal']; split_ifs with hgt; exact le_of_lt hgt; exact le_rfl
      have hv_le' : v ≤ pkVal' := by
        dsimp only [pkVal']; split_ifs with hgt; exact le_rfl; exact not_lt.mp hgt
      have hih := ih (idx + 1) pkIdx' pkVal' hpk'_lt
      dsimp only at hih
      change
        let r := ((scanRun thr (idx + 1) pkIdx' pkVal' vs).1,
                  (scanRun thr (idx + 1) pkIdx' pkVal' vs).2.1,
                  (scanRun thr (idx + 1) pkIdx' pkVal' vs).2.2.1,
                  true :: (scanRun thr (idx + 1) pkIdx' pkVal' vs).2.2.2.1,
                  (scanRun thr (idx + 1) pkIdx' pkVal' vs).2.2.2.2)
        let k := r.1 - idx
        idx ≤ r.1 ∧ r.1 ≤ idx + (v :: vs).length ∧
        r.2.2.2.1 = List.replicate k true ∧ r.2.2.2.2 = (v :: vs).drop k ∧
        (∀ j (hj : j < (v :: vs).length), j < k → (v :: vs)[j]'hj > thr) ∧
        (∀ hk : k < (v :: vs).length, ¬((v :: vs)[k]'hk > thr)) ∧
        pkVal ≤ r.2.2.1 ∧
        (∀ j (hj : j < (v :: vs).length), j < k → (v :: vs)[j]'hj ≤ r.2.2.1) ∧
        ((r.2.1 = pkIdx ∧ r.2.2.1 = pkVal) ∨
         (idx ≤ r.2.1 ∧ r.2.1 < r.1 ∧
          ∃ hlt : r.2.1 - idx < (v :: vs).length, (v :: vs)[r.2.1 - idx]'hlt = r.2.2.1))
      dsimp only
      set rSub := scanRun thr (idx + 1) pkIdx' pkVal' vs
      rcases hih with ⟨hge, hle, hmask, hdrop, hall, hstop, hpk_mono, hmax_vs, hwin⟩
      have hk_eq : rSub.1 - idx = (rSub.1 - (idx + 1)) + 1 := by omega
      refine ⟨by omega, by simp; omega, ?_, ?_, ?_, ?_, le_trans hpk_le' hpk_mono, ?_, ?_⟩
      · rw [hk_eq, List.replicate_succ, hmask]
      · rw [hk_eq, List.drop_succ_cons, hdrop]
      · intro j hj hjk
        cases j with
        | zero => exact hv
        | succ j => exact hall j (by simp at hj; omega) (by omega)
      · intro hk
        have hk' : rSub.1 - (idx + 1) < vs.length := by simp at hk; omega
        have hget : (v :: vs)[rSub.1 - idx]'hk = vs[rSub.1 - (idx + 1)]'hk' := by
          simp [hk_eq]
        rw [hget]
        exact hstop hk'
      · intro j hj hjk
        cases j with
        | zero => exact le_trans hv_le' hpk_mono
        | succ j => exact hmax_vs j (by simp at hj; omega) (by omega)
      · rcases hwin with ⟨h1, h2⟩ | ⟨h1, h2, hlt, heq⟩
        · by_cases hgt : v > pkVal
          · have hp1 : pkIdx' = idx := by simp only [pkIdx', hgt, ↓reduceIte]
            have hp2 : pkVal' = v := by simp only [pkVal', hgt, ↓reduceIte]
            have h1' : rSub.2.1 = idx := h1.trans hp1
            have h2' : rSub.2.2.1 = v := h2.trans hp2
            right
            refine ⟨by omega, by omega, by rw [h1']; simp, ?_⟩
            simp [h1', h2']
          · have hp1 : pkIdx' = pkIdx := by simp only [pkIdx', hgt, ↓reduceIte]
            have hp2 : pkVal' = pkVal := by simp only [pkVal', hgt, ↓reduceIte]
            left; exact ⟨h1.trans hp1, h2.trans hp2⟩
        · right
          refine ⟨by omega, h2, by simp; omega, ?_⟩
          have hsub : rSub.2.1 - idx = (rSub.2.1 - (idx + 1)) + 1 := by omega
          simp only [hsub, List.getElem_cons_succ]
          exact heq
    · simp [hv]

/-- Full inductive specification of `fusedThresholdRunsAux` (all properties proved simultaneously
by strong induction on `xs.length`). -/
private theorem fusedThresholdRunsAux_spec (thr : ℝ) (idx : ℕ) (xs : List ℝ) :
    let res := fusedThresholdRunsAux thr idx xs
    let mask := res.1
    let cnt := res.2.1
    let runs := res.2.2
    -- 1. Mask equivalence with `spectral.thresholdMask`
    mask = xs.map (fun v => decide (v > thr)) ∧
    -- 2. Mask count equals count of `> thr` elements AND sum of run lengths
    cnt = xs.countP (fun v => decide (v > thr)) ∧
    (runs.map (·.len)).sum = cnt ∧
    -- 3. Every run is nonempty, in `[idx, idx + xs.length]`, strictly > thr inside,
    --    maximal at boundaries, and has exact peak
    (∀ r ∈ runs,
      0 < r.len ∧
      idx ≤ r.start ∧
      r.start + r.len ≤ idx + xs.length ∧
      r.start ≤ r.peakIndex ∧ r.peakIndex < r.start + r.len ∧
      (∃ hpk : r.peakIndex - idx < xs.length, xs[r.peakIndex - idx]'hpk = r.peakValue) ∧
      (∀ j (hj : j < xs.length), r.start ≤ idx + j → idx + j < r.start + r.len →
        xs[j]'hj > thr ∧ xs[j]'hj ≤ r.peakValue) ∧
      (r.start > idx →
        ∃ hp : r.start - 1 - idx < xs.length, ¬(xs[r.start - 1 - idx]'hp > thr)) ∧
      (r.start + r.len < idx + xs.length →
        ∃ hn : r.start + r.len - idx < xs.length, ¬(xs[r.start + r.len - idx]'hn > thr))) ∧
    -- 4. Runs are strictly separated (pairwise disjoint with ≥ 1 gap)
    runs.Pairwise (fun r1 r2 => r1.start + r1.len < r2.start) ∧
    -- 5. Exact cover of `{j | xs[j] > thr}`
    (∀ j (hj : j < xs.length),
      xs[j]'hj > thr ↔ ∃ r ∈ runs, r.start ≤ idx + j ∧ idx + j < r.start + r.len) := by
  suffices hmain : ∀ n : ℕ, ∀ idx (xs : List ℝ), xs.length = n →
      let res := fusedThresholdRunsAux thr idx xs
      let mask := res.1
      let cnt := res.2.1
      let runs := res.2.2
      mask = xs.map (fun v => decide (v > thr)) ∧
      cnt = xs.countP (fun v => decide (v > thr)) ∧
      (runs.map (·.len)).sum = cnt ∧
      (∀ r ∈ runs,
        0 < r.len ∧
        idx ≤ r.start ∧
        r.start + r.len ≤ idx + xs.length ∧
        r.start ≤ r.peakIndex ∧ r.peakIndex < r.start + r.len ∧
        (∃ hpk : r.peakIndex - idx < xs.length, xs[r.peakIndex - idx]'hpk = r.peakValue) ∧
        (∀ j (hj : j < xs.length), r.start ≤ idx + j → idx + j < r.start + r.len →
          xs[j]'hj > thr ∧ xs[j]'hj ≤ r.peakValue) ∧
        (r.start > idx →
          ∃ hp : r.start - 1 - idx < xs.length, ¬(xs[r.start - 1 - idx]'hp > thr)) ∧
        (r.start + r.len < idx + xs.length →
          ∃ hn : r.start + r.len - idx < xs.length, ¬(xs[r.start + r.len - idx]'hn > thr))) ∧
      runs.Pairwise (fun r1 r2 => r1.start + r1.len < r2.start) ∧
      (∀ j (hj : j < xs.length),
        xs[j]'hj > thr ↔ ∃ r ∈ runs, r.start ≤ idx + j ∧ idx + j < r.start + r.len) from
    hmain xs.length idx xs rfl
  intro n
  induction n using Nat.strong_induction_on with
  | ind n ih =>
    intro idx xs hlen
    cases xs with
    | nil =>
      simp [fusedThresholdRunsAux]
    | cons v vs =>
      simp only [List.length_cons] at hlen
      unfold fusedThresholdRunsAux
      by_cases hv : v > thr
      · simp only [hv, ↓reduceIte]
        have hscan := scanRun_spec thr (idx + 1) idx v vs (by omega)
        dsimp only at hscan ⊢
        set rsc := scanRun thr (idx + 1) idx v vs
        set endIdx := rsc.1
        set pkIdx := rsc.2.1
        set pkVal := rsc.2.2.1
        set mRun := rsc.2.2.2.1
        set rest := rsc.2.2.2.2
        rcases hscan with ⟨hend_ge, hend_le, hmRun, hrest_eq, hvs_gt, hvs_stop, hv_le_pk, hvs_le_pk, hpk_win⟩
        set runLen := endIdx - idx
        have hrunLen_pos : 0 < runLen := by omega
        have hrunLen_eq : runLen = (endIdx - (idx + 1)) + 1 := by omega
        have hrest_len : rest.length < n := by
          rw [hrest_eq, List.length_drop]; omega
        have hih := ih rest.length hrest_len endIdx rest rfl
        dsimp only at hih
        rcases hih with ⟨hmRest, hcntRest, hsumRest, hrunsRest, hpwRest, hcovRest⟩
        -- Helper: vs = vs.take (endIdx - (idx + 1)) ++ rest
        have hvs_split : vs = vs.take (endIdx - (idx + 1)) ++ rest := by
          rw [hrest_eq]; exact (List.take_append_drop _ _).symm
        have htake_len : (vs.take (endIdx - (idx + 1))).length = endIdx - (idx + 1) :=
          List.length_take_of_le (by omega)
        have htake_map : (vs.take (endIdx - (idx + 1))).map (fun x => decide (x > thr)) = mRun := by
          rw [hmRun]
          apply List.ext_getElem
          · simp; omega
          · intro j hj1 _
            rw [List.getElem_map, List.getElem_take, List.getElem_replicate]
            simp only [List.length_map, htake_len] at hj1
            exact decide_eq_true (hvs_gt j (by omega) hj1)
        have htake_cnt : (vs.take (endIdx - (idx + 1))).countP (fun x => decide (x > thr)) =
            endIdx - (idx + 1) := by
          have htake_eq : (vs.take (endIdx - (idx + 1))).countP (fun x => decide (x > thr)) =
              (vs.take (endIdx - (idx + 1))).length := by
            rw [List.countP_eq_length]
            intro a ha
            rw [List.mem_iff_getElem] at ha
            rcases ha with ⟨j, hj, rfl⟩
            rw [List.getElem_take]
            exact decide_eq_true (hvs_gt j (by omega) (by omega))
          rw [htake_eq, htake_len]
        have hrest_get : ∀ j (hj : j < rest.length),
            rest[j]'hj = (v :: vs)[runLen + j]'(by rw [hrest_eq, List.length_drop] at hj; simp; omega) := by
          intro j hj
          have h1 : rest[j]'hj = vs[(endIdx - (idx + 1)) + j]'(by rw [hrest_eq, List.length_drop] at hj; omega) := by
            simp only [hrest_eq, List.getElem_drop]
          rw [h1]
          have h2 : runLen + j = ((endIdx - (idx + 1)) + j) + 1 := by omega
          simp [h2]
        refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
        · -- 1. Mask
          simp only [List.map_cons, decide_eq_true hv, List.cons_append]
          congr 1
          conv_rhs => rw [hvs_split]
          rw [List.map_append, htake_map, hmRest]
        · -- 2. Mask count
          simp only [List.countP_cons, decide_eq_true hv, ↓reduceIte]
          conv_rhs => rw [hvs_split]
          rw [List.countP_append, htake_cnt, hcntRest]
          omega
        · -- 2b. Sum of run lengths
          simp only [List.map_cons, List.sum_cons, hsumRest]
        · -- 3. Run properties
          intro r hr
          rcases List.mem_cons.mp hr with rfl | hrmem
          · -- New leading run `⟨idx, runLen, pkIdx, pkVal⟩`
            dsimp only
            refine ⟨hrunLen_pos, le_rfl, by simp; omega, ?_, ?_, ?_, ?_, ?_, ?_⟩
            · rcases hpk_win with ⟨h1, _⟩ | ⟨h1, _, _, _⟩ <;> omega
            · rcases hpk_win with ⟨h1, _⟩ | ⟨_, h2, _, _⟩ <;> omega
            · rcases hpk_win with ⟨h1, h2⟩ | ⟨h1, h2, hlt, heq⟩
              · refine ⟨by rw [h1]; simp, ?_⟩; simp [h1, h2]
              · refine ⟨by simp; omega, ?_⟩
                have hsub : pkIdx - idx = (pkIdx - (idx + 1)) + 1 := by omega
                simp only [hsub, List.getElem_cons_succ]
                exact heq
            · intro j hj _ hjhi
              cases j with
              | zero => exact ⟨hv, hv_le_pk⟩
              | succ j =>
                exact ⟨hvs_gt j (by simp at hj; omega) (by omega),
                       hvs_le_pk j (by simp at hj; omega) (by omega)⟩
            · intro hprev; omega
            · intro hnext
              have hk : endIdx - (idx + 1) < vs.length := by simp at hnext; omega
              refine ⟨by simp; omega, ?_⟩
              have hsub : idx + runLen - idx = (endIdx - (idx + 1)) + 1 := by omega
              simp only [hsub, List.getElem_cons_succ]
              exact hvs_stop hk
          · -- Runs from `rest`
            rcases hrunsRest r hrmem with ⟨hl, hs, he, hp1, hp2, ⟨hpk, hpkEq⟩, hall, hprev, hnext⟩
            have hrest_len_eq : rest.length = vs.length - (endIdx - (idx + 1)) := by
              rw [hrest_eq, List.length_drop]
            refine ⟨hl, by omega, by simp; omega, hp1, hp2, ?_, ?_, ?_, ?_⟩
            · refine ⟨by simp; omega, ?_⟩
              have h1 := hrest_get (r.peakIndex - endIdx) hpk
              rw [hpkEq] at h1
              have h2 : runLen + (r.peakIndex - endIdx) = r.peakIndex - idx := by omega
              simpa [h2] using h1.symm
            · intro j hj hjlo hjhi
              have hjge : runLen ≤ j := by omega
              have hjr : j - runLen < rest.length := by omega
              have h1 := hrest_get (j - runLen) hjr
              have h2 : runLen + (j - runLen) = j := by omega
              have hget : (v :: vs)[j]'hj = rest[j - runLen]'hjr := by
                simpa [h2] using h1.symm
              rw [hget]
              exact hall (j - runLen) hjr (by omega) (by omega)
            · intro _
              by_cases hgt : r.start > endIdx
              · rcases hprev hgt with ⟨hp, hnp⟩
                refine ⟨by simp; omega, ?_⟩
                have h1 := hrest_get (r.start - 1 - endIdx) hp
                have h2 : runLen + (r.start - 1 - endIdx) = r.start - 1 - idx := by omega
                have hget : (v :: vs)[r.start - 1 - idx]'(by simp; omega) =
                    rest[r.start - 1 - endIdx]'hp := by simpa [h2] using h1.symm
                rw [hget]; exact hnp
              · -- r.start = endIdx: impossible because rest[0] is not > thr!
                have hreq : r.start = endIdx := by omega
                have h0_lt : 0 < rest.length := by omega
                have h0_gt := (hall 0 h0_lt (by omega) (by omega)).1
                have hstop0 := hvs_stop (by omega : endIdx - (idx + 1) < vs.length)
                have h0_eq : rest[0]'h0_lt = vs[endIdx - (idx + 1)]'(by omega) := by
                  simp [hrest_eq]
                exact absurd (h0_eq ▸ h0_gt) hstop0
            · intro hnx
              rcases hnext (by simp at hnx; omega) with ⟨hn, hnn⟩
              refine ⟨by simp; omega, ?_⟩
              have h1 := hrest_get (r.start + r.len - endIdx) hn
              have h2 : runLen + (r.start + r.len - endIdx) = r.start + r.len - idx := by omega
              have hget : (v :: vs)[r.start + r.len - idx]'(by simp; omega) =
                  rest[r.start + r.len - endIdx]'hn := by simpa [h2] using h1.symm
              rw [hget]; exact hnn
        · -- 4. Strictly separated pairwise
          rw [List.pairwise_cons]
          refine ⟨?_, hpwRest⟩
          intro r2 hr2
          dsimp only
          rcases hrunsRest r2 hr2 with ⟨hl2, hs2, _, _, _, _, hall2, _, _⟩
          have hrest_len_eq : rest.length = vs.length - (endIdx - (idx + 1)) := by
            rw [hrest_eq, List.length_drop]
          by_contra hnot
          have hreq : r2.start = endIdx := by omega
          have h0_lt : 0 < rest.length := by omega
          have h0_gt := (hall2 0 h0_lt (by omega) (by omega)).1
          have hstop0 := hvs_stop (by omega : endIdx - (idx + 1) < vs.length)
          have h0_eq : rest[0]'h0_lt = vs[endIdx - (idx + 1)]'(by omega) := by
            simp [hrest_eq]
          exact absurd (h0_eq ▸ h0_gt) hstop0
        · -- 5. Exact cover
          intro j hj
          by_cases hjl : j < runLen
          · constructor
            · intro _
              refine ⟨⟨idx, runLen, pkIdx, pkVal⟩, List.mem_cons_self .., ?_, ?_⟩ <;>
                (dsimp only; omega)
            · intro _
              cases j with
              | zero => exact hv
              | succ j => exact hvs_gt j (by simp at hj; omega) (by omega)
          · have hrest_len_eq : rest.length = vs.length - (endIdx - (idx + 1)) := by
              rw [hrest_eq, List.length_drop]
            have hjr : j - runLen < rest.length := by simp at hj; omega
            have h1 := hrest_get (j - runLen) hjr
            have h2 : runLen + (j - runLen) = j := by omega
            have hget : (v :: vs)[j]'hj = rest[j - runLen]'hjr := by simpa [h2] using h1.symm
            rw [hget, hcovRest (j - runLen) hjr]
            have hidx_eq : endIdx + (j - runLen) = idx + j := by omega
            rw [hidx_eq]
            constructor
            · rintro ⟨r, hr, hlo, hhi⟩
              exact ⟨r, List.mem_cons_of_mem _ hr, hlo, hhi⟩
            · rintro ⟨r, hr, hlo, hhi⟩
              rcases List.mem_cons.mp hr with rfl | hrmem
              · dsimp only at hhi; omega
              · exact ⟨r, hrmem, hlo, hhi⟩
      · -- Head element `v` does NOT exceed `thr`
        simp only [hv, ↓reduceIte]
        have hih := ih vs.length (by omega) (idx + 1) vs rfl
        dsimp only at hih ⊢
        rcases hih with ⟨hmRest, hcntRest, hsumRest, hrunsRest, hpwRest, hcovRest⟩
        refine ⟨?_, ?_, ?_, ?_, hpwRest, ?_⟩
        · simp [List.map_cons, decide_eq_false hv, hmRest]
        · simp [decide_eq_false hv, hcntRest]
        · exact hsumRest
        · intro r hr
          rcases hrunsRest r hr with ⟨hl, hs, he, hp1, hp2, ⟨hpk, hpkEq⟩, hall, hprev, hnext⟩
          refine ⟨hl, by omega, by simp; omega, hp1, hp2, ?_, ?_, ?_, ?_⟩
          · refine ⟨by simp; omega, ?_⟩
            have hsub : r.peakIndex - idx = (r.peakIndex - (idx + 1)) + 1 := by omega
            simp only [hsub, List.getElem_cons_succ]
            exact hpkEq
          · intro j hj hjlo hjhi
            cases j with
            | zero => omega
            | succ j => exact hall j (by simp at hj; omega) (by omega) (by omega)
          · intro _
            by_cases hgt : r.start > idx + 1
            · rcases hprev hgt with ⟨hp, hnp⟩
              refine ⟨by simp; omega, ?_⟩
              have hsub : r.start - 1 - idx = (r.start - 1 - (idx + 1)) + 1 := by omega
              simp only [hsub, List.getElem_cons_succ]
              exact hnp
            · have hsub : r.start - 1 - idx = 0 := by omega
              refine ⟨by rw [hsub]; simp, ?_⟩
              simp [hsub, hv]
          · intro hnx
            rcases hnext (by simp at hnx; omega) with ⟨hn, hnn⟩
            refine ⟨by simp; omega, ?_⟩
            have hsub : r.start + r.len - idx = (r.start + r.len - (idx + 1)) + 1 := by omega
            simp only [hsub, List.getElem_cons_succ]
            exact hnn
        · intro j hj
          cases j with
          | zero =>
            constructor
            · intro h; exact absurd h hv
            · rintro ⟨r, hr, hlo, _⟩
              have hs := (hrunsRest r hr).2.1
              omega
          | succ j =>
            simp only [List.getElem_cons_succ]
            have hcov := hcovRest j (by simp at hj; omega)
            have hidx_eq : idx + 1 + j = idx + (j + 1) := by omega
            rwa [hidx_eq] at hcov

/-- **Fused Kernel 10 Complete Specification & Equivalence (`thresholdRuns` in `src/dsp/fused.zig`)**:
The single-pass fused kernel produces:
1. Exact boolean threshold mask `src.map (· > thr)` and exact hit count `src.countP (· > thr)`
   (matching `spectral.thresholdMask`).
2. Strictly separated (`r_1.start + r_1.len < r_2.start`, hence pairwise disjoint), nonempty,
   in-bounds maximal contiguous spans covering `{i | src[i] > thr}` exactly, with
   `∑ r.len = maskCount`.
3. Exact per-run peak: `r.start ≤ r.peakIndex < r.start + r.len`, `src[r.peakIndex] = r.peakValue`,
   and `∀ j ∈ [r.start, r.start + r.len), src[j] ≤ r.peakValue`! -/
theorem fused_thresholdRuns_spec (src : List ℝ) (thr : ℝ) :
    let res := fusedThresholdRuns src thr
    let mask := res.1
    let cnt := res.2.1
    let runs := res.2.2
    mask = src.map (fun v => decide (v > thr)) ∧
    cnt = src.countP (fun v => decide (v > thr)) ∧
    (runs.map (·.len)).sum = cnt ∧
    runs.Pairwise (fun r1 r2 => r1.start + r1.len < r2.start) ∧
    (∀ i (hi : i < src.length),
      src[i]'hi > thr ↔ ∃ r ∈ runs, r.start ≤ i ∧ i < r.start + r.len) ∧
    (∀ r ∈ runs,
      0 < r.len ∧
      r.start + r.len ≤ src.length ∧
      r.start ≤ r.peakIndex ∧ r.peakIndex < r.start + r.len ∧
      (∃ hpk : r.peakIndex < src.length, src[r.peakIndex]'hpk = r.peakValue) ∧
      (∀ j (hj : j < src.length), r.start ≤ j → j < r.start + r.len →
        src[j]'hj > thr ∧ src[j]'hj ≤ r.peakValue) ∧
      (0 < r.start →
        ∃ hp : r.start - 1 < src.length, ¬(src[r.start - 1]'hp > thr)) ∧
      (r.start + r.len < src.length →
        ∃ hn : r.start + r.len < src.length, ¬(src[r.start + r.len]'hn > thr))) := by
  have h := fusedThresholdRunsAux_spec thr 0 src
  dsimp only [fusedThresholdRuns] at h ⊢
  rcases h with ⟨hm, hcnt, hsum, hruns, hpw, hcov⟩
  refine ⟨hm, hcnt, hsum, hpw, ?_, ?_⟩
  · intro i hi
    simpa using hcov i hi
  · intro r hr
    rcases hruns r hr with ⟨hl, _, he, hp1, hp2, ⟨hpk, hpkEq⟩, hall, hprev, hnext⟩
    refine ⟨hl, by simpa using he, hp1, hp2,
      ⟨by simpa using hpk, by simpa using hpkEq⟩,
      fun j hj hlo hhi => hall j hj (by simpa using hlo) (by simpa using hhi),
      fun hp => by simpa using hprev hp,
      fun hn => by simpa using hnext (by simpa using hn)⟩

end FusedSdrKernels

end Exact.DspStatsCodingLinalg
