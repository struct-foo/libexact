import Mathlib.Analysis.Real.Sqrt
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
# Formal Verification of `src/lattice.zig` and `src/ellipsoid.zig` (`Exact.LatticeAndEllipsoid`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying:
1. **2D Lagrange-Gauss Lattice Reduction (`gaussReduce2D` in `src/lattice.zig`)**:
   - Unimodular reduction step `(v0, v1) ↦ (v0, v1 - q·v0)` and swap `(v0, v1) ↦ (v1, v0)`
     preserve `|det(v0, v1)|` and preserve the integer lattice `ℤ·v0 + ℤ·v1`.
   - Exact nearest-integer quotient `q = round(⟨v0, v1⟩ / ‖v0‖²)` (using truncated division
     matching Zig's `@divTrunc`) enforces `2 * |⟨v0, v1 - q·v0⟩| ≤ ‖v0‖²`.
   - Upon termination (`q = 0` or `‖v1'‖² ≥ ‖v0'‖²`), the basis is Gauss-reduced
     (`‖v0'‖² ≤ ‖v1'‖² ∧ 2 * |⟨v0', v1'⟩| ≤ ‖v0'‖²`), and `v0'` is a **shortest nonzero vector**
     in the entire 2D lattice!
   - Full terminating recursive `gaussReduce2D` proved sound end-to-end.
2. **LLL Size-Reduction & Lovász Potential Decrease (`src/lattice.zig`)**:
   - Exact Gram-Schmidt orthogonalization `(b_i*, μ_{i,j})` in `ℝ^d`.
   - Unimodular size-reduction `b_k ← b_k - q·b_j` (`j < k`) leaves ALL Gram-Schmidt vectors
     `b_i*` invariant and preserves `det(B)`.
   - Lovász adjacent swap (`δ ‖b_{k-1}*‖² > ‖b_k* + μ_{k,k-1} b_{k-1}*‖²`) preserves `|det(B)|`,
     preserves `‖b_{k-1}*‖² · ‖b_k*‖²`, preserves all `b_i*` for `i ∉ {k - 1, k}`, and strictly
     decreases the Gram-Schmidt potential `D = ∏_{i < d} ‖b_i*‖²^(d - i)` by a factor `< δ`!
3. **`MinimalEllipse2D` Schur-Complement & Row-Chord Soundness (`src/ellipsoid.zig`)**:
   - Exact algebraic Schur-complement identity over `ℝ`:
     `g00 * c0^2 + 2 * g01 * c0 * c1 + g11 * c1^2 = g00 * (c0 + (g01 / g00) * c1)^2 + (g11 - g01^2 / g00) * c1^2`.
   - Exact iff characterization of row-chord membership (`rowXRange` in `MinimalEllipse2D`):
     for `g00 > 0`, `shift_slope = -g01 / g00`, `g11_perp = g11 - g01^2 / g00`,
     `g00 * c0^2 + 2 * g01 * c0 * c1 + g11 * c1^2 ≤ r_sq` iff
     `g11_perp * c1^2 ≤ r_sq ∧ |c0 - shift_slope * c1| ≤ √((r_sq - g11_perp * c1^2) / g00)`
     (equivalently `|c0 + (g01 / g00) * c1| ≤ √((r_sq - g11_perp * c1^2) / g00)`).
   - Upper-triangular Cholesky `MinimalEllipsoidND` level-chord soundness (`coordBounds` / `nextRemSq`).

## Authoritative References
- **2D Lagrange-Gauss Lattice Reduction**:
  J.-L. Lagrange (1773), *Recherches d'arithmétique*;
  C. F. Gauss (1801), *Disquisitiones Arithmeticae*;
  P. Q. Nguyen & D. Stehlé (2004), *Low-Dimensional Lattice Basis Reduction Revisited*,
  ANTS VI, LNCS 3076:338-357 (<https://doi.org/10.1007/978-3-540-24847-7_26>).
- **LLL Lattice Basis Reduction**:
  A. K. Lenstra, H. W. Lenstra Jr. & L. Lovász (1982), *Factoring Polynomials with
  Rational Coefficients*, Mathematische Annalen 261(4):515-534
  (<https://doi.org/10.1007/BF01457454>).
- **Schur Complement & Cholesky Factorization**:
  I. Schur (1917), *Über Potenzreihen, die im Innern des Einheitskreises beschränkt sind*,
  J. Reine Angew. Math. 147:205-232 (<https://doi.org/10.1515/crll.1917.147.205>);
  G. H. Golub & C. F. Van Loan (2013), *Matrix Computations* (4th ed.,
  <https://doi.org/10.56021/9781421407944>).
- **Fincke-Pohst Ellipsoid Enumeration**:
  U. Fincke & M. Pohst (1985), *Improved Methods for Calculating Vectors of Short Length
  in a Lattice, Including a Complexity Analysis*, Mathematics of Computation 44(170):463-471
  (<https://doi.org/10.1090/S0025-5718-1985-0777278-8>).
-/

namespace Exact.LatticeAndEllipsoid

open scoped BigOperators

/-! ## 1. 2D Lagrange-Gauss Lattice Reduction (`gaussReduce2D`) -/

/-- 2D integer vector `(x, y) ∈ ℤ²`. -/
abbrev Vec2 := ℤ × ℤ

/-- Euclidean inner product on `ℤ²`. -/
def dot2 (u v : Vec2) : ℤ := u.1 * v.1 + u.2 * v.2

/-- Squared Euclidean norm on `ℤ²`. -/
def normSq2 (v : Vec2) : ℤ := dot2 v v

/-- Signed 2×2 determinant `det(u, v) = u₁ v₂ - u₂ v₁`. -/
def det2 (u v : Vec2) : ℤ := u.1 * v.2 - u.2 * v.1

/-- Linear combination `a · v0 + b · v1` in `ℤ²`. -/
def linComb2 (a b : ℤ) (v0 v1 : Vec2) : Vec2 :=
  (a * v0.1 + b * v1.1, a * v0.2 + b * v1.2)

/-- Membership in the 2D integer lattice `ℤ·v0 + ℤ·v1`. -/
def inLattice2 (v0 v1 w : Vec2) : Prop :=
  ∃ a b : ℤ, w = linComb2 a b v0 v1

/-- Unimodular reduction step `(v0, v1) ↦ (v0, v1 - q·v0)`. -/
def gaussStep (v0 v1 : Vec2) (q : ℤ) : Vec2 × Vec2 :=
  (v0, (v1.1 - q * v0.1, v1.2 - q * v0.2))

/-- Basis swap `(v0, v1) ↦ (v1, v0)`. -/
def gaussSwap (v0 v1 : Vec2) : Vec2 × Vec2 :=
  (v1, v0)

/-- Exact nearest-integer quotient matching `gaussReduce2D` in `src/lattice.zig`
    (`@divTrunc(ip ± @divTrunc(n0, 2), n0)`). -/
def gaussNearestQ (ip n0 : ℤ) : ℤ :=
  let half := n0.tdiv 2
  let num := if ip ≥ 0 then ip + half else ip - half
  num.tdiv n0

/-- A 2D basis `(v0, v1)` is Lagrange-Gauss reduced iff `‖v0‖² ≤ ‖v1‖²` and `2|⟨v0, v1⟩| ≤ ‖v0‖²`. -/
def IsGaussReduced (v0 v1 : Vec2) : Prop :=
  normSq2 v0 ≤ normSq2 v1 ∧ 2 * |dot2 v0 v1| ≤ normSq2 v0

/-- Squared norm is always nonnegative. -/
theorem normSq2_nonneg (v : Vec2) : 0 ≤ normSq2 v := by
  unfold normSq2 dot2
  nlinarith

/-- Unimodular reduction step preserves the signed determinant `det2` (hence `|det2|`). -/
theorem gaussStep_det (v0 v1 : Vec2) (q : ℤ) :
    let p := gaussStep v0 v1 q
    det2 p.1 p.2 = det2 v0 v1 ∧ |det2 p.1 p.2| = |det2 v0 v1| := by
  unfold gaussStep det2
  dsimp only
  have h : v0.1 * (v1.2 - q * v0.2) - v0.2 * (v1.1 - q * v0.1) = v0.1 * v1.2 - v0.2 * v1.1 := by
    ring
  exact ⟨h, congrArg abs h⟩

/-- Basis swap negates `det2` and preserves `|det2|`. -/
theorem gaussSwap_det (v0 v1 : Vec2) :
    det2 v1 v0 = -det2 v0 v1 ∧ |det2 v1 v0| = |det2 v0 v1| := by
  unfold det2
  have h : v1.1 * v0.2 - v1.2 * v0.1 = -(v0.1 * v1.2 - v0.2 * v1.1) := by ring
  exact ⟨h, by rw [h, abs_neg]⟩

/-- Unimodular reduction step preserves the integer lattice `ℤ·v0 + ℤ·v1`. -/
theorem gaussStep_preserves_lattice (v0 v1 : Vec2) (q : ℤ) (w : Vec2) :
    let p := gaussStep v0 v1 q
    inLattice2 p.1 p.2 w ↔ inLattice2 v0 v1 w := by
  unfold gaussStep inLattice2 linComb2
  dsimp only
  constructor
  · rintro ⟨a, b, hw⟩
    refine ⟨a - b * q, b, ?_⟩
    rw [hw]
    apply Prod.ext <;> dsimp only <;> ring
  · rintro ⟨a, b, hw⟩
    refine ⟨a + b * q, b, ?_⟩
    rw [hw]
    apply Prod.ext <;> dsimp only <;> ring

/-- Basis swap preserves the integer lattice `ℤ·v0 + ℤ·v1`. -/
theorem gaussSwap_preserves_lattice (v0 v1 w : Vec2) :
    inLattice2 v1 v0 w ↔ inLattice2 v0 v1 w := by
  unfold inLattice2 linComb2
  constructor
  · rintro ⟨a, b, hw⟩
    refine ⟨b, a, ?_⟩
    rw [hw]; apply Prod.ext <;> dsimp only <;> ring
  · rintro ⟨a, b, hw⟩
    refine ⟨b, a, ?_⟩
    rw [hw]; apply Prod.ext <;> dsimp only <;> ring

/-- Nearest-integer rounding bound for Zig's `@divTrunc`-based `gaussNearestQ`:
    for every `n0 > 0` and every `ip : ℤ`, `2 * |ip - gaussNearestQ ip n0 * n0| ≤ n0`. -/
theorem gaussNearestQ_bound {ip n0 : ℤ} (hn0 : 0 < n0) :
    2 * |ip - gaussNearestQ ip n0 * n0| ≤ n0 := by
  unfold gaussNearestQ
  dsimp only
  have hhalf : n0.tdiv 2 = n0 / 2 := Int.tdiv_eq_ediv_of_nonneg (by omega)
  rw [hhalf]
  split_ifs with hip
  · have hnum_nn : 0 ≤ ip + n0 / 2 := by omega
    have hdiv : (ip + n0 / 2).tdiv n0 = (ip + n0 / 2) / n0 := Int.tdiv_eq_ediv_of_nonneg hnum_nn
    rw [hdiv]
    have hmod_nn : 0 ≤ (ip + n0 / 2) % n0 := Int.emod_nonneg _ (by omega)
    have hmod_lt : (ip + n0 / 2) % n0 < n0 := Int.emod_lt_of_pos _ hn0
    have hdecomp := Int.mul_ediv_add_emod (ip + n0 / 2) n0
    have hmul : (ip + n0 / 2) / n0 * n0 = n0 * ((ip + n0 / 2) / n0) := mul_comm _ _
    have hrem : ip - (ip + n0 / 2) / n0 * n0 = (ip + n0 / 2) % n0 - n0 / 2 := by linarith
    have habs : |(ip + n0 / 2) % n0 - n0 / 2| ≤ n0 / 2 := abs_le.mpr ⟨by omega, by omega⟩
    rw [hrem]
    omega
  · have hip_neg : ip < 0 := by omega
    have hnum_neg : ip - n0 / 2 ≤ 0 := by omega
    have hpos_neg : 0 ≤ -(ip - n0 / 2) := by omega
    have hneg_tdiv : (ip - n0 / 2).tdiv n0 = -((-(ip - n0 / 2)) / n0) := by
      have h1 : ip - n0 / 2 = -(-(ip - n0 / 2)) := by ring
      conv_lhs => rw [h1, Int.neg_tdiv]
      rw [Int.tdiv_eq_ediv_of_nonneg hpos_neg]
    rw [hneg_tdiv]
    set a := -(ip - n0 / 2)
    have hmod_nn : 0 ≤ a % n0 := Int.emod_nonneg _ (by omega)
    have hmod_lt : a % n0 < n0 := Int.emod_lt_of_pos _ hn0
    have hdecomp := Int.mul_ediv_add_emod a n0
    have hmul : (-(a / n0)) * n0 = -(n0 * (a / n0)) := by ring
    have hrem : ip - (-(a / n0)) * n0 = n0 / 2 - a % n0 := by
      have ha : a = n0 / 2 - ip := by unfold a; ring
      linarith
    have habs : |n0 / 2 - a % n0| ≤ n0 / 2 := abs_le.mpr ⟨by omega, by omega⟩
    rw [hrem]
    omega

/-- After one nearest-integer Gauss reduction step, `2 * |⟨v0, v1 - q·v0⟩| ≤ ‖v0‖²`. -/
theorem gaussStep_nearest_bound {v0 v1 : Vec2} (hn0 : 0 < normSq2 v0) :
    let q := gaussNearestQ (dot2 v0 v1) (normSq2 v0)
    let v1' := (gaussStep v0 v1 q).2
    2 * |dot2 v0 v1'| ≤ normSq2 v0 := by
  dsimp only [gaussStep, dot2, normSq2]
  have hid : v0.1 * (v1.1 - gaussNearestQ (v0.1 * v1.1 + v0.2 * v1.2) (v0.1 * v0.1 + v0.2 * v0.2) * v0.1) +
      v0.2 * (v1.2 - gaussNearestQ (v0.1 * v1.1 + v0.2 * v1.2) (v0.1 * v0.1 + v0.2 * v0.2) * v0.2) =
      (v0.1 * v1.1 + v0.2 * v1.2) -
      gaussNearestQ (v0.1 * v1.1 + v0.2 * v1.2) (v0.1 * v0.1 + v0.2 * v0.2) * (v0.1 * v0.1 + v0.2 * v0.2) := by
    ring
  rw [hid]
  exact gaussNearestQ_bound hn0

/-- Upon termination of `gaussReduce2D` (either `q = 0` with `‖v0‖² ≤ ‖v1‖²`, or
    `‖v1 - q·v0‖² ≥ ‖v0‖²`), the resulting basis is Gauss-reduced. -/
theorem gauss_termination_reduced {v0 v1 : Vec2} (hn0 : 0 < normSq2 v0) :
    let q := gaussNearestQ (dot2 v0 v1) (normSq2 v0)
    let v1' := (gaussStep v0 v1 q).2
    (q = 0 → normSq2 v0 ≤ normSq2 v1 → IsGaussReduced v0 v1) ∧
    (normSq2 v0 ≤ normSq2 v1' → IsGaussReduced v0 v1') := by
  dsimp only
  have hbound := gaussStep_nearest_bound (v1 := v1) hn0
  dsimp only at hbound
  constructor
  · intro hq hle
    refine ⟨hle, ?_⟩
    have hv : (gaussStep v0 v1 (gaussNearestQ (dot2 v0 v1) (normSq2 v0))).2 = v1 := by
      rw [hq]; unfold gaussStep; apply Prod.ext <;> dsimp only <;> ring
    rw [hv] at hbound
    exact hbound
  · intro hle
    exact ⟨hle, hbound⟩

/-- **Lagrange-Gauss Shortest Vector Theorem**:
    If `(v0, v1)` is Gauss-reduced (`‖v0‖² ≤ ‖v1‖² ∧ 2|⟨v0, v1⟩| ≤ ‖v0‖²`), then `v0` is a
    **shortest nonzero vector** in the 2D integer lattice `ℤ·v0 + ℤ·v1`! -/
theorem gauss_reduced_shortest_vector {v0 v1 : Vec2} (hred : IsGaussReduced v0 v1)
    (a b : ℤ) (hnz : a ≠ 0 ∨ b ≠ 0) :
    normSq2 v0 ≤ normSq2 (linComb2 a b v0 v1) := by
  rcases hred with ⟨hle, hip⟩
  have hn0 : 0 ≤ normSq2 v0 := normSq2_nonneg v0
  have hexpand : normSq2 (linComb2 a b v0 v1) =
      a ^ 2 * normSq2 v0 + 2 * a * b * dot2 v0 v1 + b ^ 2 * normSq2 v1 := by
    unfold normSq2 dot2 linComb2
    dsimp only
    ring
  rw [hexpand]
  have hcross : -(2 * |a| * |b| * |dot2 v0 v1|) ≤ 2 * a * b * dot2 v0 v1 := by
    have h1 : |2 * a * b * dot2 v0 v1| = 2 * |a| * |b| * |dot2 v0 v1| := by
      rw [abs_mul, abs_mul, abs_mul]
      norm_num
    have h2 := neg_abs_le (2 * a * b * dot2 v0 v1)
    linarith
  have hcross2 : -(|a| * |b| * normSq2 v0) ≤ 2 * a * b * dot2 v0 v1 := by
    have hmul : |a| * |b| * (2 * |dot2 v0 v1|) ≤ |a| * |b| * normSq2 v0 :=
      mul_le_mul_of_nonneg_left hip (mul_nonneg (abs_nonneg a) (abs_nonneg b))
    linarith
  have hb2 : b ^ 2 * normSq2 v0 ≤ b ^ 2 * normSq2 v1 :=
    mul_le_mul_of_nonneg_left hle (sq_nonneg b)
  have hquad : 1 ≤ a ^ 2 - |a| * |b| + b ^ 2 := by
    have ha2 : a ^ 2 = |a| ^ 2 := (sq_abs a).symm
    have hb2' : b ^ 2 = |b| ^ 2 := (sq_abs b).symm
    rw [ha2, hb2']
    rcases le_total |a| |b| with hab | hba
    · have hb_ge : 1 ≤ |b| := by
        rcases hnz with ha | hb
        · have : 1 ≤ |a| := Int.one_le_abs ha; omega
        · exact Int.one_le_abs hb
      nlinarith [abs_nonneg a]
    · have ha_ge : 1 ≤ |a| := by
        rcases hnz with ha | hb
        · exact Int.one_le_abs ha
        · have : 1 ≤ |b| := Int.one_le_abs hb; omega
      nlinarith [abs_nonneg b]
  have hmain : 1 * normSq2 v0 ≤ (a ^ 2 - |a| * |b| + b ^ 2) * normSq2 v0 :=
    mul_le_mul_of_nonneg_right hquad hn0
  nlinarith

/-- Terminating recursive 2D Gauss reduction matching `gaussReduce2D` in `src/lattice.zig`:
    when a reduction step produces `v1' = (0, 0)` (rank-1/collinear input), it stops without
    swapping `(0, 0)` into `v0`, keeping the shortest nonzero vector in `v0`. -/
def gaussLoop (v0 v1 : Vec2) : Vec2 × Vec2 :=
  if 0 < normSq2 v0 then
    let q := gaussNearestQ (dot2 v0 v1) (normSq2 v0)
    if q = 0 then (v0, v1)
    else
      let v1' := (gaussStep v0 v1 q).2
      if 0 < normSq2 v1' ∧ normSq2 v1' < normSq2 v0 then
        gaussLoop v1' v0
      else
        (v0, v1')
  else (v0, v1)
termination_by (normSq2 v0).toNat
decreasing_by
  dsimp only [v1', q] at *
  have := normSq2_nonneg (gaussStep v0 v1 (gaussNearestQ (dot2 v0 v1) (normSq2 v0))).2
  omega

/-- Full 2D Gauss reduction entry point matching `gaussReduce2D` in `src/lattice.zig`:
    places any nonzero vector in `v0` before entering `gaussLoop` (rank-1/collinear safe). -/
def gaussReduce2D (v0 v1 : Vec2) : Vec2 × Vec2 :=
  if normSq2 v0 = 0 then
    if normSq2 v1 = 0 then (v0, v1) else (v1, v0)
  else if normSq2 v1 = 0 then
    (v0, v1)
  else if normSq2 v1 < normSq2 v0 then
    gaussLoop v1 v0
  else
    gaussLoop v0 v1

/-- End-to-end soundness of `gaussLoop`: preserves `|det2|` and the integer lattice;
    whenever `0 < normSq2 v0 ≤ normSq2 v1`, the first output vector is strictly nonzero and
    either the second vector collapsed to `(0, 0)` (rank-1) or the pair is Gauss-reduced. -/
theorem gaussLoop_sound (v0 v1 : Vec2) :
    |det2 (gaussLoop v0 v1).1 (gaussLoop v0 v1).2| = |det2 v0 v1| ∧
    (∀ w, inLattice2 (gaussLoop v0 v1).1 (gaussLoop v0 v1).2 w ↔ inLattice2 v0 v1 w) ∧
    (0 < normSq2 v0 → normSq2 v0 ≤ normSq2 v1 →
      0 < normSq2 (gaussLoop v0 v1).1 ∧
      (normSq2 (gaussLoop v0 v1).2 = 0 ∨
        IsGaussReduced (gaussLoop v0 v1).1 (gaussLoop v0 v1).2)) := by
  rw [gaussLoop]
  by_cases h0 : 0 < normSq2 v0
  · simp only [h0, ↓reduceIte]
    set q := gaussNearestQ (dot2 v0 v1) (normSq2 v0)
    by_cases hq : q = 0
    · simp only [hq, ↓reduceIte]
      exact ⟨trivial, fun _ => trivial,
        fun _ hle => ⟨h0, Or.inr ((gauss_termination_reduced h0).1 hq hle)⟩⟩
    · simp only [hq, ↓reduceIte]
      set v1' := (gaussStep v0 v1 q).2
      have hdet_step : |det2 v0 v1'| = |det2 v0 v1| := (gaussStep_det v0 v1 q).2
      have hlat_step : ∀ w, inLattice2 v0 v1' w ↔ inLattice2 v0 v1 w := by
        intro w
        have h := gaussStep_preserves_lattice v0 v1 q w
        dsimp only at h
        exact h
      by_cases hcond : 0 < normSq2 v1' ∧ normSq2 v1' < normSq2 v0
      · rw [if_pos hcond]
        have ih := gaussLoop_sound v1' v0
        rcases ih with ⟨hdet_ih, hlat_ih, hred_ih⟩
        refine ⟨?_, ?_, ?_⟩
        · rw [hdet_ih, (gaussSwap_det v0 v1').2, hdet_step]
        · intro w
          rw [hlat_ih w, gaussSwap_preserves_lattice, hlat_step w]
        · intro _ _
          exact hred_ih hcond.1 (le_of_lt hcond.2)
      · rw [if_neg hcond]
        refine ⟨hdet_step, hlat_step, ?_⟩
        intro _ _
        refine ⟨h0, ?_⟩
        have hnn : 0 ≤ normSq2 v1' := normSq2_nonneg v1'
        by_cases hz : normSq2 v1' = 0
        · exact Or.inl hz
        · have hpos : 0 < normSq2 v1' := by omega
          have hge : normSq2 v0 ≤ normSq2 v1' := by
            by_contra hlt
            exact hcond ⟨hpos, lt_of_not_ge hlt⟩
          exact Or.inr ((gauss_termination_reduced h0).2 hge)
  · simp only [h0, ↓reduceIte]
    exact ⟨trivial, fun _ => trivial, fun hfalse => False.elim hfalse⟩
termination_by (normSq2 v0).toNat
decreasing_by
  dsimp only [v1', q] at *
  have _ := normSq2_nonneg (gaussStep v0 v1 (gaussNearestQ (dot2 v0 v1) (normSq2 v0))).2
  omega

/-- End-to-end soundness of `gaussReduce2D`: preserves `|det2|` and the integer lattice;
    whenever at least one input vector is nonzero, `res.1` is strictly nonzero and either
    `res.2 = (0, 0)` (rank-1) or `(res.1, res.2)` is Gauss-reduced (rank-2). -/
theorem gaussReduce2D_sound (v0 v1 : Vec2) :
    let res := gaussReduce2D v0 v1
    |det2 res.1 res.2| = |det2 v0 v1| ∧
    (∀ w, inLattice2 res.1 res.2 w ↔ inLattice2 v0 v1 w) ∧
    (0 < normSq2 v0 ∨ 0 < normSq2 v1 →
      0 < normSq2 res.1 ∧ (normSq2 res.2 = 0 ∨ IsGaussReduced res.1 res.2)) := by
  dsimp only
  unfold gaussReduce2D
  by_cases hz0 : normSq2 v0 = 0
  · rw [if_pos hz0]
    by_cases hz1 : normSq2 v1 = 0
    · rw [if_pos hz1]
      exact ⟨rfl, fun _ => Iff.rfl, fun h => by omega⟩
    · rw [if_neg hz1]
      have hpos1 : 0 < normSq2 v1 := by have := normSq2_nonneg v1; omega
      exact ⟨(gaussSwap_det v0 v1).2, fun w => gaussSwap_preserves_lattice v0 v1 w,
        fun _ => ⟨hpos1, Or.inl hz0⟩⟩
  · rw [if_neg hz0]
    have hpos0 : 0 < normSq2 v0 := by have := normSq2_nonneg v0; omega
    by_cases hz1 : normSq2 v1 = 0
    · rw [if_pos hz1]
      exact ⟨rfl, fun _ => Iff.rfl, fun _ => ⟨hpos0, Or.inl hz1⟩⟩
    · rw [if_neg hz1]
      have hpos1 : 0 < normSq2 v1 := by have := normSq2_nonneg v1; omega
      by_cases hlt : normSq2 v1 < normSq2 v0
      · rw [if_pos hlt]
        rcases gaussLoop_sound v1 v0 with ⟨hd, hl, hr⟩
        exact ⟨by rw [hd, (gaussSwap_det v0 v1).2],
          fun w => by rw [hl w, gaussSwap_preserves_lattice],
          fun _ => hr hpos1 (le_of_lt hlt)⟩
      · rw [if_neg hlt]
        rcases gaussLoop_sound v0 v1 with ⟨hd, hl, hr⟩
        exact ⟨hd, hl, fun _ => hr hpos0 (not_lt.mp hlt)⟩

/-- **Shortest Nonzero Vector Theorem (Rank-1 & Rank-2 Unified)**:
    For ANY 2D integer input `(v0, v1)` with at least one nonzero vector (including collinear
    rank-1 inputs), `(gaussReduce2D v0 v1).1` is a strictly nonzero vector of minimal Euclidean
    norm in the generated lattice `ℤ v0 + ℤ v1`. -/
theorem gaussReduce2D_shortest_nonzero (v0 v1 : Vec2)
    (hnz : 0 < normSq2 v0 ∨ 0 < normSq2 v1) :
    let res := gaussReduce2D v0 v1
    0 < normSq2 res.1 ∧
    ∀ w, inLattice2 v0 v1 w → w ≠ (0, 0) → normSq2 res.1 ≤ normSq2 w := by
  dsimp only
  rcases gaussReduce2D_sound v0 v1 with ⟨_, hlat, hpost⟩
  rcases hpost hnz with ⟨hpos, hcase⟩
  refine ⟨hpos, ?_⟩
  intro w hw hwnz
  rcases (hlat w).mpr hw with ⟨a, b, rfl⟩
  rcases hcase with hz2 | hred
  · have hr2 : (gaussReduce2D v0 v1).2 = (0, 0) := by
      unfold normSq2 dot2 at hz2
      apply Prod.ext <;> nlinarith
    have ha : a ≠ 0 := by
      intro ha0
      apply hwnz
      unfold linComb2
      rw [ha0, hr2]
      simp
    have ha2 : 1 ≤ a * a := by
      rcases lt_or_gt_of_ne ha with hlt | hgt <;> nlinarith
    have hnorm : normSq2 (linComb2 a b (gaussReduce2D v0 v1).1 (gaussReduce2D v0 v1).2) =
        (a * a) * normSq2 (gaussReduce2D v0 v1).1 := by
      unfold linComb2 normSq2 dot2
      rw [hr2]
      dsimp only
      ring
    rw [hnorm]
    nlinarith
  · have hab : a ≠ 0 ∨ b ≠ 0 := by
      by_contra hboth
      have ha0 : a = 0 := by
        by_contra h
        exact hboth (Or.inl h)
      have hb0 : b = 0 := by
        by_contra h
        exact hboth (Or.inr h)
      apply hwnz
      unfold linComb2
      rw [ha0, hb0]
      simp
    exact gauss_reduced_shortest_vector hred a b hab

/-! ## 2. LLL Size-Reduction & Lovász Swap Potential Decrease (`src/lattice.zig`) -/

/-- Euclidean vector in `ℝ^d`. -/
abbrev VecR (d : ℕ) := Fin d → ℝ

/-- Euclidean inner product on `ℝ^d`. -/
def vDot {d : ℕ} (u v : VecR d) : ℝ := ∑ i : Fin d, u i * v i

/-- Squared Euclidean norm on `ℝ^d`. -/
def vNormSq {d : ℕ} (u : VecR d) : ℝ := vDot u u

private theorem vDot_comm {d : ℕ} (u v : VecR d) : vDot u v = vDot v u := by
  unfold vDot; apply Finset.sum_congr rfl; intro i _; ring

private theorem vDot_add_left {d : ℕ} (u v w : VecR d) : vDot (u + v) w = vDot u w + vDot v w := by
  unfold vDot; rw [← Finset.sum_add_distrib]; apply Finset.sum_congr rfl; intro i _; simp [add_mul]

private theorem vDot_add_right {d : ℕ} (u v w : VecR d) : vDot u (v + w) = vDot u v + vDot u w := by
  rw [vDot_comm, vDot_add_left, vDot_comm v, vDot_comm w]

private theorem vDot_sub_left {d : ℕ} (u v w : VecR d) : vDot (u - v) w = vDot u w - vDot v w := by
  unfold vDot; rw [← Finset.sum_sub_distrib]; apply Finset.sum_congr rfl; intro i _; simp [sub_mul]

private theorem vDot_sub_right {d : ℕ} (u v w : VecR d) : vDot u (v - w) = vDot u v - vDot u w := by
  rw [vDot_comm, vDot_sub_left, vDot_comm v, vDot_comm w]

private theorem vDot_smul_left {d : ℕ} (c : ℝ) (u v : VecR d) : vDot (c • u) v = c * vDot u v := by
  unfold vDot; rw [Finset.mul_sum]; apply Finset.sum_congr rfl; intro i _; simp [mul_assoc]

private theorem vDot_smul_right {d : ℕ} (c : ℝ) (u v : VecR d) : vDot u (c • v) = c * vDot u v := by
  rw [vDot_comm, vDot_smul_left, vDot_comm]

private theorem vDot_sum_left {d : ℕ} {ι : Type*} (s : Finset ι) (f : ι → VecR d) (w : VecR d) :
    vDot (∑ j ∈ s, f j) w = ∑ j ∈ s, vDot (f j) w := by
  unfold vDot
  simp_rw [Finset.sum_apply, Finset.sum_mul]
  exact Finset.sum_comm

private theorem vDot_sum_right {d : ℕ} {ι : Type*} (s : Finset ι) (u : VecR d) (f : ι → VecR d) :
    vDot u (∑ j ∈ s, f j) = ∑ j ∈ s, vDot u (f j) := by
  rw [vDot_comm, vDot_sum_left]
  apply Finset.sum_congr rfl
  intro j _; exact vDot_comm _ _

/-- Exact Gram-Schmidt orthogonal vector `b_i*` computed from basis stream `b : ℕ → VecR d`. -/
noncomputable def gsoVec {d : ℕ} (b : ℕ → VecR d) : ℕ → VecR d
  | 0 => b 0
  | i + 1 =>
    b (i + 1) - ∑ j : Fin (i + 1),
      (vDot (b (i + 1)) (gsoVec b j.val) / vNormSq (gsoVec b j.val)) • gsoVec b j.val
termination_by i => i
decreasing_by exact j.isLt

/-- Gram-Schmidt projection coefficient `μ_{i,j} = ⟨b_i, b_j*⟩ / ‖b_j*‖²`. -/
noncomputable def gsoMu {d : ℕ} (b : ℕ → VecR d) (i j : ℕ) : ℝ :=
  vDot (b i) (gsoVec b j) / vNormSq (gsoVec b j)

/-- Unfolding identity: `b_i* = b_i - ∑_{j < i} μ_{i,j} • b_j*` for all `i : ℕ`. -/
theorem gsoVec_eq {d : ℕ} (b : ℕ → VecR d) (i : ℕ) :
    gsoVec b i = b i - ∑ j ∈ Finset.range i, gsoMu b i j • gsoVec b j := by
  cases i with
  | zero => simp [gsoVec]
  | succ i =>
    conv_lhs => unfold gsoVec
    unfold gsoMu
    congr 1
    exact Fin.sum_univ_eq_sum_range
      (fun j => (vDot (b (i + 1)) (gsoVec b j) / vNormSq (gsoVec b j)) • gsoVec b j) (i + 1)

/-- Decomposition of basis vector `b_i` in the Gram-Schmidt basis:
    `b_i = b_i* + ∑_{j < i} μ_{i,j} • b_j*`. -/
theorem basis_eq_gso_add_sum {d : ℕ} (b : ℕ → VecR d) (i : ℕ) :
    b i = gsoVec b i + ∑ j ∈ Finset.range i, gsoMu b i j • gsoVec b j := by
  rw [gsoVec_eq b i, sub_add_cancel]

/-- Pairwise orthogonality of Gram-Schmidt vectors `⟨b_i*, b_j*⟩ = 0` for `j < i`. -/
theorem gsoVec_orthog {d : ℕ} (b : ℕ → VecR d) (n : ℕ)
    (hpos : ∀ j < n, vNormSq (gsoVec b j) ≠ 0) :
    ∀ i ≤ n, ∀ j < i, vDot (gsoVec b i) (gsoVec b j) = 0 := by
  intro i
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    intro hin j hji
    rw [gsoVec_eq b i, vDot_sub_left, vDot_sum_left]
    have hsum : ∑ l ∈ Finset.range i, vDot (gsoMu b i l • gsoVec b l) (gsoVec b j) =
        vDot (b i) (gsoVec b j) := by
      rw [Finset.sum_eq_single j]
      · rw [vDot_smul_left]
        unfold gsoMu
        have hnz : vNormSq (gsoVec b j) ≠ 0 := hpos j (by omega)
        exact div_mul_cancel₀ _ hnz
      · intro l hl hne
        rw [vDot_smul_left]
        have hli : l < i := Finset.mem_range.mp hl
        rcases lt_or_gt_of_ne hne with hlj | hjl
        · rw [vDot_comm, ih j hji (by omega) l hlj, mul_zero]
        · rw [ih l hli (by omega) j hjl, mul_zero]
      · intro hnot; exact absurd (Finset.mem_range.mpr hji) hnot
    rw [hsum, sub_self]

/-- Uniqueness characterization of Gram-Schmidt vectors:
    if `w = b_i - ∑_{l < i} c_l • b_l*` and `w ⊥ b_j*` for all `j < i`, then `w = b_i*`. -/
theorem gsoVec_unique {d : ℕ} (b : ℕ → VecR d) (i : ℕ)
    (hpos : ∀ j < i, vNormSq (gsoVec b j) ≠ 0)
    (c : ℕ → ℝ) (w : VecR d)
    (hw_eq : w = b i - ∑ l ∈ Finset.range i, c l • gsoVec b l)
    (hw_orth : ∀ j < i, vDot w (gsoVec b j) = 0) :
    w = gsoVec b i := by
  have horth := gsoVec_orthog b i hpos
  have hc_eq : ∀ j ∈ Finset.range i, c j = gsoMu b i j := by
    intro j hj
    have hji : j < i := Finset.mem_range.mp hj
    have h0 : vDot w (gsoVec b j) = 0 := hw_orth j hji
    rw [hw_eq, vDot_sub_left, vDot_sum_left] at h0
    have hsum : ∑ l ∈ Finset.range i, vDot (c l • gsoVec b l) (gsoVec b j) =
        c j * vNormSq (gsoVec b j) := by
      rw [Finset.sum_eq_single j]
      · rw [vDot_smul_left]; rfl
      · intro l hl hne
        rw [vDot_smul_left]
        have hli : l < i := Finset.mem_range.mp hl
        rcases lt_or_gt_of_ne hne with hlj | hjl
        · rw [vDot_comm, horth j (le_of_lt hji) l hlj, mul_zero]
        · rw [horth l (le_of_lt hli) j hjl, mul_zero]
      · intro hnot; exact absurd hj hnot
    rw [hsum, sub_eq_zero] at h0
    unfold gsoMu
    have hnz : vNormSq (gsoVec b j) ≠ 0 := hpos j hji
    exact eq_div_iff hnz |>.mpr h0.symm
  rw [hw_eq, gsoVec_eq b i]
  congr 1
  exact Finset.sum_congr rfl (fun j hj => by rw [hc_eq j hj])

/-- Unimodular LLL size-reduction operation: `b_k ← b_k - q • b_j` (`j < k`, `q : ℤ`). -/
def sizeReduceBasis {d : ℕ} (b : ℕ → VecR d) (k j : ℕ) (q : ℤ) : ℕ → VecR d :=
  fun i => if i = k then b k - (q : ℝ) • b j else b i

/-- **LLL Size-Reduction GSO Invariance Theorem**:
    Replacing `b_k` by `b_k - q • b_j` (`j < k`) leaves EVERY Gram-Schmidt vector `b_i*`
    unchanged! -/
theorem lll_sizeReduce_preserves_gso {d : ℕ} (b : ℕ → VecR d) (n k j : ℕ)
    (hjk : j < k) (hpos : ∀ l < n, vNormSq (gsoVec b l) ≠ 0) (q : ℤ) :
    ∀ i ≤ n, gsoVec (sizeReduceBasis b k j q) i = gsoVec b i := by
  intro i
  induction i using Nat.strong_induction_on with
  | ind i ih =>
    intro hin
    by_cases hik : i = k
    · subst hik
      have hpos' : ∀ l < i, vNormSq (gsoVec (sizeReduceBasis b i j q) l) ≠ 0 := by
        intro l hli
        rw [ih l hli (by omega)]
        exact hpos l (by omega)
      have horth := gsoVec_orthog b n hpos i hin
      -- Express `gsoVec b i` as `b' i - ∑_{l < i} c l • gsoVec b' l`
      set c : ℕ → ℝ := fun l =>
        gsoMu b i l - (q : ℝ) * (if l = j then 1 else if l < j then gsoMu b j l else 0)
      have hsum_j : ∑ l ∈ Finset.range i,
          (if l = j then (1 : ℝ) else if l < j then gsoMu b j l else 0) • gsoVec b l = b j := by
        have hsplit : ∑ l ∈ Finset.range i,
            (if l = j then (1 : ℝ) else if l < j then gsoMu b j l else 0) • gsoVec b l =
            gsoVec b j + ∑ l ∈ Finset.range j, gsoMu b j l • gsoVec b l := by
          have hmem : j ∈ Finset.range i := Finset.mem_range.mpr hjk
          rw [← Finset.add_sum_erase _ _ hmem]
          simp only [↓reduceIte, one_smul]
          congr 1
          have hsub : Finset.range j ⊆ (Finset.range i).erase j := by
            intro l hl
            have hlj : l < j := Finset.mem_range.mp hl
            exact Finset.mem_erase.mpr ⟨by omega, Finset.mem_range.mpr (by omega)⟩
          rw [← Finset.sum_subset hsub]
          · apply Finset.sum_congr rfl
            intro l hl
            have hlj : l < j := Finset.mem_range.mp hl
            have hne : l ≠ j := by omega
            simp [hne, hlj]
          · intro l hl hnot
            have hne : l ≠ j := (Finset.mem_erase.mp hl).1
            have hge : ¬ l < j := fun hlt => hnot (Finset.mem_range.mpr hlt)
            simp [hne, hge]
        rw [hsplit, ← basis_eq_gso_add_sum b j]
      have hw_eq : gsoVec b i =
          sizeReduceBasis b i j q i - ∑ l ∈ Finset.range i, c l • gsoVec (sizeReduceBasis b i j q) l := by
        have hsum_eq : ∑ l ∈ Finset.range i, c l • gsoVec (sizeReduceBasis b i j q) l =
            ∑ l ∈ Finset.range i, c l • gsoVec b l := by
          apply Finset.sum_congr rfl
          intro l hl
          have hli : l < i := Finset.mem_range.mp hl
          rw [ih l hli (by omega)]
        rw [hsum_eq]
        have hsum_c : ∑ l ∈ Finset.range i, c l • gsoVec b l =
            (∑ l ∈ Finset.range i, gsoMu b i l • gsoVec b l) - (q : ℝ) • b j := by
          unfold c
          simp_rw [sub_smul, Finset.sum_sub_distrib, mul_smul, ← Finset.smul_sum, hsum_j]
        rw [hsum_c]
        unfold sizeReduceBasis
        simp only [↓reduceIte]
        rw [gsoVec_eq b i]
        ext m; simp
      have hw_orth : ∀ l < i, vDot (gsoVec b i) (gsoVec (sizeReduceBasis b i j q) l) = 0 := by
        intro l hli
        rw [ih l hli (by omega)]
        exact horth l hli
      exact (gsoVec_unique (sizeReduceBasis b i j q) i hpos' c (gsoVec b i) hw_eq hw_orth).symm
    · rw [gsoVec_eq (sizeReduceBasis b k j q) i, gsoVec_eq b i]
      have hbi : sizeReduceBasis b k j q i = b i := by unfold sizeReduceBasis; simp [hik]
      rw [hbi]
      congr 1
      apply Finset.sum_congr rfl
      intro l hl
      have hli : l < i := Finset.mem_range.mp hl
      have hl_eq := ih l hli (by omega)
      unfold gsoMu
      rw [hbi, hl_eq]

/-- **LLL Size-Reduction Determinant Invariance Theorem**:
    Updating row `k` of a `d × d` matrix `M` to `M k - q • M j` (`j ≠ k`) preserves `det M`. -/
theorem lll_sizeReduce_preserves_det {d : ℕ} (M : Matrix (Fin d) (Fin d) ℝ)
    (k j : Fin d) (hne : k ≠ j) (q : ℤ) :
    Matrix.det (Matrix.updateRow M k (M k - (q : ℝ) • M j)) = Matrix.det M := by
  have hsub : M k - (q : ℝ) • M j = M k + (-(q : ℝ)) • M j := by
    ext c; simp; ring
  rw [hsub]
  exact Matrix.det_updateRow_add_smul_self M hne (-(q : ℝ))

/-- Swap adjacent basis vectors `k` and `k + 1` (corresponding to `k_zig - 1` and `k_zig`). -/
def swapBasis {d : ℕ} (b : ℕ → VecR d) (k : ℕ) : ℕ → VecR d :=
  fun i => if i = k then b (k + 1) else if i = k + 1 then b k else b i

/-- Swapping two distinct rows of a `d × d` matrix preserves `|det M|`. -/
theorem lll_swap_abs_det {d : ℕ} (M : Matrix (Fin d) (Fin d) ℝ) (i j : Fin d) (hne : i ≠ j) :
    |Matrix.det (M.submatrix (Equiv.swap i j) id)| = |Matrix.det M| := by
  rw [Matrix.det_permute, Equiv.Perm.sign_swap hne]
  simp

/-- LLL Gram-Schmidt potential `D(B) = ∏_{i < d} ‖b_i*‖²^(d - i)` (Lenstra-Lenstra-Lovász 1982). -/
noncomputable def lllPotential (d : ℕ) (b : ℕ → VecR d) : ℝ :=
  ∏ i ∈ Finset.range d, (vNormSq (gsoVec b i)) ^ (d - i)

/-- **Exact GSO Swap Transformation Lemma**:
    Swapping adjacent basis vectors `k` and `k + 1` leaves `b_i*` unchanged for all `i ∉ {k, k+1}`,
    sets `b_k*' = b_{k+1}* + μ_{k+1,k} • b_k*`, and preserves the 2D Gram-Schmidt area
    `‖b_k*'‖² * ‖b_{k+1}*'‖² = ‖b_k*‖² * ‖b_{k+1}*‖²`. -/
theorem lll_swap_gso_spec {d : ℕ} (b : ℕ → VecR d) (n k : ℕ) (hk : k + 1 < n)
    (hpos : ∀ i < n, 0 < vNormSq (gsoVec b i)) :
    let b' := swapBasis b k
    let u := gsoVec b k
    let v := gsoVec b (k + 1)
    let μ := gsoMu b (k + 1) k
    (∀ i < k, gsoVec b' i = gsoVec b i) ∧
    gsoVec b' k = v + μ • u ∧
    vNormSq (gsoVec b' k) = vNormSq v + μ ^ 2 * vNormSq u ∧
    vNormSq (gsoVec b' k) * vNormSq (gsoVec b' (k + 1)) = vNormSq u * vNormSq v ∧
    (∀ i, k + 1 < i → i < n → gsoVec b' i = gsoVec b i) := by
  set b' := swapBasis b k
  set u := gsoVec b k
  set v := gsoVec b (k + 1)
  set μ := gsoMu b (k + 1) k
  have hne : ∀ i < n, vNormSq (gsoVec b i) ≠ 0 := fun i hi => ne_of_gt (hpos i hi)
  have horth := gsoVec_orthog b n hne
  have huv : vDot v u = 0 := horth (k + 1) (le_of_lt hk) k (Nat.lt_succ_self k)
  -- 1. Prefix `i < k` unchanged
  have hpre : ∀ i < k, gsoVec b' i = gsoVec b i := by
    intro i
    induction i using Nat.strong_induction_on with
    | ind i ih =>
      intro hik
      rw [gsoVec_eq b' i, gsoVec_eq b i]
      have hbi : b' i = b i := by unfold b' swapBasis; simp [show i ≠ k by omega, show i ≠ k + 1 by omega]
      rw [hbi]
      congr 1
      apply Finset.sum_congr rfl
      intro l hl
      have hli : l < i := Finset.mem_range.mp hl
      have hl_eq := ih l hli (by omega)
      unfold gsoMu
      rw [hbi, hl_eq]
  -- 2. At index `k`: `gsoVec b' k = v + μ • u`
  have hk_eq : gsoVec b' k = v + μ • u := by
    have hpos_k : ∀ l < k, vNormSq (gsoVec b' l) ≠ 0 := by
      intro l hl; rw [hpre l hl]; exact hne l (by omega)
    have hw_eq : v + μ • u = b' k - ∑ l ∈ Finset.range k, gsoMu b (k + 1) l • gsoVec b' l := by
      have hsum_eq : ∑ l ∈ Finset.range k, gsoMu b (k + 1) l • gsoVec b' l =
          ∑ l ∈ Finset.range k, gsoMu b (k + 1) l • gsoVec b l :=
        Finset.sum_congr rfl (fun l hl => by rw [hpre l (Finset.mem_range.mp hl)])
      have hbk : b' k = b (k + 1) := by unfold b' swapBasis; simp
      rw [hsum_eq, hbk]
      unfold v u μ
      rw [gsoVec_eq b (k + 1), Finset.sum_range_succ]
      ext m; simp; ring
    have hw_orth : ∀ l < k, vDot (v + μ • u) (gsoVec b' l) = 0 := by
      intro l hl
      rw [hpre l hl, vDot_add_left, vDot_smul_left,
          horth (k + 1) (le_of_lt hk) l (by omega), horth k (by omega) l hl]
      ring
    exact (gsoVec_unique b' k hpos_k (gsoMu b (k + 1)) (v + μ • u) hw_eq hw_orth).symm
  -- Norm squared of `gsoVec b' k`
  have hnorm_k' : vNormSq (gsoVec b' k) = vNormSq v + μ ^ 2 * vNormSq u := by
    rw [hk_eq]
    unfold vNormSq
    rw [vDot_add_left, vDot_add_right, vDot_add_right, vDot_smul_left, vDot_smul_right,
        vDot_smul_left, vDot_smul_right, vDot_comm u v, huv]
    ring
  have hNk_pos : 0 < vNormSq u := hpos k (by omega)
  have hNv_pos : 0 < vNormSq v := hpos (k + 1) hk
  have hNk'_pos : 0 < vNormSq (gsoVec b' k) := by
    rw [hnorm_k']
    have h1 : 0 ≤ μ ^ 2 * vNormSq u := mul_nonneg (sq_nonneg μ) (le_of_lt hNk_pos)
    linarith
  -- 3. At index `k + 1`
  set Nk := vNormSq u
  set Nv := vNormSq v
  set Nk' := vNormSq (gsoVec b' k)
  set α : ℝ := Nv / Nk'
  set β : ℝ := μ * Nk / Nk'
  set w1 : VecR d := α • u - β • v
  have hNk'_eq : Nk' = Nv + μ ^ 2 * Nk := hnorm_k'
  have hNk'_ne : Nk' ≠ 0 := ne_of_gt hNk'_pos
  have hk1_eq : gsoVec b' (k + 1) = w1 := by
    have hpos_k1 : ∀ l < k + 1, vNormSq (gsoVec b' l) ≠ 0 := by
      intro l hl
      by_cases hlk : l < k
      · rw [hpre l hlk]; exact hne l (by omega)
      · have hle : l = k := by omega
        subst hle; exact hNk'_ne
    set c : ℕ → ℝ := fun l => if l = k then β else gsoMu b k l
    have hw1_eq : w1 = b' (k + 1) - ∑ l ∈ Finset.range (k + 1), c l • gsoVec b' l := by
      have hbk1 : b' (k + 1) = b k := by unfold b' swapBasis; simp
      rw [hbk1, Finset.sum_range_succ]
      have hsum_pre : ∑ l ∈ Finset.range k, c l • gsoVec b' l =
          ∑ l ∈ Finset.range k, gsoMu b k l • gsoVec b l := by
        apply Finset.sum_congr rfl
        intro l hl
        have hlk : l < k := Finset.mem_range.mp hl
        have hneq : l ≠ k := by omega
        simp [c, hneq, hpre l hlk]
      rw [hsum_pre]
      simp only [c, ↓reduceIte, hk_eq]
      rw [basis_eq_gso_add_sum b k]
      unfold w1 α β
      ext m
      simp only [Pi.sub_apply, Pi.add_apply, Pi.smul_apply, Finset.sum_apply, smul_eq_mul]
      change Nv / Nk' * u m - μ * Nk / Nk' * v m =
        u m + (∑ x ∈ Finset.range k, gsoMu b k x * gsoVec b x m) -
          ((∑ x ∈ Finset.range k, gsoMu b k x * gsoVec b x m) +
            μ * Nk / Nk' * (v m + μ * u m))
      have hcomb : 1 - μ * Nk / Nk' * μ = Nv / Nk' := by
        field_simp [hNk'_ne]; linarith
      calc Nv / Nk' * u m - μ * Nk / Nk' * v m
          = (1 - μ * Nk / Nk' * μ) * u m - μ * Nk / Nk' * v m := by rw [hcomb]
        _ = u m + (∑ x ∈ Finset.range k, gsoMu b k x * gsoVec b x m) -
              ((∑ x ∈ Finset.range k, gsoMu b k x * gsoVec b x m) +
                μ * Nk / Nk' * (v m + μ * u m)) := by ring
    have hw1_orth : ∀ l < k + 1, vDot w1 (gsoVec b' l) = 0 := by
      intro l hl
      by_cases hlk : l < k
      · rw [hpre l hlk]
        unfold w1
        rw [vDot_sub_left, vDot_smul_left, vDot_smul_left,
            horth k (by omega) l hlk, horth (k + 1) (le_of_lt hk) l (by omega)]
        ring
      · have hle : l = k := by omega
        subst hle
        rw [hk_eq]
        unfold w1 α β
        simp only [vDot_sub_left, vDot_add_right, vDot_smul_left, vDot_smul_right,
            vDot_comm u v, huv]
        change (Nv / Nk') * 0 - (μ * Nk / Nk') * Nv + μ * ((Nv / Nk') * Nk - (μ * Nk / Nk') * 0) = 0
        field_simp [hNk'_ne]
        ring
    exact (gsoVec_unique b' (k + 1) hpos_k1 c w1 hw1_eq hw1_orth).symm
  -- Area preservation `Nk' * N_{k+1}' = Nk * Nv`
  have harea : Nk' * vNormSq (gsoVec b' (k + 1)) = Nk * Nv := by
    rw [hk1_eq]
    unfold w1 vNormSq α β
    simp only [vDot_sub_left, vDot_sub_right, vDot_smul_left, vDot_smul_right,
        vDot_comm u v, huv]
    change Nk' * ((Nv / Nk') * ((Nv / Nk') * Nk - (μ * Nk / Nk') * 0) -
      (μ * Nk / Nk') * ((Nv / Nk') * 0 - (μ * Nk / Nk') * Nv)) = Nk * Nv
    field_simp [hNk'_ne]
    nlinarith [hNk'_eq]
  -- 4. Suffix `i > k + 1` unchanged
  have hNk1'_ne : vNormSq (gsoVec b' (k + 1)) ≠ 0 := by
    intro h0
    rw [h0, mul_zero] at harea
    have hmul_pos : 0 < Nk * Nv := mul_pos hNk_pos hNv_pos
    linarith
  have hsuf : ∀ i, k + 1 < i → i < n → gsoVec b' i = gsoVec b i := by
    intro i
    induction i using Nat.strong_induction_on with
    | ind i ih =>
      intro hgt hin
      have hpos_i : ∀ l < i, vNormSq (gsoVec b' l) ≠ 0 := by
        intro l hl
        by_cases h1 : l < k
        · rw [hpre l h1]; exact hne l (by omega)
        · by_cases h2 : l = k
          · subst h2; exact hNk'_ne
          · by_cases h3 : l = k + 1
            · subst h3; exact hNk1'_ne
            · rw [ih l hl (by omega) (by omega)]; exact hne l (by omega)
      -- Express `u` and `v` in terms of `gsoVec b' k = v + μ • u` and `gsoVec b' (k+1) = α•u - β•v`
      have hu_comb : u = β • gsoVec b' k + gsoVec b' (k + 1) := by
        rw [hk_eq, hk1_eq]
        unfold w1 α β
        ext m; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        field_simp [hNk'_ne]; rw [hNk'_eq]; ring
      have hv_comb : v = (1 - μ * β) • gsoVec b' k - μ • gsoVec b' (k + 1) := by
        rw [hk_eq, hk1_eq]
        unfold w1 α β
        ext m; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
        field_simp [hNk'_ne]; rw [hNk'_eq]; ring
      set ck : ℝ := gsoMu b i k * β + gsoMu b i (k + 1) * (1 - μ * β)
      set ck1 : ℝ := gsoMu b i k - gsoMu b i (k + 1) * μ
      set c : ℕ → ℝ := fun l => if l = k then ck else if l = k + 1 then ck1 else gsoMu b i l
      have hbi : b' i = b i := by unfold b' swapBasis; simp [show i ≠ k by omega, show i ≠ k + 1 by omega]
      have hw_eq : gsoVec b i = b' i - ∑ l ∈ Finset.range i, c l • gsoVec b' l := by
        rw [hbi, gsoVec_eq b i]
        congr 1
        have hmem_k : k ∈ Finset.range i := Finset.mem_range.mpr (by omega)
        have hmem_k1 : k + 1 ∈ (Finset.range i).erase k :=
          Finset.mem_erase.mpr ⟨by omega, Finset.mem_range.mpr (by omega)⟩
        rw [← Finset.add_sum_erase _ _ hmem_k, ← Finset.add_sum_erase _ _ hmem_k1]
        conv_rhs => rw [← Finset.add_sum_erase _ _ hmem_k, ← Finset.add_sum_erase _ _ hmem_k1]
        have hrest : ∑ l ∈ ((Finset.range i).erase k).erase (k + 1), gsoMu b i l • gsoVec b l =
            ∑ l ∈ ((Finset.range i).erase k).erase (k + 1), c l • gsoVec b' l := by
          apply Finset.sum_congr rfl
          intro l hl
          have hne1 : l ≠ k + 1 := (Finset.mem_erase.mp hl).1
          have hl' := (Finset.mem_erase.mp hl).2
          have hne0 : l ≠ k := (Finset.mem_erase.mp hl').1
          have hli : l < i := Finset.mem_range.mp (Finset.mem_erase.mp hl').2
          simp only [c, hne0, hne1, ↓reduceIte]
          by_cases hlt : l < k
          · rw [hpre l hlt]
          · rw [ih l hli (by omega) (by omega)]
        rw [hrest]
        simp only [c, ↓reduceIte, show k + 1 ≠ k by omega]
        have hpair : gsoMu b i k • gsoVec b k + gsoMu b i (k + 1) • gsoVec b (k + 1) =
            ck • gsoVec b' k + ck1 • gsoVec b' (k + 1) := by
          change gsoMu b i k • u + gsoMu b i (k + 1) • v = ck • gsoVec b' k + ck1 • gsoVec b' (k + 1)
          rw [hu_comb, hv_comb]
          unfold ck ck1
          ext m; simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]; ring
        ext m
        have hpm := congrFun hpair m
        simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul] at hpm ⊢
        linarith
      have hw_orth : ∀ l < i, vDot (gsoVec b i) (gsoVec b' l) = 0 := by
        intro l hl
        by_cases h1 : l < k
        · rw [hpre l h1]; exact horth i (le_of_lt hin) l hl
        · by_cases h2 : l = k
          · rcases h2 with rfl
            rw [hk_eq, vDot_add_right, vDot_smul_right,
                horth i (le_of_lt hin) (l + 1) hgt, horth i (le_of_lt hin) l (by omega)]
            ring
          · by_cases h3 : l = k + 1
            · rcases h3 with rfl
              rw [hk1_eq]
              unfold w1
              rw [vDot_sub_right, vDot_smul_right, vDot_smul_right,
                  horth i (le_of_lt hin) k (by omega), horth i (le_of_lt hin) (k + 1) hgt]
              ring
            · rw [ih l hl (by omega) (by omega)]
              exact horth i (le_of_lt hin) l hl
      exact (gsoVec_unique b' i hpos_i c (gsoVec b i) hw_eq hw_orth).symm
  exact ⟨hpre, hk_eq, hnorm_k', harea, hsuf⟩

/-- **LLL Lovász Swap Potential Decrease Theorem** (Lenstra-Lenstra-Lovász 1982):
    When the Lovász condition fails at index `k + 1` (`0 ≤ k`, `k + 1 < d`), i.e.,
    `‖b_{k+1}* + μ_{k+1,k} • b_k*‖² < δ * ‖b_k*‖²` (equivalently
    `‖b_{k+1}*‖² < (δ - μ_{k+1,k}²) * ‖b_k*‖²` as tested in `src/lattice.zig`),
    swapping `b_k` and `b_{k+1}` strictly decreases the LLL Gram-Schmidt potential by a factor `< δ`:
    `lllPotential d (swapBasis b k) < δ * lllPotential d b`! -/
theorem lll_lovasz_swap_potential_decrease {d : ℕ} (b : ℕ → VecR d) (k : ℕ) (hk : k + 1 < d)
    (hpos : ∀ i < d, 0 < vNormSq (gsoVec b i))
    {δ : ℝ}
    (hlov : vNormSq (gsoVec b (k + 1) + gsoMu b (k + 1) k • gsoVec b k) < δ * vNormSq (gsoVec b k)) :
    lllPotential d (swapBasis b k) < δ * lllPotential d b := by
  have hspec := lll_swap_gso_spec b d k hk hpos
  rcases hspec with ⟨hpre, hk_eq, _hnorm_k', harea, hsuf⟩
  set b' := swapBasis b k
  have hpot_pos : 0 < lllPotential d b := by
    unfold lllPotential
    apply Finset.prod_pos
    intro i hi
    exact pow_pos (hpos i (Finset.mem_range.mp hi)) _
  -- Compute exact ratio `lllPotential d b' * ‖b_k*‖² = ‖b_k*'‖² * lllPotential d b`
  have hratio : lllPotential d b' * vNormSq (gsoVec b k) =
      vNormSq (gsoVec b' k) * lllPotential d b := by
    unfold lllPotential
    have hmem_k : k ∈ Finset.range d := Finset.mem_range.mpr (by omega)
    have hmem_k1 : k + 1 ∈ (Finset.range d).erase k :=
      Finset.mem_erase.mpr ⟨by omega, Finset.mem_range.mpr hk⟩
    rw [← Finset.mul_prod_erase _ _ hmem_k, ← Finset.mul_prod_erase _ _ hmem_k1]
    conv_rhs => rw [← Finset.mul_prod_erase _ _ hmem_k, ← Finset.mul_prod_erase _ _ hmem_k1]
    have hrest : ∏ i ∈ ((Finset.range d).erase k).erase (k + 1), (vNormSq (gsoVec b' i)) ^ (d - i) =
        ∏ i ∈ ((Finset.range d).erase k).erase (k + 1), (vNormSq (gsoVec b i)) ^ (d - i) := by
      apply Finset.prod_congr rfl
      intro i hi
      have hne1 : i ≠ k + 1 := (Finset.mem_erase.mp hi).1
      have hi' := (Finset.mem_erase.mp hi).2
      have hne0 : i ≠ k := (Finset.mem_erase.mp hi').1
      have hid : i < d := Finset.mem_range.mp (Finset.mem_erase.mp hi').2
      by_cases hlt : i < k
      · rw [hpre i hlt]
      · rw [hsuf i (by omega) hid]
    rw [hrest]
    have hexp : d - k = (d - (k + 1)) + 1 := by omega
    rw [hexp, pow_succ, pow_succ]
    set P := ∏ i ∈ ((Finset.range d).erase k).erase (k + 1), (vNormSq (gsoVec b i)) ^ (d - i)
    set m := d - (k + 1)
    have hpair_pow : (vNormSq (gsoVec b' k)) ^ m * (vNormSq (gsoVec b' (k + 1))) ^ m =
        (vNormSq (gsoVec b k)) ^ m * (vNormSq (gsoVec b (k + 1))) ^ m := by
      rw [← mul_pow, ← mul_pow, harea]
    calc (vNormSq (gsoVec b' k) ^ m * vNormSq (gsoVec b' k)) *
            (vNormSq (gsoVec b' (k + 1)) ^ m * P) * vNormSq (gsoVec b k)
        = (vNormSq (gsoVec b' k) ^ m * vNormSq (gsoVec b' (k + 1)) ^ m) *
            (vNormSq (gsoVec b' k) * P * vNormSq (gsoVec b k)) := by ring
      _ = (vNormSq (gsoVec b k) ^ m * vNormSq (gsoVec b (k + 1)) ^ m) *
            (vNormSq (gsoVec b' k) * P * vNormSq (gsoVec b k)) := by rw [hpair_pow]
      _ = vNormSq (gsoVec b' k) *
            ((vNormSq (gsoVec b k) ^ m * vNormSq (gsoVec b k)) *
              (vNormSq (gsoVec b (k + 1)) ^ m * P)) := by ring
  have hNk_pos : 0 < vNormSq (gsoVec b k) := hpos k (by omega)
  have hlov' : vNormSq (gsoVec b' k) < δ * vNormSq (gsoVec b k) := by rwa [hk_eq]
  have hmul : vNormSq (gsoVec b' k) * lllPotential d b <
      (δ * vNormSq (gsoVec b k)) * lllPotential d b :=
    mul_lt_mul_of_pos_right hlov' hpot_pos
  have hmul' : lllPotential d b' * vNormSq (gsoVec b k) <
      (δ * lllPotential d b) * vNormSq (gsoVec b k) := by
    rw [hratio]; linarith
  exact lt_of_mul_lt_mul_right hmul' (le_of_lt hNk_pos)

/-- Equivalence of the two forms of the Lovász condition (showing `src/lattice.zig`'s test
    `bnorm[k] < (delta - mkk * mkk) * bnorm[k - 1]` is algebraically identical to
    `‖b_k* + μ_{k,k-1} • b_{k-1}*‖² < δ * ‖b_{k-1}*‖²`). -/
theorem lovasz_condition_equiv {d : ℕ} (b : ℕ → VecR d) (k : ℕ)
    (horth : vDot (gsoVec b (k + 1)) (gsoVec b k) = 0) (δ : ℝ) :
    vNormSq (gsoVec b (k + 1) + gsoMu b (k + 1) k • gsoVec b k) < δ * vNormSq (gsoVec b k) ↔
    vNormSq (gsoVec b (k + 1)) < (δ - (gsoMu b (k + 1) k) ^ 2) * vNormSq (gsoVec b k) := by
  have hexp : vNormSq (gsoVec b (k + 1) + gsoMu b (k + 1) k • gsoVec b k) =
      vNormSq (gsoVec b (k + 1)) + (gsoMu b (k + 1) k) ^ 2 * vNormSq (gsoVec b k) := by
    unfold vNormSq
    rw [vDot_add_left, vDot_add_right, vDot_add_right, vDot_smul_left, vDot_smul_right,
        vDot_smul_left, vDot_smul_right, vDot_comm (gsoVec b k), horth]
    ring
  rw [hexp]
  constructor <;> intro h <;> linarith

/-! ## 3. `MinimalEllipse2D` Schur-Complement & Row-Chord Soundness (`src/ellipsoid.zig`) -/

/-- Exact 2D Schur complement `g11_perp = g11 - g01^2 / g00 = (g00 * g11 - g01^2) / g00`
    matching `MinimalEllipse2D.init` in `src/ellipsoid.zig`. -/
noncomputable def g11Perp (g00 g01 g11 : ℝ) : ℝ :=
  g11 - g01 ^ 2 / g00

/-- Exact row center slope `shift_slope = -g01 / g00` matching `MinimalEllipse2D.init`
    in `src/ellipsoid.zig` (`ctr = shift_slope * c1`). -/
noncomputable def shiftSlope (g00 g01 : ℝ) : ℝ :=
  -g01 / g00

/-- `g11Perp g00 g01 g11 = (g00 * g11 - g01^2) / g00` matching `det_mq / g00` in `src/ellipsoid.zig`. -/
theorem g11Perp_eq_det_div {g00 g01 g11 : ℝ} (hg00 : g00 ≠ 0) :
    g11Perp g00 g01 g11 = (g00 * g11 - g01 ^ 2) / g00 := by
  unfold g11Perp
  field_simp [hg00]

/-- **Exact 2D Schur-Complement Algebraic Identity**:
    for `g00 > 0`,
    `g00 * c0^2 + 2 * g01 * c0 * c1 + g11 * c1^2 = g00 * (c0 + (g01 / g00) * c1)^2 + (g11 - g01^2 / g00) * c1^2`. -/
theorem schur_complement_2d {g00 g01 g11 c0 c1 : ℝ} (hg00 : 0 < g00) :
    g00 * c0 ^ 2 + 2 * g01 * c0 * c1 + g11 * c1 ^ 2 =
      g00 * (c0 + (g01 / g00) * c1) ^ 2 + (g11 - g01 ^ 2 / g00) * c1 ^ 2 := by
  have hne : g00 ≠ 0 := ne_of_gt hg00
  field_simp [hne]
  ring

/-- **`MinimalEllipse2D` Row-Chord Soundness & Completeness Theorem**:
    For `g00 > 0`, a point `(c0, c1) ∈ ℝ²` lies inside the pullback ellipse
    `g00 * c0^2 + 2 * g01 * c0 * c1 + g11 * c1^2 ≤ r_sq` IF AND ONLY IF:
    1. `g11Perp g00 g01 g11 * c1^2 ≤ r_sq` (non-empty row chord `rem ≥ 0`), AND
    2. `|c0 - shiftSlope g00 g01 * c1| ≤ √((r_sq - g11Perp g00 g01 g11 * c1^2) / g00)`
       (equivalently `|c0 + (g01 / g00) * c1| ≤ √((r_sq - g11Perp g00 g01 g11 * c1^2) / g00)`). -/
theorem ellipse2d_row_chord_iff {g00 g01 g11 r_sq c0 c1 : ℝ} (hg00 : 0 < g00) :
    g00 * c0 ^ 2 + 2 * g01 * c0 * c1 + g11 * c1 ^ 2 ≤ r_sq ↔
      g11Perp g00 g01 g11 * c1 ^ 2 ≤ r_sq ∧
      |c0 - shiftSlope g00 g01 * c1| ≤
        Real.sqrt ((r_sq - g11Perp g00 g01 g11 * c1 ^ 2) / g00) := by
  rw [schur_complement_2d hg00]
  unfold g11Perp shiftSlope
  have hshift : c0 - -g01 / g00 * c1 = c0 + g01 / g00 * c1 := by ring
  rw [hshift]
  set d := c0 + g01 / g00 * c1
  set rem := r_sq - (g11 - g01 ^ 2 / g00) * c1 ^ 2
  constructor
  · intro h
    have hsq_nn : 0 ≤ g00 * d ^ 2 := mul_nonneg (le_of_lt hg00) (sq_nonneg d)
    have hrem_nn : 0 ≤ rem := by linarith
    refine ⟨by linarith, ?_⟩
    have hd_sq : d ^ 2 ≤ rem / g00 := (le_div_iff₀ hg00).mpr (by linarith)
    have hsqrt : Real.sqrt (d ^ 2) ≤ Real.sqrt (rem / g00) := Real.sqrt_le_sqrt hd_sq
    rwa [Real.sqrt_sq_eq_abs] at hsqrt
  · rintro ⟨hrem, habs⟩
    have hrem_nn : 0 ≤ rem := by linarith
    have hdiv_nn : 0 ≤ rem / g00 := div_nonneg hrem_nn (le_of_lt hg00)
    have hsq : |d| ^ 2 ≤ (Real.sqrt (rem / g00)) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg d) habs 2
    rw [sq_abs, Real.sq_sqrt hdiv_nn] at hsq
    have hmul : g00 * d ^ 2 ≤ rem := by
      have := (le_div_iff₀ hg00).mp hsq
      linarith
    linarith

/-- Direct forward soundness corollary matching `MinimalEllipse2D.rowXRange` in `src/ellipsoid.zig`. -/
theorem ellipse2d_row_chord_sound {g00 g01 g11 r_sq c0 c1 : ℝ} (hg00 : 0 < g00)
    (hin : g00 * c0 ^ 2 + 2 * g01 * c0 * c1 + g11 * c1 ^ 2 ≤ r_sq) :
    g11Perp g00 g01 g11 * c1 ^ 2 ≤ r_sq ∧
    |c0 + (g01 / g00) * c1| ≤ Real.sqrt ((r_sq - g11Perp g00 g01 g11 * c1 ^ 2) / g00) := by
  have h := (ellipse2d_row_chord_iff hg00).mp hin
  unfold shiftSlope at h
  have hshift : c0 - -g01 / g00 * c1 = c0 + g01 / g00 * c1 := by ring
  rwa [hshift] at h

/-- **Fincke-Pohst Upper-Triangular Cholesky Level-Chord Soundness** (`MinimalEllipsoidND.coordBounds`
    and `nextRemSq` in `src/ellipsoid.zig`):
    for positive pivot `u_ii > 0` and remaining squared radius `rem ≥ 0`,
    `(u_ii * c_i + shift)^2 ≤ rem ↔ |c_i + shift / u_ii| ≤ √rem / u_ii`. -/
theorem fincke_pohst_chord_iff {u_ii shift rem c_i : ℝ} (hu : 0 < u_ii) (hrem : 0 ≤ rem) :
    (u_ii * c_i + shift) ^ 2 ≤ rem ↔ |c_i + shift / u_ii| ≤ Real.sqrt rem / u_ii := by
  have hfac : u_ii * c_i + shift = u_ii * (c_i + shift / u_ii) := by
    field_simp [ne_of_gt hu]
  rw [hfac, mul_pow]
  constructor
  · intro h
    have h1 : (c_i + shift / u_ii) ^ 2 ≤ rem / u_ii ^ 2 :=
      (le_div_iff₀ (pow_pos hu 2)).mpr (by linarith)
    have h2 : Real.sqrt ((c_i + shift / u_ii) ^ 2) ≤ Real.sqrt (rem / u_ii ^ 2) :=
      Real.sqrt_le_sqrt h1
    rw [Real.sqrt_sq_eq_abs, Real.sqrt_div hrem, Real.sqrt_sq (le_of_lt hu)] at h2
    exact h2
  · intro h
    have h1 : |c_i + shift / u_ii| ^ 2 ≤ (Real.sqrt rem / u_ii) ^ 2 :=
      pow_le_pow_left₀ (abs_nonneg _) h 2
    rw [sq_abs, div_pow, Real.sq_sqrt hrem] at h1
    have h2 := (le_div_iff₀ (pow_pos hu 2)).mp h1
    linarith

end Exact.LatticeAndEllipsoid
