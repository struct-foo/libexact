import Mathlib.Basic.Real.Basic
import Mathlib.Data.Int.Basic
import Mathlib.Data.Nat.Bitwise
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Formal Verification of `libexact` DSP Core (`types.zig`, `vec.zig`, `convert.zig`)

Rigorous Lean 4.37.1 + Mathlib proofs verifying the mathematical correctness,
overflow freedom, SIMD parity, and memory-layout involutions of:
- `src/dsp/types.zig`: Fixed-point `Q15` / `Q31` saturating arithmetic, complex
  algebraic identities, and Smith's overflow-safe complex division.
- `src/dsp/vec.zig`: SIMD deinterlace/interlace complex arithmetic and
  Hillis-Steele log-depth parallel prefix scans (`prefixSumInclusive`,
  `prefixSumExclusive`, `cumProd`).
- `src/dsp/convert.zig`: Little-endian & big-endian 12-bit packed IQ round-trip
  bijections, planar/interleaved conversions, IQ swap, and matrix transpose.

## Authoritative References
- ARM CMSIS-DSP Fixed-Point Q15/Q31 Specification:
  <https://arm-software.github.io/CMSIS-DSP/latest/>
- Brahmagupta-Fibonacci Multiplicative Norm Identity:
  <https://mathworld.wolfram.com/FibonacciIdentity.html>
- R. L. Smith (1962), "Algorithm 116: Complex division",
  *Communications of the ACM* 5(8):435:
  <https://doi.org/10.1145/368637.368661>
- M. Baudin & R. L. Smith (2012), "A Robust Complex Division in Scilab":
  <https://arxiv.org/abs/1210.4539>
- W. D. Hillis & G. L. Steele Jr. (1986), "Data parallel algorithms",
  *Communications of the ACM* 29(12):1170-1183:
  <https://doi.org/10.1145/7902.7903>
- G. E. Blelloch (1990), "Prefix Sums and Their Applications", CMU-CS-90-190:
  <https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf>
- Zig Standard Library `std.simd` (`deinterlace`, `interlace`, `prefixScan`,
  `shiftElementsRight`):
  <https://ziglang.org/documentation/master/std/#std.simd>

All theorems depend solely on Lean 4's standard foundational axioms
(subset of `[propext, Classical.choice, Quot.sound]`), with zero `sorry`,
zero custom axioms, zero `native_decide`, and zero `bv_decide`.
-/

namespace Exact.DspCore

/-!
## 1. Fixed-Point `Q15` and `Q31` Exact Arithmetic & Saturation (`src/dsp/types.zig`)

Models `Q15` (`i16`, scale `2^15`) and `Q31` (`i32`, scale `2^31`) following the
ARM CMSIS-DSP Q1.15 / Q1.31 fixed-point convention
(<https://arm-software.github.io/CMSIS-DSP/latest/>) and exact Zig operations in
`src/dsp/types.zig`. Signed arithmetic right-shift `>> k` on two's-complement
integers equals floor division by `2^k`, which coincides with Lean's Euclidean
division `Int.ediv · (2^k)` since `2^k > 0`.
-/

/-- Exact integer clamping to `[lo, hi]`, matching `std.math.clamp`. -/
def clampInt (x lo hi : ℤ) : ℤ := max lo (min hi x)

theorem clampInt_bounds (x lo hi : ℤ) (h : lo ≤ hi) :
    lo ≤ clampInt x lo hi ∧ clampInt x lo hi ≤ hi := by
  unfold clampInt
  omega

theorem clampInt_eq_self {x lo hi : ℤ} (hlo : lo ≤ x) (hhi : x ≤ hi) :
    clampInt x lo hi = x := by
  unfold clampInt
  omega

-- Q15 (`i16`, Q1.15) constants from `src/dsp/types.zig`
def q15Min : ℤ := -32768       -- -(2^15) = std.math.minInt(i16)
def q15Max : ℤ := 32767        -- 2^15 - 1 = std.math.maxInt(i16)
def q15Scale : ℤ := 32768      -- 2^15 = Q15.SCALE
def q15RoundHalf : ℤ := 16384  -- 2^14 = Q15.ROUND_HALF

-- Q31 (`i32`, Q1.31) constants from `src/dsp/types.zig`
def q31Min : ℤ := -2147483648       -- -(2^31) = std.math.minInt(i32)
def q31Max : ℤ := 2147483647        -- 2^31 - 1 = std.math.maxInt(i32)
def q31Scale : ℤ := 2147483648      -- 2^31 = Q31.SCALE
def q31RoundHalf : ℤ := 1073741824  -- 2^30 = Q31.ROUND_HALF

/-- `Q15` saturating addition (`self.raw +| other.raw` in `src/dsp/types.zig`). -/
def q15Add (a b : ℤ) : ℤ := clampInt (a + b) q15Min q15Max

/-- `Q15` saturating subtraction (`self.raw -| other.raw` in `src/dsp/types.zig`). -/
def q15Sub (a b : ℤ) : ℤ := clampInt (a - b) q15Min q15Max

/-- `Q15` saturating negation (`Q15.neg` in `src/dsp/types.zig`). -/
def q15Neg (a : ℤ) : ℤ := if a = q15Min then q15Max else -a

/-- `Q15` rounded, saturating multiplication (`Q15.mul` in `src/dsp/types.zig`):
    saturates `(-1) * (-1)` to `ONE_MINUS_EPS = 32767`, otherwise computes
    `clamp((a * b + 2^14) >> 15, -32768, 32767)`. -/
def q15Mul (a b : ℤ) : ℤ :=
  if a = q15Min ∧ b = q15Min then q15Max
  else clampInt ((a * b + q15RoundHalf) / q15Scale) q15Min q15Max

/-- `Q15.fromWideAcc`: round and saturate a Q2.30 wide accumulator back to Q1.15. -/
def q15FromWideAcc (acc : ℤ) : ℤ :=
  clampInt ((acc + q15RoundHalf) / q15Scale) q15Min q15Max

/-- `Q15.toQ31`: align fractional point from Q1.15 to Q1.31 (`raw << 16`). -/
def q15ToQ31 (a : ℤ) : ℤ := a * 65536

/-- `Q31` saturating addition (`self.raw +| other.raw` in `src/dsp/types.zig`). -/
def q31Add (a b : ℤ) : ℤ := clampInt (a + b) q31Min q31Max

/-- `Q31` saturating subtraction (`self.raw -| other.raw` in `src/dsp/types.zig`). -/
def q31Sub (a b : ℤ) : ℤ := clampInt (a - b) q31Min q31Max

/-- `Q31` saturating negation (`Q31.neg` in `src/dsp/types.zig`). -/
def q31Neg (a : ℤ) : ℤ := if a = q31Min then q31Max else -a

/-- `Q31` rounded, saturating multiplication (`Q31.mul` in `src/dsp/types.zig`):
    saturates `(-1) * (-1)` to `ONE_MINUS_EPS = 2^31 - 1`, otherwise computes
    `clamp((a * b + 2^30) >> 31, -2^31, 2^31 - 1)`. -/
def q31Mul (a b : ℤ) : ℤ :=
  if a = q31Min ∧ b = q31Min then q31Max
  else clampInt ((a * b + q31RoundHalf) / q31Scale) q31Min q31Max

/-- `Q31.toQ15`: round and saturate Q1.31 down to Q1.15 (`(raw + 2^15) >> 16`). -/
def q31ToQ15 (a : ℤ) : ℤ :=
  clampInt ((a + 32768) / 65536) q15Min q15Max

theorem q15Add_bounds (a b : ℤ) : q15Min ≤ q15Add a b ∧ q15Add a b ≤ q15Max :=
  clampInt_bounds _ _ _ (by decide)

theorem q15Sub_bounds (a b : ℤ) : q15Min ≤ q15Sub a b ∧ q15Sub a b ≤ q15Max :=
  clampInt_bounds _ _ _ (by decide)

theorem q15Neg_bounds {a : ℤ} (ha : q15Min ≤ a ∧ a ≤ q15Max) :
    q15Min ≤ q15Neg a ∧ q15Neg a ≤ q15Max := by
  unfold q15Neg q15Min q15Max at *
  split_ifs <;> omega

theorem q15Mul_bounds (a b : ℤ) : q15Min ≤ q15Mul a b ∧ q15Mul a b ≤ q15Max := by
  unfold q15Mul
  split_ifs
  · exact ⟨by decide, le_rfl⟩
  · exact clampInt_bounds _ _ _ (by decide)

theorem q15FromWideAcc_bounds (acc : ℤ) :
    q15Min ≤ q15FromWideAcc acc ∧ q15FromWideAcc acc ≤ q15Max :=
  clampInt_bounds _ _ _ (by decide)

theorem q15Neg_min : q15Neg (-32768) = 32767 := rfl

theorem q15Mul_min_min : q15Mul (-32768) (-32768) = 32767 := rfl

theorem q15Mul_comm (a b : ℤ) : q15Mul a b = q15Mul b a := by
  unfold q15Mul
  by_cases h : a = q15Min ∧ b = q15Min
  · simp [h]
  · have h' : ¬(b = q15Min ∧ a = q15Min) := fun ⟨hb, ha⟩ => h ⟨ha, hb⟩
    simp [h, h', mul_comm]

theorem q15Mul_zero_right (a : ℤ) : q15Mul a 0 = 0 := by
  unfold q15Mul q15Min q15Max q15RoundHalf q15Scale clampInt
  simp

theorem q15Mul_zero_left (b : ℤ) : q15Mul 0 b = 0 := by
  rw [q15Mul_comm, q15Mul_zero_right]

/-- The special `(-32768) * (-32768)` branch in `Q15.mul` agrees identically with
    rounding and clamping `(a * b + 2^14) / 2^15` into `[-32768, 32767]`. -/
theorem q15Mul_eq_clamp (a b : ℤ) :
    q15Mul a b = clampInt ((a * b + q15RoundHalf) / q15Scale) q15Min q15Max := by
  unfold q15Mul
  split_ifs with h
  · rcases h with ⟨rfl, rfl⟩
    decide
  · rfl

/-- The `i32` intermediate product `prod + ROUND_HALF` in `Q15.mul` never overflows `i32`. -/
theorem q15Mul_intermediate_no_i32_overflow {a b : ℤ}
    (ha : q15Min ≤ a ∧ a ≤ q15Max) (hb : q15Min ≤ b ∧ b ≤ q15Max) :
    q31Min ≤ a * b + q15RoundHalf ∧ a * b + q15RoundHalf ≤ q31Max := by
  unfold q15Min q15Max q15RoundHalf q31Min q31Max at *
  have h1 : a * b ≤ 32768 * 32768 := by nlinarith
  have h2 : -(32768 * 32768) ≤ a * b := by nlinarith
  omega

theorem q31Add_bounds (a b : ℤ) : q31Min ≤ q31Add a b ∧ q31Add a b ≤ q31Max :=
  clampInt_bounds _ _ _ (by decide)

theorem q31Sub_bounds (a b : ℤ) : q31Min ≤ q31Sub a b ∧ q31Sub a b ≤ q31Max :=
  clampInt_bounds _ _ _ (by decide)

theorem q31Neg_bounds {a : ℤ} (ha : q31Min ≤ a ∧ a ≤ q31Max) :
    q31Min ≤ q31Neg a ∧ q31Neg a ≤ q31Max := by
  unfold q31Neg q31Min q31Max at *
  split_ifs <;> omega

theorem q31Mul_bounds (a b : ℤ) : q31Min ≤ q31Mul a b ∧ q31Mul a b ≤ q31Max := by
  unfold q31Mul
  split_ifs
  · exact ⟨by decide, le_rfl⟩
  · exact clampInt_bounds _ _ _ (by decide)

theorem q31Neg_min : q31Neg (-2147483648) = 2147483647 := rfl

theorem q31Mul_min_min : q31Mul (-2147483648) (-2147483648) = 2147483647 := rfl

theorem q31Mul_comm (a b : ℤ) : q31Mul a b = q31Mul b a := by
  unfold q31Mul
  by_cases h : a = q31Min ∧ b = q31Min
  · simp [h]
  · have h' : ¬(b = q31Min ∧ a = q31Min) := fun ⟨hb, ha⟩ => h ⟨ha, hb⟩
    simp [h, h', mul_comm]

theorem q31Mul_zero_right (a : ℤ) : q31Mul a 0 = 0 := by
  unfold q31Mul q31Min q31Max q31RoundHalf q31Scale clampInt
  simp

theorem q31Mul_zero_left (b : ℤ) : q31Mul 0 b = 0 := by
  rw [q31Mul_comm, q31Mul_zero_right]

/-- The `i64` intermediate product `prod + ROUND_HALF` in `Q31.mul` never overflows `i64`. -/
theorem q31Mul_intermediate_no_i64_overflow {a b : ℤ}
    (ha : q31Min ≤ a ∧ a ≤ q31Max) (hb : q31Min ≤ b ∧ b ≤ q31Max) :
    -(2 ^ 63 : ℤ) ≤ a * b + q31RoundHalf ∧ a * b + q31RoundHalf ≤ 2 ^ 63 - 1 := by
  unfold q31Min q31Max q31RoundHalf at *
  have h1 : a * b ≤ 2147483648 * 2147483648 := by nlinarith
  have h2 : -(2147483648 * 2147483648) ≤ a * b := by nlinarith
  omega

theorem q15ToQ31_bounds {a : ℤ} (ha : q15Min ≤ a ∧ a ≤ q15Max) :
    q31Min ≤ q15ToQ31 a ∧ q15ToQ31 a ≤ q31Max := by
  unfold q15ToQ31 q15Min q15Max q31Min q31Max at *
  omega

theorem q31ToQ15_bounds (a : ℤ) : q15Min ≤ q31ToQ15 a ∧ q31ToQ15 a ≤ q15Max :=
  clampInt_bounds _ _ _ (by decide)

/-- Promoting `Q15` to `Q31` (`<< 16`) and narrowing back (`(x + 2^15) >> 16`) is exact
    for every representable `Q15` value. -/
theorem q31ToQ15_q15ToQ31 {a : ℤ} (ha : q15Min ≤ a ∧ a ≤ q15Max) :
    q31ToQ15 (q15ToQ31 a) = a := by
  unfold q31ToQ15 q15ToQ31 q15Min q15Max clampInt at *
  have hdiv : (a * 65536 + 32768) / 65536 = a := by omega
  rw [hdiv]
  omega

/-!
## 2. Complex Algebraic Identities & SIMD Deinterlace/Interlace Exact Equality
(`src/dsp/types.zig`, `src/dsp/vec.zig`)

Models `Complex(T)` (`extern struct { re: T, im: T }`) over any commutative ring `R`,
proving the Brahmagupta-Fibonacci multiplicative norm identity
(<https://mathworld.wolfram.com/FibonacciIdentity.html>) and exact equivalence between
SIMD `std.simd.deinterlace(2, ...)` / `std.simd.interlace(.{ re, im })` kernels in
`src/dsp/vec.zig` (<https://ziglang.org/documentation/master/std/#std.simd>) and
elementwise scalar complex arithmetic.
-/

/-- Interleaved complex number `{ re, im }` modeling `libexact.dsp.types.Complex(T)`. -/
@[ext]
structure DspComplex (R : Type*) where
  re : R
  im : R
  deriving DecidableEq, Repr

namespace DspComplex

variable {R : Type*}

def zero [Zero R] : DspComplex R := ⟨0, 0⟩
def one [Zero R] [One R] : DspComplex R := ⟨1, 0⟩
def add [Add R] (z w : DspComplex R) : DspComplex R := ⟨z.re + w.re, z.im + w.im⟩
def sub [Sub R] (z w : DspComplex R) : DspComplex R := ⟨z.re - w.re, z.im - w.im⟩
def neg [Neg R] (z : DspComplex R) : DspComplex R := ⟨-z.re, -z.im⟩
def conj [Neg R] (z : DspComplex R) : DspComplex R := ⟨z.re, -z.im⟩
def mulByI [Neg R] (z : DspComplex R) : DspComplex R := ⟨-z.im, z.re⟩
def scale [Mul R] (z : DspComplex R) (s : R) : DspComplex R := ⟨z.re * s, z.im * s⟩

def mul [Ring R] (z w : DspComplex R) : DspComplex R :=
  ⟨z.re * w.re - z.im * w.im, z.re * w.im + z.im * w.re⟩

/-- `z.mulConj w` matching `Complex(T).mulConj` in `src/dsp/types.zig`. -/
def mulConj [Ring R] (z w : DspComplex R) : DspComplex R :=
  ⟨z.re * w.re + z.im * w.im, z.im * w.re - z.re * w.im⟩

/-- `z.conjMul w` matching `Complex(T).conjMul` in `src/dsp/types.zig`. -/
def conjMul [Ring R] (z w : DspComplex R) : DspComplex R :=
  ⟨z.re * w.re + z.im * w.im, z.re * w.im - z.im * w.re⟩

/-- Squared Euclidean magnitude `re^2 + im^2` matching `Complex(T).magSq`. -/
def magSq [Add R] [Mul R] (z : DspComplex R) : R :=
  z.re * z.re + z.im * z.im

/-- **Brahmagupta-Fibonacci multiplicative norm identity**: `|z * w|^2 = |z|^2 * |w|^2`
    (<https://mathworld.wolfram.com/FibonacciIdentity.html>). -/
theorem magSq_mul [CommRing R] (z w : DspComplex R) :
    (z.mul w).magSq = z.magSq * w.magSq := by
  simp only [mul, magSq]
  ring

theorem mul_conj_self [CommRing R] (z : DspComplex R) :
    z.mul z.conj = ⟨z.magSq, 0⟩ := by
  ext <;> simp only [mul, conj, magSq] <;> ring

theorem mulConj_eq_mul_conj [CommRing R] (z w : DspComplex R) :
    z.mulConj w = z.mul w.conj := by
  ext <;> simp only [mulConj, mul, conj] <;> ring

theorem conjMul_eq_conj_mul [CommRing R] (z w : DspComplex R) :
    z.conjMul w = z.conj.mul w := by
  ext <;> simp only [conjMul, mul, conj] <;> ring

theorem conj_conj [InvolutiveNeg R] (z : DspComplex R) :
    z.conj.conj = z := by
  ext <;> simp [conj]

theorem conj_mul [CommRing R] (z w : DspComplex R) :
    (z.mul w).conj = z.conj.mul w.conj := by
  ext <;> simp only [mul, conj] <;> ring

theorem mulByI_mulByI [InvolutiveNeg R] (z : DspComplex R) :
    z.mulByI.mulByI = z.neg := by
  ext <;> simp [mulByI, neg]

end DspComplex

/-- View an interleaved `Fin L → DspComplex R` slice as a flat `Fin (2 * L) → R` buffer
    (modeling `complexAsFlat` / `std.mem.bytesAsSlice` in `src/dsp/vec.zig`). -/
def complexAsFlat {R : Type*} {L : ℕ} (a : Fin L → DspComplex R) : Fin (2 * L) → R :=
  fun i => if i.val % 2 = 0 then (a ⟨i.val / 2, by omega⟩).re
           else (a ⟨i.val / 2, by omega⟩).im

/-- Reinterpret a flat `Fin (2 * L) → R` buffer back as `Fin L → DspComplex R`. -/
def flatAsComplex {R : Type*} {L : ℕ} (f : Fin (2 * L) → R) : Fin L → DspComplex R :=
  fun i => ⟨f ⟨2 * i.val, by omega⟩, f ⟨2 * i.val + 1, by omega⟩⟩

/-- Exact model of `std.simd.deinterlace(2, v)` separating even (Re) and odd (Im) lanes. -/
def simdDeinterlace2 {R : Type*} {L : ℕ} (v : Fin (2 * L) → R) :
    (Fin L → R) × (Fin L → R) :=
  (fun i => v ⟨2 * i.val, by omega⟩, fun i => v ⟨2 * i.val + 1, by omega⟩)

/-- Exact model of `std.simd.interlace(.{ re, im })` zipping Re and Im lanes. -/
def simdInterlace2 {R : Type*} {L : ℕ} (re im : Fin L → R) : Fin (2 * L) → R :=
  fun i => if i.val % 2 = 0 then re ⟨i.val / 2, by omega⟩
           else im ⟨i.val / 2, by omega⟩

theorem simdInterlace2_deinterlace2 {R : Type*} {L : ℕ} (v : Fin (2 * L) → R) :
    let p := simdDeinterlace2 v
    simdInterlace2 p.1 p.2 = v := by
  funext i
  dsimp only [simdDeinterlace2, simdInterlace2]
  split_ifs with h
  · exact congrArg v (Fin.ext (by dsimp only; omega))
  · exact congrArg v (Fin.ext (by dsimp only; omega))

theorem simdDeinterlace2_interlace2 {R : Type*} {L : ℕ} (re im : Fin L → R) :
    simdDeinterlace2 (simdInterlace2 re im) = (re, im) := by
  ext i <;> dsimp only [simdDeinterlace2, simdInterlace2]
  · have h : (2 * i.val) % 2 = 0 := by omega
    simp only [h, ↓reduceIte]
    exact congrArg re (Fin.ext (by dsimp only; omega))
  · have h : ¬((2 * i.val + 1) % 2 = 0) := by omega
    simp only [h, ↓reduceIte]
    exact congrArg im (Fin.ext (by dsimp only; omega))

/-- SIMD deinterlace-compute-interlace complex multiplication (`vec.complexMul`). -/
def simdComplexMul {R : Type*} [Ring R] {L : ℕ}
    (a b : Fin L → DspComplex R) : Fin L → DspComplex R :=
  let (ar, ai) := simdDeinterlace2 (complexAsFlat a)
  let (br, bi) := simdDeinterlace2 (complexAsFlat b)
  let rr := fun i => ar i * br i - ai i * bi i
  let ri := fun i => ar i * bi i + ai i * br i
  flatAsComplex (simdInterlace2 rr ri)

/-- SIMD deinterlace-compute-interlace complex multiply-conjugate (`vec.complexMulConj`). -/
def simdComplexMulConj {R : Type*} [Ring R] {L : ℕ}
    (a b : Fin L → DspComplex R) : Fin L → DspComplex R :=
  let (ar, ai) := simdDeinterlace2 (complexAsFlat a)
  let (br, bi) := simdDeinterlace2 (complexAsFlat b)
  let rr := fun i => ar i * br i + ai i * bi i
  let ri := fun i => ai i * br i - ar i * bi i
  flatAsComplex (simdInterlace2 rr ri)

/-- SIMD deinterlace-compute-interlace complex conjugate-multiply (`vec.complexConjMul`). -/
def simdComplexConjMul {R : Type*} [Ring R] {L : ℕ}
    (a b : Fin L → DspComplex R) : Fin L → DspComplex R :=
  let (ar, ai) := simdDeinterlace2 (complexAsFlat a)
  let (br, bi) := simdDeinterlace2 (complexAsFlat b)
  let rr := fun i => ar i * br i + ai i * bi i
  let ri := fun i => ar i * bi i - ai i * br i
  flatAsComplex (simdInterlace2 rr ri)

/-- SIMD deinterlace complex squared magnitude (`vec.complexMagSq`). -/
def simdComplexMagSq {R : Type*} [Ring R] {L : ℕ}
    (a : Fin L → DspComplex R) : Fin L → R :=
  let (ar, ai) := simdDeinterlace2 (complexAsFlat a)
  fun i => ar i * ar i + ai i * ai i

/-- SIMD sign-mask conjugation (`vec.complexConj`). -/
def simdComplexConj {R : Type*} [Ring R] {L : ℕ}
    (a : Fin L → DspComplex R) : Fin L → DspComplex R :=
  let signVec := simdInterlace2 (fun _ : Fin L => (1 : R)) (fun _ : Fin L => (-1 : R))
  flatAsComplex (fun j => complexAsFlat a j * signVec j)

/-- SIMD deinterlace-accumulate-reduce complex dot product (`vec.complexDot`). -/
def simdComplexDot {R : Type*} [CommRing R] {L : ℕ}
    (a b : Fin L → DspComplex R) : DspComplex R :=
  let (ar, ai) := simdDeinterlace2 (complexAsFlat a)
  let (br, bi) := simdDeinterlace2 (complexAsFlat b)
  ⟨∑ i : Fin L, (ar i * br i + (-ai i) * bi i),
   ∑ i : Fin L, (ar i * bi i + ai i * br i)⟩

/-- SIMD deinterlace-accumulate-reduce conjugated dot product (`vec.complexDotConj`). -/
def simdComplexDotConj {R : Type*} [CommRing R] {L : ℕ}
    (a b : Fin L → DspComplex R) : DspComplex R :=
  let (ar, ai) := simdDeinterlace2 (complexAsFlat a)
  let (br, bi) := simdDeinterlace2 (complexAsFlat b)
  ⟨∑ i : Fin L, (ar i * br i + ai i * bi i),
   ∑ i : Fin L, (ai i * br i + (-ar i) * bi i)⟩

private lemma deinterlace_complexAsFlat_fst {R : Type*} {L : ℕ}
    (a : Fin L → DspComplex R) (i : Fin L) :
    (simdDeinterlace2 (complexAsFlat a)).1 i = (a i).re := by
  dsimp only [simdDeinterlace2, complexAsFlat]
  have h : (2 * i.val) % 2 = 0 := by omega
  simp only [h, ↓reduceIte]
  exact congrArg (fun z : DspComplex R => z.re) (congrArg a (Fin.ext (by dsimp only; omega)))

private lemma deinterlace_complexAsFlat_snd {R : Type*} {L : ℕ}
    (a : Fin L → DspComplex R) (i : Fin L) :
    (simdDeinterlace2 (complexAsFlat a)).2 i = (a i).im := by
  dsimp only [simdDeinterlace2, complexAsFlat]
  have h : ¬((2 * i.val + 1) % 2 = 0) := by omega
  simp only [h, ↓reduceIte]
  exact congrArg (fun z : DspComplex R => z.im) (congrArg a (Fin.ext (by dsimp only; omega)))

private lemma flatAsComplex_simdInterlace2 {R : Type*} {L : ℕ}
    (re im : Fin L → R) (i : Fin L) :
    flatAsComplex (simdInterlace2 re im) i = ⟨re i, im i⟩ := by
  ext <;> dsimp only [flatAsComplex, simdInterlace2]
  · have h : (2 * i.val) % 2 = 0 := by omega
    simp only [h, ↓reduceIte]
    exact congrArg re (Fin.ext (by dsimp only; omega))
  · have h : ¬((2 * i.val + 1) % 2 = 0) := by omega
    simp only [h, ↓reduceIte]
    exact congrArg im (Fin.ext (by dsimp only; omega))

theorem simdComplexMul_eq_scalar {R : Type*} [Ring R] {L : ℕ}
    (a b : Fin L → DspComplex R) :
    simdComplexMul a b = fun i => (a i).mul (b i) := by
  funext i
  dsimp only [simdComplexMul]
  rw [flatAsComplex_simdInterlace2]
  simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.mul]

theorem simdComplexMulConj_eq_scalar {R : Type*} [Ring R] {L : ℕ}
    (a b : Fin L → DspComplex R) :
    simdComplexMulConj a b = fun i => (a i).mulConj (b i) := by
  funext i
  dsimp only [simdComplexMulConj]
  rw [flatAsComplex_simdInterlace2]
  simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.mulConj]

theorem simdComplexConjMul_eq_scalar {R : Type*} [Ring R] {L : ℕ}
    (a b : Fin L → DspComplex R) :
    simdComplexConjMul a b = fun i => (a i).conjMul (b i) := by
  funext i
  dsimp only [simdComplexConjMul]
  rw [flatAsComplex_simdInterlace2]
  simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.conjMul]

theorem simdComplexMagSq_eq_scalar {R : Type*} [Ring R] {L : ℕ}
    (a : Fin L → DspComplex R) :
    simdComplexMagSq a = fun i => (a i).magSq := by
  funext i
  dsimp only [simdComplexMagSq]
  simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.magSq]

theorem simdComplexConj_eq_scalar {R : Type*} [Ring R] {L : ℕ}
    (a : Fin L → DspComplex R) :
    simdComplexConj a = fun i => (a i).conj := by
  funext i
  ext <;> dsimp only [simdComplexConj, flatAsComplex, complexAsFlat, simdInterlace2, DspComplex.conj]
  · have h : (2 * i.val) % 2 = 0 := by omega
    simp only [h, ↓reduceIte, mul_one]
    exact congrArg (fun z : DspComplex R => z.re) (congrArg a (Fin.ext (by dsimp only; omega)))
  · have h : ¬((2 * i.val + 1) % 2 = 0) := by omega
    simp only [h, ↓reduceIte, mul_neg_one]
    exact congrArg (fun z : DspComplex R => -z.im) (congrArg a (Fin.ext (by dsimp only; omega)))

theorem simdComplexDot_eq_scalar {R : Type*} [CommRing R] {L : ℕ}
    (a b : Fin L → DspComplex R) :
    simdComplexDot a b = ⟨∑ i : Fin L, ((a i).mul (b i)).re,
                          ∑ i : Fin L, ((a i).mul (b i)).im⟩ := by
  ext
  · dsimp only [simdComplexDot]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.mul]
    ring
  · dsimp only [simdComplexDot]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.mul]

theorem simdComplexDotConj_eq_scalar {R : Type*} [CommRing R] {L : ℕ}
    (a b : Fin L → DspComplex R) :
    simdComplexDotConj a b = ⟨∑ i : Fin L, ((a i).mulConj (b i)).re,
                              ∑ i : Fin L, ((a i).mulConj (b i)).im⟩ := by
  ext
  · dsimp only [simdComplexDotConj]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.mulConj]
  · dsimp only [simdComplexDotConj]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd, DspComplex.mulConj]
    ring

/-!
## 3. Smith's Overflow-Safe Complex Division Algebraic Identity (`src/dsp/types.zig`)

Verifies Robert L. Smith's Algorithm 116 complex division formula
(<https://doi.org/10.1145/368637.368661>; see also Baudin & Smith 2012,
<https://arxiv.org/abs/1210.4539>) as implemented in `Complex(T).div` in
`src/dsp/types.zig`. Both branches (`|c| ≥ |d|` and `|d| > |c|`) keep the ratio
`|r| ≤ 1` to avoid intermediate squaring overflow while remaining algebraically
identical to `(a + bi) / (c + di) = ((ac + bd)/(c^2 + d^2), (bc - ad)/(c^2 + d^2))`.
-/

/-- Textbook complex division over `ℝ`. -/
noncomputable def exactComplexDiv (z w : DspComplex ℝ) : DspComplex ℝ :=
  let d2 := w.re ^ 2 + w.im ^ 2
  ⟨(z.re * w.re + z.im * w.im) / d2, (z.im * w.re - z.re * w.im) / d2⟩

/-- Smith's overflow-safe complex division matching `Complex(T).div` in `src/dsp/types.zig`. -/
noncomputable def smithComplexDiv (z w : DspComplex ℝ) : DspComplex ℝ :=
  if |w.re| ≥ |w.im| then
    let r := w.im / w.re
    let denom := w.re + w.im * r
    ⟨(z.re + z.im * r) / denom, (z.im - z.re * r) / denom⟩
  else
    let r := w.re / w.im
    let denom := w.im + w.re * r
    ⟨(z.re * r + z.im) / denom, (z.im * r - z.re) / denom⟩

/-- Branch 1 of Smith's division (`|c| ≥ |d|`, `c ≠ 0`): ratio satisfies `|r| ≤ 1`,
    denominator is nonzero, and the result equals exact complex division. -/
theorem smithComplexDiv_ge_eq (a b c d : ℝ) (hc : c ≠ 0) (hle : |d| ≤ |c|) :
    let r := d / c
    let denom := c + d * r
    |r| ≤ 1 ∧ denom ≠ 0 ∧
      (a + b * r) / denom = (a * c + b * d) / (c ^ 2 + d ^ 2) ∧
      (b - a * r) / denom = (b * c - a * d) / (c ^ 2 + d ^ 2) := by
  intro r denom
  have hsq : c ^ 2 + d ^ 2 ≠ 0 := by positivity
  have habs_c : 0 < |c| := abs_pos.mpr hc
  have hr : |r| ≤ 1 := by
    rw [abs_div]
    exact (div_le_one habs_c).mpr hle
  have hdenom_eq : denom = (c ^ 2 + d ^ 2) / c := by
    dsimp only [denom, r]
    field_simp [hc]
  have hdenom_ne : denom ≠ 0 := by
    rw [hdenom_eq]
    exact div_ne_zero hsq hc
  refine ⟨hr, hdenom_ne, ?_, ?_⟩
  · dsimp only [denom, r]
    field_simp [hc, hsq]
  · dsimp only [denom, r]
    field_simp [hc, hsq]

/-- Branch 2 of Smith's division (`|d| > |c|`): `d ≠ 0`, ratio satisfies `|r| < 1`,
    denominator is nonzero, and the result equals exact complex division. -/
theorem smithComplexDiv_lt_eq (a b c d : ℝ) (hlt : |c| < |d|) :
    let r := c / d
    let denom := d + c * r
    |r| < 1 ∧ denom ≠ 0 ∧
      (a * r + b) / denom = (a * c + b * d) / (c ^ 2 + d ^ 2) ∧
      (b * r - a) / denom = (b * c - a * d) / (c ^ 2 + d ^ 2) := by
  intro r denom
  have habs_d : 0 < |d| := lt_of_le_of_lt (abs_nonneg c) hlt
  have hd : d ≠ 0 := abs_pos.mp habs_d
  have hsq : c ^ 2 + d ^ 2 ≠ 0 := by positivity
  have hr : |r| < 1 := by
    rw [abs_div]
    exact (div_lt_one habs_d).mpr hlt
  have hdenom_eq : denom = (c ^ 2 + d ^ 2) / d := by
    dsimp only [denom, r]
    field_simp [hd]
    ring
  have hdenom_ne : denom ≠ 0 := by
    rw [hdenom_eq]
    exact div_ne_zero hsq hd
  refine ⟨hr, hdenom_ne, ?_, ?_⟩
  · dsimp only [denom, r]
    field_simp [hd, hsq]
    ring
  · dsimp only [denom, r]
    field_simp [hd, hsq]
    ring

/-- Unified theorem: Smith's division matches exact complex division for every nonzero `w`. -/
theorem smithComplexDiv_eq_exact (z w : DspComplex ℝ) (hw : w.re ≠ 0 ∨ w.im ≠ 0) :
    smithComplexDiv z w = exactComplexDiv z w := by
  unfold smithComplexDiv exactComplexDiv
  split_ifs with h
  · have hc : w.re ≠ 0 := by
      rcases hw with hc | hd
      · exact hc
      · intro h0
        rw [h0, abs_zero] at h
        exact hd (abs_eq_zero.mp (le_antisymm h (abs_nonneg w.im)))
    have ⟨_, _, hre, him⟩ := smithComplexDiv_ge_eq z.re z.im w.re w.im hc h
    ext <;> simp [hre, him]
  · have hlt : |w.re| < |w.im| := not_le.mp h
    have ⟨_, _, hre, him⟩ := smithComplexDiv_lt_eq z.re z.im w.re w.im hlt
    ext <;> simp [hre, him]

/-- Right-inverse property: `(smithComplexDiv z w) * w = z` for all nonzero `w`. -/
theorem smithComplexDiv_mul_cancel (z w : DspComplex ℝ) (hw : w.re ≠ 0 ∨ w.im ≠ 0) :
    (smithComplexDiv z w).mul w = z := by
  rw [smithComplexDiv_eq_exact z w hw]
  have hsq : w.re ^ 2 + w.im ^ 2 ≠ 0 := by
    rcases hw with hc | hd <;> positivity
  ext <;> dsimp only [exactComplexDiv, DspComplex.mul] <;> field_simp [hsq] <;> ring

/-!
## 4. Hillis-Steele SIMD `prefixScan` Exact Equality (`src/dsp/vec.zig`)

Proves that the log-depth parallel prefix scan of Hillis & Steele (1986)
(<https://doi.org/10.1145/7902.7903>; see also Blelloch 1990,
<https://www.cs.cmu.edu/~guyb/papers/Ble93.pdf>) implemented by Zig's
`std.simd.prefixScan` / `std.simd.prefixScanWithFunc` computes the exact same
output as sequential prefix folding for **any** associative binary operation `op`,
and that block-wise carry propagation with `std.simd.shiftElementsRight` in
`src/dsp/vec.zig` matches sequential `prefixSumInclusive`, `prefixSumExclusive`,
and `cumProd` across arbitrary array lengths.
-/

/-- Sequential associative range fold `v[lo] ⊕ v[lo+1] ⊕ ... ⊕ v[hi]` for `lo ≤ hi < L`. -/
def rangeFold {α : Type*} {L : ℕ} (op : α → α → α) (v : Fin L → α) :
    (lo hi : ℕ) → hi < L → α
  | _, 0, h => v ⟨0, h⟩
  | lo, hi + 1, h =>
    if lo ≤ hi then op (rangeFold op v lo hi (by omega)) (v ⟨hi + 1, h⟩)
    else v ⟨hi + 1, h⟩

private lemma rangeFold_congr_idx {α : Type*} {L : ℕ} (op : α → α → α) (v : Fin L → α)
    {lo1 lo2 hi1 hi2 : ℕ} (hlo : lo1 = lo2) (hhi : hi1 = hi2) (h1 : hi1 < L) (h2 : hi2 < L) :
    rangeFold op v lo1 hi1 h1 = rangeFold op v lo2 hi2 h2 := by
  subst hlo; subst hhi; rfl

private lemma rangeFold_self {α : Type*} {L : ℕ} (op : α → α → α) (v : Fin L → α)
    (n : ℕ) (hn : n < L) :
    rangeFold op v n n hn = v ⟨n, hn⟩ := by
  cases n with
  | zero => rfl
  | succ m =>
    have hnot : ¬(m + 1 ≤ m) := by omega
    simp only [rangeFold, hnot, ↓reduceIte]

/-- Splitting lemma for an associative binary operation: folding `[a .. m]` followed by
    `[m + 1 .. b]` equals folding `[a .. b]`. -/
theorem rangeFold_append {α : Type*} {L : ℕ} (op : α → α → α)
    (h_assoc : ∀ x y z, op (op x y) z = op x (op y z))
    (v : Fin L → α) {a m b : ℕ} (ham : a ≤ m) (hmb : m < b) (hb : b < L) :
    op (rangeFold op v a m (by omega)) (rangeFold op v (m + 1) b hb) =
      rangeFold op v a b hb := by
  induction b with
  | zero => omega
  | succ b' ih =>
    by_cases h : m = b'
    · subst h
      have h1 : ¬(m + 1 ≤ m) := by omega
      simp only [rangeFold, h1, ↓reduceIte, ham]
    · have hmb' : m < b' := by omega
      have h1 : m + 1 ≤ b' := by omega
      have h2 : a ≤ b' := by omega
      simp only [rangeFold, h1, h2, ↓reduceIte]
      rw [← h_assoc, ih hmb' (by omega)]

/-- Sequential inclusive prefix scan `seqPrefixInclusive op v i = v[0] ⊕ ... ⊕ v[i]`. -/
def seqPrefixInclusive {α : Type*} {L : ℕ} (op : α → α → α) (v : Fin L → α) (i : Fin L) : α :=
  rangeFold op v 0 i.val i.isLt

/-- Sequential exclusive prefix scan with identity `e`:
    `seqPrefixExclusive op e v 0 = e`, `seqPrefixExclusive op e v (i + 1) = v[0] ⊕ ... ⊕ v[i]`. -/
def seqPrefixExclusive {α : Type*} {L : ℕ} (op : α → α → α) (e : α) (v : Fin L → α)
    (i : Fin L) : α :=
  if h : 0 < i.val then rangeFold op v 0 (i.val - 1) (by omega) else e

/-- One Hillis-Steele doubling step of stride `d`: lane `i` combines lane `i - d` with lane `i`. -/
def hillisSteeleStep {α : Type*} {L : ℕ} (op : α → α → α) (d : ℕ) (v : Fin L → α) :
    Fin L → α :=
  fun i => if h : d ≤ i.val then op (v ⟨i.val - d, by omega⟩) (v i) else v i

/-- `k` rounds of Hillis-Steele parallel prefix scan (strides `1, 2, 4, ..., 2^(k-1)`). -/
def hillisSteeleScan {α : Type*} {L : ℕ} (op : α → α → α) : ℕ → (Fin L → α) → (Fin L → α)
  | 0, v => v
  | k + 1, v => hillisSteeleStep op (2 ^ k) (hillisSteeleScan op k v)

/-- Exact loop invariant of Hillis-Steele scan after `k` rounds: lane `i` equals the
    associative fold over the window `[i + 1 - 2^k .. i]`. -/
theorem hillisSteeleScan_invariant {α : Type*} {L : ℕ} (op : α → α → α)
    (h_assoc : ∀ x y z, op (op x y) z = op x (op y z))
    (v : Fin L → α) (k : ℕ) (i : Fin L) :
    hillisSteeleScan op k v i = rangeFold op v (i.val + 1 - 2 ^ k) i.val i.isLt := by
  induction k generalizing i with
  | zero =>
    simp only [hillisSteeleScan, pow_zero, Nat.add_sub_cancel]
    exact (rangeFold_self op v i.val i.isLt).symm
  | succ k ih =>
    dsimp only [hillisSteeleScan, hillisSteeleStep]
    split_ifs with hd
    · have hj_lt : i.val - 2 ^ k < L := lt_of_le_of_lt (Nat.sub_le _ _) i.isLt
      rw [ih ⟨i.val - 2 ^ k, hj_lt⟩, ih i]
      dsimp only
      have h1 : (i.val - 2 ^ k) + 1 - 2 ^ k = i.val + 1 - 2 ^ (k + 1) := by
        rw [pow_succ]; omega
      have h2 : i.val - 2 ^ k + 1 = i.val + 1 - 2 ^ k := by omega
      rw [rangeFold_congr_idx op v h1 rfl hj_lt hj_lt,
        rangeFold_congr_idx op v h2.symm rfl i.isLt i.isLt]
      have hpos : 0 < 2 ^ k := Nat.two_pow_pos k
      have hle : i.val + 1 - 2 ^ (k + 1) ≤ i.val - 2 ^ k := by rw [pow_succ]; omega
      exact rangeFold_append op h_assoc v hle (by omega) i.isLt
    · rw [ih i]
      have hzero1 : i.val + 1 - 2 ^ k = 0 := by omega
      have hzero2 : i.val + 1 - 2 ^ (k + 1) = 0 := by
        rw [pow_succ]; omega
      exact rangeFold_congr_idx op v (hzero1.trans hzero2.symm) rfl i.isLt i.isLt

/-- **Hillis-Steele Exact Equivalence Theorem**: once `L ≤ 2 ^ k`, the log-depth parallel
    prefix scan equals the sequential inclusive prefix scan for ANY associative operation. -/
theorem hillisSteeleScan_eq_seqPrefixInclusive {α : Type*} {L : ℕ} (op : α → α → α)
    (h_assoc : ∀ x y z, op (op x y) z = op x (op y z))
    (v : Fin L → α) {k : ℕ} (hk : L ≤ 2 ^ k) :
    hillisSteeleScan op k v = seqPrefixInclusive op v := by
  funext i
  rw [hillisSteeleScan_invariant op h_assoc v k i]
  have h0 : i.val + 1 - 2 ^ k = 0 := by omega
  exact rangeFold_congr_idx op v h0 rfl i.isLt i.isLt

/-- Exact model of `std.simd.shiftElementsRight(v, 1, fill)` in `src/dsp/vec.zig`. -/
def shiftElementsRight {α : Type*} {L : ℕ} (v : Fin L → α) (fill : α) : Fin L → α :=
  fun i => if h : 0 < i.val then v ⟨i.val - 1, by omega⟩ else fill

/-- Shifting the Hillis-Steele inclusive scan right by 1 with fill `e` produces the
    exact sequential exclusive prefix scan. -/
theorem shiftElementsRight_hillisSteeleScan_eq_exclusive {α : Type*} {L : ℕ}
    (op : α → α → α) (h_assoc : ∀ x y z, op (op x y) z = op x (op y z))
    (e : α) (v : Fin L → α) {k : ℕ} (hk : L ≤ 2 ^ k) :
    shiftElementsRight (hillisSteeleScan op k v) e = seqPrefixExclusive op e v := by
  rw [hillisSteeleScan_eq_seqPrefixInclusive op h_assoc v hk]
  rfl

theorem rangeFold_eq_finset_sum {M : Type*} [AddCommMonoid M] {L : ℕ} (v : Fin L → M)
    (n : ℕ) (hn : n < L) :
    rangeFold (· + ·) v 0 n hn =
      ∑ j ∈ Finset.range (n + 1), if hj : j < L then v ⟨j, hj⟩ else 0 := by
  induction n with
  | zero =>
    simp [rangeFold, hn]
  | succ m ih =>
    simp only [rangeFold, Nat.zero_le, ↓reduceIte]
    rw [ih (by omega)]
    symm
    rw [Finset.sum_range_succ]
    simp [hn]

theorem rangeFold_eq_finset_prod {M : Type*} [CommMonoid M] {L : ℕ} (v : Fin L → M)
    (n : ℕ) (hn : n < L) :
    rangeFold (· * ·) v 0 n hn =
      ∏ j ∈ Finset.range (n + 1), if hj : j < L then v ⟨j, hj⟩ else 1 := by
  induction n with
  | zero =>
    simp [rangeFold, hn]
  | succ m ih =>
    simp only [rangeFold, Nat.zero_le, ↓reduceIte]
    rw [ih (by omega)]
    symm
    rw [Finset.prod_range_succ]
    simp [hn]

/-- Multi-block SIMD prefix scan combining `carry` from previous blocks with a width-`L`
    Hillis-Steele local scan (`vec.zig`: `prefixSumInclusive`, `prefixSumExclusive`, `cumProd`). -/
def blockedInclusiveScan {α : Type*} (op : α → α → α) (e : α) (L k : ℕ) (hL : 1 ≤ L)
    {N : ℕ} (a : Fin N → α) (i : Fin N) : α :=
  let blk := i.val / L
  let off := i.val % L
  let carry := if h : 0 < blk * L then rangeFold op a 0 (blk * L - 1) (by
    have hle : blk * L ≤ i.val := Nat.div_mul_le_self i.val L
    have hilt : i.val < N := i.isLt
    omega) else e
  if hblk : blk * L + L ≤ N then
    let localVec : Fin L → α := fun j => a ⟨blk * L + j.val, by omega⟩
    let localScan := hillisSteeleScan op k localVec
    op carry (localScan ⟨off, Nat.mod_lt _ (by omega)⟩)
  else
    op carry (rangeFold op a (blk * L) i.val i.isLt)

/-- Multi-block SIMD exclusive scan using `shiftElementsRight` on each width-`L` Hillis-Steele
    block (`vec.zig`: `prefixSumExclusive`). -/
def blockedExclusiveScan {α : Type*} (op : α → α → α) (e : α) (L k : ℕ) (hL : 1 ≤ L)
    {N : ℕ} (a : Fin N → α) (i : Fin N) : α :=
  let blk := i.val / L
  let off := i.val % L
  let carry := if h : 0 < blk * L then rangeFold op a 0 (blk * L - 1) (by
    have hle : blk * L ≤ i.val := Nat.div_mul_le_self i.val L
    have hilt : i.val < N := i.isLt
    omega) else e
  if hblk : blk * L + L ≤ N then
    let localVec : Fin L → α := fun j => a ⟨blk * L + j.val, by omega⟩
    let localExcl := shiftElementsRight (hillisSteeleScan op k localVec) e
    op carry (localExcl ⟨off, Nat.mod_lt _ (by omega)⟩)
  else
    if hoff : 0 < off then
      op carry (rangeFold op a (blk * L) (i.val - 1) (by omega))
    else
      carry

private lemma rangeFold_shift {α : Type*} {N L : ℕ} (op : α → α → α)
    (a : Fin N → α) (base : ℕ) (hbase : base + L ≤ N) (m : ℕ) (hm : m < L) :
    rangeFold op (fun j : Fin L => a ⟨base + j.val, by omega⟩) 0 m hm =
      rangeFold op a base (base + m) (by omega) := by
  induction m with
  | zero =>
    dsimp only [rangeFold]
    rw [rangeFold_congr_idx op a rfl (Nat.add_zero base) (by omega) (by omega),
      rangeFold_self op a base (by omega)]
    exact congrArg a (Fin.ext (by dsimp only; omega))
  | succ m' ih =>
    have h1 : base ≤ base + m' := by omega
    simp only [rangeFold, Nat.zero_le, ↓reduceIte]
    rw [ih (by omega)]
    simp only [Nat.add_eq, h1, ↓reduceIte]
    rfl

/-- **Blocked SIMD Inclusive Scan = Sequential Inclusive Scan** for ANY monoid `(α, op, e)`,
    any SIMD width `L ≥ 1` with `L ≤ 2 ^ k`, and ANY array length `N` (including tail). -/
theorem blockedInclusiveScan_eq_seq {α : Type*} (op : α → α → α) (e : α)
    (h_assoc : ∀ x y z, op (op x y) z = op x (op y z))
    (h_left_id : ∀ x, op e x = x)
    (L k : ℕ) (hL : 1 ≤ L) (hk : L ≤ 2 ^ k) {N : ℕ} (a : Fin N → α) :
    blockedInclusiveScan op e L k hL a = seqPrefixInclusive op a := by
  funext i
  dsimp only [blockedInclusiveScan, seqPrefixInclusive]
  have hdiv : i.val / L * L + i.val % L = i.val := by
    have := Nat.div_add_mod i.val L; linarith
  have hmod_lt : i.val % L < L := Nat.mod_lt _ (by omega)
  by_cases hblk : i.val / L * L + L ≤ N
  · simp only [hblk, ↓reduceDIte]
    rw [hillisSteeleScan_eq_seqPrefixInclusive op h_assoc _ hk]
    dsimp only [seqPrefixInclusive]
    rw [rangeFold_shift op a (i.val / L * L) hblk (i.val % L) hmod_lt]
    by_cases hpos : 0 < i.val / L * L
    · simp only [hpos, ↓reduceDIte]
      have hsub : i.val / L * L - 1 + 1 = i.val / L * L := by omega
      rw [rangeFold_congr_idx op a hsub.symm rfl (by omega) (by omega)]
      have heq := rangeFold_append op h_assoc a (a := 0) (m := i.val / L * L - 1)
        (b := i.val / L * L + i.val % L) (by omega) (by omega) (by omega)
      exact heq.trans (rangeFold_congr_idx op a rfl hdiv (by omega) i.isLt)
    · simp only [hpos, ↓reduceDIte, h_left_id]
      have h0 : i.val / L * L = 0 := by omega
      exact rangeFold_congr_idx op a h0 (by omega) (by omega) i.isLt
  · simp only [hblk, ↓reduceDIte]
    by_cases hpos : 0 < i.val / L * L
    · simp only [hpos, ↓reduceDIte]
      have hsub : i.val / L * L - 1 + 1 = i.val / L * L := by omega
      rw [rangeFold_congr_idx op a hsub.symm rfl i.isLt i.isLt]
      exact rangeFold_append op h_assoc a (a := 0) (m := i.val / L * L - 1)
        (b := i.val) (by omega) (by omega) i.isLt
    · simp only [hpos, ↓reduceDIte, h_left_id]
      have h0 : i.val / L * L = 0 := by omega
      exact rangeFold_congr_idx op a h0 rfl i.isLt i.isLt

/-- **Blocked SIMD Exclusive Scan = Sequential Exclusive Scan** for ANY monoid `(α, op, e)`,
    any SIMD width `L ≥ 1` with `L ≤ 2 ^ k`, and ANY array length `N`. -/
theorem blockedExclusiveScan_eq_seq {α : Type*} (op : α → α → α) (e : α)
    (h_assoc : ∀ x y z, op (op x y) z = op x (op y z))
    (h_left_id : ∀ x, op e x = x) (h_right_id : ∀ x, op x e = x)
    (L k : ℕ) (hL : 1 ≤ L) (hk : L ≤ 2 ^ k) {N : ℕ} (a : Fin N → α) :
    blockedExclusiveScan op e L k hL a = seqPrefixExclusive op e a := by
  funext i
  dsimp only [blockedExclusiveScan, seqPrefixExclusive]
  have hdiv : i.val / L * L + i.val % L = i.val := by
    have := Nat.div_add_mod i.val L; linarith
  have hmod_lt : i.val % L < L := Nat.mod_lt _ (by omega)
  by_cases hblk : i.val / L * L + L ≤ N
  · simp only [hblk, ↓reduceDIte]
    rw [shiftElementsRight_hillisSteeleScan_eq_exclusive op h_assoc e _ hk]
    dsimp only [seqPrefixExclusive]
    by_cases hoff : 0 < i.val % L
    · have hi_pos : 0 < i.val := by omega
      simp only [hoff, hi_pos, ↓reduceDIte]
      rw [rangeFold_shift op a (i.val / L * L) hblk (i.val % L - 1) (by omega)]
      by_cases hpos : 0 < i.val / L * L
      · simp only [hpos, ↓reduceDIte]
        have hsub : i.val / L * L - 1 + 1 = i.val / L * L := by omega
        rw [rangeFold_congr_idx op a hsub.symm rfl (by omega) (by omega)]
        have heq := rangeFold_append op h_assoc a (a := 0) (m := i.val / L * L - 1)
          (b := i.val / L * L + (i.val % L - 1)) (by omega) (by omega) (by omega)
        exact heq.trans (rangeFold_congr_idx op a rfl (by omega) (by omega) (by omega))
      · simp only [hpos, ↓reduceDIte, h_left_id]
        exact rangeFold_congr_idx op a (by omega) (by omega) (by omega) (by omega)
    · simp only [hoff, ↓reduceDIte, h_right_id]
      by_cases hpos : 0 < i.val / L * L
      · have hi_pos : 0 < i.val := by omega
        simp only [hpos, hi_pos, ↓reduceDIte]
        exact rangeFold_congr_idx op a rfl (by omega) (by omega) (by omega)
      · have hi_not : ¬(0 < i.val) := by omega
        simp only [hpos, hi_not, ↓reduceDIte]
  · simp only [hblk, ↓reduceDIte]
    by_cases hoff : 0 < i.val % L
    · have hi_pos : 0 < i.val := by omega
      simp only [hoff, hi_pos, ↓reduceDIte]
      by_cases hpos : 0 < i.val / L * L
      · simp only [hpos, ↓reduceDIte]
        have hsub : i.val / L * L - 1 + 1 = i.val / L * L := by omega
        rw [rangeFold_congr_idx op a hsub.symm rfl (by omega) (by omega)]
        exact rangeFold_append op h_assoc a (a := 0) (m := i.val / L * L - 1)
          (b := i.val - 1) (by omega) (by omega) (by omega)
      · simp only [hpos, ↓reduceDIte, h_left_id]
        exact rangeFold_congr_idx op a (by omega) rfl (by omega) (by omega)
    · simp only [hoff, ↓reduceDIte]
      by_cases hpos : 0 < i.val / L * L
      · have hi_pos : 0 < i.val := by omega
        simp only [hpos, hi_pos, ↓reduceDIte]
        exact rangeFold_congr_idx op a rfl (by omega) (by omega) (by omega)
      · have hi_not : ¬(0 < i.val) := by omega
        simp only [hpos, hi_not, ↓reduceDIte]

/-- Exact SIMD `prefixSumInclusive` equals sequential inclusive sum (`vec.zig`). -/
theorem simdPrefixSumInclusive_eq_seq {M : Type*} [AddCommMonoid M]
    (L k : ℕ) (hL : 1 ≤ L) (hk : L ≤ 2 ^ k) {N : ℕ} (a : Fin N → M) (i : Fin N) :
    blockedInclusiveScan (· + ·) 0 L k hL a i =
      ∑ j ∈ Finset.range (i.val + 1), if hj : j < N then a ⟨j, hj⟩ else 0 := by
  have h := congrFun (blockedInclusiveScan_eq_seq (· + ·) (0 : M) add_assoc zero_add L k hL hk a) i
  rw [h, seqPrefixInclusive, rangeFold_eq_finset_sum]

/-- Exact SIMD `prefixSumExclusive` equals sequential exclusive sum (`vec.zig`). -/
theorem simdPrefixSumExclusive_eq_seq {M : Type*} [AddCommMonoid M]
    (L k : ℕ) (hL : 1 ≤ L) (hk : L ≤ 2 ^ k) {N : ℕ} (a : Fin N → M) (i : Fin N) :
    blockedExclusiveScan (· + ·) 0 L k hL a i =
      ∑ j ∈ Finset.range i.val, if hj : j < N then a ⟨j, hj⟩ else 0 := by
  have h := congrFun
    (blockedExclusiveScan_eq_seq (· + ·) (0 : M) add_assoc zero_add add_zero L k hL hk a) i
  rw [h]
  dsimp only [seqPrefixExclusive]
  split_ifs with hi
  · rw [rangeFold_eq_finset_sum]
    have h1 : i.val - 1 + 1 = i.val := by omega
    rw [h1]
  · have hi0 : i.val = 0 := by omega
    simp [hi0]

/-- Exact SIMD `cumProd` equals sequential cumulative product (`vec.zig`). -/
theorem simdCumProd_eq_seq {M : Type*} [CommMonoid M]
    (L k : ℕ) (hL : 1 ≤ L) (hk : L ≤ 2 ^ k) {N : ℕ} (a : Fin N → M) (i : Fin N) :
    blockedInclusiveScan (· * ·) 1 L k hL a i =
      ∏ j ∈ Finset.range (i.val + 1), if hj : j < N then a ⟨j, hj⟩ else 1 := by
  have h := congrFun (blockedInclusiveScan_eq_seq (· * ·) (1 : M) mul_assoc one_mul L k hL hk a) i
  rw [h, seqPrefixInclusive, rangeFold_eq_finset_prod]

/-!
## 5. Data Conversion & Memory Involutions (`src/dsp/convert.zig`)

Verifies:
1. Exact 12-bit packed IQ little-endian (`pack12BitIqLe` / `unpack12BitIqLeI16`) and
   big-endian (`unpack12BitIqBeI16`) round-trip bijections for all signed 12-bit
   samples in `[-2048, 2047]`.
2. Planar ↔ Interleaved conversions (`complexToSplit` / `splitToComplex`,
   `interleavedToPlanar` / `planarToInterleaved`).
3. IQ swap involution (`swapIq(swapIq(x)) = x`).
4. Cache-blocked matrix transpose involution (`transpose(transpose(A)) = A`) in both
   2D indexed and 1D row-major flat representations.
-/

def i12Min : ℤ := -2048
def i12Max : ℤ := 2047

/-- Two's-complement 12-bit unsigned encoding (`@bitCast(@as(i12, clamp(x, -2048, 2047)))`). -/
def i12ToU12 (x : ℤ) : ℕ :=
  let c := clampInt x i12Min i12Max
  if 0 ≤ c then c.toNat else (c + 4096).toNat

/-- Two's-complement 12-bit sign extension (`@as(i16, @bitCast(u12))`). -/
def u12ToI12 (u : ℕ) : ℤ :=
  let m := u % 4096
  if m < 2048 then (m : ℤ) else (m : ℤ) - 4096

/-- Exact model of `pack12BitIqLe` in `src/dsp/convert.zig`: packs one signed 12-bit
    `(i, q)` pair into 3 bytes `(b0, b1, b2)` with `I` in the low 12 bits and `Q` in
    the high 12 bits of the 24-bit little-endian word. -/
def pack12BitIqLe (i q : ℤ) : BitVec 8 × BitVec 8 × BitVec 8 :=
  let iu : BitVec 12 := BitVec.ofNat 12 (i12ToU12 i)
  let qu : BitVec 12 := BitVec.ofNat 12 (i12ToU12 q)
  let b0 : BitVec 8 := iu.setWidth 8
  let b1 : BitVec 8 := (iu >>> 8).setWidth 8 ||| (((qu &&& BitVec.ofNat 12 0x0F).setWidth 8) <<< 4)
  let b2 : BitVec 8 := (qu >>> 4).setWidth 8
  (b0, b1, b2)

/-- Exact model of `unpack12BitIqLeI16` in `src/dsp/convert.zig`: unpacks 3 little-endian
    bytes `(b0, b1, b2)` into sign-extended `(i, q) ∈ [-2048, 2047]²`. -/
def unpack12BitIqLe (b0 b1 b2 : BitVec 8) : ℤ × ℤ :=
  let w0 : BitVec 32 := b0.setWidth 32
  let w1 : BitVec 32 := b1.setWidth 32
  let w2 : BitVec 32 := b2.setWidth 32
  let i_u12 : BitVec 12 := (w0 ||| ((w1 &&& BitVec.ofNat 32 0x0F) <<< 8)).setWidth 12
  let q_u12 : BitVec 12 := ((w1 >>> 4) ||| (w2 <<< 4)).setWidth 12
  (u12ToI12 i_u12.toNat, u12ToI12 q_u12.toNat)

/-- Big-endian 12-bit IQ pack matching `unpack12BitIqBeI16` in `src/dsp/convert.zig`. -/
def pack12BitIqBe (i q : ℤ) : BitVec 8 × BitVec 8 × BitVec 8 :=
  let iu : BitVec 12 := BitVec.ofNat 12 (i12ToU12 i)
  let qu : BitVec 12 := BitVec.ofNat 12 (i12ToU12 q)
  let b0 : BitVec 8 := (iu >>> 4).setWidth 8
  let b1 : BitVec 8 := (((iu &&& BitVec.ofNat 12 0x0F).setWidth 8) <<< 4) ||| (qu >>> 8).setWidth 8
  let b2 : BitVec 8 := qu.setWidth 8
  (b0, b1, b2)

/-- Exact model of `unpack12BitIqBeI16` in `src/dsp/convert.zig`. -/
def unpack12BitIqBe (b0 b1 b2 : BitVec 8) : ℤ × ℤ :=
  let w0 : BitVec 32 := b0.setWidth 32
  let w1 : BitVec 32 := b1.setWidth 32
  let w2 : BitVec 32 := b2.setWidth 32
  let i_u12 : BitVec 12 := ((w0 <<< 4) ||| (w1 >>> 4)).setWidth 12
  let q_u12 : BitVec 12 := (((w1 &&& BitVec.ofNat 32 0x0F) <<< 8) ||| w2).setWidth 12
  (u12ToI12 i_u12.toNat, u12ToI12 q_u12.toNat)

/-- Disjoint bit-field recombination: when `lo < 2^k`, `lo ||| (hi <<< k) = lo + hi * 2^k`. -/
private lemma nat_or_shiftLeft_eq_add (lo hi k : ℕ) (hlo : lo < 2 ^ k) :
    (lo ||| (hi <<< k)) = lo + hi * 2 ^ k := by
  rw [add_comm, mul_comm]
  apply Nat.eq_of_testBit_eq
  intro j
  rw [Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_two_pow_mul_add hi hlo j]
  by_cases hj : j < k
  · simp [hj, Nat.not_le.mpr hj]
  · have hge : k ≤ j := by omega
    have hlt : lo < 2 ^ j := lt_of_lt_of_le hlo (Nat.pow_le_pow_right (by omega) hge)
    simp [hj, hge, Nat.testBit_lt_two_pow hlt]

private lemma nat_and_15 (n : ℕ) : (n &&& 15) = n % 16 := by
  have h : (15 : ℕ) = 2 ^ 4 - 1 := rfl
  rw [h, Nat.and_two_pow_sub_one_eq_mod]

private lemma i12ToU12_lt (x : ℤ) : i12ToU12 x < 4096 := by
  have hc := clampInt_bounds x i12Min i12Max (by decide)
  change -2048 ≤ clampInt x i12Min i12Max ∧ clampInt x i12Min i12Max ≤ 2047 at hc
  dsimp only [i12ToU12]
  split_ifs <;> omega

private lemma u12ToI12_i12ToU12 {x : ℤ} (hx : -2048 ≤ x ∧ x ≤ 2047) :
    u12ToI12 (i12ToU12 x) = x := by
  have hcl : clampInt x i12Min i12Max = x := clampInt_eq_self hx.1 hx.2
  simp only [u12ToI12, i12ToU12, hcl]
  split_ifs <;> omega

private lemma i12ToU12_u12ToI12 {u : ℕ} (hu : u < 4096) :
    i12ToU12 (u12ToI12 u) = u := by
  have hm : u % 4096 = u := Nat.mod_eq_of_lt hu
  simp only [u12ToI12, hm]
  split_ifs with hlt
  · have hcl : clampInt (u : ℤ) i12Min i12Max = (u : ℤ) :=
      clampInt_eq_self (by unfold i12Min; omega) (by unfold i12Max; omega)
    simp only [i12ToU12, hcl]
    split_ifs <;> omega
  · have hcl : clampInt ((u : ℤ) - 4096) i12Min i12Max = (u : ℤ) - 4096 :=
      clampInt_eq_self (by unfold i12Min; omega) (by unfold i12Max; omega)
    simp only [i12ToU12, hcl]
    split_ifs <;> omega

/-- Unpacked 12-bit IQ components always lie within signed 12-bit range `[-2048, 2047]`. -/
theorem unpack12BitIqLe_bounds (b0 b1 b2 : BitVec 8) :
    let p := unpack12BitIqLe b0 b1 b2;
    -2048 ≤ p.1 ∧ p.1 ≤ 2047 ∧ -2048 ≤ p.2 ∧ p.2 ≤ 2047 := by
  dsimp only [unpack12BitIqLe, u12ToI12]
  split_ifs <;> omega

/-- **12-Bit Packed IQ Little-Endian Round-Trip Theorem**:
    `unpack12BitIqLe (pack12BitIqLe i q) = (i, q)` for ALL signed 12-bit integers
    `-2048 ≤ i ≤ 2047` and `-2048 ≤ q ≤ 2047` (`src/dsp/convert.zig`). -/
theorem unpack12BitIqLe_pack12BitIqLe (i q : ℤ)
    (hi : -2048 ≤ i ∧ i ≤ 2047) (hq : -2048 ≤ q ∧ q ≤ 2047) :
    let p := pack12BitIqLe i q
    unpack12BitIqLe p.1 p.2.1 p.2.2 = (i, q) := by
  dsimp only [pack12BitIqLe, unpack12BitIqLe]
  set iu := i12ToU12 i
  set qu := i12ToU12 q
  have hiu : iu < 4096 := i12ToU12_lt i
  have hqu : qu < 4096 := i12ToU12_lt q
  have hb0 : (BitVec.setWidth 8 (BitVec.ofNat 12 iu)).toNat = iu % 256 := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    omega
  have hb1 : ((BitVec.setWidth 8 (BitVec.ofNat 12 iu >>> 8)) |||
      ((BitVec.setWidth 8 (BitVec.ofNat 12 qu &&& BitVec.ofNat 12 0x0F)) <<< 4)).toNat =
      iu / 256 + (qu % 16) * 16 := by
    simp only [BitVec.toNat_or, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      BitVec.toNat_shiftLeft, BitVec.toNat_and, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hiu, Nat.mod_eq_of_lt hqu,
      Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 12), nat_and_15]
    have hqmod : qu % 16 % 2 ^ 8 = qu % 16 := by omega
    have hidiv : (iu >>> 8) % 2 ^ 8 = iu / 256 := by rw [Nat.shiftRight_eq_div_pow]; omega
    have hsh : ((qu % 16) <<< 4) % 2 ^ 8 = (qu % 16) <<< 4 := by rw [Nat.shiftLeft_eq]; omega
    rw [hqmod, hidiv, hsh]
    exact nat_or_shiftLeft_eq_add (iu / 256) (qu % 16) 4 (by omega)
  have hb2 : (BitVec.setWidth 8 (BitVec.ofNat 12 qu >>> 4)).toNat = qu / 16 := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat,
      Nat.shiftRight_eq_div_pow]
    omega
  have hi_nat : (BitVec.setWidth 12
      ((BitVec.setWidth 32 (BitVec.setWidth 8 (BitVec.ofNat 12 iu))) |||
        ((BitVec.setWidth 32
          ((BitVec.setWidth 8 (BitVec.ofNat 12 iu >>> 8)) |||
            ((BitVec.setWidth 8 (BitVec.ofNat 12 qu &&& BitVec.ofNat 12 0x0F)) <<< 4)) &&&
          BitVec.ofNat 32 0x0F) <<< 8))).toNat = iu := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_or, BitVec.toNat_shiftLeft,
      BitVec.toNat_and, BitVec.toNat_ofNat, hb0, hb1]
    rw [Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : iu % 256 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : iu / 256 + (qu % 16) * 16 < 2 ^ 32), nat_and_15]
    have hlow : (iu / 256 + (qu % 16) * 16) % 16 = iu / 256 := by omega
    rw [hlow]
    have hsh : ((iu / 256) <<< 8) % 2 ^ 32 = (iu / 256) <<< 8 := by rw [Nat.shiftLeft_eq]; omega
    rw [hsh, nat_or_shiftLeft_eq_add (iu % 256) (iu / 256) 8 (by omega)]
    omega
  have hq_nat : (BitVec.setWidth 12
      (((BitVec.setWidth 32
          ((BitVec.setWidth 8 (BitVec.ofNat 12 iu >>> 8)) |||
            ((BitVec.setWidth 8 (BitVec.ofNat 12 qu &&& BitVec.ofNat 12 0x0F)) <<< 4))) >>> 4) |||
        ((BitVec.setWidth 32 (BitVec.setWidth 8 (BitVec.ofNat 12 qu >>> 4))) <<< 4))).toNat = qu := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_or, BitVec.toNat_ushiftRight,
      BitVec.toNat_shiftLeft, hb1, hb2]
    rw [Nat.mod_eq_of_lt (by omega : iu / 256 + (qu % 16) * 16 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : qu / 16 < 2 ^ 32)]
    have hrsh : (iu / 256 + (qu % 16) * 16) >>> 4 = qu % 16 := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    have hlsh : ((qu / 16) <<< 4) % 2 ^ 32 = (qu / 16) <<< 4 := by rw [Nat.shiftLeft_eq]; omega
    rw [hrsh, hlsh, nat_or_shiftLeft_eq_add (qu % 16) (qu / 16) 4 (by omega)]
    omega
  rw [hi_nat, hq_nat]
  exact Prod.ext (u12ToI12_i12ToU12 hi) (u12ToI12_i12ToU12 hq)

/-- Reverse bijection: packing any unpacked 3-byte triple restores the exact original bytes. -/
theorem pack12BitIqLe_unpack12BitIqLe (b0 b1 b2 : BitVec 8) :
    let p := unpack12BitIqLe b0 b1 b2
    pack12BitIqLe p.1 p.2 = (b0, b1, b2) := by
  dsimp only [unpack12BitIqLe, pack12BitIqLe]
  have h0 : b0.toNat < 256 := b0.isLt
  have h1 : b1.toNat < 256 := b1.isLt
  have h2 : b2.toNat < 256 := b2.isLt
  have hi_val : (BitVec.setWidth 12
      ((b0.setWidth 32) ||| (((b1.setWidth 32) &&& BitVec.ofNat 32 0x0F) <<< 8))).toNat =
      b0.toNat + (b1.toNat % 16) * 256 := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_or, BitVec.toNat_shiftLeft,
      BitVec.toNat_and, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : b0.toNat < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : b1.toNat < 2 ^ 32), nat_and_15]
    have hsh : ((b1.toNat % 16) <<< 8) % 2 ^ 32 = (b1.toNat % 16) <<< 8 := by
      rw [Nat.shiftLeft_eq]; omega
    rw [hsh, nat_or_shiftLeft_eq_add b0.toNat (b1.toNat % 16) 8 h0]
    omega
  have hq_val : (BitVec.setWidth 12
      (((b1.setWidth 32) >>> 4) ||| ((b2.setWidth 32) <<< 4))).toNat =
      b1.toNat / 16 + b2.toNat * 16 := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_or, BitVec.toNat_ushiftRight,
      BitVec.toNat_shiftLeft]
    rw [Nat.mod_eq_of_lt (by omega : b1.toNat < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : b2.toNat < 2 ^ 32)]
    have hr : b1.toNat >>> 4 = b1.toNat / 16 := by rw [Nat.shiftRight_eq_div_pow]
    have hl : (b2.toNat <<< 4) % 2 ^ 32 = b2.toNat <<< 4 := by rw [Nat.shiftLeft_eq]; omega
    rw [hr, hl, nat_or_shiftLeft_eq_add (b1.toNat / 16) b2.toNat 4 (by omega)]
    omega
  rw [hi_val, hq_val, i12ToU12_u12ToI12 (by omega), i12ToU12_u12ToI12 (by omega)]
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    omega
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_or, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      BitVec.toNat_shiftLeft, BitVec.toNat_and, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 12),
      Nat.mod_eq_of_lt (by omega : b0.toNat + b1.toNat % 16 * 256 < 2 ^ 12),
      Nat.mod_eq_of_lt (by omega : b1.toNat / 16 + b2.toNat * 16 < 2 ^ 12), nat_and_15]
    have hlo : ((b0.toNat + b1.toNat % 16 * 256) >>> 8) % 2 ^ 8 = b1.toNat % 16 := by
      rw [Nat.shiftRight_eq_div_pow]; omega
    have hhi : (b1.toNat / 16 + b2.toNat * 16) % 16 % 2 ^ 8 = b1.toNat / 16 := by omega
    rw [hlo, hhi]
    have hsh : ((b1.toNat / 16) <<< 4) % 2 ^ 8 = (b1.toNat / 16) <<< 4 := by
      rw [Nat.shiftLeft_eq]; omega
    rw [hsh, nat_or_shiftLeft_eq_add (b1.toNat % 16) (b1.toNat / 16) 4 (by omega)]
    omega
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt (by omega : b1.toNat / 16 + b2.toNat * 16 < 2 ^ 12),
      Nat.shiftRight_eq_div_pow]
    omega

/-- **12-Bit Packed IQ Big-Endian Round-Trip Theorem** (`unpack12BitIqBeI16` in `convert.zig`). -/
theorem unpack12BitIqBe_pack12BitIqBe (i q : ℤ)
    (hi : -2048 ≤ i ∧ i ≤ 2047) (hq : -2048 ≤ q ∧ q ≤ 2047) :
    let p := pack12BitIqBe i q
    unpack12BitIqBe p.1 p.2.1 p.2.2 = (i, q) := by
  dsimp only [pack12BitIqBe, unpack12BitIqBe]
  set iu := i12ToU12 i
  set qu := i12ToU12 q
  have hiu : iu < 4096 := i12ToU12_lt i
  have hqu : qu < 4096 := i12ToU12_lt q
  have hb0 : (BitVec.setWidth 8 (BitVec.ofNat 12 iu >>> 4)).toNat = iu / 16 := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ushiftRight, BitVec.toNat_ofNat,
      Nat.shiftRight_eq_div_pow]
    omega
  have hb1 : (((BitVec.setWidth 8 (BitVec.ofNat 12 iu &&& BitVec.ofNat 12 0x0F)) <<< 4) |||
      (BitVec.setWidth 8 (BitVec.ofNat 12 qu >>> 8))).toNat =
      qu / 256 + (iu % 16) * 16 := by
    simp only [BitVec.toNat_or, BitVec.toNat_setWidth, BitVec.toNat_ushiftRight,
      BitVec.toNat_shiftLeft, BitVec.toNat_and, BitVec.toNat_ofNat]
    rw [Nat.mod_eq_of_lt hiu, Nat.mod_eq_of_lt hqu,
      Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 12), nat_and_15]
    have himod : iu % 16 % 2 ^ 8 = iu % 16 := by omega
    have hsh : ((iu % 16) <<< 4) % 2 ^ 8 = (iu % 16) <<< 4 := by rw [Nat.shiftLeft_eq]; omega
    have hqdiv : (qu >>> 8) % 2 ^ 8 = qu / 256 := by rw [Nat.shiftRight_eq_div_pow]; omega
    rw [himod, hsh, hqdiv, Nat.or_comm]
    exact nat_or_shiftLeft_eq_add (qu / 256) (iu % 16) 4 (by omega)
  have hb2 : (BitVec.setWidth 8 (BitVec.ofNat 12 qu)).toNat = qu % 256 := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_ofNat]
    omega
  have hi_nat : (BitVec.setWidth 12
      (((BitVec.setWidth 32 (BitVec.setWidth 8 (BitVec.ofNat 12 iu >>> 4))) <<< 4) |||
        ((BitVec.setWidth 32
          (((BitVec.setWidth 8 (BitVec.ofNat 12 iu &&& BitVec.ofNat 12 0x0F)) <<< 4) |||
            (BitVec.setWidth 8 (BitVec.ofNat 12 qu >>> 8)))) >>> 4))).toNat = iu := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_or, BitVec.toNat_ushiftRight,
      BitVec.toNat_shiftLeft, hb0, hb1]
    rw [Nat.mod_eq_of_lt (by omega : iu / 16 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : qu / 256 + iu % 16 * 16 < 2 ^ 32)]
    have hl : ((iu / 16) <<< 4) % 2 ^ 32 = (iu / 16) <<< 4 := by rw [Nat.shiftLeft_eq]; omega
    have hr : (qu / 256 + iu % 16 * 16) >>> 4 = iu % 16 := by rw [Nat.shiftRight_eq_div_pow]; omega
    rw [hl, hr, Nat.or_comm, nat_or_shiftLeft_eq_add (iu % 16) (iu / 16) 4 (by omega)]
    omega
  have hq_nat : (BitVec.setWidth 12
      ((((BitVec.setWidth 32
          (((BitVec.setWidth 8 (BitVec.ofNat 12 iu &&& BitVec.ofNat 12 0x0F)) <<< 4) |||
            (BitVec.setWidth 8 (BitVec.ofNat 12 qu >>> 8)))) &&& BitVec.ofNat 32 0x0F) <<< 8) |||
        (BitVec.setWidth 32 (BitVec.setWidth 8 (BitVec.ofNat 12 qu))))).toNat = qu := by
    simp only [BitVec.toNat_setWidth, BitVec.toNat_or, BitVec.toNat_shiftLeft,
      BitVec.toNat_and, BitVec.toNat_ofNat, hb1, hb2]
    rw [Nat.mod_eq_of_lt (by omega : 15 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : qu / 256 + iu % 16 * 16 < 2 ^ 32),
      Nat.mod_eq_of_lt (by omega : qu % 256 < 2 ^ 32), nat_and_15]
    have hlo : (qu / 256 + iu % 16 * 16) % 16 = qu / 256 := by omega
    rw [hlo]
    have hsh : ((qu / 256) <<< 8) % 2 ^ 32 = (qu / 256) <<< 8 := by rw [Nat.shiftLeft_eq]; omega
    rw [hsh, Nat.or_comm, nat_or_shiftLeft_eq_add (qu % 256) (qu / 256) 8 (by omega)]
    omega
  rw [hi_nat, hq_nat]
  exact Prod.ext (u12ToI12_i12ToU12 hi) (u12ToI12_i12ToU12 hq)

-- Interleave / Deinterleave (`complexToSplit` / `splitToComplex` in `src/dsp/convert.zig`)

/-- Deinterleave complex slice into planar `(re, im)` arrays (`convert.complexToSplit`). -/
def deinterleave {T : Type*} {N : ℕ} (x : Fin N → DspComplex T) : (Fin N → T) × (Fin N → T) :=
  (fun i => (x i).re, fun i => (x i).im)

/-- Interleave planar `(re, im)` arrays into complex slice (`convert.splitToComplex`). -/
def interleave {T : Type*} {N : ℕ} (re im : Fin N → T) : Fin N → DspComplex T :=
  fun i => ⟨re i, im i⟩

theorem interleave_deinterleave {T : Type*} {N : ℕ} (x : Fin N → DspComplex T) :
    let p := deinterleave x
    interleave p.1 p.2 = x := by
  funext i; rfl

theorem deinterleave_interleave {T : Type*} {N : ℕ} (re im : Fin N → T) :
    deinterleave (interleave re im) = (re, im) := rfl

-- Swap IQ (`convert.swapIq` / `convert.swapIqInPlace`)

/-- Swap real and imaginary components (`convert.swapIq`). -/
def swapIq {T : Type*} {N : ℕ} (x : Fin N → DspComplex T) : Fin N → DspComplex T :=
  fun i => ⟨(x i).im, (x i).re⟩

/-- SIMD deinterlace/interlace implementation of `swapIq` in `src/dsp/convert.zig`. -/
def simdSwapIq {T : Type*} {L : ℕ} (x : Fin L → DspComplex T) : Fin L → DspComplex T :=
  let (re, im) := simdDeinterlace2 (complexAsFlat x)
  flatAsComplex (simdInterlace2 im re)

theorem simdSwapIq_eq_swapIq {T : Type*} {L : ℕ} (x : Fin L → DspComplex T) :
    simdSwapIq x = swapIq x := by
  funext i
  dsimp only [simdSwapIq, swapIq]
  rw [flatAsComplex_simdInterlace2, deinterlace_complexAsFlat_fst, deinterlace_complexAsFlat_snd]

theorem swapIq_swapIq {T : Type*} {N : ℕ} (x : Fin N → DspComplex T) :
    swapIq (swapIq x) = x := by
  funext i; rfl

-- Matrix Transpose (`convert.transposeMatrix`)

/-- 2D matrix transpose (`rows × cols` → `cols × rows`). -/
def transpose2D {T : Type*} {rows cols : ℕ} (A : Fin rows → Fin cols → T) :
    Fin cols → Fin rows → T :=
  fun c r => A r c

theorem transpose2D_transpose2D {T : Type*} {rows cols : ℕ} (A : Fin rows → Fin cols → T) :
    transpose2D (transpose2D A) = A := rfl

/-- Flat row-major matrix transpose matching `convert.transposeMatrix`:
    for `src : Fin (rows * cols) → T`, `dst[c * rows + r] = src[r * cols + c]`. -/
def transposeFlat {T : Type*} (rows cols : ℕ) (src : Fin (rows * cols) → T) :
    Fin (cols * rows) → T :=
  fun idx =>
    have hrows : 0 < rows := by
      by_contra h
      have h0 : cols * rows = 0 := by
        have hr0 : rows = 0 := by omega
        rw [hr0, Nat.mul_zero]
      exact absurd idx.isLt (by omega)
    let c := idx.val / rows
    let r := idx.val % rows
    have hc : c < cols := (Nat.div_lt_iff_lt_mul hrows).mpr (by simpa [Nat.mul_comm] using idx.isLt)
    have hr : r < rows := Nat.mod_lt _ hrows
    src ⟨r * cols + c, by
      have : r * cols + c < r * cols + cols := Nat.add_lt_add_left hc _
      have : (r + 1) * cols ≤ rows * cols := Nat.mul_le_mul_right cols hr
      linarith⟩

/-- Exact involution of flat row-major matrix transpose:
    `transposeFlat cols rows (transposeFlat rows cols A) = A`. -/
theorem transposeFlat_transposeFlat {T : Type*} (rows cols : ℕ)
    (A : Fin (rows * cols) → T) :
    transposeFlat cols rows (transposeFlat rows cols A) = A := by
  funext idx
  have hrc : 0 < rows * cols := Nat.pos_of_ne_zero (by
    intro h0; exact absurd idx.isLt (by omega))
  have hrows : 0 < rows := Nat.pos_of_mul_pos_right hrc
  have hcols : 0 < cols := Nat.pos_of_mul_pos_left hrc
  dsimp only [transposeFlat]
  congr 1
  apply Fin.ext
  dsimp only
  set r := idx.val / cols
  set c := idx.val % cols
  have hr : r < rows := (Nat.div_lt_iff_lt_mul hcols).mpr (by simp [idx.isLt])
  have hdiv : (c * rows + r) / rows = c := by
    rw [Nat.mul_comm c rows, Nat.mul_add_div hrows, Nat.div_eq_of_lt hr, add_zero]
  have hmod : (c * rows + r) % rows = r := by
    rw [Nat.mul_comm c rows, Nat.mul_add_mod, Nat.mod_eq_of_lt hr]
  rw [hdiv, hmod]
  exact Nat.div_add_mod' idx.val cols

end Exact.DspCore
