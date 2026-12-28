import Mathlib.Data.BitVec
import Mathlib.Data.Fintype.Card
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.FinCases

/-!
# Formal Verification of `src/bfuse.zig` and `src/simd_kernels.zig` (`Exact.BfuseAndSimd`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying:
1. **`BinaryFuse8` Zero False-Negative Theorem (`src/bfuse.zig`)**:
   - Segment-slot disjointness & bounds (`h0 < h1 < h2 < array_length`) for `bfuseLocations`.
   - For ANY valid peeling sequence `(k_i, slot_i)` where `slot_i ∈ {h0(k_i), h1(k_i), h2(k_i)}`
     does not appear in any subsequent key's `{h0, h1, h2}`, the backward XOR-assignment
     `fp[slot_i] := fingerprint(k_i) ⊕ fp[other1] ⊕ fp[other2]` (and Zig's equivalent
     `fp[slot_i] := fingerprint(k_i) ⊕ fp[h0] ⊕ fp[h1] ⊕ fp[h2]` on a zero-initialized array)
     establishes `fp[h0(k)] ⊕ fp[h1(k)] ⊕ fp[h2(k)] = fingerprint(k)` for EVERY peeled key `k`
     (0% false negatives guaranteed).
2. **SplitMix64 Exact Bijection (`src/bfuse.zig`)**:
   - `x ↦ x ⊕ (x >>> k)` (`k > 0`), `x ↦ x * c` (odd `c`), and `x ↦ x + γ` are bijections
     on `BitVec 64`, hence `splitMix64` (Steele-Lea-Flood / Stafford Mix13) is a bijection
     on `BitVec 64`, plus verification of the golden test vector `splitMix64(0) = 0xe220a8397b1dcdaf`.
3. **`dotI8U8` Exactness & Non-Overflow (`src/simd_kernels.zig`)**:
   - 4-lane / 16-lane / 64-lane tiled accumulation equals exact mathematical `∑ w_i * x_i`.
   - Exact non-overflow bound `|∑_{i < 64} w_i * x_i| ≤ 64 * 128 * 255 = 2,088,960 < 2^31`
     (zero `i32` overflow), plus ARMv8.2 `sdot` byte-splitting exactness `x = (x & 0x7F) + (x >> 7) * 128`.
4. **`gf2AffineTransform8x8` Nibble-LUT Exact Equality (`src/simd_kernels.zig`)**:
   - For ALL 8×8 binary matrices `M : Fin 8 → BitVec 8`, ALL `c : BitVec 8`, and ALL `x : BitVec 8`:
     `(gf2MatVec M (x &&& 0x0F) ^^^ c) ^^^ gf2MatVec M (x &&& 0xF0) = gf2MatVec M x ^^^ c`
     and `gf2MatVec M (x &&& 0x0F) ^^^ (gf2MatVec M (x &&& 0xF0) ^^^ c) = gf2MatVec M x ^^^ c`.
5. **`pext64` Specification & Popcount Preservation (`src/simd_kernels.zig`)**:
   - Exact bit-extraction specification (nth set mask bit maps to rank bit; upper bits zero).
   - Popcount preservation `popcount (pext64 src mask) = popcount (src &&& mask)`.
   - Identity & zero-mask laws.
6. **SHA-256 `Ch` / `Maj` Algebraic Equivalences (`src/simd_kernels.zig`)**:
   - `Ch(e, f, g) = (e &&& f) ^^^ (~~~e &&& g) = g ^^^ (e &&& (f ^^^ g)) = (e &&& f) ||| (~~~e &&& g)`
   - `Maj(a, b, c) = (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c) = (a &&& b) ^^^ (c &&& (a ^^^ b)) = (a &&& b) ||| ((a ^^^ b) &&& c)`
   verified purely by kernel bit-level induction (zero `bv_decide`, zero `native_decide`).

## Authoritative References
- **Binary Fuse Filters**:
  T. M. Graf & D. Lemire (2022), *Binary Fuse Filters: Fast and Smaller Than Xor Filters*,
  ACM Journal of Experimental Algorithmics 27(1):Article 1.5
  (<https://doi.org/10.1145/3510449>).
- **SplitMix64 PRNG & Stafford Mix13 Finalizer**:
  G. L. Steele Jr., D. Lea & C. H. Flood (2014), *Fast Splittable Pseudorandom Number
  Generators*, OOPSLA 2014, ACM SIGPLAN Notices 49(10):453-472
  (<https://doi.org/10.1145/2660193.2660195>).
- **FIPS 180-4 SHA-256 (`Ch` and `Maj`)**:
  NIST (2015), *Secure Hash Standard (SHS)*, FIPS PUB 180-4
  (<https://doi.org/10.6028/NIST.FIPS.180-4>).
- **GFNI / AVX-512 VNNI / BMI2 (`pextq`) & ARMv8.2 DotProd (`sdot`)**:
  Intel 64 and IA-32 Architectures Software Developer's Manual
  (<https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html>);
  ARM Architecture Reference Manual for A-profile Architecture
  (<https://developer.arm.com/documentation/ddi0487/latest/>);
  V. L. Arlazarov, E. A. Dinic, M. A. Kronrod & I. A. Faradžev (1970), *On Economical
  Construction of the Transitive Closure of an Oriented Graph* (Method of Four Russians),
  Doklady Akad. Nauk SSSR 194(3):487-488.
-/

namespace Exact.BfuseAndSimd

open scoped BigOperators

/-! ## 1. `BinaryFuse8` Zero False-Negative Theorem & Slot Disjointness -/

/-- Functional update helper. -/
def slotUpdate {Slot α : Type*} [DecidableEq Slot] (t : Slot → α) (s : Slot) (v : α) : Slot → α :=
  fun x => if x = s then v else t x

/-- 3-slot hash structure with pairwise distinct slots per key (guaranteed by 3 consecutive
    segments in `bfuseLocations`). -/
structure FuseSpec (Key Slot : Type*) where
  h0 : Key → Slot
  h1 : Key → Slot
  h2 : Key → Slot
  fp : Key → BitVec 8
  h01_ne : ∀ k, h0 k ≠ h1 k
  h02_ne : ∀ k, h0 k ≠ h2 k
  h12_ne : ∀ k, h1 k ≠ h2 k

/-- Predicate stating that slot `s` is one of the 3 slots `{h0 k, h1 k, h2 k}`. -/
def FuseSpec.usesSlot {Key Slot : Type*} (F : FuseSpec Key Slot) (k : Key) (s : Slot) : Prop :=
  s = F.h0 k ∨ s = F.h1 k ∨ s = F.h2 k

/-- Valid peeling sequence: head `(k, s)` peels slot `s ∈ {h0 k, h1 k, h2 k}` which does NOT
    appear in `{h0 k', h1 k', h2 k'}` for any later-peeled key `(k', _) ∈ rest`.
    Backward assignment processes `rest` first and then sets `fp[s]` for `k`. -/
inductive ValidPeel {Key Slot : Type*} (F : FuseSpec Key Slot) : List (Key × Slot) → Prop where
  | nil : ValidPeel F []
  | cons {k : Key} {s : Slot} {rest : List (Key × Slot)} :
      F.usesSlot k s →
      (∀ p ∈ rest, ¬ F.usesSlot p.1 s) →
      ValidPeel F rest →
      ValidPeel F ((k, s) :: rest)

/-- Given `s ∈ {h0 k, h1 k, h2 k}`, compute the XOR of the other two slots in table `t`. -/
def FuseSpec.otherXor {Key Slot : Type*} [DecidableEq Slot]
    (F : FuseSpec Key Slot) (t : Slot → BitVec 8) (k : Key) (s : Slot) : BitVec 8 :=
  if s = F.h0 k then t (F.h1 k) ^^^ t (F.h2 k)
  else if s = F.h1 k then t (F.h0 k) ^^^ t (F.h2 k)
  else t (F.h0 k) ^^^ t (F.h1 k)

/-- Backward XOR-assignment matching `BinaryFuse8.build` (lines 390-401 of `src/bfuse.zig`):
    assigns `rest` first, then sets `T[s] := fp(k) ⊕ T[other1] ⊕ T[other2]`. -/
def assignFingerprints {Key Slot : Type*} [DecidableEq Slot]
    (F : FuseSpec Key Slot) (t0 : Slot → BitVec 8) : List (Key × Slot) → (Slot → BitVec 8)
  | [] => t0
  | (k, s) :: rest =>
    let t := assignFingerprints F t0 rest
    slotUpdate t s (F.fp k ^^^ F.otherXor t k s)

/-- Zig's exact backward XOR-assignment on a zero-initialized array (`@memset(out_bytes, 0)`):
    `T[s] := fp(k) ⊕ T[h0(k)] ⊕ T[h1(k)] ⊕ T[h2(k)]`. -/
def assignFingerprintsZig {Key Slot : Type*} [DecidableEq Slot]
    (F : FuseSpec Key Slot) (t0 : Slot → BitVec 8) : List (Key × Slot) → (Slot → BitVec 8)
  | [] => t0
  | (k, s) :: rest =>
    let t := assignFingerprintsZig F t0 rest
    slotUpdate t s (F.fp k ^^^ t (F.h0 k) ^^^ t (F.h1 k) ^^^ t (F.h2 k))

/-- Helper: backward assignment only modifies slots that appear as peeled slots in `peel`. -/
private theorem assignFingerprints_eq_of_not_peeled {Key Slot : Type*} [DecidableEq Slot]
    (F : FuseSpec Key Slot) (t0 : Slot → BitVec 8) (peel : List (Key × Slot)) (x : Slot)
    (hnot : ∀ p ∈ peel, p.2 ≠ x) :
    assignFingerprints F t0 peel x = t0 x := by
  induction peel with
  | nil => rfl
  | cons hd tl ih =>
    rcases hd with ⟨k, s⟩
    unfold assignFingerprints slotUpdate
    dsimp only
    have hne : x ≠ s := Ne.symm (hnot (k, s) (by simp))
    simp only [hne, ↓reduceIte]
    exact ih (fun p hp => hnot p (by simp [hp]))

/-- **`BinaryFuse8` Zero False-Negative Theorem**:
    For ANY valid peeling sequence `peel`, ANY initial table `t0`, and EVERY peeled key `(k, s) ∈ peel`,
    the backward-assigned table `T = assignFingerprints F t0 peel` satisfies:
    `T (h0 k) ⊕ T (h1 k) ⊕ T (h2 k) = fp k` (0% false negatives guaranteed)! -/
theorem bfuse_zero_false_negatives {Key Slot : Type*} [DecidableEq Slot]
    (F : FuseSpec Key Slot) (t0 : Slot → BitVec 8) {peel : List (Key × Slot)}
    (hvalid : ValidPeel F peel) :
    ∀ p ∈ peel,
      let T := assignFingerprints F t0 peel
      T (F.h0 p.1) ^^^ T (F.h1 p.1) ^^^ T (F.h2 p.1) = F.fp p.1 := by
  induction hvalid with
  | nil => intro p hp; simp at hp
  | @cons k s rest huses hdisj hrest ih =>
    intro p hp
    unfold assignFingerprints
    dsimp only
    set t := assignFingerprints F t0 rest
    set v := F.fp k ^^^ F.otherXor t k s
    rcases List.mem_cons.mp hp with rfl | hmem
    · -- Head key `(k, s)`: updating `s` establishes exact XOR equality
      have h01 := F.h01_ne k
      have h02 := F.h02_ne k
      have h12 := F.h12_ne k
      rcases huses with rfl | rfl | rfl
      · dsimp only [v, slotUpdate, FuseSpec.otherXor]
        simp only [↓reduceIte, h01.symm, h02.symm]
        apply BitVec.eq_of_getLsbD_eq; intro i _
        simp only [BitVec.getLsbD_xor]
        cases (F.fp k).getLsbD i <;> cases (t (F.h1 k)).getLsbD i <;>
          cases (t (F.h2 k)).getLsbD i <;> rfl
      · dsimp only [v, slotUpdate, FuseSpec.otherXor]
        simp only [↓reduceIte, h01, h01.symm, h12.symm]
        apply BitVec.eq_of_getLsbD_eq; intro i _
        simp only [BitVec.getLsbD_xor]
        cases (F.fp k).getLsbD i <;> cases (t (F.h0 k)).getLsbD i <;>
          cases (t (F.h2 k)).getLsbD i <;> rfl
      · dsimp only [v, slotUpdate, FuseSpec.otherXor]
        simp only [↓reduceIte, h02, h02.symm, h12, h12.symm]
        apply BitVec.eq_of_getLsbD_eq; intro i _
        simp only [BitVec.getLsbD_xor]
        cases (F.fp k).getLsbD i <;> cases (t (F.h0 k)).getLsbD i <;>
          cases (t (F.h1 k)).getLsbD i <;> rfl
    · -- Previously assigned key `p ∈ rest`: `s` is disjoint from `{h0 p.1, h1 p.1, h2 p.1}`
      have hnot_uses : ¬ F.usesSlot p.1 s := hdisj p hmem
      unfold FuseSpec.usesSlot at hnot_uses
      push Not at hnot_uses
      rcases hnot_uses with ⟨h0ne, h1ne, h2ne⟩
      unfold slotUpdate
      simp only [h0ne.symm, h1ne.symm, h2ne.symm, ↓reduceIte]
      exact ih p hmem

/-- Equivalence of Zig's zero-initialized formula `fp[s] := fp(k) ⊕ fp[h0] ⊕ fp[h1] ⊕ fp[h2]`
    with `assignFingerprints` whenever `t0 = 0`, proving `BinaryFuse8.build` has 0% false negatives. -/
theorem bfuse_zig_eq_assignFingerprints {Key Slot : Type*} [DecidableEq Slot]
    (F : FuseSpec Key Slot) {peel : List (Key × Slot)} (hvalid : ValidPeel F peel) :
    assignFingerprintsZig F (fun _ => 0#8) peel = assignFingerprints F (fun _ => 0#8) peel := by
  induction hvalid with
  | nil => rfl
  | @cons k s rest huses hdisj hrest ih =>
    unfold assignFingerprintsZig assignFingerprints
    rw [ih]
    set t := assignFingerprints F (fun _ => 0#8) rest
    have hs_zero : t s = 0#8 := by
      apply assignFingerprints_eq_of_not_peeled
      intro p hp heq
      have huses_p : F.usesSlot p.1 p.2 := by
        clear huses hdisj ih t
        induction hrest with
        | nil => simp at hp
        | cons h1 _ _ ihp =>
          rcases List.mem_cons.mp hp with rfl | hm
          · exact h1
          · exact ihp hm
      rw [heq] at huses_p
      exact hdisj p hp huses_p
    have hval_eq : F.fp k ^^^ t (F.h0 k) ^^^ t (F.h1 k) ^^^ t (F.h2 k) =
        F.fp k ^^^ F.otherXor t k s := by
      have h01 := F.h01_ne k
      have h02 := F.h02_ne k
      have h12 := F.h12_ne k
      rcases huses with rfl | rfl | rfl
      · unfold FuseSpec.otherXor
        simp only [↓reduceIte, hs_zero]
        ext i; simp
      · unfold FuseSpec.otherXor
        simp only [↓reduceIte, h01.symm, hs_zero]
        ext i; simp
      · unfold FuseSpec.otherXor
        simp only [↓reduceIte, h02.symm, h12.symm, hs_zero]
        ext i; simp
    dsimp only
    rw [hval_eq]

/-- Segment disjointness & in-bounds theorem for `bfuseLocations` (`src/bfuse.zig`):
    when `h0 < (seg_cnt - 2) * seg_len`, `seg_base = (h0 / seg_len) * seg_len`,
    `h1 = seg_base + seg_len + o1`, `h2 = seg_base + 2 * seg_len + o2` with `o1, o2 < seg_len`,
    we ALWAYS have `h0 < h1 ∧ h1 < h2 ∧ h2 < seg_cnt * seg_len`! -/
theorem bfuseLocations_disjoint_and_in_bounds {seg_len seg_cnt h0 o1 o2 : ℕ}
    (hlen : 0 < seg_len) (hcnt : 3 ≤ seg_cnt)
    (hh0 : h0 < (seg_cnt - 2) * seg_len) (ho1 : o1 < seg_len) (ho2 : o2 < seg_len) :
    let seg_base := (h0 / seg_len) * seg_len
    let h1 := seg_base + seg_len + o1
    let h2 := seg_base + 2 * seg_len + o2
    h0 < h1 ∧ h1 < h2 ∧ h2 < seg_cnt * seg_len := by
  dsimp only
  have hdiv : h0 = (h0 / seg_len) * seg_len + h0 % seg_len := by
    have := Nat.mod_add_div h0 seg_len; linarith
  have hmod : h0 % seg_len < seg_len := Nat.mod_lt h0 hlen
  have hq : h0 / seg_len < seg_cnt - 2 := Nat.div_lt_of_lt_mul (by linarith)
  have hq_le : h0 / seg_len + 3 ≤ seg_cnt := by omega
  have hmul_le : (h0 / seg_len + 3) * seg_len ≤ seg_cnt * seg_len :=
    Nat.mul_le_mul_right seg_len hq_le
  refine ⟨by omega, by omega, ?_⟩
  nlinarith

/-! ## 2. SplitMix64 Exact Bijection on `BitVec 64` -/

/-- Right XOR-shift step `x ↦ x ⊕ (x >>> k)` on `BitVec 64`. -/
def xorshiftR (k : ℕ) (x : BitVec 64) : BitVec 64 :=
  x ^^^ (x >>> k)

/-- Constant multiplication `x ↦ x * c` on `BitVec 64`. -/
def mulConst64 (c : BitVec 64) (x : BitVec 64) : BitVec 64 :=
  x * c

/-- Weyl constant addition `x ↦ x + γ` on `BitVec 64`. -/
def addConst64 (γ : BitVec 64) (x : BitVec 64) : BitVec 64 :=
  x + γ

/-- Exact SplitMix64 finalizer (Steele, Lea & Flood 2014 / Stafford Mix13) matching
    `splitMix64` in `src/bfuse.zig`. -/
def splitMix64 (x : BitVec 64) : BitVec 64 :=
  let z0 := addConst64 0x9e3779b97f4a7c15#64 x
  let z1 := mulConst64 0xbf58476d1ce4e5b9#64 (xorshiftR 30 z0)
  let z2 := mulConst64 0x94d049bb133111eb#64 (xorshiftR 27 z1)
  xorshiftR 31 z2

/-- Golden test vector matching `src/bfuse.zig` line 417 (`splitMix64(0) == 0xe220a8397b1dcdaf`). -/
theorem splitMix64_zero_golden :
    splitMix64 0#64 = 0xe220a8397b1dcdaf#64 := by
  decide

/-- Key algebraic squaring law for right XOR-shift:
    `xorshiftR k (xorshiftR k x) = xorshiftR (2 * k) x`. -/
private theorem xorshiftR_twice (k : ℕ) (x : BitVec 64) :
    xorshiftR k (xorshiftR k x) = xorshiftR (2 * k) x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold xorshiftR
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]
  have h2k : k + (k + i) = 2 * k + i := by omega
  rw [h2k]
  cases x.getLsbD i <;> cases x.getLsbD (k + i) <;> cases x.getLsbD (2 * k + i) <;> rfl

/-- Explicit 6-stage inverse of `xorshiftR k` on `BitVec 64` for any `k > 0`. -/
private def xorshiftRInv (k : ℕ) (y : BitVec 64) : BitVec 64 :=
  xorshiftR (32 * k) (xorshiftR (16 * k) (xorshiftR (8 * k)
    (xorshiftR (4 * k) (xorshiftR (2 * k) (xorshiftR k y)))))

private theorem xorshiftR_ge64 {m : ℕ} (hm : 64 ≤ m) (x : BitVec 64) :
    xorshiftR m x = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold xorshiftR
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]
  have h0 : x.getLsbD (m + i) = false := by
    rw [BitVec.getLsbD_eq_getElem?_getD, BitVec.getElem?_eq_none (by omega)]
    rfl
  rw [h0, Bool.xor_false]

private theorem xorshiftR_comm (a b : ℕ) (x : BitVec 64) :
    xorshiftR a (xorshiftR b x) = xorshiftR b (xorshiftR a x) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold xorshiftR
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ushiftRight]
  have hab : b + (a + i) = a + (b + i) := by omega
  rw [hab]
  cases x.getLsbD i <;> cases x.getLsbD (a + i) <;>
    cases x.getLsbD (b + i) <;> cases x.getLsbD (a + (b + i)) <;> rfl

/-- For ANY positive shift `k > 0`, `x ↦ x ⊕ (x >>> k)` is a bijection on `BitVec 64`. -/
theorem xorshiftR_bijective {k : ℕ} (hk : 0 < k) :
    Function.Bijective (xorshiftR k) := by
  have hleft : ∀ x, xorshiftRInv k (xorshiftR k x) = x := by
    intro x
    unfold xorshiftRInv
    rw [xorshiftR_twice k, xorshiftR_twice (2 * k),
        show 2 * (2 * k) = 4 * k by ring, xorshiftR_twice (4 * k),
        show 2 * (4 * k) = 8 * k by ring, xorshiftR_twice (8 * k),
        show 2 * (8 * k) = 16 * k by ring, xorshiftR_twice (16 * k),
        show 2 * (16 * k) = 32 * k by ring, xorshiftR_twice (32 * k)]
    exact xorshiftR_ge64 (by omega) x
  have hright : ∀ y, xorshiftR k (xorshiftRInv k y) = y := by
    intro y
    have hswap : xorshiftR k (xorshiftRInv k y) = xorshiftRInv k (xorshiftR k y) := by
      unfold xorshiftRInv
      rw [xorshiftR_comm k (32 * k), xorshiftR_comm k (16 * k),
          xorshiftR_comm k (8 * k), xorshiftR_comm k (4 * k),
          xorshiftR_comm k (2 * k)]
    rw [hswap, hleft y]
  exact Function.bijective_iff_has_inverse.mpr ⟨xorshiftRInv k, hleft, hright⟩

/-- For ANY odd 64-bit constant `c` (`c.toNat % 2 = 1`), `x ↦ x * c` is a bijection on `BitVec 64`. -/
theorem mulConst64_bijective {c : BitVec 64} (hodd : c.toNat % 2 = 1) :
    Function.Bijective (mulConst64 c) := by
  have hcop : Nat.Coprime c.toNat (2 ^ 64) := by
    apply Nat.Coprime.pow_right
    rw [Nat.coprime_comm]
    exact Nat.Coprime.symm (Nat.coprime_two_right.mpr (Nat.odd_iff.mpr hodd))
  rcases Nat.exists_mul_mod_eq_one_of_coprime hcop (by norm_num : 1 < 2 ^ 64) with ⟨inv, _, hinv⟩
  set cInv : BitVec 64 := BitVec.ofNat 64 inv
  have hmul1 : c * cInv = (1 : BitVec 64) := by
    apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_mul, BitVec.toNat_ofNat, cInv]
    rw [Nat.mul_mod_mod, hinv]
    norm_num
  refine ⟨?_, ?_⟩
  · intro x y hxy
    have h1 : x * c * cInv = y * c * cInv := congrArg (· * cInv) hxy
    rw [mul_assoc, mul_assoc, hmul1, mul_one, mul_one] at h1
    exact h1
  · intro y
    refine ⟨y * cInv, ?_⟩
    unfold mulConst64
    rw [mul_assoc, mul_comm cInv c, hmul1, mul_one]

/-- For ANY `γ : BitVec 64`, `x ↦ x + γ` is a bijection on `BitVec 64`. -/
theorem addConst64_bijective (γ : BitVec 64) :
    Function.Bijective (addConst64 γ) := by
  refine ⟨?_, ?_⟩
  · intro x y hxy
    unfold addConst64 at hxy
    have h1 := congrArg (· - γ) hxy
    simpa [add_sub_cancel_right] using h1
  · intro y
    refine ⟨y - γ, ?_⟩
    unfold addConst64
    exact sub_add_cancel y γ

/-- **SplitMix64 Exact Bijection Theorem**:
    `splitMix64 : BitVec 64 → BitVec 64` is a bijection on all `2^64` 64-bit words. -/
theorem splitMix64_bijective : Function.Bijective splitMix64 := by
  have hcomp : splitMix64 =
      (xorshiftR 31) ∘
      (mulConst64 0x94d049bb133111eb#64) ∘
      (xorshiftR 27) ∘
      (mulConst64 0xbf58476d1ce4e5b9#64) ∘
      (xorshiftR 30) ∘
      (addConst64 0x9e3779b97f4a7c15#64) := rfl
  rw [hcomp]
  exact (xorshiftR_bijective (by norm_num)).comp
    ((mulConst64_bijective (by decide)).comp
      ((xorshiftR_bijective (by norm_num)).comp
        ((mulConst64_bijective (by decide)).comp
          ((xorshiftR_bijective (by norm_num)).comp
            (addConst64_bijective _)))))

/-! ## 3. `dotI8U8` Exactness & Non-Overflow (`src/simd_kernels.zig`) -/

/-- Termwise bound for signed `i8` (`[-128, 127]`) times unsigned `u8` (`[0, 255]`). -/
theorem dotI8U8_term_bound {w x : ℤ} (hw : -128 ≤ w ∧ w ≤ 127) (hx : 0 ≤ x ∧ x ≤ 255) :
    |w * x| ≤ 128 * 255 := by
  rw [abs_mul, abs_of_nonneg hx.1]
  have habs_w : |w| ≤ 128 := abs_le.mpr ⟨by omega, by omega⟩
  nlinarith

/-- **64-Lane `dotI8U8` Non-Overflow Theorem**:
    For ANY 64 signed `i8` weights `w` and unsigned `u8` activations `x`,
    `|∑_{i < 64} w_i * x_i| ≤ 64 * 128 * 255 = 2,088,960 < 2^31` (zero signed `i32` overflow). -/
theorem dotI8U8_64_no_overflow (w x : Fin 64 → ℤ)
    (hw : ∀ i, -128 ≤ w i ∧ w i ≤ 127) (hx : ∀ i, 0 ≤ x i ∧ x i ≤ 255) :
    |∑ i : Fin 64, w i * x i| ≤ 64 * 128 * 255 ∧
    |∑ i : Fin 64, w i * x i| < 2 ^ 31 := by
  have h1 : |∑ i : Fin 64, w i * x i| ≤ ∑ i : Fin 64, |w i * x i| :=
    Finset.abs_sum_le_sum_abs _ _
  have h2 : ∑ i : Fin 64, |w i * x i| ≤ ∑ _i : Fin 64, (128 * 255 : ℤ) :=
    Finset.sum_le_sum (fun i _ => dotI8U8_term_bound (hw i) (hx i))
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h2
  have h2' : ∑ i : Fin 64, |w i * x i| ≤ 64 * 128 * 255 := by
    have : (64 : ℕ) * (128 * 255 : ℤ) = 64 * 128 * 255 := by norm_num
    linarith
  have hbound : |∑ i : Fin 64, w i * x i| ≤ 64 * 128 * 255 := le_trans h1 h2'
  exact ⟨hbound, by linarith⟩

/-- **4-Lane × 16-Group Tiled Accumulation Exactness** (matching `dotI8U8Simd` & `vpdpbusd`
    64-byte block structure in `src/simd_kernels.zig`):
    summing 16 groups of 4 lanes equals the exact scalar dot product `∑_{i < 64} w_i * x_i`. -/
theorem dotI8U8_tiled_64_eq (w x : Fin 64 → ℤ) :
    (∑ g : Fin 16, ∑ k : Fin 4,
      w ⟨g.val * 4 + k.val, by omega⟩ * x ⟨g.val * 4 + k.val, by omega⟩) =
    ∑ i : Fin 64, w i * x i := by
  let e : Fin 16 × Fin 4 ≃ Fin 64 := {
    toFun := fun p => ⟨p.1.val * 4 + p.2.val, by omega⟩
    invFun := fun i => (⟨i.val / 4, by omega⟩, ⟨i.val % 4, by omega⟩)
    left_inv := fun ⟨g, k⟩ => by
      apply Prod.ext <;> ext <;> dsimp only <;> omega
    right_inv := fun i => by
      ext; dsimp only; omega
  }
  rw [← Fintype.sum_prod_type']
  exact Fintype.sum_equiv e _ _ (fun _ => rfl)

/-- **ARMv8.2 `sdot` Exact Unsigned Byte Split Identity** (`src/simd_kernels.zig` lines 173-194):
    for every `u8` value `0 ≤ x < 256`, `x = (x % 128) + (x / 128) * 128` with both
    `x % 128 ≤ 127` and `x / 128 ≤ 1` non-negative signed `i8` values. -/
theorem dotI8U8_arm_sdot_split_exact {x : ℕ} (hx : x < 256) :
    (x % 128) + (x / 128) * 128 = x ∧ x % 128 ≤ 127 ∧ x / 128 ≤ 1 := by
  omega

/-! ## 4. `gf2AffineTransform8x8` Nibble-LUT Exact Equality (`src/simd_kernels.zig`) -/

/-- Exact bit-parity (XOR-popcount mod 2) of an 8-bit vector. -/
def bitParity8 (v : BitVec 8) : Bool :=
  (List.range 8).foldl (fun acc i => xor acc (v.getLsbD i)) false

/-- Helper: `foldl xor` distributes over pointwise `xor`. -/
private theorem foldl_xor_init (l : List ℕ) (f : ℕ → Bool) (a b : Bool) :
    l.foldl (fun acc i => xor acc (f i)) (xor a b) =
      xor a (l.foldl (fun acc i => xor acc (f i)) b) := by
  induction l generalizing a b with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons]
    have hassoc : xor (xor a b) (f x) = xor a (xor b (f x)) := by
      cases a <;> cases b <;> cases f x <;> rfl
    rw [hassoc, ih]

private theorem foldl_xor_pointwise (l : List ℕ) (f g : ℕ → Bool) :
    l.foldl (fun acc i => xor acc (xor (f i) (g i))) false =
      xor (l.foldl (fun acc i => xor acc (f i)) false)
          (l.foldl (fun acc i => xor acc (g i)) false) := by
  induction l with
  | nil => rfl
  | cons x xs ih =>
    simp only [List.foldl_cons, Bool.false_xor]
    have h1 : xs.foldl (fun acc i => xor acc (xor (f i) (g i))) (xor (f x) (g x)) =
        xor (f x) (xor (g x) (xs.foldl (fun acc i => xor acc (xor (f i) (g i))) false)) := by
      rw [foldl_xor_init, ← Bool.xor_false (g x), foldl_xor_init]
      simp
    have h2 : xs.foldl (fun acc i => xor acc (f i)) (f x) =
        xor (f x) (xs.foldl (fun acc i => xor acc (f i)) false) := by
      conv_lhs => rw [← Bool.xor_false (f x)]
      exact foldl_xor_init xs f (f x) false
    have h3 : xs.foldl (fun acc i => xor acc (g i)) (g x) =
        xor (g x) (xs.foldl (fun acc i => xor acc (g i)) false) := by
      conv_lhs => rw [← Bool.xor_false (g x)]
      exact foldl_xor_init xs g (g x) false
    rw [h1, ih, h2, h3]
    cases f x <;> cases g x <;>
      cases xs.foldl (fun acc i => xor acc (f i)) false <;>
      cases xs.foldl (fun acc i => xor acc (g i)) false <;> rfl

/-- `bitParity8` is linear over GF(2) XOR: `bitParity8 (a ^^^ b) = bitParity8 a ⊕ bitParity8 b`. -/
theorem bitParity8_xor (a b : BitVec 8) :
    bitParity8 (a ^^^ b) = xor (bitParity8 a) (bitParity8 b) := by
  unfold bitParity8
  have hfun : (fun acc i => xor acc ((a ^^^ b).getLsbD i)) =
      (fun acc i => xor acc (xor (a.getLsbD i) (b.getLsbD i))) := by
    funext acc i; rw [BitVec.getLsbD_xor]
  rw [hfun]
  exact foldl_xor_pointwise (List.range 8) (fun i => a.getLsbD i) (fun i => b.getLsbD i)

/-- Helper building an 8-bit `BitVec 8` from a bit predicate `f : Fin 8 → Bool`
    (matching Zig's `inline for (0..8) |r| { y |= bit(r) << r }`). -/
def ofBits8 (f : Fin 8 → Bool) : BitVec 8 :=
  BitVec.ofNat 8 (∑ r : Fin 8, if f r then 2 ^ r.val else 0)

/-- Exact bit extraction from `ofBits8`. -/
private theorem ofBits8_getLsbD (f : Fin 8 → Bool) (i : ℕ) (hi : i < 8) :
    (ofBits8 f).getLsbD i = f ⟨i, hi⟩ := by
  unfold ofBits8
  rw [BitVec.getLsbD_ofNat]
  simp only [hi, decide_true, Bool.true_and]
  -- Split sum into `< i`, `= i`, and `> i`
  have hdecomp : ∀ n ≤ 8,
      (∑ r ∈ Finset.range n, if h : r < 8 then (if f ⟨r, h⟩ then 2 ^ r else 0) else 0) / 2 ^ i % 2 =
      if i < n then (if f ⟨i, hi⟩ then 1 else 0) else 0 := by
    intro n
    induction n with
    | zero => intro _; simp
    | succ n ih =>
      intro hn
      rw [Finset.sum_range_succ]
      have hprev := ih (by omega)
      have hterm_lt : n < 8 := by omega
      simp only [hterm_lt, ↓reduceDIte]
      by_cases hni : n < i
      · -- Adding a term `≤ 2^n` with all terms `< 2^i` keeps the sum `< 2^i`
        have hlt_sum : (∑ r ∈ Finset.range (n + 1),
            if h : r < 8 then (if f ⟨r, h⟩ then 2 ^ r else 0) else 0) < 2 ^ i := by
          have hbound : ∀ m, (∑ r ∈ Finset.range m,
              if h : r < 8 then (if f ⟨r, h⟩ then 2 ^ r else 0) else 0) < 2 ^ m := by
            intro m
            induction m with
            | zero => simp
            | succ m ihm =>
              rw [Finset.sum_range_succ, pow_succ]
              split_ifs <;> omega
          exact lt_of_lt_of_le (hbound (n + 1)) (Nat.pow_le_pow_right (by norm_num) (by omega))
        rw [Finset.sum_range_succ] at hlt_sum
        simp only [hterm_lt, ↓reduceDIte] at hlt_sum
        rw [Nat.div_eq_of_lt hlt_sum]
        have hnot : ¬ i < n + 1 := by omega
        simp [hnot]
      · by_cases hneq : n = i
        · subst hneq
          have hlt_prev : (∑ r ∈ Finset.range n,
              if h : r < 8 then (if f ⟨r, h⟩ then 2 ^ r else 0) else 0) < 2 ^ n := by
            have hbound : ∀ m, (∑ r ∈ Finset.range m,
                if h : r < 8 then (if f ⟨r, h⟩ then 2 ^ r else 0) else 0) < 2 ^ m := by
              intro m
              induction m with
              | zero => simp
              | succ m ihm =>
                rw [Finset.sum_range_succ, pow_succ]
                split_ifs <;> omega
            exact hbound n
          cases hf : f ⟨n, hi⟩
          · simp [Nat.div_eq_of_lt hlt_prev]
          · simp only [↓reduceIte, Nat.lt_succ_self]
            rw [Nat.add_div_right _ (by positivity), Nat.div_eq_of_lt hlt_prev]
        · have hgt : i < n := by omega
          have hdvd : 2 ^ i ∣ (if f ⟨n, hterm_lt⟩ then 2 ^ n else 0) := by
            split_ifs
            · exact pow_dvd_pow 2 (le_of_lt hgt)
            · exact dvd_zero _
          have heven : ((if f ⟨n, hterm_lt⟩ then 2 ^ n else 0) / 2 ^ i) % 2 = 0 := by
            split_ifs
            · rw [Nat.pow_div (le_of_lt hgt) (by positivity)]
              have h1 : 1 ≤ n - i := by omega
              rw [← Nat.sub_add_cancel h1, pow_succ]; omega
            · simp
          rw [Nat.add_div_of_dvd_left hdvd, Nat.add_mod, heven, Nat.add_zero, Nat.mod_mod, hprev]
          simp [hgt, show i < n + 1 by omega]
  have hsum_eq : (∑ r : Fin 8, if f r then 2 ^ r.val else 0) =
      ∑ r ∈ Finset.range 8, if h : r < 8 then (if f ⟨r, h⟩ then 2 ^ r else 0) else 0 := by
    rw [← Fin.sum_univ_eq_sum_range]
    apply Finset.sum_congr rfl
    intro r _
    simp [r.isLt]
  rw [hsum_eq, Nat.testBit_eq_decide_div_mod_eq, hdecomp 8 (le_refl 8)]
  simp only [hi, ↓reduceIte]
  cases f ⟨i, hi⟩ <;> rfl

/-- 8×8 GF(2) matrix-vector product `y.bit[r] = parity(M[r] & x)` matching `gf2AffineTransform8x8`
    in `src/simd_kernels.zig`. -/
def gf2MatVec (M : Fin 8 → BitVec 8) (x : BitVec 8) : BitVec 8 :=
  ofBits8 (fun r => bitParity8 (M r &&& x))

/-- Linearity of `gf2MatVec M` over GF(2): `M(a ⊕ b) = M(a) ⊕ M(b)`. -/
theorem gf2MatVec_xor (M : Fin 8 → BitVec 8) (a b : BitVec 8) :
    gf2MatVec M (a ^^^ b) = gf2MatVec M a ^^^ gf2MatVec M b := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold gf2MatVec
  rw [BitVec.getLsbD_xor, ofBits8_getLsbD _ i hi, ofBits8_getLsbD _ i hi, ofBits8_getLsbD _ i hi]
  have hand : M ⟨i, hi⟩ &&& (a ^^^ b) = (M ⟨i, hi⟩ &&& a) ^^^ (M ⟨i, hi⟩ &&& b) := by
    apply BitVec.eq_of_getLsbD_eq
    intro j _
    simp only [BitVec.getLsbD_and, BitVec.getLsbD_xor]
    cases (M ⟨i, hi⟩).getLsbD j <;> cases a.getLsbD j <;> cases b.getLsbD j <;> rfl
  rw [hand, bitParity8_xor]

/-- Exact byte nibble decomposition: `(x &&& 0x0F) ^^^ (x &&& 0xF0) = x` for all `x : BitVec 8`. -/
theorem byte_nibble_split (x : BitVec 8) :
    (x &&& 0x0F#8) ^^^ (x &&& 0xF0#8) = x := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and]
  have hmask : ∀ j : Fin 8,
      ((0x0F#8 : BitVec 8).getLsbD j.val = true ∧ (0xF0#8 : BitVec 8).getLsbD j.val = false) ∨
      ((0x0F#8 : BitVec 8).getLsbD j.val = false ∧ (0xF0#8 : BitVec 8).getLsbD j.val = true) := by
    intro j; fin_cases j <;> decide
  rcases hmask ⟨i, hi⟩ with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · simp [h1, h2]
  · simp [h1, h2]

/-- **`gf2AffineTransform8x8` Nibble-LUT Exact Equality Theorem**:
    For ALL 8×8 binary matrices `M : Fin 8 → BitVec 8`, ALL `c : BitVec 8`, and ALL `x : BitVec 8`,
    `(gf2MatVec M (x &&& 0x0F) ^^^ c) ^^^ gf2MatVec M (x &&& 0xF0) = gf2MatVec M x ^^^ c`. -/
theorem gf2Affine_nibble_lut_eq (M : Fin 8 → BitVec 8) (c x : BitVec 8) :
    (gf2MatVec M (x &&& 0x0F#8) ^^^ c) ^^^ gf2MatVec M (x &&& 0xF0#8) =
      gf2MatVec M x ^^^ c := by
  have hlin := gf2MatVec_xor M (x &&& 0x0F#8) (x &&& 0xF0#8)
  rw [byte_nibble_split] at hlin
  rw [hlin]
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases (gf2MatVec M (x &&& 0x0F#8)).getLsbD i <;>
  cases (gf2MatVec M (x &&& 0xF0#8)).getLsbD i <;>
  cases c.getLsbD i <;> rfl

/-- Exact equality matching `buildGf2NibbleLuts` in `src/simd_kernels.zig` (where `luts.hi`
    absorbs `xor_const`):
    `gf2MatVec M (x &&& 0x0F) ^^^ (gf2MatVec M (x &&& 0xF0) ^^^ c) = gf2MatVec M x ^^^ c`. -/
theorem gf2Affine_zig_lut_eq (M : Fin 8 → BitVec 8) (c x : BitVec 8) :
    gf2MatVec M (x &&& 0x0F#8) ^^^ (gf2MatVec M (x &&& 0xF0#8) ^^^ c) =
      gf2MatVec M x ^^^ c := by
  have h := gf2Affine_nibble_lut_eq M c x
  rw [← h]
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  simp only [BitVec.getLsbD_xor]
  cases (gf2MatVec M (x &&& 0x0F#8)).getLsbD i <;>
  cases (gf2MatVec M (x &&& 0xF0#8)).getLsbD i <;>
  cases c.getLsbD i <;> rfl

/-! ## 5. `pext64` Specification & Popcount Preservation (`src/simd_kernels.zig`) -/

/-- Exact bit-level popcount of a `w`-bit vector `v`. -/
def bvPopcount {w : ℕ} (v : BitVec w) : ℕ :=
  ∑ i : Fin w, if v.getLsbD i.val then 1 else 0

/-- Number of set bits of `mask` strictly below bit position `k` (the destination output bit index
    of bit `k` under BMI2 `pext`). -/
def maskRank {w : ℕ} (mask : BitVec w) (k : ℕ) : ℕ :=
  ∑ i ∈ Finset.range k, if mask.getLsbD i then 1 else 0

/-- Bitwise specification of parallel bit extract `pext`:
    scans bit positions `0, 1, ..., k - 1`, placing `src.getLsbD i` at output bit `maskRank mask i`
    whenever `mask.getLsbD i = true`. -/
def pextPrefix {w : ℕ} (src mask : BitVec w) : ℕ → BitVec w
  | 0 => 0
  | k + 1 =>
    let prev := pextPrefix src mask k
    if mask.getLsbD k && src.getLsbD k then
      prev ||| (1#w <<< maskRank mask k)
    else
      prev

/-- Full `w`-bit parallel bit extract (`pext64` when `w = 64`), matching `pext64Portable` /
    BMI2 `pextq` in `src/simd_kernels.zig`. -/
def pext {w : ℕ} (src mask : BitVec w) : BitVec w :=
  pextPrefix src mask w

/-- Specialized 64-bit `pext64` matching `src/simd_kernels.zig`. -/
def pext64 (src mask : BitVec 64) : BitVec 64 :=
  pext src mask

/-- `maskRank` is monotone and bounded by `k`. -/
private theorem maskRank_le (w : ℕ) (mask : BitVec w) (k : ℕ) : maskRank mask k ≤ k := by
  unfold maskRank
  calc ∑ i ∈ Finset.range k, (if mask.getLsbD i then 1 else 0)
      ≤ ∑ _i ∈ Finset.range k, 1 := Finset.sum_le_sum (fun i _ => by split_ifs <;> omega)
    _ = k := by simp

private theorem maskRank_mono {w : ℕ} (mask : BitVec w) {a b : ℕ} (hab : a ≤ b) :
    maskRank mask a ≤ maskRank mask b := by
  unfold maskRank
  exact Finset.sum_le_sum_of_subset (Finset.range_mono hab)

private theorem maskRank_lt_of_bit {w : ℕ} (mask : BitVec w) {a b : ℕ} (hab : a < b)
    (ha : mask.getLsbD a = true) :
    maskRank mask a < maskRank mask b := by
  have h1 : maskRank mask (a + 1) = maskRank mask a + 1 := by
    unfold maskRank; rw [Finset.sum_range_succ, ha]; simp
  have h2 := maskRank_mono mask (show a + 1 ≤ b by omega)
  omega

private theorem testBit_one_ne_zero {d : ℕ} (hd : d ≠ 0) : Nat.testBit 1 d = false := by
  cases d with
  | zero => exact absurd rfl hd
  | succ d => simp [Nat.testBit_succ]

/-- Helper: every bit of `pextPrefix src mask k` at position `j ≥ maskRank mask k` is `false`. -/
private theorem pextPrefix_getLsbD_ge {w : ℕ} (src mask : BitVec w) (k : ℕ) :
    ∀ j, maskRank mask k ≤ j → (pextPrefix src mask k).getLsbD j = false := by
  induction k with
  | zero =>
    intro j _
    simp [pextPrefix]
  | succ k ih =>
    intro j hj
    unfold pextPrefix
    dsimp only
    have hstep : maskRank mask (k + 1) = maskRank mask k + if mask.getLsbD k then 1 else 0 := by
      unfold maskRank; rw [Finset.sum_range_succ]
    split_ifs with hms
    · have hm : mask.getLsbD k = true := (Bool.and_eq_true _ _).mp hms |>.1
      have hgt : maskRank mask k < j := by rw [hstep, hm] at hj; simp at hj; omega
      rw [BitVec.getLsbD_or, ih j (by omega)]
      simp only [Bool.false_or, BitVec.getLsbD_shiftLeft]
      by_cases hjw : j < w
      · have hne : j - maskRank mask k ≠ 0 := by omega
        have h1 : (1#w).getLsbD (j - maskRank mask k) = false := by
          rw [BitVec.getLsbD_ofNat, testBit_one_ne_zero hne, Bool.and_false]
        simp [hjw, h1]
      · simp [hjw]
    · have hle : maskRank mask k ≤ j := by
        have := maskRank_mono mask (Nat.le_succ k); omega
      exact ih j hle

/-- Helper: exact bit characterization of `pextPrefix src mask k`:
    for every `i < k` with `mask.getLsbD i = true`, bit `maskRank mask i` equals `src.getLsbD i`. -/
private theorem pextPrefix_spec_bit {w : ℕ} (src mask : BitVec w) (k : ℕ) (hkw : k ≤ w) :
    ∀ i < k, mask.getLsbD i = true →
      (pextPrefix src mask k).getLsbD (maskRank mask i) = src.getLsbD i := by
  induction k with
  | zero => intro i hi; omega
  | succ k ih =>
    intro i hi hmi
    unfold pextPrefix
    dsimp only
    by_cases hik : i < k
    · have hrank_lt : maskRank mask i < maskRank mask k := maskRank_lt_of_bit mask hik hmi
      split_ifs with hms
      · rw [BitVec.getLsbD_or, ih (by omega) i hik hmi]
        simp only [BitVec.getLsbD_shiftLeft]
        have hnot : ¬ (maskRank mask k ≤ maskRank mask i) := by omega
        simp [hnot]
      · exact ih (by omega) i hik hmi
    · have hieq : i = k := by omega
      subst hieq
      have hrank_lt_w : maskRank mask i < w := by
        have := maskRank_le w mask i; omega
      have hprev_false : (pextPrefix src mask i).getLsbD (maskRank mask i) = false :=
        pextPrefix_getLsbD_ge src mask i (maskRank mask i) (le_refl _)
      split_ifs with hms
      · have hs : src.getLsbD i = true := (Bool.and_eq_true _ _).mp hms |>.2
        rw [BitVec.getLsbD_or, hprev_false, hs]
        simp only [Bool.false_or, BitVec.getLsbD_shiftLeft, hrank_lt_w, Nat.sub_self,
          decide_true, Bool.true_and]
        rw [BitVec.getLsbD_ofNat]
        simp [show 0 < w by omega]
      · have hs : src.getLsbD i = false := by
          cases h : src.getLsbD i
          · rfl
          · exfalso; exact hms (by simp [hmi, h])
        rw [hprev_false, hs]

/-- **`pext` Bit-Position Specification Theorem**:
    For every bit position `i < w` where `mask.getLsbD i = true`,
    `(pext src mask).getLsbD (maskRank mask i) = src.getLsbD i`, and every bit at position
    `j ≥ bvPopcount mask` is `false`. -/
theorem pext_spec {w : ℕ} (src mask : BitVec w) :
    (∀ i < w, mask.getLsbD i = true → (pext src mask).getLsbD (maskRank mask i) = src.getLsbD i) ∧
    (∀ j, bvPopcount mask ≤ j → (pext src mask).getLsbD j = false) := by
  have hrank_eq : maskRank mask w = bvPopcount mask := by
    unfold maskRank bvPopcount
    exact (Fin.sum_univ_eq_sum_range (fun i => if mask.getLsbD i then 1 else 0) w).symm
  refine ⟨pextPrefix_spec_bit src mask w (le_refl w), ?_⟩
  intro j hj
  rw [← hrank_eq] at hj
  exact pextPrefix_getLsbD_ge src mask w j hj

/-- **`pext` Popcount Preservation Theorem**:
    `bvPopcount (pext src mask) = bvPopcount (src &&& mask)` for all bit widths `w` (in particular `w = 64`). -/
theorem pext_popcount_eq {w : ℕ} (src mask : BitVec w) :
    bvPopcount (pext src mask) = bvPopcount (src &&& mask) := by
  -- Prove by induction on `k ≤ w`: `bvPopcount (pextPrefix src mask k) = ∑ i ∈ range k, if (mask &&& src).bit i then 1 else 0`
  suffices ∀ k ≤ w,
      bvPopcount (pextPrefix src mask k) =
      ∑ i ∈ Finset.range k, if (src &&& mask).getLsbD i then 1 else 0 by
    rw [pext, this w (le_refl w)]
    unfold bvPopcount
    exact (Fin.sum_univ_eq_sum_range (fun i => if (src &&& mask).getLsbD i then 1 else 0) w).symm
  intro k
  induction k with
  | zero =>
    intro _
    simp [pextPrefix, bvPopcount]
  | succ k ih =>
    intro hkw
    rw [Finset.sum_range_succ]
    unfold pextPrefix
    dsimp only
    have hprev := ih (by omega)
    by_cases hms : (mask.getLsbD k && src.getLsbD k) = true
    · simp only [hms, ↓reduceIte]
      have hm : mask.getLsbD k = true := (Bool.and_eq_true _ _).mp hms |>.1
      have hs : src.getLsbD k = true := (Bool.and_eq_true _ _).mp hms |>.2
      have hand : (src &&& mask).getLsbD k = true := by simp [BitVec.getLsbD_and, hs, hm]
      simp only [hand, ↓reduceIte]
      rw [← hprev]
      set r := maskRank mask k
      have hr_lt : r < w := by have := maskRank_le w mask k; omega
      set rFin : Fin w := ⟨r, hr_lt⟩
      unfold bvPopcount
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ rFin)]
      conv_rhs => rw [← Finset.add_sum_erase _ _ (Finset.mem_univ rFin)]
      have hprev_r : (pextPrefix src mask k).getLsbD r = false :=
        pextPrefix_getLsbD_ge src mask k r (le_refl r)
      have hnew_r : (pextPrefix src mask k ||| 1#w <<< r).getLsbD r = true := by
        rw [BitVec.getLsbD_or, hprev_r]
        simp only [Bool.false_or, BitVec.getLsbD_shiftLeft, hr_lt, Nat.sub_self,
          decide_true, Bool.true_and]
        rw [BitVec.getLsbD_ofNat]
        simp [show 0 < w by omega]
      have hrest : ∑ x ∈ Finset.univ.erase rFin,
          (if (pextPrefix src mask k ||| 1#w <<< r).getLsbD x.val then 1 else 0) =
          ∑ x ∈ Finset.univ.erase rFin, (if (pextPrefix src mask k).getLsbD x.val then 1 else 0) := by
        apply Finset.sum_congr rfl
        intro x hx
        have hne : x.val ≠ r := by intro h; exact (Finset.mem_erase.mp hx).1 (Fin.ext h)
        have hbit : (1#w <<< r).getLsbD x.val = false := by
          rw [BitVec.getLsbD_shiftLeft]
          by_cases hle : r ≤ x.val
          · have hsub_ne : x.val - r ≠ 0 := by omega
            have h1 : (1#w).getLsbD (x.val - r) = false := by
              rw [BitVec.getLsbD_ofNat, testBit_one_ne_zero hsub_ne, Bool.and_false]
            simp [x.isLt, h1]
          · simp [hle]
        rw [BitVec.getLsbD_or, hbit, Bool.or_false]
      rw [hrest]
      change (if (pextPrefix src mask k ||| 1#w <<< r).getLsbD r then 1 else 0) + _ =
        (if (pextPrefix src mask k).getLsbD r then 1 else 0) + _ + 1
      rw [hnew_r, hprev_r]
      simp [Nat.add_comm]
    · simp only [hms, Bool.false_eq_true, ↓reduceIte]
      have hand : (src &&& mask).getLsbD k = false := by
        rw [BitVec.getLsbD_and]
        cases hs : src.getLsbD k <;> cases hm : mask.getLsbD k <;> simp_all
      simp [hand, hprev]

/-- `pext64` popcount preservation instantiated at `w = 64`. -/
theorem pext64_popcount_eq (src mask : BitVec 64) :
    bvPopcount (pext64 src mask) = bvPopcount (src &&& mask) :=
  pext_popcount_eq src mask

/-- `pext64` with all-ones mask is the identity function. -/
theorem pext64_allOnes (src : BitVec 64) :
    pext64 src (BitVec.allOnes 64) = src := by
  have hrank : ∀ i ≤ 64, maskRank (BitVec.allOnes 64) i = i := by
    intro i hi
    unfold maskRank
    have hsum : ∑ j ∈ Finset.range i, (if (BitVec.allOnes 64).getLsbD j then 1 else 0) =
        ∑ _j ∈ Finset.range i, 1 := by
      apply Finset.sum_congr rfl
      intro j hj
      have hj' : j < 64 := lt_of_lt_of_le (Finset.mem_range.mp hj) hi
      rw [BitVec.getLsbD_allOnes]
      simp [hj']
    rw [hsum]; simp
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold pext64
  have hspec := (pext_spec src (BitVec.allOnes 64)).1 i hi (by rw [BitVec.getLsbD_allOnes]; simp [hi])
  rw [hrank i (le_of_lt hi)] at hspec
  exact hspec

/-- `pext64` with zero mask returns `0`. -/
theorem pext64_zero_mask (src : BitVec 64) :
    pext64 src 0#64 = 0#64 := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold pext64
  have hpop0 : bvPopcount (0#64 : BitVec 64) = 0 := by simp [bvPopcount]
  have hspec := (pext_spec src 0#64).2 i (by omega)
  simpa using hspec

/-! ## 6. SHA-256 `Ch` and `Maj` Algebraic Equivalences (`src/simd_kernels.zig`) -/

/-- FIPS 180-4 §4.1.2 `Ch(e, f, g) = (e ∧ f) ⊕ (¬e ∧ g)`. -/
def sha256Ch {w : ℕ} (e f g : BitVec w) : BitVec w :=
  (e &&& f) ^^^ (~~~e &&& g)

/-- FIPS 180-4 §4.1.2 `Maj(a, b, c) = (a ∧ b) ⊕ (a ∧ c) ⊕ (b ∧ c)`. -/
def sha256Maj {w : ℕ} (a b c : BitVec w) : BitVec w :=
  (a &&& b) ^^^ (a &&& c) ^^^ (b &&& c)

/-- Exact SHA-256 `Ch` 3-op XOR equivalence:
    `Ch(e, f, g) = (e ∧ f) ⊕ (¬e ∧ g) = g ⊕ (e ∧ (f ⊕ g))`. -/
theorem sha256Ch_equiv_xor {w : ℕ} (e f g : BitVec w) :
    sha256Ch e f g = g ^^^ (e &&& (f ^^^ g)) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold sha256Ch
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and, BitVec.getLsbD_not, hi, decide_true, Bool.true_and]
  cases e.getLsbD i <;> cases f.getLsbD i <;> cases g.getLsbD i <;> rfl

/-- Exact SHA-256 `Ch` bitwise-OR / ITE equivalence (matching `ternlog3U64x8(0xCA)`):
    `Ch(e, f, g) = (e ∧ f) ∨ (¬e ∧ g)`. -/
theorem sha256Ch_equiv_or {w : ℕ} (e f g : BitVec w) :
    sha256Ch e f g = (e &&& f) ||| (~~~e &&& g) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  unfold sha256Ch
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_not, hi,
    decide_true, Bool.true_and]
  cases e.getLsbD i <;> cases f.getLsbD i <;> cases g.getLsbD i <;> rfl

/-- Exact SHA-256 `Maj` factored XOR equivalence:
    `Maj(a, b, c) = (a ∧ b) ⊕ (a ∧ c) ⊕ (b ∧ c) = (a ∧ b) ⊕ (c ∧ (a ⊕ b))`. -/
theorem sha256Maj_equiv_xor {w : ℕ} (a b c : BitVec w) :
    sha256Maj a b c = (a &&& b) ^^^ (c &&& (a ^^^ b)) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold sha256Maj
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_and]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> rfl

/-- Exact SHA-256 `Maj` bitwise-OR equivalence (matching `ternlog3U64x8(0xE8)`):
    `Maj(a, b, c) = (a ∧ b) ∨ ((a ⊕ b) ∧ c)`. -/
theorem sha256Maj_equiv_or {w : ℕ} (a b c : BitVec w) :
    sha256Maj a b c = (a &&& b) ||| ((a ^^^ b) &&& c) := by
  apply BitVec.eq_of_getLsbD_eq
  intro i _
  unfold sha256Maj
  simp only [BitVec.getLsbD_xor, BitVec.getLsbD_or, BitVec.getLsbD_and]
  cases a.getLsbD i <;> cases b.getLsbD i <;> cases c.getLsbD i <;> rfl

end Exact.BfuseAndSimd
