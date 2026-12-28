import Mathlib.Data.Nat.ModEq
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
# Formal Verification of `src/curves.zig` and `src/sparse_mont.zig` (`Exact.CurvesAndMont`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying:
1. SEC 2 `secp112r1` pseudo-Crandall identity (`SECP112_P * 76439 = 2^128 - 3`),
   radix-52 limb reassembly, `reduceModMSecp112`, `mulSecp112ModM` folding congruence,
   and `reducePSecp112` Barrett canonical reduction exactness (`src/curves.zig`).
2. `Curve125` (`p = 2^125 - 9`) radix-52 limb decomposition, folding congruence,
   and two-fold exact modular multiplication (`src/curves.zig`).
3. Generic `L`-limb radix-52 CIOS Montgomery multiplication (`SparseMont` in
   `src/sparse_mont.zig` and `montProduct` in `src/wide_arith.zig`), including
   lazy `[0, 2*M)` closure under `4 * M ≤ 2^(52 * L)`, canonical normalization `< M`,
   the `HAS_UNIT_M0` (`M[0] = 2^52 - 1`) carry-collapse optimization, and standard
   elliptic curve prime parameter checks (NIST P-192, P-256, P-384, BN254, Ed25519).

## Authoritative References
- **SEC 2 v2 §2.2.1 (`secp112r1`)**:
  Certicom Research (2010), *SEC 2: Recommended Elliptic Curve Domain Parameters*,
  Version 2.0 (<https://www.secg.org/sec2-v2.pdf>).
- **Barrett Modular Reduction**:
  P. Barrett (1987), *Implementing the Rivest Shamir and Adleman Public Key
  Encryption Algorithm on a Standard Digital Signal Processor*, CRYPTO '86,
  LNCS 263:311-323 (<https://doi.org/10.1007/3-540-47721-7_24>).
- **Crandall Primes & Pseudo-Crandall Reduction**:
  R. E. Crandall (1992), *Method and apparatus for public key exchange in a
  cryptographic system*, U.S. Patent 5,159,632
  (<https://patents.google.com/patent/US5159632A/en>).
- **Montgomery Multiplication & CIOS**:
  P. L. Montgomery (1985), *Modular Multiplication Without Trial Division*,
  Mathematics of Computation 44(170):519-521
  (<https://doi.org/10.1090/S0025-5718-1985-0777282-X>);
  Ç. K. Koç, T. Acar & B. S. Kaliski Jr. (1996), *Analyzing and Comparing
  Montgomery Multiplication Algorithms*, IEEE Micro 16(3):26-33
  (<https://doi.org/10.1109/40.502403>).
- **NIST Elliptic Curve Primes (FIPS 186-4)**:
  NIST (2013), *Digital Signature Standard (DSS)*, FIPS PUB 186-4
  (<https://doi.org/10.6028/NIST.FIPS.186-4>).
-/

namespace Exact.CurvesAndMont

open scoped BigOperators

/-! ## 1. SEC 2 `secp112r1` Pseudo-Crandall Constants & Limb Reassembly -/

/-- Radix-52 base `B = 2^52`. -/
def B52 : ℕ := 2 ^ 52

/-- 52-bit limb mask `2^52 - 1`. -/
def MASK52 : ℕ := 2 ^ 52 - 1

/-- 24-bit top-limb mask `2^24 - 1`. -/
def MASK24 : ℕ := 2 ^ 24 - 1

/-- 21-bit top-limb mask `2^21 - 1` for `Curve125`. -/
def MASK21 : ℕ := 2 ^ 21 - 1

/-- SEC 2 v2 §2.2.1 `secp112r1` field prime `p = (2^128 - 3) / 76439`. -/
def SECP112_P : ℕ := 0xdb7c2abf62e35e668076bead208b

/-- Pseudo-Crandall cofactor `q = 76439`. -/
def SECP112_Q_MULT : ℕ := 76439

/-- Pseudo-Crandall modulus `M = 2^128 - 3 = 76439 * SECP112_P`. -/
def SECP112_M : ℕ := 2 ^ 128 - 3

/-- Radix-52 limbs of `SECP112_P` matching `src/curves.zig`. -/
def SECP112_P0 : ℕ := SECP112_P % 2 ^ 52
def SECP112_P1 : ℕ := (SECP112_P / 2 ^ 52) % 2 ^ 52
def SECP112_P2 : ℕ := (SECP112_P / 2 ^ 104) % 2 ^ 52

/-- Radix-52 limbs of `SECP112_M = 2^128 - 3` matching `src/curves.zig`. -/
def SECP112_M0 : ℕ := MASK52 - 2
def SECP112_M1 : ℕ := MASK52
def SECP112_M2 : ℕ := MASK24

/-- 3-limb radix-52 unpacking matching `wide_arith.unpack3`. -/
def unpack3 (l0 l1 l2 : ℕ) : ℕ :=
  l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2

/-- Exact SEC 2 `secp112r1` pseudo-Crandall identity: `SECP112_P * 76439 = 2^128 - 3`. -/
theorem secp112_pseudo_crandall_eq :
    SECP112_P * SECP112_Q_MULT = 2 ^ 128 - 3 := by
  unfold SECP112_P SECP112_Q_MULT
  norm_num

/-- `SECP112_P` divides `SECP112_M = 2^128 - 3`. -/
theorem secp112_p_dvd_m : SECP112_P ∣ SECP112_M :=
  ⟨SECP112_Q_MULT, secp112_pseudo_crandall_eq.symm⟩

/-- Exact radix-52 limb reassembly of `SECP112_P`. -/
theorem secp112_p_limb_reassemble :
    SECP112_P0 + 2 ^ 52 * SECP112_P1 + 2 ^ 104 * SECP112_P2 = SECP112_P := by
  unfold SECP112_P0 SECP112_P1 SECP112_P2 SECP112_P
  norm_num

/-- Exact radix-52 limb reassembly of `SECP112_M = 2^128 - 3`. -/
theorem secp112_m_limb_reassemble :
    SECP112_M0 + 2 ^ 52 * SECP112_M1 + 2 ^ 104 * SECP112_M2 = 2 ^ 128 - 3 := by
  unfold SECP112_M0 SECP112_M1 SECP112_M2 MASK52 MASK24
  norm_num

/-! ## 2. `reduceModMSecp112` and `mulSecp112ModM` Folding Soundness -/

/-- Exact scalar model of `reduceModMSecp112` in `src/curves.zig`. -/
def reduceModMSecp112 (l0 l1 l2 : ℕ) : ℕ × ℕ × ℕ :=
  if l2 = MASK24 ∧ l1 = MASK52 ∧ l0 ≥ SECP112_M0 then
    ((l0 + 3) % 2 ^ 52, 0, 0)
  else
    (l0, l1, l2)

/-- `reduceModMSecp112` computes the exact canonical remainder modulo `2^128 - 3`
    for all 128-bit radix-52 triples `(l0, l1, l2)`. -/
theorem reduceModMSecp112_exact {l0 l1 l2 : ℕ}
    (h0 : l0 < 2 ^ 52) (h1 : l1 < 2 ^ 52) (h2 : l2 < 2 ^ 24) :
    let r := reduceModMSecp112 l0 l1 l2
    unpack3 r.1 r.2.1 r.2.2 = unpack3 l0 l1 l2 % SECP112_M ∧
    unpack3 r.1 r.2.1 r.2.2 < SECP112_M := by
  unfold reduceModMSecp112 unpack3 SECP112_M SECP112_M0 MASK52 MASK24
  dsimp only
  split_ifs with h
  · rcases h with ⟨hl2, hl1, hl0⟩
    have hmod : (l0 + 3) % 2 ^ 52 = l0 + 3 - 2 ^ 52 := by omega
    have hlt3 : l0 + 3 - 2 ^ 52 < 3 := by omega
    have hltM : l0 + 3 - 2 ^ 52 < 2 ^ 128 - 3 := by
      have : 3 ≤ 2 ^ 128 - 3 := by norm_num
      linarith
    have hval : l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2 =
        (2 ^ 128 - 3) + (l0 + 3 - 2 ^ 52) := by
      rw [hl1, hl2]
      have hbase : 2 ^ 52 * (2 ^ 52 - 1) + 2 ^ 104 * (2 ^ 24 - 1) = 2 ^ 128 - 2 ^ 52 := by norm_num
      have hge : 2 ^ 52 - 3 ≤ l0 := by omega
      have hsub1 : (2 ^ 128 - 3) + (l0 + 3 - 2 ^ 52) = 2 ^ 128 - 2 ^ 52 + l0 := by
        have : 2 ^ 52 ≤ l0 + 3 := by omega
        have : 2 ^ 52 ≤ 2 ^ 128 := by norm_num
        omega
      linarith
    simp only [Nat.mul_zero, Nat.add_zero]
    rw [hmod, hval, Nat.add_mod_left]
    exact ⟨(Nat.mod_eq_of_lt hltM).symm, hltM⟩
  · have hlt : l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2 < 2 ^ 128 - 3 := by
      by_contra hge
      push Not at hge
      have hl2_le : l2 ≤ 2 ^ 24 - 1 := Nat.le_sub_one_of_lt h2
      have hl1_le : l1 ≤ 2 ^ 52 - 1 := Nat.le_sub_one_of_lt h1
      have hl0_le : l0 ≤ 2 ^ 52 - 1 := Nat.le_sub_one_of_lt h0
      have hl2_eq : l2 = 2 ^ 24 - 1 := by
        by_contra hne
        have hl2' : l2 ≤ 2 ^ 24 - 2 := by omega
        have hbound : l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2 ≤
            (2 ^ 52 - 1) + 2 ^ 52 * (2 ^ 52 - 1) + 2 ^ 104 * (2 ^ 24 - 2) := by nlinarith
        have hc : (2 ^ 52 - 1) + 2 ^ 52 * (2 ^ 52 - 1) + 2 ^ 104 * (2 ^ 24 - 2) < 2 ^ 128 - 3 := by
          norm_num
        linarith
      have hl1_eq : l1 = 2 ^ 52 - 1 := by
        by_contra hne
        have hl1' : l1 ≤ 2 ^ 52 - 2 := by omega
        have hbound : l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2 ≤
            (2 ^ 52 - 1) + 2 ^ 52 * (2 ^ 52 - 2) + 2 ^ 104 * (2 ^ 24 - 1) := by
          rw [hl2_eq]; nlinarith
        have hc : (2 ^ 52 - 1) + 2 ^ 52 * (2 ^ 52 - 2) + 2 ^ 104 * (2 ^ 24 - 1) < 2 ^ 128 - 3 := by
          norm_num
        linarith
      have hl0_ge : 2 ^ 52 - 1 - 2 ≤ l0 := by
        rw [hl2_eq, hl1_eq] at hge
        have hc : 2 ^ 52 * (2 ^ 52 - 1) + 2 ^ 104 * (2 ^ 24 - 1) + (2 ^ 52 - 1 - 2) = 2 ^ 128 - 3 := by
          norm_num
        linarith
      exact h ⟨hl2_eq, hl1_eq, hl0_ge⟩
    exact ⟨(Nat.mod_eq_of_lt hlt).symm, hlt⟩

/-- Pseudo-Crandall folding congruence for `secp112r1` modulo `M = 2^128 - 3`:
    `(x % 2^128) + 3 * (x / 2^128) ≡ x [MOD 2^128 - 3]`. -/
theorem secp112_fold_modEq_M (x : ℕ) :
    x % 2 ^ 128 + 3 * (x / 2 ^ 128) ≡ x [MOD SECP112_M] := by
  have hbase : 2 ^ 128 ≡ 3 [MOD SECP112_M] := by
    unfold SECP112_M
    rw [Nat.ModEq]
    have h1 : 2 ^ 128 = (2 ^ 128 - 3) + 3 := by norm_num
    conv_lhs => arg 1; rw [h1]
    rw [Nat.add_mod_left]
  have h1 := Nat.ModEq.add_left (x % 2 ^ 128) (hbase.symm.mul_right (x / 2 ^ 128))
  rwa [Nat.mod_add_div] at h1

/-- Pseudo-Crandall folding congruence immediately descends modulo `SECP112_P`
    since `SECP112_P ∣ (2^128 - 3)`. -/
theorem secp112_fold_modEq_P (x : ℕ) :
    x % 2 ^ 128 + 3 * (x / 2 ^ 128) ≡ x [MOD SECP112_P] :=
  Nat.ModEq.of_dvd secp112_p_dvd_m (secp112_fold_modEq_M x)

/-- Arithmetic model of the three-stage folding performed by `mulSecp112ModM` in `src/curves.zig`
    on the exact product `x = a * b` (`a, b < 2^128`):
    1. `t = (x % 2^128) + 3 * (x / 2^128)`
    2. `f = (t % 2^128) + 3 * (t / 2^128)`
    3. `s = (f % 2^128) + 3 * (f / 2^128)` -/
def mulSecp112Fold (x : ℕ) : ℕ :=
  let t := x % 2 ^ 128 + 3 * (x / 2 ^ 128)
  let f := t % 2 ^ 128 + 3 * (t / 2 ^ 128)
  f % 2 ^ 128 + 3 * (f / 2 ^ 128)

/-- `mulSecp112Fold` preserves congruence modulo `M = 2^128 - 3` (and hence modulo `SECP112_P`)
    and produces a result strictly below `2^128` for all `a, b < 2^128`. -/
theorem mulSecp112Fold_sound {a b : ℕ} (ha : a < 2 ^ 128) (hb : b < 2 ^ 128) :
    mulSecp112Fold (a * b) ≡ a * b [MOD SECP112_M] ∧
    mulSecp112Fold (a * b) ≡ a * b [MOD SECP112_P] ∧
    mulSecp112Fold (a * b) < 2 ^ 128 := by
  unfold mulSecp112Fold
  set x := a * b
  set t := x % 2 ^ 128 + 3 * (x / 2 ^ 128)
  set f := t % 2 ^ 128 + 3 * (t / 2 ^ 128)
  set s := f % 2 ^ 128 + 3 * (f / 2 ^ 128)
  have hmodM : s ≡ x [MOD SECP112_M] :=
    (secp112_fold_modEq_M f).trans ((secp112_fold_modEq_M t).trans (secp112_fold_modEq_M x))
  have hmodP : s ≡ x [MOD SECP112_P] := Nat.ModEq.of_dvd secp112_p_dvd_m hmodM
  have hx : x < 2 ^ 128 * 2 ^ 128 := Nat.mul_lt_mul'' ha hb
  have hx_hi : x / 2 ^ 128 < 2 ^ 128 := Nat.div_lt_of_lt_mul hx
  have ht_lt : t < 4 * 2 ^ 128 := by
    have hlo : x % 2 ^ 128 < 2 ^ 128 := Nat.mod_lt _ (by positivity)
    omega
  have ht_hi : t / 2 ^ 128 < 4 := by omega
  have hf_lt : f < 2 ^ 128 + 12 := by
    have hlo : t % 2 ^ 128 < 2 ^ 128 := Nat.mod_lt _ (by positivity)
    omega
  have hs_lt : s < 2 ^ 128 := by
    by_cases hfc : f < 2 ^ 128
    · have hfd : f / 2 ^ 128 = 0 := Nat.div_eq_of_lt hfc
      have hfm : f % 2 ^ 128 = f := Nat.mod_eq_of_lt hfc
      omega
    · have hfd : f / 2 ^ 128 = 1 := by omega
      have hfm : f % 2 ^ 128 < 12 := by omega
      omega
  exact ⟨hmodM, hmodP, hs_lt⟩

/-! ## 3. `reducePSecp112` Barrett Canonical Reduction Exactness -/

/-- Exact Barrett quotient estimate computed by `reducePSecp112` in `src/curves.zig`:
    `q = floor(floor(z / 2^64) * 76439 / 2^64)`. -/
def barrettQSecp112 (z : ℕ) : ℕ :=
  ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64

/-- Exact radix-52 limb computation of `q_v` in `reducePSecp112` (`src/curves.zig` lines 171-174). -/
def barrettQSecp112Limbs (l1 l2 : ℕ) : ℕ :=
  let h_lo := (l1 / 2 ^ 12) + (l2 % 2 ^ 12) * 2 ^ 40
  let h_hi := l2 / 2 ^ 12
  let t_q := (h_lo * SECP112_Q_MULT) / 2 ^ 52 + h_hi * SECP112_Q_MULT
  t_q / 2 ^ 12

/-- Prove that `reducePSecp112`'s limb-level `q_v` calculation equals `barrettQSecp112 z`
    bit-for-bit for every 128-bit radix-52 triple `z = unpack3 l0 l1 l2`. -/
theorem reducePSecp112_limb_q_eq {l0 l1 l2 : ℕ}
    (h0 : l0 < 2 ^ 52) :
    barrettQSecp112Limbs l1 l2 = barrettQSecp112 (unpack3 l0 l1 l2) := by
  unfold barrettQSecp112Limbs barrettQSecp112 unpack3
  have hz64 : (l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2) / 2 ^ 64 =
      l1 / 2 ^ 12 + (l2 % 2 ^ 12) * 2 ^ 40 + (l2 / 2 ^ 12) * 2 ^ 52 := by
    have hsplit : l2 = l2 % 2 ^ 12 + 2 ^ 12 * (l2 / 2 ^ 12) := (Nat.mod_add_div l2 (2 ^ 12)).symm
    have hsplit1 : l1 = l1 % 2 ^ 12 + 2 ^ 12 * (l1 / 2 ^ 12) := (Nat.mod_add_div l1 (2 ^ 12)).symm
    have hr : l0 + 2 ^ 52 * (l1 % 2 ^ 12) < 2 ^ 64 := by
      have hm1 : l1 % 2 ^ 12 < 2 ^ 12 := Nat.mod_lt _ (by positivity)
      omega
    have heq : l0 + 2 ^ 52 * l1 + 2 ^ 104 * l2 =
        (l0 + 2 ^ 52 * (l1 % 2 ^ 12)) +
        2 ^ 64 * (l1 / 2 ^ 12 + (l2 % 2 ^ 12) * 2 ^ 40 + (l2 / 2 ^ 12) * 2 ^ 52) := by
      conv_lhs => rw [hsplit, hsplit1]
      ring
    rw [heq, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt hr, Nat.zero_add]
  rw [hz64]
  set h_lo := l1 / 2 ^ 12 + (l2 % 2 ^ 12) * 2 ^ 40
  set h_hi := l2 / 2 ^ 12
  have hmul : (h_lo + h_hi * 2 ^ 52) * SECP112_Q_MULT =
      h_lo * SECP112_Q_MULT + 2 ^ 52 * (h_hi * SECP112_Q_MULT) := by ring
  have hdiv : ((h_lo + h_hi * 2 ^ 52) * SECP112_Q_MULT) / 2 ^ 64 =
      (((h_lo + h_hi * 2 ^ 52) * SECP112_Q_MULT) / 2 ^ 52) / 2 ^ 12 := by
    rw [Nat.div_div_eq_div_mul]
    have h64 : (2 ^ 64 : ℕ) = 2 ^ 52 * 2 ^ 12 := by norm_num
    rw [h64]
  rw [hdiv, hmul, Nat.add_mul_div_left _ _ (by positivity)]

/-- `reducePSecp112` canonical reduction: `condSub (z - q * p) p`. -/
def reducePSecp112 (z : ℕ) : ℕ :=
  let r := z - barrettQSecp112 z * SECP112_P
  if r ≥ SECP112_P then r - SECP112_P else r

/-- The Barrett quotient estimate never overshoots: `barrettQSecp112 z * SECP112_P ≤ z`
    for all `z : ℕ`, ensuring `z - q * p` never underflows. -/
theorem barrettQSecp112_le (z : ℕ) :
    barrettQSecp112 z * SECP112_P ≤ z := by
  unfold barrettQSecp112
  have hq : ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * 2 ^ 128 ≤ z * SECP112_Q_MULT := by
    have h1 : ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * 2 ^ 64 ≤ (z / 2 ^ 64) * SECP112_Q_MULT :=
      Nat.div_mul_le_self _ _
    have h2 : (z / 2 ^ 64) * 2 ^ 64 ≤ z := Nat.div_mul_le_self z (2 ^ 64)
    have h3 : ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * 2 ^ 64 * 2 ^ 64 ≤
        (z / 2 ^ 64) * SECP112_Q_MULT * 2 ^ 64 := Nat.mul_le_mul_right _ h1
    have h4 : (z / 2 ^ 64) * SECP112_Q_MULT * 2 ^ 64 = (z / 2 ^ 64) * 2 ^ 64 * SECP112_Q_MULT := by ring
    have h5 : (z / 2 ^ 64) * 2 ^ 64 * SECP112_Q_MULT ≤ z * SECP112_Q_MULT :=
      Nat.mul_le_mul_right _ h2
    calc ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * 2 ^ 128
        = ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * 2 ^ 64 * 2 ^ 64 := by
          have h128 : (2 ^ 128 : ℕ) = 2 ^ 64 * 2 ^ 64 := by norm_num
          rw [h128, ← mul_assoc]
      _ ≤ z * SECP112_Q_MULT := by rw [h4] at h3; exact le_trans h3 h5
  have hpm : SECP112_P * SECP112_Q_MULT ≤ 2 ^ 128 := by
    rw [secp112_pseudo_crandall_eq]; exact Nat.sub_le _ _
  have hmul : ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * SECP112_P * SECP112_Q_MULT ≤
      z * SECP112_Q_MULT := by
    calc ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * SECP112_P * SECP112_Q_MULT
        = ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * (SECP112_P * SECP112_Q_MULT) := by ring
      _ ≤ ((z / 2 ^ 64) * SECP112_Q_MULT) / 2 ^ 64 * 2 ^ 128 := Nat.mul_le_mul_left _ hpm
      _ ≤ z * SECP112_Q_MULT := hq
  exact Nat.le_of_mul_le_mul_right hmul (by unfold SECP112_Q_MULT; positivity)

/-- The Barrett remainder is strictly less than `2 * SECP112_P` for all `z < 2^128`,
    so a single conditional subtraction suffices. -/
theorem barrettQSecp112_rem_lt_two_p {z : ℕ} (hz : z < 2 ^ 128) :
    z - barrettQSecp112 z * SECP112_P < 2 * SECP112_P := by
  have hle := barrettQSecp112_le z
  suffices h : z < (barrettQSecp112 z + 2) * SECP112_P by
    have hmul : (barrettQSecp112 z + 2) * SECP112_P = barrettQSecp112 z * SECP112_P + 2 * SECP112_P := by ring
    exact Nat.sub_lt_left_of_lt_add hle (by linarith)
  -- Multiply both sides by SECP112_Q_MULT = 76439 and use P * Q = 2^128 - 3
  apply Nat.lt_of_mul_lt_mul_right (a := SECP112_Q_MULT)
  have h2 : (z / 2 ^ 64) * SECP112_Q_MULT < (barrettQSecp112 z + 1) * 2 ^ 64 := by
    unfold barrettQSecp112
    have := Nat.mod_add_div ((z / 2 ^ 64) * SECP112_Q_MULT) (2 ^ 64)
    have hm : ((z / 2 ^ 64) * SECP112_Q_MULT) % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
    linarith
  have h3 : z * SECP112_Q_MULT < (barrettQSecp112 z + 1) * 2 ^ 128 + SECP112_Q_MULT * 2 ^ 64 := by
    have ha : z * SECP112_Q_MULT < (z / 2 ^ 64) * SECP112_Q_MULT * 2 ^ 64 + SECP112_Q_MULT * 2 ^ 64 := by
      have hm : z % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
      have hdiv := Nat.mod_add_div z (2 ^ 64)
      have hmul : (z % 2 ^ 64) * SECP112_Q_MULT < 2 ^ 64 * SECP112_Q_MULT :=
        Nat.mul_lt_mul_of_pos_right hm (by unfold SECP112_Q_MULT; positivity)
      nlinarith
    have hb : (z / 2 ^ 64) * SECP112_Q_MULT * 2 ^ 64 < (barrettQSecp112 z + 1) * 2 ^ 128 := by
      calc (z / 2 ^ 64) * SECP112_Q_MULT * 2 ^ 64
          < (barrettQSecp112 z + 1) * 2 ^ 64 * 2 ^ 64 := Nat.mul_lt_mul_of_pos_right h2 (by positivity)
        _ = (barrettQSecp112 z + 1) * 2 ^ 128 := by ring
    linarith
  have hq_le : barrettQSecp112 z ≤ SECP112_Q_MULT := by
    unfold barrettQSecp112
    have h128 : (2 ^ 128 : ℕ) = 2 ^ 64 * 2 ^ 64 := by norm_num
    have hz_hi : z / 2 ^ 64 < 2 ^ 64 := Nat.div_lt_of_lt_mul (h128 ▸ hz)
    have hmul : (z / 2 ^ 64) * SECP112_Q_MULT < 2 ^ 64 * SECP112_Q_MULT :=
      Nat.mul_lt_mul_of_pos_right hz_hi (by unfold SECP112_Q_MULT; positivity)
    exact Nat.le_of_lt (Nat.div_lt_of_lt_mul (by linarith))
  have hrhs : (barrettQSecp112 z + 2) * SECP112_P * SECP112_Q_MULT =
      (barrettQSecp112 z + 2) * (2 ^ 128 - 3) := by
    rw [mul_assoc, secp112_pseudo_crandall_eq]
  rw [hrhs]
  have hmargin : SECP112_Q_MULT * 2 ^ 64 + 3 * (barrettQSecp112 z + 2) < 2 ^ 128 := by
    have hbound : SECP112_Q_MULT * 2 ^ 64 + 3 * (SECP112_Q_MULT + 2) < 2 ^ 128 := by
      unfold SECP112_Q_MULT; norm_num
    linarith
  have hstep : (barrettQSecp112 z + 1) * 2 ^ 128 + SECP112_Q_MULT * 2 ^ 64 <
      (barrettQSecp112 z + 2) * (2 ^ 128 - 3) := by
    have hmul_sub : (barrettQSecp112 z + 2) * (2 ^ 128 - 3) + (barrettQSecp112 z + 2) * 3 =
        (barrettQSecp112 z + 2) * 2 ^ 128 := by
      rw [← Nat.mul_add]
      have : 2 ^ 128 - 3 + 3 = 2 ^ 128 := by norm_num
      rw [this]
    linarith
  exact lt_trans h3 hstep

/-- Exactness of `reducePSecp112`: for every 128-bit `z < 2^128`,
    `reducePSecp112 z = z % SECP112_P` and `reducePSecp112 z < SECP112_P`. -/
theorem reducePSecp112_exact {z : ℕ} (hz : z < 2 ^ 128) :
    reducePSecp112 z = z % SECP112_P ∧ reducePSecp112 z < SECP112_P := by
  have hle := barrettQSecp112_le z
  have hlt2 := barrettQSecp112_rem_lt_two_p hz
  unfold reducePSecp112
  dsimp only
  set r := z - barrettQSecp112 z * SECP112_P
  have hmod_r : r ≡ z [MOD SECP112_P] := by
    rw [Nat.ModEq]
    have hsum : r + barrettQSecp112 z * SECP112_P = z := Nat.sub_add_cancel hle
    calc r % SECP112_P = (r + barrettQSecp112 z * SECP112_P) % SECP112_P :=
          (Nat.add_mul_mod_self_right r (barrettQSecp112 z) SECP112_P).symm
      _ = z % SECP112_P := by rw [hsum]
  split_ifs with hge
  · have hlt : r - SECP112_P < SECP112_P := by omega
    have hmod : r - SECP112_P ≡ z [MOD SECP112_P] := by
      refine Nat.ModEq.trans ?_ hmod_r
      rw [Nat.ModEq]
      calc (r - SECP112_P) % SECP112_P
          = (r - SECP112_P + SECP112_P) % SECP112_P := (Nat.add_mod_right _ _).symm
        _ = r % SECP112_P := by rw [Nat.sub_add_cancel hge]
    rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod
    exact ⟨hmod, hlt⟩
  · have hlt : r < SECP112_P := by omega
    rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod_r
    exact ⟨hmod_r, hlt⟩

/-! ## 4. `Curve125` (`p = 2^125 - 9`) Decomposition & Folding Soundness -/

/-- `Curve125` 125-bit Crandall prime `p = 2^125 - 9`. -/
def CURVE125_P : ℕ := 2 ^ 125 - 9

/-- Radix-52 limbs of `CURVE125_P` matching `src/curves.zig`. -/
def CURVE125_P0 : ℕ := 0xffffffffffff7
def CURVE125_P1 : ℕ := MASK52
def CURVE125_P2 : ℕ := MASK21

/-- Exact radix-52 limb reassembly of `CURVE125_P = 2^125 - 9`. -/
theorem curve125_limb_reassemble :
    CURVE125_P0 + 2 ^ 52 * CURVE125_P1 + 2 ^ 104 * CURVE125_P2 = CURVE125_P := by
  unfold CURVE125_P0 CURVE125_P1 CURVE125_P2 CURVE125_P MASK52 MASK21
  norm_num

/-- Crandall folding congruence for `Curve125`:
    `(x % 2^125) + 9 * (x / 2^125) ≡ x [MOD 2^125 - 9]`. -/
theorem curve125_fold_modEq (x : ℕ) :
    x % 2 ^ 125 + 9 * (x / 2 ^ 125) ≡ x [MOD CURVE125_P] := by
  have hbase : 2 ^ 125 ≡ 9 [MOD CURVE125_P] := by
    unfold CURVE125_P
    rw [Nat.ModEq]
    have h1 : 2 ^ 125 = (2 ^ 125 - 9) + 9 := by norm_num
    conv_lhs => arg 1; rw [h1]
    rw [Nat.add_mod_left]
  have h1 := Nat.ModEq.add_left (x % 2 ^ 125) (hbase.symm.mul_right (x / 2 ^ 125))
  rwa [Nat.mod_add_div] at h1

/-- Exact arithmetic model of `foldReduceCurve125Words` in `src/curves.zig`
    (three Crandall folds + one conditional subtraction). -/
def reduceCurve125 (x : ℕ) : ℕ :=
  let t := x % 2 ^ 125 + 9 * (x / 2 ^ 125)
  let f := t % 2 ^ 125 + 9 * (t / 2 ^ 125)
  let s := f % 2 ^ 125 + 9 * (f / 2 ^ 125)
  if s ≥ CURVE125_P then s - CURVE125_P else s

/-- Exactness of `reduceCurve125` on products `a * b` with `a, b < CURVE125_P`:
    returns the canonical remainder `(a * b) % CURVE125_P`. -/
theorem reduceCurve125_exact {a b : ℕ} (ha : a < CURVE125_P) (hb : b < CURVE125_P) :
    reduceCurve125 (a * b) = (a * b) % CURVE125_P ∧
    reduceCurve125 (a * b) < CURVE125_P := by
  unfold reduceCurve125
  dsimp only
  set x := a * b
  set t := x % 2 ^ 125 + 9 * (x / 2 ^ 125)
  set f := t % 2 ^ 125 + 9 * (t / 2 ^ 125)
  set s := f % 2 ^ 125 + 9 * (f / 2 ^ 125)
  have hmod : s ≡ x [MOD CURVE125_P] :=
    (curve125_fold_modEq f).trans ((curve125_fold_modEq t).trans (curve125_fold_modEq x))
  have ha' : a < 2 ^ 125 := lt_trans ha (by unfold CURVE125_P; norm_num)
  have hb' : b < 2 ^ 125 := lt_trans hb (by unfold CURVE125_P; norm_num)
  have hx : x < 2 ^ 125 * 2 ^ 125 := Nat.mul_lt_mul'' ha' hb'
  have hx_hi : x / 2 ^ 125 < 2 ^ 125 := Nat.div_lt_of_lt_mul hx
  have ht_lt : t < 10 * 2 ^ 125 := by
    have hlo : x % 2 ^ 125 < 2 ^ 125 := Nat.mod_lt _ (by positivity)
    omega
  have ht_hi : t / 2 ^ 125 < 10 := by omega
  have hf_lt : f < 2 ^ 125 + 90 := by
    have hlo : t % 2 ^ 125 < 2 ^ 125 := Nat.mod_lt _ (by positivity)
    omega
  have hs_lt : s < 2 ^ 125 := by
    by_cases hfc : f < 2 ^ 125
    · have hfd : f / 2 ^ 125 = 0 := Nat.div_eq_of_lt hfc
      have hfm : f % 2 ^ 125 = f := Nat.mod_eq_of_lt hfc
      omega
    · have hfd : f / 2 ^ 125 = 1 := by omega
      have hfm : f % 2 ^ 125 < 90 := by omega
      omega
  have hs_lt_2p : s < 2 * CURVE125_P := by unfold CURVE125_P at *; omega
  split_ifs with hge
  · have hlt : s - CURVE125_P < CURVE125_P := by omega
    have hmod' : s - CURVE125_P ≡ x [MOD CURVE125_P] := by
      refine Nat.ModEq.trans ?_ hmod
      rw [Nat.ModEq]
      calc (s - CURVE125_P) % CURVE125_P
          = (s - CURVE125_P + CURVE125_P) % CURVE125_P := (Nat.add_mod_right _ _).symm
        _ = s % CURVE125_P := by rw [Nat.sub_add_cancel hge]
    rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod'
    exact ⟨hmod', hlt⟩
  · have hlt : s < CURVE125_P := by omega
    rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod
    exact ⟨hmod, hlt⟩

/-- Shift-add folding identity used in `foldReduceCurve125Words`: `lo + hi + 8 * hi = lo + 9 * hi`. -/
theorem curve125_shift_add_eq (lo hi : ℕ) : lo + hi + hi * 2 ^ 3 = lo + 9 * hi := by
  ring

/-! ## 5. `SparseMont` Multi-Limb Radix-52 CIOS Soundness -/

/-- Value represented by an `L`-limb radix-52 array `x : Fin L → ℕ`. -/
def evalLimbs (L : ℕ) (x : Fin L → ℕ) : ℕ :=
  ∑ j : Fin L, x j * B52 ^ (j : ℕ)

/-- Single radix-52 CIOS outer-loop step: adds `a_i * b`, cancels the low 52 bits via `q * p`,
    and shifts right by `B52 = 2^52`. -/
def ciosStep (p n0_inv acc a_i b : ℕ) : ℕ :=
  let low := acc + a_i * b
  let q := (low * n0_inv) % B52
  (low + q * p) / B52

/-- Iterated `k`-step radix-52 CIOS loop given limb stream `a : ℕ → ℕ`. -/
def ciosLoop (p n0_inv : ℕ) (a : ℕ → ℕ) (b : ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => ciosStep p n0_inv (ciosLoop p n0_inv a b k) (a k) b

/-- Partial sum of the first `k` radix-52 limbs of `a`. -/
def partialLimbs (a : ℕ → ℕ) (k : ℕ) : ℕ :=
  ∑ i ∈ Finset.range k, a i * B52 ^ i

/-- Each CIOS step divides cleanly by `B52 = 2^52` when `(p * n0_inv + 1) % 2^52 = 0`. -/
theorem ciosStep_divisible {p n0_inv : ℕ} (hinv : (p * n0_inv + 1) % B52 = 0)
    (acc a_i b : ℕ) :
    B52 ∣ (acc + a_i * b) + (((acc + a_i * b) * n0_inv) % B52) * p := by
  set low := acc + a_i * b
  have h1 : ((low * n0_inv) % B52) * p ≡ (low * n0_inv) * p [MOD B52] :=
    (Nat.mod_modEq (low * n0_inv) B52).mul_right p
  have h2 : low + ((low * n0_inv) % B52) * p ≡ low + (low * n0_inv) * p [MOD B52] :=
    Nat.ModEq.add_left low h1
  have h3 : low + (low * n0_inv) * p = low * (p * n0_inv + 1) := by ring
  rw [h3] at h2
  have h4 : (low * (p * n0_inv + 1)) % B52 = 0 := by
    rw [Nat.mul_mod, hinv, mul_zero, Nat.zero_mod]
  rw [Nat.ModEq, h4] at h2
  exact Nat.dvd_of_mod_eq_zero h2

/-- Exact loop invariant after `k` steps of radix-52 CIOS:
    there exists a multiplier `Q < B52^k` such that
    `ciosLoop p n0_inv a b k * B52^k = partialLimbs a k * b + Q * p`. -/
theorem ciosLoop_exact_eq {p n0_inv : ℕ} (hinv : (p * n0_inv + 1) % B52 = 0)
    (a : ℕ → ℕ) (b : ℕ) (k : ℕ) :
    ∃ Q < B52 ^ k, ciosLoop p n0_inv a b k * B52 ^ k = partialLimbs a k * b + Q * p := by
  induction k with
  | zero =>
    refine ⟨0, by norm_num [B52], ?_⟩
    simp [ciosLoop, partialLimbs]
  | succ k ih =>
    rcases ih with ⟨Q, hQ_lt, hQ_eq⟩
    set acc := ciosLoop p n0_inv a b k
    set low := acc + a k * b
    set q := (low * n0_inv) % B52
    have hq_lt : q < B52 := Nat.mod_lt _ (by unfold B52; positivity)
    have hdvd := ciosStep_divisible hinv acc (a k) b
    have hstep : ciosStep p n0_inv acc (a k) b * B52 = acc + a k * b + q * p := by
      unfold ciosStep
      exact Nat.div_mul_cancel hdvd
    refine ⟨Q + q * B52 ^ k, ?_, ?_⟩
    · have hB : 0 < B52 ^ k := by unfold B52; positivity
      have hq_le : q ≤ B52 - 1 := Nat.le_sub_one_of_lt hq_lt
      calc Q + q * B52 ^ k
          < B52 ^ k + q * B52 ^ k := Nat.add_lt_add_right hQ_lt _
        _ = (q + 1) * B52 ^ k := by ring
        _ ≤ B52 * B52 ^ k := Nat.mul_le_mul_right _ hq_lt
        _ = B52 ^ (k + 1) := by ring
    · unfold ciosLoop partialLimbs
      rw [Finset.sum_range_succ]
      calc ciosStep p n0_inv acc (a k) b * B52 ^ (k + 1)
          = (ciosStep p n0_inv acc (a k) b * B52) * B52 ^ k := by ring
        _ = (acc + a k * b + q * p) * B52 ^ k := by rw [hstep]
        _ = acc * B52 ^ k + a k * B52 ^ k * b + q * B52 ^ k * p := by ring
        _ = (partialLimbs a k * b + Q * p) + a k * B52 ^ k * b + q * B52 ^ k * p := by rw [hQ_eq]
        _ = (∑ x ∈ Finset.range k, a x * B52 ^ x + a k * B52 ^ k) * b + (Q + q * B52 ^ k) * p := by
            unfold partialLimbs; ring

/-- Multi-limb `L`-step CIOS congruence theorem:
    `ciosLoop p n0_inv a b L * (2^52)^L ≡ partialLimbs a L * b [MOD p]`. -/
theorem sparseMont_cios_modEq {p n0_inv : ℕ} (hinv : (p * n0_inv + 1) % B52 = 0)
    (a : ℕ → ℕ) (b L : ℕ) :
    ciosLoop p n0_inv a b L * B52 ^ L ≡ partialLimbs a L * b [MOD p] := by
  rcases ciosLoop_exact_eq hinv a b L with ⟨Q, _, hQ⟩
  rw [hQ, Nat.ModEq, Nat.add_mul_mod_self_right]

/-- Redundant lazy `[0, 2*p)` closure of `SparseMont.mulLazy` under the exact Zig guard
    `4 * p ≤ (2^52)^L`: if `a_val < 2*p` and `b < 2*p`, then `ciosLoop p n0_inv a b L < 2*p`. -/
theorem sparseMont_cios_lazy_bound {p n0_inv L : ℕ}
    (hinv : (p * n0_inv + 1) % B52 = 0) (hp : 0 < p) (h4p : 4 * p ≤ B52 ^ L)
    (a : ℕ → ℕ) (b : ℕ) (ha : partialLimbs a L < 2 * p) (hb : b < 2 * p) :
    ciosLoop p n0_inv a b L < 2 * p := by
  rcases ciosLoop_exact_eq hinv a b L with ⟨Q, hQ_lt, hQ_eq⟩
  have hB : 0 < B52 ^ L := by unfold B52; positivity
  have hab : partialLimbs a L * b < 4 * p * p := by
    have h1 := Nat.mul_lt_mul'' ha hb
    linarith
  have h4p2 : 4 * p * p ≤ p * B52 ^ L := by
    calc 4 * p * p = p * (4 * p) := by ring
      _ ≤ p * B52 ^ L := Nat.mul_le_mul_left p h4p
  have hQp : Q * p < B52 ^ L * p := Nat.mul_lt_mul_of_pos_right hQ_lt hp
  have htot : ciosLoop p n0_inv a b L * B52 ^ L < (2 * p) * B52 ^ L := by
    rw [hQ_eq]
    nlinarith
  exact Nat.lt_of_mul_lt_mul_right htot

/-- Canonical normalization (`SparseMont.normalize`) after `SparseMont.mulLazy` yields `< p`
    and satisfies `r * (2^52)^L ≡ a * b [MOD p]`. -/
theorem sparseMont_cios_canonical {p n0_inv L : ℕ}
    (hinv : (p * n0_inv + 1) % B52 = 0) (hp : 0 < p) (h4p : 4 * p ≤ B52 ^ L)
    (a : ℕ → ℕ) (b : ℕ) (ha : partialLimbs a L < 2 * p) (hb : b < 2 * p) :
    let raw := ciosLoop p n0_inv a b L
    let norm := if raw ≥ p then raw - p else raw
    norm < p ∧ norm * B52 ^ L ≡ partialLimbs a L * b [MOD p] := by
  have hlt := sparseMont_cios_lazy_bound hinv hp h4p a b ha hb
  have hmod := sparseMont_cios_modEq hinv a b L
  dsimp only
  split_ifs with hge
  · refine ⟨by omega, ?_⟩
    have hsub : (ciosLoop p n0_inv a b L - p) ≡ ciosLoop p n0_inv a b L [MOD p] := by
      rw [Nat.ModEq]
      calc (ciosLoop p n0_inv a b L - p) % p
          = (ciosLoop p n0_inv a b L - p + p) % p := (Nat.add_mod_right _ _).symm
        _ = ciosLoop p n0_inv a b L % p := by rw [Nat.sub_add_cancel hge]
    exact (hsub.mul_right (B52 ^ L)).trans hmod
  · exact ⟨by omega, hmod⟩

/-- Verification of `SparseMont.HAS_UNIT_M0` carry-collapse optimization (`src/sparse_mont.zig`):
    when `M[0] = 2^52 - 1`, `N0_INV = 1` satisfies `(M * 1 + 1) % 2^52 = 0`, and for `q = low % 2^52`,
    `(low + q * (2^52 - 1)) / 2^52 = (low / 2^52) + q` with zero remainder. -/
theorem sparseMont_unit_m0_carry_collapse (M low : ℕ) (hM : M % B52 = B52 - 1) :
    (M * 1 + 1) % B52 = 0 ∧
    (low + (low % B52) * (B52 - 1)) / B52 = low / B52 + low % B52 ∧
    (low + (low % B52) * (B52 - 1)) % B52 = 0 := by
  have hB : 1 < B52 := by unfold B52; norm_num
  have h1 : (M * 1 + 1) % B52 = 0 := by
    rw [mul_one, Nat.add_mod, hM]
    have : B52 - 1 + 1 % B52 = B52 := by
      rw [Nat.mod_eq_of_lt hB]; omega
    rw [this, Nat.mod_self]
  have hid : low + (low % B52) * (B52 - 1) = (low / B52 + low % B52) * B52 := by
    have hdiv := Nat.mod_add_div low B52
    have hsub : (low % B52) * (B52 - 1) + low % B52 = (low % B52) * B52 := by
      have : (low % B52) * (B52 - 1) + (low % B52) * 1 = (low % B52) * (B52 - 1 + 1) :=
        (Nat.mul_add _ _ _).symm
      rw [mul_one, Nat.sub_add_cancel (by omega)] at this
      exact this
    linarith
  refine ⟨h1, ?_, ?_⟩
  · rw [hid, Nat.mul_div_cancel _ (by omega)]
  · rw [hid, Nat.mul_mod_left]

/-! ## 6. Standard Curve Modulus Parameter Verification (`src/sparse_mont.zig`) -/

def NIST_P192_P : ℕ := 0xfffffffffffffffffffffffffffffffeffffffffffffffff
def NIST_P256_P : ℕ := 0xffffffff00000001000000000000000000000000ffffffffffffffffffffffff
def BN254_P : ℕ := 0x30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd47
def ED25519_ORDER : ℕ := 0x1000000000000000000000000000000014def9dea2f79cd65812631a5cf5d3ed
def NIST_P384_P : ℕ := 0xfffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff

/-- All 5 standard elliptic-curve moduli in `src/sparse_mont.zig` are odd and satisfy
    `4 * M ≤ (2^52)^L`, and NIST P-192 / P-256 satisfy `HAS_UNIT_M0` (`M % 2^52 = 2^52 - 1`). -/
theorem standard_curve_sparseMont_invariants :
    (NIST_P192_P % 2 = 1 ∧ 4 * NIST_P192_P ≤ B52 ^ 4 ∧ NIST_P192_P % B52 = B52 - 1) ∧
    (NIST_P256_P % 2 = 1 ∧ 4 * NIST_P256_P ≤ B52 ^ 5 ∧ NIST_P256_P % B52 = B52 - 1) ∧
    (BN254_P % 2 = 1 ∧ 4 * BN254_P ≤ B52 ^ 5) ∧
    (ED25519_ORDER % 2 = 1 ∧ 4 * ED25519_ORDER ≤ B52 ^ 5) ∧
    (NIST_P384_P % 2 = 1 ∧ 4 * NIST_P384_P ≤ B52 ^ 8) := by
  unfold NIST_P192_P NIST_P256_P BN254_P ED25519_ORDER NIST_P384_P B52
  norm_num

end Exact.CurvesAndMont
