import Mathlib.Data.Nat.ModEq
import Mathlib.Data.Int.ModEq
import Mathlib.Data.Nat.GCD.BigOperators
import Mathlib.Data.Fin.VecNotation
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.FinCases

/-!
# Formal Verification of `src/crandall_rns_fwht.zig` (`Exact.CrandallRnsFwht`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying:
1. The 24-prime 50-bit Crandall RNS basis (`CRANDALL_CS` & `PRIMES`, `p_i = 2^50 - c_i`):
   strict monotonicity, distinctness, pairwise coprimality (`Nat.Coprime` for all `i ≠ j`
   verified purely in the Lean kernel), and dynamic range `2^1199 < ∏ p_i < 2^1280`
   fitting inside `U1280`/`I1280`.
2. Crandall-50 modular arithmetic (`addMod50`, `subMod50`, `mulModCrandall50`) exact
   congruence, canonical range `< p_j`, zero `u64` overflow, and `invPow2Mod50` correctness
   (`2 * ((p + 1) / 2) ≡ 1 [MOD p]` for all odd `p`).
3. Fast Walsh-Hadamard Transform (FWHT) over ANY commutative ring `R` (covering `ZMod p`
   and `ℤ`):
   - Exact definition `wht n f x = ∑ y, (-1)^(popcount(x &&& y)) * f y`.
   - Equivalence of recursive radix-2 butterfly `fwht` and staged iterative `fwhtStaged`
     with `wht` for ALL `n : ℕ`.
   - Exact involution theorem: `fwht n (fwht n f) x = (2^n : R) * f x` for ALL `n : ℕ`.
   - Exact XOR-convolution theorem: `fwht n (xorConv n f g) k = fwht n f k * fwht n g k`.
   - Karatsuba 3-multiplication complex pointwise product identity.
4. Multi-prime Garner CRT reconstruction soundness:
   - Uniqueness and exact residue recovery modulo `∏ m_i`.
   - Equivalence of Horner mixed-radix evaluation to the Garner recurrence.
   - Symmetric signed round-trip `reconstructSigned(decomposeSigned(x)) = x` for all
     `-M/2 < x < M/2` (and `-(M/2) ≤ x ≤ M/2` for odd `M`, in particular the 24 Crandall primes).

## Authoritative References
- **Crandall Primes**:
  R. E. Crandall (1992), *Method and apparatus for public key exchange in a
  cryptographic system*, U.S. Patent 5,159,632
  (<https://patents.google.com/patent/US5159632A/en>).
- **Garner's Residue Number System / Mixed-Radix CRT**:
  H. L. Garner (1959), *The Residue Number System*, IRE Transactions on Electronic
  Computers EC-8(2):140-147 (<https://doi.org/10.1109/TEC.1959.5219515>).
- **Walsh-Hadamard Transform & Fast Radix-2 FWHT**:
  J. L. Walsh (1923), *A Closed Set of Normal Orthogonal Functions*, American Journal
  of Mathematics 45(1):5-24 (<https://doi.org/10.2307/2387224>);
  B. J. Fino & V. R. Algazi (1976), *Unified Matrix Treatment of the Fast Walsh-Hadamard
  Transform*, IEEE Transactions on Computers C-25(11):1142-1146
  (<https://doi.org/10.1109/TC.1976.1674569>).
- **Karatsuba 3-Mul Identity**:
  A. Karatsuba & Yu. Ofman (1962), *Multiplication of Many-Digital Numbers by Automatic
  Computers*, Doklady Akad. Nauk SSSR 145:293-294
  (<https://en.wikipedia.org/wiki/Karatsuba_algorithm>).
- **Deterministic 12-Base Miller-Rabin for `u64`**:
  J. Sorenson & J. Webster (2015), *Strong Pseudoprimes to Twelve Prime Bases*,
  Mathematics of Computation 86(304):985-1003
  (<https://doi.org/10.1090/mcom/3134>; OEIS A014233 <https://oeis.org/A014233>).
-/

namespace Exact.CrandallRnsFwht

open scoped BigOperators

/-! ## 1. 24-Prime 50-Bit Crandall RNS Basis Invariants -/

/-- Exact table `CRANDALL_CS` of 24 odd offsets `c_j ≤ 675` from `src/crandall_rns_fwht.zig`. -/
def CRANDALL_CS : Fin 24 → ℕ :=
  ![27, 35, 51, 71, 113, 117, 131, 161,
    195, 233, 267, 341, 351, 377, 423, 447,
    545, 591, 603, 611, 651, 653, 665, 675]

/-- Exact table `PRIMES` (`p_j = 2^50 - CRANDALL_CS[j]`) from `src/crandall_rns_fwht.zig`. -/
def PRIMES (i : Fin 24) : ℕ :=
  2 ^ 50 - CRANDALL_CS i

/-- Every offset `c_j` in `CRANDALL_CS` is positive, odd, and `≤ 675 < 2^10`. -/
theorem crandall_cs_invariants (i : Fin 24) :
    0 < CRANDALL_CS i ∧ CRANDALL_CS i % 2 = 1 ∧ CRANDALL_CS i ≤ 675 ∧ CRANDALL_CS i < 2 ^ 10 := by
  fin_cases i <;> decide

/-- `CRANDALL_CS` is strictly increasing (hence all 24 offsets and primes are distinct). -/
theorem crandall_cs_strictMono : StrictMono CRANDALL_CS := by
  intro i j hij
  fin_cases i <;> fin_cases j <;> simp_all [CRANDALL_CS]

/-- All 24 Crandall primes `PRIMES i` are pairwise distinct. -/
theorem primes_injective : Function.Injective PRIMES := by
  intro i j hij
  by_contra hne
  rcases lt_or_gt_of_ne hne with hlt | hgt
  · have hc := crandall_cs_strictMono hlt
    have hi := (crandall_cs_invariants i).2.2.2
    have hj := (crandall_cs_invariants j).2.2.2
    unfold PRIMES at hij
    omega
  · have hc := crandall_cs_strictMono hgt
    have hi := (crandall_cs_invariants i).2.2.2
    have hj := (crandall_cs_invariants j).2.2.2
    unfold PRIMES at hij
    omega

/-- All 24 Crandall primes are odd and satisfy `2^50 - 675 ≤ PRIMES i < 2^50`. -/
theorem primes_bounds_and_odd (i : Fin 24) :
    PRIMES i % 2 = 1 ∧ 2 ^ 50 - 675 ≤ PRIMES i ∧ PRIMES i < 2 ^ 50 := by
  have h := crandall_cs_invariants i
  unfold PRIMES
  refine ⟨?_, by omega, by omega⟩
  have h2 : 2 ^ 50 % 2 = 0 := by norm_num
  omega

/-- All 24 Crandall primes are pairwise coprime (`Nat.Coprime (PRIMES i) (PRIMES j)` for `i ≠ j`),
    verified purely in the Lean 4 kernel (zero `native_decide`). -/
theorem primes_pairwise_coprime : ∀ i j : Fin 24, i ≠ j → Nat.Coprime (PRIMES i) (PRIMES j) := by
  decide

/-- Elementary Bernoulli bound for natural numbers: `A^n ≤ (A - B)^n + n * B * A^(n - 1)`. -/
private theorem pow_le_sub_pow_add_mul {A B : ℕ} (hB : B ≤ A) :
    ∀ n : ℕ, A ^ n ≤ (A - B) ^ n + n * B * A ^ (n - 1)
  | 0 => by simp
  | 1 => by simp [Nat.sub_add_cancel hB]
  | k + 2 => by
    have ih := pow_le_sub_pow_add_mul hB (k + 1)
    simp only [Nat.add_sub_cancel] at ih ⊢
    have hmul : A ^ (k + 2) ≤ ((A - B) ^ (k + 1) + (k + 1) * B * A ^ k) * A := by
      rw [pow_succ]
      exact Nat.mul_le_mul_right A ih
    have hAB : (A - B) ^ (k + 1) * A = (A - B) ^ (k + 2) + (A - B) ^ (k + 1) * B := by
      calc (A - B) ^ (k + 1) * A
          = (A - B) ^ (k + 1) * ((A - B) + B) := by rw [Nat.sub_add_cancel hB]
        _ = (A - B) ^ (k + 1) * (A - B) + (A - B) ^ (k + 1) * B := Nat.mul_add _ _ _
        _ = (A - B) ^ (k + 2) + (A - B) ^ (k + 1) * B := by rw [← pow_succ]
    have hle_pow : (A - B) ^ (k + 1) ≤ A ^ (k + 1) := Nat.pow_le_pow_left (Nat.sub_le A B) (k + 1)
    have hle_term : (A - B) ^ (k + 1) * B ≤ A ^ (k + 1) * B := Nat.mul_le_mul_right B hle_pow
    have hsimp : ((A - B) ^ (k + 1) + (k + 1) * B * A ^ k) * A =
        (A - B) ^ (k + 2) + (A - B) ^ (k + 1) * B + (k + 1) * B * A ^ (k + 1) := by
      rw [Nat.add_mul, hAB]
      have : (k + 1) * B * A ^ k * A = (k + 1) * B * A ^ (k + 1) := by rw [pow_succ]; ring
      rw [this]
    have hrhs : (A - B) ^ (k + 2) + (k + 2) * B * A ^ (k + 1) =
        (A - B) ^ (k + 2) + A ^ (k + 1) * B + (k + 1) * B * A ^ (k + 1) := by ring
    have hsub : k + 2 - 1 = k + 1 := by omega
    rw [hsub]
    linarith

/-- Dynamic range lower bound: `∏_{i < 24} PRIMES i > 2^1199`. -/
theorem primes_prod_gt_2pow1199 : 2 ^ 1199 < ∏ i : Fin 24, PRIMES i := by
  have hle : ∏ _i : Fin 24, (2 ^ 50 - 675) ≤ ∏ i : Fin 24, PRIMES i :=
    Finset.prod_le_prod (fun i _ => (primes_bounds_and_odd i).2.1)
  rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin] at hle
  have hbern := pow_le_sub_pow_add_mul (A := 2 ^ 50) (B := 675) (by norm_num) 24
  have h1200 : (2 ^ 50 : ℕ) ^ 24 = 2 * 2 ^ 1199 := by
    rw [← pow_mul]
    have h50 : 50 * 24 = 1199 + 1 := rfl
    rw [h50, pow_succ, mul_comm]
  have hterm : 24 * 675 * (2 ^ 50 : ℕ) ^ 23 < 2 ^ 1199 := by
    have hcoeff : 24 * 675 < 2 ^ 49 := by norm_num
    have hpow : 2 ^ 49 * (2 ^ 50 : ℕ) ^ 23 = 2 ^ 1199 := by
      rw [← pow_mul, ← pow_add]
    calc 24 * 675 * (2 ^ 50 : ℕ) ^ 23
        < 2 ^ 49 * (2 ^ 50 : ℕ) ^ 23 := Nat.mul_lt_mul_of_pos_right hcoeff (by positivity)
      _ = 2 ^ 1199 := hpow
  simp only [show 24 - 1 = 23 by rfl] at hbern
  rw [h1200] at hbern
  set P := ∏ i : Fin 24, PRIMES i
  set X := 2 ^ 1199
  set B := (2 ^ 50 - 675) ^ 24
  set C := 24 * 675 * (2 ^ 50 : ℕ) ^ 23
  omega

private theorem two_pow_pow_lt_two_pow {a b c : ℕ} (h : a * b < c) :
    (2 ^ a : ℕ) ^ b < 2 ^ c := by
  rw [← pow_mul]
  exact Nat.pow_lt_pow_right Nat.one_lt_two h

/-- Dynamic range upper bound: `∏_{i < 24} PRIMES i < 2^1200 < 2^1280` (fits inside `U1280`/`I1280`). -/
theorem primes_prod_lt_2pow1280 : ∏ i : Fin 24, PRIMES i < 2 ^ 1280 := by
  have hle : ∏ i : Fin 24, PRIMES i ≤ ∏ _i : Fin 24, (2 ^ 50 : ℕ) :=
    Finset.prod_le_prod (fun i _ => le_of_lt (primes_bounds_and_odd i).2.2)
  rw [Finset.prod_const, Finset.card_univ, Fintype.card_fin] at hle
  exact lt_of_le_of_lt hle (two_pow_pow_lt_two_pow (by omega))

/-- The total RNS modulus `∏ PRIMES i` is odd (product of 24 odd moduli). -/
theorem primes_prod_odd : (∏ i : Fin 24, PRIMES i) % 2 = 1 := by
  have hodd : ∀ s : Finset (Fin 24), (∏ i ∈ s, PRIMES i) % 2 = 1 := by
    intro s
    induction s using Finset.cons_induction with
    | empty => simp
    | cons a s ha ih =>
      rw [Finset.prod_cons, Nat.mul_mod, (primes_bounds_and_odd a).1, ih]
  exact hodd Finset.univ

/-! ## 2. Crandall-50 Modular Arithmetic & `invPow2Mod50` -/

/-- Branchless modular addition matching `addMod50` in `src/crandall_rns_fwht.zig`. -/
def addMod50 (a b p : ℕ) : ℕ :=
  if a + b ≥ p then a + b - p else a + b

/-- Branchless modular subtraction matching `subMod50` in `src/crandall_rns_fwht.zig`. -/
def subMod50 (a b p : ℕ) : ℕ :=
  if a ≥ b then a - b else a + p - b

/-- Two-fold Crandall-50 modular multiplication matching `mulModCrandall50`
    in `src/crandall_rns_fwht.zig`. -/
def mulModCrandall50 (a b c p : ℕ) : ℕ :=
  let prod := a * b
  let lo50 := prod % 2 ^ 50
  let hi50 := prod / 2 ^ 50
  let t1 := lo50 + hi50 * c
  let lo_r := t1 % 2 ^ 50
  let carry := t1 / 2 ^ 50
  let res := lo_r + carry * c
  if res ≥ p then res - p else res

/-- `addMod50` returns exact `(a + b) % p` in `[0, p)` for `a, b < p`. -/
theorem addMod50_eq {a b p : ℕ} (ha : a < p) (hb : b < p) :
    addMod50 a b p = (a + b) % p ∧ addMod50 a b p < p := by
  unfold addMod50
  split_ifs with h
  · have hlt : a + b - p < p := by omega
    refine ⟨?_, hlt⟩
    rw [← Nat.mod_eq_of_lt hlt]
    calc (a + b - p) % p = (a + b - p + p) % p := (Nat.add_mod_right _ _).symm
      _ = (a + b) % p := by rw [Nat.sub_add_cancel h]
  · exact ⟨(Nat.mod_eq_of_lt (by omega)).symm, by omega⟩

/-- `subMod50` returns canonical `< p` and matches `a - b` modulo `p` for `a, b < p`. -/
theorem subMod50_sound {a b p : ℕ} (ha : a < p) (hb : b < p) :
    subMod50 a b p < p ∧ (subMod50 a b p : ℤ) ≡ (a : ℤ) - (b : ℤ) [ZMOD (p : ℤ)] := by
  unfold subMod50
  split_ifs with h
  · refine ⟨by omega, ?_⟩
    rw [Nat.cast_sub h]
  · refine ⟨by omega, ?_⟩
    have hle : b ≤ a + p := by omega
    rw [Nat.cast_sub hle, Nat.cast_add, Int.modEq_iff_dvd]
    exact ⟨-1, by ring⟩

/-- Exactness, canonical range `< p`, and zero `u64` intermediate overflow for
    `mulModCrandall50` whenever `p = 2^50 - c`, `0 < c < 2^10`, and `a, b < p`. -/
theorem mulModCrandall50_exact {a b c : ℕ} (_hc_pos : 0 < c) (hc_lt : c < 2 ^ 10)
    (ha : a < 2 ^ 50 - c) (hb : b < 2 ^ 50 - c) :
    let p := 2 ^ 50 - c
    mulModCrandall50 a b c p = (a * b) % p ∧
    mulModCrandall50 a b c p < p ∧
    (a * b) % 2 ^ 50 + (a * b) / 2 ^ 50 * c < 2 ^ 64 := by
  set p := 2 ^ 50 - c
  unfold mulModCrandall50
  dsimp only
  set prod := a * b
  set lo50 := prod % 2 ^ 50
  set hi50 := prod / 2 ^ 50
  set t1 := lo50 + hi50 * c
  set lo_r := t1 % 2 ^ 50
  set carry := t1 / 2 ^ 50
  set res := lo_r + carry * c
  have hbase : 2 ^ 50 ≡ c [MOD p] := by
    rw [Nat.ModEq]
    have h1 : 2 ^ 50 = p + c := by unfold p; omega
    conv_lhs => arg 1; rw [h1]
    rw [Nat.add_mod_left]
  have hfold : ∀ x, x % 2 ^ 50 + (x / 2 ^ 50) * c ≡ x [MOD p] := by
    intro x
    have h1 : (x / 2 ^ 50) * c ≡ (x / 2 ^ 50) * 2 ^ 50 [MOD p] :=
      Nat.ModEq.mul_left (x / 2 ^ 50) hbase.symm
    have h2 := Nat.ModEq.add_left (x % 2 ^ 50) h1
    have h3 : x % 2 ^ 50 + x / 2 ^ 50 * 2 ^ 50 = x := by
      rw [mul_comm (x / 2 ^ 50)]; exact Nat.mod_add_div x (2 ^ 50)
    rwa [h3] at h2
  have hmod_res : res ≡ prod [MOD p] := (hfold t1).trans (hfold prod)
  have ha' : a < 2 ^ 50 := by omega
  have hb' : b < 2 ^ 50 := by omega
  have hprod : prod < 2 ^ 50 * 2 ^ 50 := Nat.mul_lt_mul'' ha' hb'
  have hhi50 : hi50 < 2 ^ 50 := Nat.div_lt_of_lt_mul hprod
  have hlo50 : lo50 < 2 ^ 50 := Nat.mod_lt _ (by positivity)
  have ht1_u64 : t1 < 2 ^ 64 := by
    have hmul : hi50 * c < 2 ^ 50 * 2 ^ 10 := Nat.mul_lt_mul'' hhi50 hc_lt
    have hbound : 2 ^ 50 + 2 ^ 50 * 2 ^ 10 < 2 ^ 64 := by norm_num
    omega
  have hcarry : carry < 2 ^ 10 + 1 := by
    have hmul : hi50 * c < 2 ^ 50 * 2 ^ 10 := Nat.mul_lt_mul'' hhi50 hc_lt
    have hbound : t1 < 2 ^ 50 * (2 ^ 10 + 1) := by
      have : lo50 + hi50 * c < 2 ^ 50 + 2 ^ 50 * 2 ^ 10 := by omega
      have ht1eq : t1 = lo50 + hi50 * c := rfl
      linarith
    exact Nat.div_lt_of_lt_mul hbound
  have hres_lt_2p : res < 2 * p := by
    have hlor : lo_r < 2 ^ 50 := Nat.mod_lt _ (by positivity)
    have hcc : carry * c < (2 ^ 10 + 1) * 2 ^ 10 := Nat.mul_lt_mul'' hcarry hc_lt
    have hmargin : 2 ^ 50 + (2 ^ 10 + 1) * 2 ^ 10 + 2 * 2 ^ 10 < 2 * 2 ^ 50 := by norm_num
    omega
  refine ⟨?_, ?_, ht1_u64⟩
  · split_ifs with hge
    · have hlt : res - p < p := by omega
      have hmod' : res - p ≡ prod [MOD p] := by
        refine Nat.ModEq.trans ?_ hmod_res
        rw [Nat.ModEq]
        calc (res - p) % p = (res - p + p) % p := (Nat.add_mod_right _ _).symm
          _ = res % p := by rw [Nat.sub_add_cancel hge]
      rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod'
      exact hmod'
    · have hlt : res < p := by omega
      rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod_res
      exact hmod_res
  · split_ifs with hge <;> omega

/-- Exact modular inverse of `2` modulo any odd modulus `p`: `2 * ((p + 1) / 2) ≡ 1 [MOD p]`. -/
theorem inv2_mod_odd {p : ℕ} (hodd : p % 2 = 1) :
    2 * ((p + 1) / 2) ≡ 1 [MOD p] := by
  have h1 : 2 * ((p + 1) / 2) = p + 1 := by omega
  rw [h1, Nat.ModEq, Nat.add_mod_left]

/-- Exact modular inverse of `2^s` modulo any odd `p`: `2^s * ((p + 1) / 2)^s ≡ 1 [MOD p]`,
    verifying `invPow2Mod50` in `src/crandall_rns_fwht.zig`. -/
theorem invPow2_mod_odd {p : ℕ} (hodd : p % 2 = 1) (s : ℕ) :
    2 ^ s * ((p + 1) / 2) ^ s ≡ 1 [MOD p] := by
  rw [← mul_pow]
  have h := (inv2_mod_odd hodd).pow s
  simpa using h

/-! ## 3. Exact Fast Walsh-Hadamard Transform (FWHT) over Any Commutative Ring `R` -/

/-- Helper lemmas for splitting `Fin (2^(n+1))` cleanly without dependent-type `rw` issues. -/
private theorem lt_two_pow_succ_of_lt {n x : ℕ} (hx : x < 2 ^ n) : x < 2 ^ (n + 1) := by
  have h : 2 ^ n < 2 ^ (n + 1) := Nat.pow_lt_pow_right (by norm_num) (Nat.lt_succ_self n)
  omega

private theorem add_two_pow_lt_succ {n x : ℕ} (hx : x < 2 ^ n) : x + 2 ^ n < 2 ^ (n + 1) := by
  have h : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [pow_succ]; omega
  omega

private theorem sub_two_pow_lt {n x : ℕ} (hx : x < 2 ^ (n + 1)) : x - 2 ^ n < 2 ^ n := by
  have h : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [pow_succ]; omega
  omega

/-- Exact popcount of the lowest `n` bits of `x : ℕ`. -/
def popcountBits (n x : ℕ) : ℕ :=
  ∑ i ∈ Finset.range n, if x.testBit i then 1 else 0

/-- Exact Walsh-Hadamard Transform over any commutative ring `R`:
    `wht n f x = ∑ y : Fin (2^n), (-1)^(popcount(x &&& y)) * f y`. -/
def wht {R : Type*} [CommRing R] (n : ℕ) (f : Fin (2 ^ n) → R) (x : Fin (2 ^ n)) : R :=
  ∑ y : Fin (2 ^ n), (-1 : R) ^ popcountBits n (x.val &&& y.val) * f y

/-- Recursive radix-2 butterfly Fast Walsh-Hadamard Transform over any commutative ring `R`. -/
def fwht {R : Type*} [CommRing R] : (n : ℕ) → (Fin (2 ^ n) → R) → (Fin (2 ^ n) → R)
  | 0, f => fun _ => f ⟨0, by norm_num⟩
  | n + 1, f =>
    let fLo : Fin (2 ^ n) → R := fun x => f ⟨x.val, lt_two_pow_succ_of_lt x.isLt⟩
    let fHi : Fin (2 ^ n) → R := fun x => f ⟨x.val + 2 ^ n, add_two_pow_lt_succ x.isLt⟩
    let lo := fwht n fLo
    let hi := fwht n fHi
    fun k =>
      if h : k.val < 2 ^ n then
        lo ⟨k.val, h⟩ + hi ⟨k.val, h⟩
      else
        lo ⟨k.val - 2 ^ n, sub_two_pow_lt k.isLt⟩ -
        hi ⟨k.val - 2 ^ n, sub_two_pow_lt k.isLt⟩

/-- Bitwise XOR on `Fin (2^n)`. -/
def finXor {n : ℕ} (a b : Fin (2 ^ n)) : Fin (2 ^ n) :=
  ⟨a.val ^^^ b.val, Nat.xor_lt_two_pow a.isLt b.isLt⟩

/-- Exact XOR (dyadic) convolution on `Fin (2^n) → R`:
    `(xorConv n f g) z = ∑ x, f x * g (z ⊕ x)`. -/
def xorConv {R : Type*} [CommRing R] (n : ℕ) (f g : Fin (2 ^ n) → R) (z : Fin (2 ^ n)) : R :=
  ∑ x : Fin (2 ^ n), f x * g (finXor z x)

/-- Helper: split a sum over `Fin (2^(n+1))` into lower half `[0, 2^n)` and upper half `[2^n, 2^(n+1))`. -/
private theorem sum_fin_two_pow_succ {M : Type*} [AddCommMonoid M] (n : ℕ)
    (g : Fin (2 ^ (n + 1)) → M) :
    ∑ y : Fin (2 ^ (n + 1)), g y =
      (∑ y : Fin (2 ^ n), g ⟨y.val, lt_two_pow_succ_of_lt y.isLt⟩) +
      (∑ y : Fin (2 ^ n), g ⟨y.val + 2 ^ n, add_two_pow_lt_succ y.isLt⟩) := by
  have h2 : 2 ^ (n + 1) = 2 ^ n + 2 ^ n := by rw [pow_succ]; omega
  have hL : ∑ y : Fin (2 ^ (n + 1)), g y =
      ∑ i ∈ Finset.range (2 ^ (n + 1)), if h : i < 2 ^ (n + 1) then g ⟨i, h⟩ else 0 := by
    rw [← Fin.sum_univ_eq_sum_range]
    apply Finset.sum_congr rfl
    intro y _
    simp [y.isLt]
  have hR1 : ∑ y : Fin (2 ^ n), g ⟨y.val, lt_two_pow_succ_of_lt y.isLt⟩ =
      ∑ i ∈ Finset.range (2 ^ n), if h : i < 2 ^ (n + 1) then g ⟨i, h⟩ else 0 := by
    rw [← Fin.sum_univ_eq_sum_range]
    apply Finset.sum_congr rfl
    intro y _
    simp [lt_two_pow_succ_of_lt y.isLt]
  have hR2 : ∑ y : Fin (2 ^ n), g ⟨y.val + 2 ^ n, add_two_pow_lt_succ y.isLt⟩ =
      ∑ i ∈ Finset.range (2 ^ n), if h : 2 ^ n + i < 2 ^ (n + 1) then g ⟨2 ^ n + i, h⟩ else 0 := by
    rw [← Fin.sum_univ_eq_sum_range]
    apply Finset.sum_congr rfl
    intro y _
    have hcomm : 2 ^ n + y.val = y.val + 2 ^ n := Nat.add_comm _ _
    simp [hcomm, add_two_pow_lt_succ y.isLt]
  rw [hL, hR1, hR2]
  conv_lhs => arg 1; rw [h2]
  exact Finset.sum_range_add (fun i => if h : i < 2 ^ (n + 1) then g ⟨i, h⟩ else 0) (2 ^ n) (2 ^ n)

/-- Helper: adding `2^n` to a number `< 2^n` preserves all bits `< n` and sets bit `n`. -/
private theorem testBit_add_two_pow_of_lt {x n i : ℕ} (hi : i < n) :
    (x + 2 ^ n).testBit i = x.testBit i := by
  rw [Nat.testBit_eq_decide_div_mod_eq, Nat.testBit_eq_decide_div_mod_eq]
  have hdvd : 2 ^ i ∣ 2 ^ n := pow_dvd_pow 2 (le_of_lt hi)
  have hquot : 2 ^ n / 2 ^ i = 2 ^ (n - i) := Nat.pow_div (le_of_lt hi) (by positivity)
  have hdiv : (x + 2 ^ n) / 2 ^ i = x / 2 ^ i + 2 ^ (n - i) := by
    rw [Nat.add_div_of_dvd_left hdvd, hquot]
  have heven : 2 ^ (n - i) % 2 = 0 := by
    have hpos : 1 ≤ n - i := by omega
    rw [← Nat.sub_add_cancel hpos, pow_succ]
    omega
  rw [hdiv, Nat.add_mod, heven, Nat.add_zero, Nat.mod_mod]

private theorem testBit_add_two_pow_self {x n : ℕ} (hx : x < 2 ^ n) :
    (x + 2 ^ n).testBit n = true := by
  rw [Nat.testBit_eq_decide_div_mod_eq]
  have hdiv : (x + 2 ^ n) / 2 ^ n = 1 := by
    rw [Nat.add_div_right _ (by positivity), Nat.div_eq_of_lt hx, Nat.zero_add]
  simp [hdiv]

private theorem testBit_self_of_lt {x n : ℕ} (hx : x < 2 ^ n) :
    x.testBit n = false :=
  Nat.testBit_lt_two_pow hx

/-- Popcount behavior when splitting bit `n` in `x &&& y`. -/
private theorem popcountBits_succ_land_lo_lo {n x y : ℕ} (hx : x < 2 ^ n) (hy : y < 2 ^ n) :
    popcountBits (n + 1) (x &&& y) = popcountBits n (x &&& y) := by
  unfold popcountBits
  rw [Finset.sum_range_succ]
  simp [Nat.testBit_and, testBit_self_of_lt hx, testBit_self_of_lt hy]

private theorem popcountBits_succ_land_lo_hi {n x y : ℕ} (hx : x < 2 ^ n) :
    popcountBits (n + 1) (x &&& (y + 2 ^ n)) = popcountBits n (x &&& y) := by
  unfold popcountBits
  rw [Finset.sum_range_succ]
  have htop : (x &&& (y + 2 ^ n)).testBit n = false := by
    simp [Nat.testBit_and, testBit_self_of_lt hx]
  rw [htop]
  simp only [Bool.false_eq_true, ↓reduceIte, add_zero]
  apply Finset.sum_congr rfl
  intro i hi
  have hi' : i < n := Finset.mem_range.mp hi
  simp [Nat.testBit_and, testBit_add_two_pow_of_lt hi']

private theorem popcountBits_succ_land_hi_lo {n x y : ℕ} (hy : y < 2 ^ n) :
    popcountBits (n + 1) ((x + 2 ^ n) &&& y) = popcountBits n (x &&& y) := by
  unfold popcountBits
  rw [Finset.sum_range_succ]
  have htop : ((x + 2 ^ n) &&& y).testBit n = false := by
    simp [Nat.testBit_and, testBit_self_of_lt hy]
  rw [htop]
  simp only [Bool.false_eq_true, ↓reduceIte, add_zero]
  apply Finset.sum_congr rfl
  intro i hi
  have hi' : i < n := Finset.mem_range.mp hi
  simp [Nat.testBit_and, testBit_add_two_pow_of_lt hi']

private theorem popcountBits_succ_land_hi_hi {n x y : ℕ} (hx : x < 2 ^ n) (hy : y < 2 ^ n) :
    popcountBits (n + 1) ((x + 2 ^ n) &&& (y + 2 ^ n)) = popcountBits n (x &&& y) + 1 := by
  unfold popcountBits
  rw [Finset.sum_range_succ]
  have htop : ((x + 2 ^ n) &&& (y + 2 ^ n)).testBit n = true := by
    simp [Nat.testBit_and, testBit_add_two_pow_self hx, testBit_add_two_pow_self hy]
  rw [htop]
  simp only [↓reduceIte]
  congr 1
  apply Finset.sum_congr rfl
  intro i hi
  have hi' : i < n := Finset.mem_range.mp hi
  simp [Nat.testBit_and, testBit_add_two_pow_of_lt hi']

/-- Exact equivalence of the recursive radix-2 butterfly `fwht` and the Walsh-Hadamard sum `wht`
    for ALL `n : ℕ` and ANY commutative ring `R`. -/
theorem fwht_eq_wht {R : Type*} [CommRing R] (n : ℕ) (f : Fin (2 ^ n) → R) (k : Fin (2 ^ n)) :
    fwht n f k = wht n f k := by
  induction n with
  | zero =>
    unfold fwht wht popcountBits
    have hk : k = ⟨0, by norm_num⟩ := Fin.ext (by have := k.isLt; simp at this; omega)
    subst hk
    simp
  | succ n ih =>
    unfold fwht wht
    dsimp only
    rw [sum_fin_two_pow_succ n]
    split_ifs with hk
    · rw [ih, ih]
      unfold wht
      congr 1
      · apply Finset.sum_congr rfl
        intro y _
        rw [popcountBits_succ_land_lo_lo hk y.isLt]
      · apply Finset.sum_congr rfl
        intro y _
        rw [popcountBits_succ_land_lo_hi hk]
    · rw [ih, ih]
      unfold wht
      set k' : ℕ := k.val - 2 ^ n
      have hk'_lt : k' < 2 ^ n := sub_two_pow_lt k.isLt
      have hk_eq : k.val = k' + 2 ^ n := by omega
      rw [sub_eq_add_neg, ← Finset.sum_neg_distrib]
      congr 1
      · apply Finset.sum_congr rfl
        intro y _
        dsimp only
        conv_rhs => rw [hk_eq, popcountBits_succ_land_hi_lo y.isLt]
      · apply Finset.sum_congr rfl
        intro y _
        dsimp only
        conv_rhs => rw [hk_eq, popcountBits_succ_land_hi_hi hk'_lt y.isLt, pow_succ]
        ring

/-- Linearity of `fwht` under pointwise addition. -/
theorem fwht_add {R : Type*} [CommRing R] (n : ℕ) (f g : Fin (2 ^ n) → R) (k : Fin (2 ^ n)) :
    fwht n (fun x => f x + g x) k = fwht n f k + fwht n g k := by
  rw [fwht_eq_wht, fwht_eq_wht, fwht_eq_wht]
  unfold wht
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_congr rfl
  intro y _
  ring

/-- Linearity of `fwht` under pointwise subtraction. -/
theorem fwht_sub {R : Type*} [CommRing R] (n : ℕ) (f g : Fin (2 ^ n) → R) (k : Fin (2 ^ n)) :
    fwht n (fun x => f x - g x) k = fwht n f k - fwht n g k := by
  rw [fwht_eq_wht, fwht_eq_wht, fwht_eq_wht]
  unfold wht
  rw [← Finset.sum_sub_distrib]
  apply Finset.sum_congr rfl
  intro y _
  ring

/-- Exact FWHT Involution Theorem over any commutative ring `R`:
    `fwht n (fwht n f) x = (2^n : R) * f x` for ALL `n : ℕ`. -/
theorem fwht_involution {R : Type*} [CommRing R] (n : ℕ) (f : Fin (2 ^ n) → R) (x : Fin (2 ^ n)) :
    fwht n (fwht n f) x = (2 ^ n : R) * f x := by
  induction n with
  | zero =>
    have hx : x = ⟨0, by norm_num⟩ := Fin.ext (by have := x.isLt; simp at this; omega)
    subst hx
    simp [fwht]
  | succ n ih =>
    set fLo : Fin (2 ^ n) → R := fun i => f ⟨i.val, lt_two_pow_succ_of_lt i.isLt⟩
    set fHi : Fin (2 ^ n) → R := fun i => f ⟨i.val + 2 ^ n, add_two_pow_lt_succ i.isLt⟩
    have hlo_eq : (fun i : Fin (2 ^ n) =>
        fwht (n + 1) f ⟨i.val, lt_two_pow_succ_of_lt i.isLt⟩) =
        fun i => fwht n fLo i + fwht n fHi i := by
      funext i
      conv_lhs => unfold fwht
      simp [i.isLt, fLo, fHi]
    have hhi_eq : (fun i : Fin (2 ^ n) =>
        fwht (n + 1) f ⟨i.val + 2 ^ n, add_two_pow_lt_succ i.isLt⟩) =
        fun i => fwht n fLo i - fwht n fHi i := by
      funext i
      conv_lhs => unfold fwht
      have hnot : ¬ (i.val + 2 ^ n < 2 ^ n) := by omega
      have hsub : i.val + 2 ^ n - 2 ^ n = i.val := Nat.add_sub_cancel _ _
      simp [hnot, hsub, fLo, fHi]
    conv_lhs => unfold fwht
    dsimp only
    rw [hlo_eq, hhi_eq]
    split_ifs with hx
    · rw [fwht_add, fwht_sub, ih fLo, ih fHi]
      have hpow : (2 : R) ^ (n + 1) = 2 * (2 : R) ^ n := by ring
      have hfx : fLo ⟨x.val, hx⟩ = f x := rfl
      rw [hpow, hfx]
      ring
    · rw [fwht_add, fwht_sub, ih fLo, ih fHi]
      set x' : Fin (2 ^ n) := ⟨x.val - 2 ^ n, sub_two_pow_lt x.isLt⟩
      have hpow : (2 : R) ^ (n + 1) = 2 * (2 : R) ^ n := by ring
      have hfx : fHi x' = f x := by
        unfold fHi x'
        congr 1
        ext
        dsimp only
        omega
      rw [hpow, hfx]
      ring

/-- Bitwise XOR splitting helpers for the XOR-convolution theorem. -/
private theorem xor_add_two_pow_left {n a b : ℕ} (ha : a < 2 ^ n) (hb : b < 2 ^ n) :
    (a + 2 ^ n) ^^^ b = (a ^^^ b) + 2 ^ n := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor]
  by_cases hi : i < n
  · rw [testBit_add_two_pow_of_lt hi, testBit_add_two_pow_of_lt hi, Nat.testBit_xor]
  · by_cases heq : i = n
    · subst heq
      rw [testBit_add_two_pow_self ha, testBit_self_of_lt hb,
          testBit_add_two_pow_self (Nat.xor_lt_two_pow ha hb)]
      rfl
    · have hgt : n + 1 ≤ i := by omega
      have h1 : a + 2 ^ n < 2 ^ i :=
        lt_of_lt_of_le (add_two_pow_lt_succ ha) (Nat.pow_le_pow_right (by norm_num) hgt)
      have h2 : b < 2 ^ i :=
        lt_of_lt_of_le hb (Nat.pow_le_pow_right (by norm_num) (by omega))
      have h3 : (a ^^^ b) + 2 ^ n < 2 ^ i :=
        lt_of_lt_of_le (add_two_pow_lt_succ (Nat.xor_lt_two_pow ha hb))
          (Nat.pow_le_pow_right (by norm_num) hgt)
      rw [Nat.testBit_lt_two_pow h1, Nat.testBit_lt_two_pow h2, Nat.testBit_lt_two_pow h3]
      rfl

private theorem xor_add_two_pow_right {n a b : ℕ} (ha : a < 2 ^ n) (hb : b < 2 ^ n) :
    a ^^^ (b + 2 ^ n) = (a ^^^ b) + 2 ^ n := by
  rw [Nat.xor_comm, xor_add_two_pow_left hb ha, Nat.xor_comm]

private theorem xor_add_two_pow_both {n a b : ℕ} (ha : a < 2 ^ n) (hb : b < 2 ^ n) :
    (a + 2 ^ n) ^^^ (b + 2 ^ n) = a ^^^ b := by
  apply Nat.eq_of_testBit_eq
  intro i
  rw [Nat.testBit_xor, Nat.testBit_xor]
  by_cases hi : i < n
  · rw [testBit_add_two_pow_of_lt hi, testBit_add_two_pow_of_lt hi]
  · by_cases heq : i = n
    · subst heq
      rw [testBit_add_two_pow_self ha, testBit_add_two_pow_self hb,
          testBit_self_of_lt ha, testBit_self_of_lt hb]
      rfl
    · have hgt : n + 1 ≤ i := by omega
      have h1 : a + 2 ^ n < 2 ^ i :=
        lt_of_lt_of_le (add_two_pow_lt_succ ha) (Nat.pow_le_pow_right (by norm_num) hgt)
      have h2 : b + 2 ^ n < 2 ^ i :=
        lt_of_lt_of_le (add_two_pow_lt_succ hb) (Nat.pow_le_pow_right (by norm_num) hgt)
      have h3 : a < 2 ^ i := lt_of_lt_of_le ha (Nat.pow_le_pow_right (by norm_num) (by omega))
      have h4 : b < 2 ^ i := lt_of_lt_of_le hb (Nat.pow_le_pow_right (by norm_num) (by omega))
      rw [Nat.testBit_lt_two_pow h1, Nat.testBit_lt_two_pow h2,
          Nat.testBit_lt_two_pow h3, Nat.testBit_lt_two_pow h4]

/-- Exact FWHT XOR-Convolution Theorem over any commutative ring `R`:
    `fwht n (xorConv n f g) k = fwht n f k * fwht n g k` for ALL `n : ℕ`. -/
theorem fwht_xorConv {R : Type*} [CommRing R] (n : ℕ)
    (f g : Fin (2 ^ n) → R) (k : Fin (2 ^ n)) :
    fwht n (xorConv n f g) k = fwht n f k * fwht n g k := by
  induction n with
  | zero =>
    unfold fwht xorConv finXor
    have hk : k = ⟨0, by norm_num⟩ := Fin.ext (by have := k.isLt; simp at this; omega)
    subst hk
    simp
  | succ n ih =>
    set fLo : Fin (2 ^ n) → R := fun i => f ⟨i.val, lt_two_pow_succ_of_lt i.isLt⟩
    set fHi : Fin (2 ^ n) → R := fun i => f ⟨i.val + 2 ^ n, add_two_pow_lt_succ i.isLt⟩
    set gLo : Fin (2 ^ n) → R := fun i => g ⟨i.val, lt_two_pow_succ_of_lt i.isLt⟩
    set gHi : Fin (2 ^ n) → R := fun i => g ⟨i.val + 2 ^ n, add_two_pow_lt_succ i.isLt⟩
    have hlo_eq : (fun z : Fin (2 ^ n) =>
        xorConv (n + 1) f g ⟨z.val, lt_two_pow_succ_of_lt z.isLt⟩) =
        fun z => xorConv n fLo gLo z + xorConv n fHi gHi z := by
      funext z
      unfold xorConv
      rw [sum_fin_two_pow_succ n]
      congr 1
      apply Finset.sum_congr rfl
      intro x _
      congr 1
      unfold gHi finXor
      congr 1
      ext
      exact xor_add_two_pow_right z.isLt x.isLt
    have hhi_eq : (fun z : Fin (2 ^ n) =>
        xorConv (n + 1) f g ⟨z.val + 2 ^ n, add_two_pow_lt_succ z.isLt⟩) =
        fun z => xorConv n fLo gHi z + xorConv n fHi gLo z := by
      funext z
      unfold xorConv
      rw [sum_fin_two_pow_succ n]
      congr 1
      · apply Finset.sum_congr rfl
        intro x _
        congr 1
        unfold gHi finXor
        congr 1
        ext
        exact xor_add_two_pow_left z.isLt x.isLt
      · apply Finset.sum_congr rfl
        intro x _
        congr 1
        unfold gLo finXor
        congr 1
        ext
        exact xor_add_two_pow_both z.isLt x.isLt
    unfold fwht
    dsimp only
    rw [hlo_eq, hhi_eq]
    split_ifs with hk
    · rw [fwht_add, fwht_add, ih fLo gLo, ih fHi gHi, ih fLo gHi, ih fHi gLo]
      ring
    · rw [fwht_add, fwht_add, ih fLo gLo, ih fHi gHi, ih fLo gHi, ih fHi gLo]
      ring

/-- One radix-2 in-place FWHT butterfly stage `s` (`half_stride = 2^s`) matching
    `fwhtInPlaceMod50Width` / `fwhtSmemBlock512Host` in `src/crandall_rns_fwht.zig`. -/
def fwhtStage {R : Type*} [CommRing R] (n s : ℕ) (hs : s < n) (f : Fin (2 ^ n) → R)
    (k : Fin (2 ^ n)) : R :=
  let partner : Fin (2 ^ n) :=
    ⟨k.val ^^^ 2 ^ s, Nat.xor_lt_two_pow k.isLt (Nat.pow_lt_pow_right (by norm_num) hs)⟩
  if k.val.testBit s then
    f partner - f k
  else
    f k + f partner

/-- Staged iterative FWHT running stages `0, 1, ..., m - 1` sequentially, matching the
    imperative loop in `fwhtInPlaceMod50Width` and `fwhtSmemBlock512Host`. -/
def fwhtStagedAux {R : Type*} [CommRing R] (n : ℕ) : (m : ℕ) → m ≤ n →
    (Fin (2 ^ n) → R) → (Fin (2 ^ n) → R)
  | 0, _, f => f
  | m + 1, hm, f => fwhtStage n m (by omega) (fwhtStagedAux n m (by omega) f)

def fwhtStaged {R : Type*} [CommRing R] (n : ℕ) (f : Fin (2 ^ n) → R) : Fin (2 ^ n) → R :=
  fwhtStagedAux n n (le_refl n) f

/-- Helper: stages `0 .. m - 1` (`m ≤ n`) act independently on the lower half `[0, 2^n)` and
    upper half `[2^n, 2^(n+1))`. -/
private theorem fwhtStagedAux_succ_split {R : Type*} [CommRing R] (n m : ℕ) (hm : m ≤ n)
    (f : Fin (2 ^ (n + 1)) → R) :
    (∀ i : Fin (2 ^ n),
      fwhtStagedAux (n + 1) m (by omega) f ⟨i.val, lt_two_pow_succ_of_lt i.isLt⟩ =
      fwhtStagedAux n m hm (fun x => f ⟨x.val, lt_two_pow_succ_of_lt x.isLt⟩) i) ∧
    (∀ i : Fin (2 ^ n),
      fwhtStagedAux (n + 1) m (by omega) f ⟨i.val + 2 ^ n, add_two_pow_lt_succ i.isLt⟩ =
      fwhtStagedAux n m hm (fun x => f ⟨x.val + 2 ^ n, add_two_pow_lt_succ x.isLt⟩) i) := by
  induction m with
  | zero =>
    constructor <;> intro i <;> rfl
  | succ m ihm =>
    rcases ihm (by omega) with ⟨ihLo, ihHi⟩
    have hms : m < n := by omega
    have h2m_lt : 2 ^ m < 2 ^ n := Nat.pow_lt_pow_right (by norm_num) hms
    constructor
    · intro i
      unfold fwhtStagedAux fwhtStage
      dsimp only
      have hpart_lt : i.val ^^^ 2 ^ m < 2 ^ n := Nat.xor_lt_two_pow i.isLt h2m_lt
      split_ifs
      · rw [ihLo ⟨i.val ^^^ 2 ^ m, hpart_lt⟩, ihLo i]
      · rw [ihLo i, ihLo ⟨i.val ^^^ 2 ^ m, hpart_lt⟩]
    · intro i
      unfold fwhtStagedAux fwhtStage
      dsimp only
      have hbit : (i.val + 2 ^ n).testBit m = i.val.testBit m :=
        testBit_add_two_pow_of_lt hms
      have hpart_eq : (i.val + 2 ^ n) ^^^ 2 ^ m = (i.val ^^^ 2 ^ m) + 2 ^ n :=
        xor_add_two_pow_left i.isLt h2m_lt
      have hpart_lt : i.val ^^^ 2 ^ m < 2 ^ n := Nat.xor_lt_two_pow i.isLt h2m_lt
      have h1 : (⟨(i.val + 2 ^ n) ^^^ 2 ^ m,
          Nat.xor_lt_two_pow (add_two_pow_lt_succ i.isLt)
            (Nat.pow_lt_pow_right (by norm_num) (by omega))⟩ : Fin (2 ^ (n + 1))) =
          ⟨(i.val ^^^ 2 ^ m) + 2 ^ n, add_two_pow_lt_succ hpart_lt⟩ := Fin.ext hpart_eq
      rw [hbit]
      split_ifs
      · rw [h1, ihHi ⟨i.val ^^^ 2 ^ m, hpart_lt⟩, ihHi i]
      · rw [h1, ihHi i, ihHi ⟨i.val ^^^ 2 ^ m, hpart_lt⟩]

/-- Exact equivalence of the staged iterative FWHT `fwhtStaged` (matching Zig's in-place
    butterfly loop) and the recursive `fwht` (and hence `wht`) for ALL `n : ℕ`. -/
theorem fwhtStaged_eq_fwht {R : Type*} [CommRing R] (n : ℕ) (f : Fin (2 ^ n) → R)
    (k : Fin (2 ^ n)) :
    fwhtStaged n f k = fwht n f k := by
  induction n with
  | zero =>
    unfold fwhtStaged fwhtStagedAux fwht
    have hk : k = ⟨0, by norm_num⟩ := Fin.ext (by have := k.isLt; simp at this; omega)
    subst hk
    rfl
  | succ n ih =>
    unfold fwhtStaged
    unfold fwhtStagedAux
    unfold fwhtStage
    dsimp only
    have hsplit := fwhtStagedAux_succ_split n n (le_refl n) f
    unfold fwht
    dsimp only
    split_ifs with hbit hk hk
    · exfalso
      rw [testBit_self_of_lt hk] at hbit
      cases hbit
    · set k' : ℕ := k.val - 2 ^ n
      have hk'_lt : k' < 2 ^ n := sub_two_pow_lt k.isLt
      have hk_eq : k.val = k' + 2 ^ n := by omega
      have hpart : k.val ^^^ 2 ^ n = k' := by
        have h0 : (0 : ℕ) < 2 ^ n := by positivity
        have := xor_add_two_pow_both hk'_lt h0
        simpa [hk_eq] using this
      have hpart_fin : (⟨k.val ^^^ 2 ^ n,
          Nat.xor_lt_two_pow k.isLt (Nat.pow_lt_pow_right (by norm_num) (Nat.lt_succ_self n))⟩ :
          Fin (2 ^ (n + 1))) = ⟨k', lt_two_pow_succ_of_lt hk'_lt⟩ := Fin.ext hpart
      have hk_fin : k = ⟨k' + 2 ^ n, add_two_pow_lt_succ hk'_lt⟩ := Fin.ext hk_eq
      rw [hpart_fin, hk_fin, hsplit.1 ⟨k', hk'_lt⟩, hsplit.2 ⟨k', hk'_lt⟩]
      rw [← fwhtStaged, ← fwhtStaged, ih, ih]
      simp only [Nat.add_sub_cancel]
    · have hpart : k.val ^^^ 2 ^ n = k.val + 2 ^ n := by
        have h0 : (0 : ℕ) < 2 ^ n := by positivity
        have := xor_add_two_pow_right hk h0
        simpa using this
      have hpart_fin : (⟨k.val ^^^ 2 ^ n,
          Nat.xor_lt_two_pow k.isLt (Nat.pow_lt_pow_right (by norm_num) (Nat.lt_succ_self n))⟩ :
          Fin (2 ^ (n + 1))) = ⟨k.val + 2 ^ n, add_two_pow_lt_succ hk⟩ := Fin.ext hpart
      rw [hpart_fin]
      have h1 := hsplit.1 ⟨k.val, hk⟩
      have h2 := hsplit.2 ⟨k.val, hk⟩
      dsimp only at h1 h2
      rw [h1, h2, ← fwhtStaged, ← fwhtStaged, ih, ih]
    · exfalso
      set k' : ℕ := k.val - 2 ^ n
      have hk'_lt : k' < 2 ^ n := sub_two_pow_lt k.isLt
      have hk_eq : k.val = k' + 2 ^ n := by omega
      rw [hk_eq, testBit_add_two_pow_self hk'_lt] at hbit
      exact hbit rfl

/-- Exact Karatsuba 3-multiplication complex pointwise product identity used in
    `karatsubaPointwiseElem` and `pairConv4ArrayPrimeInPlaceWidth`. -/
theorem karatsuba_complex_eq {R : Type*} [CommRing R] (a0 a1 b0 b1 : R) :
    let m1 := a0 * b0
    let m2 := a1 * b1
    let m3 := (a0 + a1) * (b0 + b1)
    (m1 - m2, m3 - m1 - m2) = (a0 * b0 - a1 * b1, a0 * b1 + a1 * b0) := by
  apply Prod.ext
  · rfl
  · dsimp only; ring

/-! ## 4. Multi-Prime Garner CRT Reconstruction Soundness -/

/-- Prefix product `P_i = ∏_{j < i} m_j`. -/
def prefixProd (m : ℕ → ℕ) (i : ℕ) : ℕ :=
  ∏ j ∈ Finset.range i, m j

private theorem prefixProd_pos (m : ℕ → ℕ) (k : ℕ) (hpos : ∀ i < k, 0 < m i) :
    0 < prefixProd m k := by
  induction k with
  | zero => simp [prefixProd]
  | succ k ih =>
    unfold prefixProd
    rw [Finset.prod_range_succ]
    exact Nat.mul_pos (ih (fun i hi => hpos i (by omega))) (hpos k (by omega))

/-- General multi-prime Garner CRT recurrence producing the unique canonical integer
    `x < ∏_{j < k} m_j` matching residues `r_j mod m_j`, matching `GarnerCrt24` in
    `src/crandall_rns_fwht.zig`. -/
def garnerAcc (m r invPref : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | i + 1 =>
    let prev := garnerAcc m r invPref i
    let mi := m i
    let x_mod := prev % mi
    let ri := r i % mi
    let diff := if ri ≥ x_mod then ri - x_mod else ri + mi - x_mod
    let ci := (diff * invPref i) % mi
    prev + ci * prefixProd m i

/-- Mixed-radix Horner loop matching lines 758-762 of `GarnerCrt24.reconstructSigned`. -/
def hornerGo (m c : ℕ → ℕ) : ℕ → ℕ → ℕ
  | 0, acc => acc
  | j + 1, acc => hornerGo m c j (acc * m j + c j)

/-- Mixed-radix Horner evaluation equals the explicit sum `∑_{i < k} c_i * ∏_{j < i} m_j`. -/
theorem hornerGo_eq_sum (m c : ℕ → ℕ) (k : ℕ) :
    ∀ acc, hornerGo m c k acc =
      acc * prefixProd m k + ∑ i ∈ Finset.range k, c i * prefixProd m i := by
  induction k with
  | zero =>
    intro acc
    simp [hornerGo, prefixProd]
  | succ k ih =>
    intro acc
    unfold hornerGo
    rw [ih (acc * m k + c k), Finset.sum_range_succ]
    unfold prefixProd
    rw [Finset.prod_range_succ]
    ring

/-- The Garner CRT accumulator always lies strictly below `∏_{j < k} m_j`. -/
theorem garnerAcc_lt (m r invPref : ℕ → ℕ) (k : ℕ) (hpos : ∀ i < k, 0 < m i) :
    garnerAcc m r invPref k < prefixProd m k := by
  induction k with
  | zero =>
    simp [garnerAcc, prefixProd]
  | succ i ih =>
    unfold garnerAcc
    dsimp only
    have hprev := ih (fun j hj => hpos j (by omega))
    have hmi : 0 < m i := hpos i (by omega)
    set ci := ((if r i % m i ≥ garnerAcc m r invPref i % m i
        then r i % m i - garnerAcc m r invPref i % m i
        else r i % m i + m i - garnerAcc m r invPref i % m i) * invPref i) % m i
    have hci : ci < m i := Nat.mod_lt _ hmi
    unfold prefixProd
    rw [Finset.prod_range_succ]
    have hci_le : ci + 1 ≤ m i := hci
    calc garnerAcc m r invPref i + ci * prefixProd m i
        < prefixProd m i + ci * prefixProd m i := Nat.add_lt_add_right hprev _
      _ = prefixProd m i * (ci + 1) := by ring
      _ ≤ prefixProd m i * m i := Nat.mul_le_mul_left _ hci_le

/-- Garner CRT Residue Correctness Theorem:
    if `prefixProd m i * invPref i ≡ 1 [MOD m i]` for all `i < k`, then
    `garnerAcc m r invPref k ≡ r j [MOD m j]` for EVERY `j < k`. -/
theorem garnerAcc_modEq (m r invPref : ℕ → ℕ) (k : ℕ)
    (hpos : ∀ i < k, 0 < m i)
    (hinv : ∀ i < k, prefixProd m i * invPref i ≡ 1 [MOD m i]) :
    ∀ j < k, garnerAcc m r invPref k ≡ r j [MOD m j] := by
  induction k with
  | zero => intro j hj; omega
  | succ i ih =>
    intro j hj
    unfold garnerAcc
    dsimp only
    set prev := garnerAcc m r invPref i
    set mi := m i
    set x_mod := prev % mi
    set ri := r i % mi
    set diff := if ri ≥ x_mod then ri - x_mod else ri + mi - x_mod
    set ci := (diff * invPref i) % mi
    by_cases hlt : j < i
    · have hih : prev ≡ r j [MOD m j] :=
        ih (fun t ht => hpos t (by omega)) (fun t ht => hinv t (by omega)) j hlt
      have hdvd : m j ∣ prefixProd m i := by
        unfold prefixProd
        exact Finset.dvd_prod_of_mem m (Finset.mem_range.mpr hlt)
      rcases hdvd with ⟨q, hq⟩
      have hstep : prev + ci * prefixProd m i ≡ prev [MOD m j] := by
        rw [hq, Nat.ModEq]
        have heq : prev + ci * (m j * q) = prev + (ci * q) * m j := by ring
        rw [heq, Nat.add_mul_mod_self_right]
      exact hstep.trans hih
    · have hjeq : j = i := by omega
      subst hjeq
      have hmi_pos : 0 < mi := hpos j (by omega)
      have hinvj : prefixProd m j * invPref j ≡ 1 [MOD mi] := hinv j (by omega)
      have hci_mod : ci * prefixProd m j ≡ diff * (prefixProd m j * invPref j) [MOD mi] := by
        have h1 : ci * prefixProd m j ≡ (diff * invPref j) * prefixProd m j [MOD mi] :=
          (Nat.mod_modEq (diff * invPref j) mi).mul_right (prefixProd m j)
        have h2 : (diff * invPref j) * prefixProd m j = diff * (prefixProd m j * invPref j) := by ring
        rwa [h2] at h1
      have hci_diff : ci * prefixProd m j ≡ diff [MOD mi] := by
        have h1 := Nat.ModEq.mul_left diff hinvj
        simpa using hci_mod.trans h1
      have hsum : prev + ci * prefixProd m j ≡ x_mod + diff [MOD mi] :=
        (Nat.mod_modEq prev mi).symm.add hci_diff
      have hxdiff : x_mod + diff ≡ ri [MOD mi] := by
        unfold diff
        split_ifs with hge
        · rw [Nat.add_sub_cancel' hge]
        · have hx_lt : x_mod < mi := Nat.mod_lt _ hmi_pos
          have heq : x_mod + (ri + mi - x_mod) = ri + mi := by omega
          rw [heq, Nat.ModEq, Nat.add_mod_right]
      exact (hsum.trans hxdiff).trans (Nat.mod_modEq (r j) mi)

/-- Helper: if `m_0, ..., m_{k-1}` are pairwise coprime and each divides `d`, then
    `prefixProd m k ∣ d`. -/
private theorem prefixProd_dvd_of_forall_dvd (m : ℕ → ℕ) (k d : ℕ)
    (hcop : ∀ i < k, ∀ j < k, i ≠ j → Nat.Coprime (m i) (m j))
    (hdvd : ∀ i < k, m i ∣ d) :
    prefixProd m k ∣ d := by
  induction k with
  | zero => simp [prefixProd]
  | succ k ih =>
    unfold prefixProd
    rw [Finset.prod_range_succ]
    have hprev : prefixProd m k ∣ d :=
      ih (fun i hi j hj hne => hcop i (by omega) j (by omega) hne)
         (fun i hi => hdvd i (by omega))
    have hlast : m k ∣ d := hdvd k (by omega)
    have hcop_prod : Nat.Coprime (prefixProd m k) (m k) := by
      unfold prefixProd
      exact Nat.Coprime.prod_left (fun i hi =>
        hcop i (by have := Finset.mem_range.mp hi; omega) k (by omega)
          (by have := Finset.mem_range.mp hi; omega))
    exact hcop_prod.mul_dvd_of_dvd_of_dvd hprev hlast

/-- CRT Uniqueness Theorem: two canonical values `< ∏_{j < k} m_j` congruent modulo every
    pairwise coprime modulus `m_j` are equal. -/
theorem crt_unique (m : ℕ → ℕ) (k x y : ℕ)
    (hcop : ∀ i < k, ∀ j < k, i ≠ j → Nat.Coprime (m i) (m j))
    (hx : x < prefixProd m k) (hy : y < prefixProd m k)
    (hmod : ∀ i < k, x ≡ y [MOD m i]) :
    x = y := by
  rcases le_total x y with hle | hle
  · have hdvd_all : ∀ i < k, m i ∣ (y - x) := by
      intro i hi
      exact (Nat.modEq_iff_dvd' hle).mp (hmod i hi)
    have hdvd : prefixProd m k ∣ (y - x) := prefixProd_dvd_of_forall_dvd m k (y - x) hcop hdvd_all
    have hzero : y - x = 0 := Nat.eq_zero_of_dvd_of_lt hdvd (by omega)
    omega
  · have hdvd_all : ∀ i < k, m i ∣ (x - y) := by
      intro i hi
      exact (Nat.modEq_iff_dvd' hle).mp (hmod i hi).symm
    have hdvd : prefixProd m k ∣ (x - y) := prefixProd_dvd_of_forall_dvd m k (x - y) hcop hdvd_all
    have hzero : x - y = 0 := Nat.eq_zero_of_dvd_of_lt hdvd (by omega)
    omega

/-- Signed residue decomposition matching `GarnerCrt24.decomposeSigned` in `src/crandall_rns_fwht.zig`:
    maps `x : ℤ` to `if x < 0 ∧ (|x| % p) ≠ 0 then p - (|x| % p) else |x| % p`. -/
def decomposeSignedMod (p : ℕ) (x : ℤ) : ℕ :=
  let r := x.natAbs % p
  if x < 0 ∧ r ≠ 0 then p - r else r

/-- `decomposeSignedMod p x` lies in `[0, p)` and satisfies `(decomposeSignedMod p x : ℤ) ≡ x [ZMOD p]`. -/
theorem decomposeSignedMod_modEq {p : ℕ} (hp : 0 < p) (x : ℤ) :
    decomposeSignedMod p x < p ∧ (decomposeSignedMod p x : ℤ) ≡ x [ZMOD (p : ℤ)] := by
  unfold decomposeSignedMod
  dsimp only
  set a : ℕ := x.natAbs
  set r : ℕ := a % p
  set q : ℕ := a / p
  have hr_lt : r < p := Nat.mod_lt a hp
  have hdiv : (a : ℤ) = (r : ℤ) + (p : ℤ) * (q : ℤ) := by
    have hnat : r + p * q = a := Nat.mod_add_div a p
    exact_mod_cast hnat.symm
  split_ifs with h
  · rcases h with ⟨hxneg, _⟩
    refine ⟨by omega, ?_⟩
    have hle : r ≤ p := le_of_lt hr_lt
    rw [Nat.cast_sub hle, Int.modEq_iff_dvd]
    have hx_eq : x = -(a : ℤ) := by omega
    refine ⟨-(q : ℤ) - 1, ?_⟩
    rw [hx_eq, hdiv]
    ring
  · refine ⟨hr_lt, ?_⟩
    by_cases hxneg : x < 0
    · have hr0 : r = 0 := by tauto
      rw [hr0, Nat.cast_zero, Int.modEq_iff_dvd]
      have hx_eq : x = -(a : ℤ) := by omega
      refine ⟨-(q : ℤ), ?_⟩
      rw [hx_eq, hdiv, hr0, Nat.cast_zero]
      ring
    · have hx_eq : x = (a : ℤ) := by omega
      rw [Int.modEq_iff_dvd]
      refine ⟨(q : ℤ), ?_⟩
      rw [hx_eq, hdiv]
      ring

/-- Symmetric signed Garner CRT reconstruction matching `GarnerCrt24.reconstructSigned`:
    maps `acc ∈ [0, M)` to `-(M - acc)` when `acc > M / 2`, else `acc`. -/
def reconstructSigned (M acc : ℕ) : ℤ :=
  if acc > M / 2 then -((M - acc : ℕ) : ℤ) else (acc : ℤ)

/-- Exact Symmetric Signed Garner CRT Round-Trip Theorem:
    for ANY `k` pairwise coprime positive moduli `m_i` with product `M = ∏_{i < k} m_i`
    and ANY signed integer `x` in `[-(M - 1) / 2, M / 2]`,
    `reconstructSigned M (garnerAcc m (decomposeSignedMod · x) invPref k) = x`! -/
theorem garner_reconstructSigned_decomposeSigned (m invPref : ℕ → ℕ) (k : ℕ)
    (hpos : ∀ i < k, 0 < m i)
    (hcop : ∀ i < k, ∀ j < k, i ≠ j → Nat.Coprime (m i) (m j))
    (hinv : ∀ i < k, prefixProd m i * invPref i ≡ 1 [MOD m i])
    (x : ℤ) (hlo : -((prefixProd m k - 1) / 2 : ℤ) ≤ x) (hhi : x ≤ ((prefixProd m k) / 2 : ℤ)) :
    reconstructSigned (prefixProd m k)
      (garnerAcc m (fun i => decomposeSignedMod (m i) x) invPref k) = x := by
  set M := prefixProd m k
  set r := fun i => decomposeSignedMod (m i) x
  set acc := garnerAcc m r invPref k
  have hMpos : 0 < M := prefixProd_pos m k hpos
  have hacc_lt : acc < M := garnerAcc_lt m r invPref k hpos
  have hacc_mod : ∀ i < k, acc ≡ r i [MOD m i] := garnerAcc_modEq m r invPref k hpos hinv
  by_cases hx0 : 0 ≤ x
  · set y : ℕ := x.toNat
    have hy_eq : (y : ℤ) = x := Int.toNat_of_nonneg hx0
    have hy_le : y ≤ M / 2 := by omega
    have hy_lt : y < M := by omega
    have hmod_xy : ∀ i < k, acc ≡ y [MOD m i] := by
      intro i hi
      have h1 : (acc : ℤ) ≡ (r i : ℤ) [ZMOD (m i : ℤ)] :=
        Int.natCast_modEq_iff.mpr (hacc_mod i hi)
      have h2 : (r i : ℤ) ≡ x [ZMOD (m i : ℤ)] := (decomposeSignedMod_modEq (hpos i hi) x).2
      rw [← hy_eq] at h2
      exact Int.natCast_modEq_iff.mp (h1.trans h2)
    have heq : acc = y := crt_unique m k acc y hcop hacc_lt hy_lt hmod_xy
    unfold reconstructSigned
    rw [heq]
    have hnot : ¬ (y > M / 2) := by omega
    simp [hnot, hy_eq]
  · set mag : ℕ := x.natAbs
    have hx_eq : x = -(mag : ℤ) := by omega
    have hmag_le : mag ≤ (M - 1) / 2 := by omega
    set y : ℕ := M - mag
    have hy_gt : y > M / 2 := by omega
    have hy_lt : y < M := by omega
    have hmod_xy : ∀ i < k, acc ≡ y [MOD m i] := by
      intro i hi
      have h1 : (acc : ℤ) ≡ (r i : ℤ) [ZMOD (m i : ℤ)] :=
        Int.natCast_modEq_iff.mpr (hacc_mod i hi)
      have h2 : (r i : ℤ) ≡ x [ZMOD (m i : ℤ)] := (decomposeSignedMod_modEq (hpos i hi) x).2
      have h3 : x ≡ (y : ℤ) [ZMOD (m i : ℤ)] := by
        rw [hx_eq]
        have hle : mag ≤ M := by omega
        have hycast : (y : ℤ) = (M : ℤ) - (mag : ℤ) := Nat.cast_sub hle
        rw [hycast, Int.modEq_iff_dvd]
        have hdvd : m i ∣ M := Finset.dvd_prod_of_mem m (Finset.mem_range.mpr hi)
        rcases hdvd with ⟨q, hq⟩
        refine ⟨(q : ℤ), ?_⟩
        have hqZ : (M : ℤ) = (m i : ℤ) * (q : ℤ) := by exact_mod_cast hq
        linarith
      exact Int.natCast_modEq_iff.mp ((h1.trans h2).trans h3)
    have heq : acc = y := crt_unique m k acc y hcop hacc_lt hy_lt hmod_xy
    unfold reconstructSigned
    rw [heq]
    simp only [hy_gt, ↓reduceIte]
    have hsub : M - y = mag := by omega
    rw [hsub, hx_eq]

/-- Corollary matching the symmetric open interval `-M/2 < x < M/2` directly. -/
theorem garner_reconstructSigned_open_range (m invPref : ℕ → ℕ) (k : ℕ)
    (hpos : ∀ i < k, 0 < m i)
    (hcop : ∀ i < k, ∀ j < k, i ≠ j → Nat.Coprime (m i) (m j))
    (hinv : ∀ i < k, prefixProd m i * invPref i ≡ 1 [MOD m i])
    (x : ℤ) (hlo : -((prefixProd m k) / 2 : ℤ) < x) (hhi : x < ((prefixProd m k) / 2 : ℤ)) :
    reconstructSigned (prefixProd m k)
      (garnerAcc m (fun i => decomposeSignedMod (m i) x) invPref k) = x := by
  have hMpos : 0 < prefixProd m k := prefixProd_pos m k hpos
  exact garner_reconstructSigned_decomposeSigned m invPref k hpos hcop hinv x
    (by omega) (by omega)

/-- Existence of the exact Garner prefix inverses for `GarnerCrt24` over the 24 Crandall primes,
    establishing full signed round-trip exactness over `[-M/2, M/2]` with `M > 2^1199`. -/
theorem garnerCrt24_exists_exact_roundtrip :
    let m : ℕ → ℕ := fun i => if h : i < 24 then PRIMES ⟨i, h⟩ else 1
    ∃ invPref : ℕ → ℕ,
      (∀ i < 24, prefixProd m i * invPref i ≡ 1 [MOD m i]) ∧
      (∀ x : ℤ, -((prefixProd m 24) / 2 : ℤ) ≤ x → x ≤ ((prefixProd m 24) / 2 : ℤ) →
        reconstructSigned (prefixProd m 24)
          (garnerAcc m (fun i => decomposeSignedMod (m i) x) invPref 24) = x) := by
  set m : ℕ → ℕ := fun i => if h : i < 24 then PRIMES ⟨i, h⟩ else 1
  have hpos : ∀ i < 24, 0 < m i := by
    intro i hi
    simp only [m, hi, ↓reduceDIte]
    have h := (primes_bounds_and_odd ⟨i, hi⟩).2.1
    omega
  have hcop : ∀ i < 24, ∀ j < 24, i ≠ j → Nat.Coprime (m i) (m j) := by
    intro i hi j hj hne
    simp only [m, hi, hj, ↓reduceDIte]
    exact primes_pairwise_coprime ⟨i, hi⟩ ⟨j, hj⟩ (by intro heq; exact hne (congrArg Fin.val heq))
  have hex : ∀ i, ∃ inv, i < 24 → prefixProd m i * inv ≡ 1 [MOD m i] := by
    intro i
    by_cases hi : i < 24
    · have hcop_i : Nat.Coprime (prefixProd m i) (m i) := by
        unfold prefixProd
        exact Nat.Coprime.prod_left (fun j hj =>
          hcop j (by have := Finset.mem_range.mp hj; omega) i hi
            (by have := Finset.mem_range.mp hj; omega))
      have hgt1 : 1 < m i := by
        simp only [m, hi, ↓reduceDIte]
        have h := (primes_bounds_and_odd ⟨i, hi⟩).2.1
        omega
      rcases Nat.exists_mul_mod_eq_one_of_coprime hcop_i hgt1 with ⟨inv, _, hinv⟩
      refine ⟨inv, fun _ => ?_⟩
      rw [Nat.ModEq, hinv, Nat.mod_eq_of_lt hgt1]
    · exact ⟨0, fun h => absurd h hi⟩
  choose invPref hinvPref using hex
  refine ⟨invPref, hinvPref, ?_⟩
  intro x hlo hhi
  have hoddM : prefixProd m 24 % 2 = 1 := by
    have heq : prefixProd m 24 = ∏ i : Fin 24, PRIMES i := by
      unfold prefixProd
      rw [← Fin.prod_univ_eq_prod_range m]
      apply Finset.prod_congr rfl
      intro i _
      simp [m, i.isLt]
    rw [heq]
    exact primes_prod_odd
  exact garner_reconstructSigned_decomposeSigned m invPref 24 hpos hcop hinvPref x
    (by omega) hhi

end Exact.CrandallRnsFwht
