import Mathlib.Data.Nat.ModEq
import Mathlib.Data.Int.ModEq
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity

/-!
# Formal Verification of `src/wide_arith.zig` (`Exact.WideArith`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying the core exact radix-52
IFMA arithmetic, Crandall modular reduction, Hensel/Newton-Raphson inversion
modulo `2^m`, and Montgomery REDC / multiplication primitives in
`src/wide_arith.zig`.

## Authoritative References
- **Intel AVX-512 IFMA (`vpmadd52luq` / `vpmadd52huq`)**:
  Intel 64 and IA-32 Architectures Software Developer's Manual, Vol. 2
  (<https://www.intel.com/content/www/us/en/developer/articles/technical/intel-sdm.html>);
  N. Drucker & S. Gueron (2020), *Fast Multiplication Using AVX512-IFMA*,
  IACR ePrint 2020/1191 (<https://eprint.iacr.org/2020/1191>).
- **Crandall Modular Reduction (`p = 2^k - c`)**:
  R. E. Crandall (1992), *Method and apparatus for public key exchange in a
  cryptographic system*, U.S. Patent 5,159,632
  (<https://patents.google.com/patent/US5159632A/en>).
- **Hensel / Newton-Raphson Inversion Modulo `2^k`**:
  J.-G. Dumas (2014), *On Newton-Raphson Iteration for Multiplicative Inverses
  Modulo Prime Powers*, IEEE Trans. Computers 63(8):2106-2109
  (<https://doi.org/10.1109/TC.2013.94>).
- **Montgomery Modular Multiplication & REDC**:
  P. L. Montgomery (1985), *Modular Multiplication Without Trial Division*,
  Mathematics of Computation 44(170):519-521
  (<https://doi.org/10.1090/S0025-5718-1985-0777282-X>).
- **CIOS Multi-Limb Montgomery Product**:
  Ç. K. Koç, T. Acar & B. S. Kaliski Jr. (1996), *Analyzing and Comparing
  Montgomery Multiplication Algorithms*, IEEE Micro 16(3):26-33
  (<https://doi.org/10.1109/40.502403>).
-/

namespace Exact.WideArith

/-! ## 1. Radix-52 IFMA `madd52lo` / `madd52hi` Exact 104-bit Reassembly -/

/-- Radix-52 limb width matching `RADIX_BITS` in `src/wide_arith.zig`. -/
def RADIX_BITS : ℕ := 52

/-- Radix-52 base `2^52`. -/
def RADIX52 : ℕ := 2 ^ 52

/-- 52-bit limb mask `2^52 - 1` matching `MASK52` in `src/wide_arith.zig`. -/
def MASK52 : ℕ := 2 ^ 52 - 1

/-- Low 52-bit multiply-accumulate matching `madd52lo` (`vpmadd52luq`) in `src/wide_arith.zig`:
    `acc + ((a % 2^52) * (b % 2^52)) % 2^52`. -/
def madd52lo (acc a b : ℕ) : ℕ :=
  acc + ((a % 2 ^ 52) * (b % 2 ^ 52)) % 2 ^ 52

/-- High 52-bit multiply-accumulate matching `madd52hi` (`vpmadd52huq`) in `src/wide_arith.zig`:
    `acc + ((a % 2^52) * (b % 2^52)) / 2^52`. -/
def madd52hi (acc a b : ℕ) : ℕ :=
  acc + ((a % 2 ^ 52) * (b % 2 ^ 52)) / 2 ^ 52

/-- The high 52-bit word of a 52×52 product fits strictly below `2^52`, proving that
    `((p >> 52) & MASK52)` in `src/wide_arith.zig`'s portable `madd52hi` drops zero bits. -/
theorem madd52hi_prod_lt (a b : ℕ) :
    ((a % 2 ^ 52) * (b % 2 ^ 52)) / 2 ^ 52 < 2 ^ 52 := by
  have ha : a % 2 ^ 52 < 2 ^ 52 := Nat.mod_lt _ (by positivity)
  have hb : b % 2 ^ 52 < 2 ^ 52 := Nat.mod_lt _ (by positivity)
  have hmul : (a % 2 ^ 52) * (b % 2 ^ 52) < 2 ^ 52 * 2 ^ 52 := Nat.mul_lt_mul'' ha hb
  exact Nat.div_lt_of_lt_mul hmul

/-- Exact 104-bit product reassembly for `madd52lo` / `madd52hi` with zero accumulator:
    `lo + 2^52 * hi = (a % 2^52) * (b % 2^52)`. -/
theorem madd52_reassemble (a b : ℕ) :
    madd52lo 0 a b + 2 ^ 52 * madd52hi 0 a b = (a % 2 ^ 52) * (b % 2 ^ 52) := by
  unfold madd52lo madd52hi
  simp only [Nat.zero_add]
  have h := Nat.mod_add_div ((a % 2 ^ 52) * (b % 2 ^ 52)) (2 ^ 52)
  linarith

/-- Exact accumulated 104-bit reassembly identity for arbitrary accumulators `accLo`, `accHi`. -/
theorem madd52_accum_reassemble (accLo accHi a b : ℕ) :
    madd52lo accLo a b + 2 ^ 52 * madd52hi accHi a b =
      accLo + 2 ^ 52 * accHi + (a % 2 ^ 52) * (b % 2 ^ 52) := by
  unfold madd52lo madd52hi
  have h := Nat.mod_add_div ((a % 2 ^ 52) * (b % 2 ^ 52)) (2 ^ 52)
  linarith

/-- Portable `madd52hi` masking `((p >> 52) & MASK52)` equals exact division `p / 2^52`. -/
theorem madd52hi_mask_eq (acc a b : ℕ) :
    acc + (((a % 2 ^ 52) * (b % 2 ^ 52)) / 2 ^ 52) % 2 ^ 52 = madd52hi acc a b := by
  unfold madd52hi
  rw [Nat.mod_eq_of_lt (madd52hi_prod_lt a b)]

/-! ## 2. Crandall Modular Reduction (`p = 2^k - c`) & Canonical Subtraction -/

/-- One Crandall folding step replacing `2^k` by `c` modulo `p = 2^k - c`. -/
def crandallFold (k c x : ℕ) : ℕ :=
  x % 2 ^ k + c * (x / 2 ^ k)

/-- Conditional subtraction canonicalizer matching `@select(u64, res >= p, res -% p, res)`. -/
def condSub (r p : ℕ) : ℕ :=
  if r ≥ p then r - p else r

/-- Fundamental Crandall congruence: `2^k ≡ c [MOD (2^k - c)]` for `0 < c < 2^k`. -/
theorem crandall_base_modEq {k c : ℕ} (hc_lt : c < 2 ^ k) :
    2 ^ k ≡ c [MOD (2 ^ k - c)] := by
  have hle : c ≤ 2 ^ k := le_of_lt hc_lt
  have h1 : 2 ^ k = (2 ^ k - c) + c := (Nat.sub_add_cancel hle).symm
  rw [Nat.ModEq]
  conv_lhs => arg 1; rw [h1]
  rw [Nat.add_mod_left]

/-- Exact Crandall folding congruence:
    `(x % 2^k) + c * (x / 2^k) ≡ x [MOD (2^k - c)]` for `0 < c < 2^k`. -/
theorem crandallFold_modEq {k c : ℕ} (_hc_pos : 0 < c) (hc_lt : c < 2 ^ k) (x : ℕ) :
    crandallFold k c x ≡ x [MOD (2 ^ k - c)] := by
  unfold crandallFold
  have hbase : 2 ^ k ≡ c [MOD (2 ^ k - c)] := crandall_base_modEq hc_lt
  have hmul : c * (x / 2 ^ k) ≡ 2 ^ k * (x / 2 ^ k) [MOD (2 ^ k - c)] :=
    hbase.symm.mul_right (x / 2 ^ k)
  have hadd : x % 2 ^ k + c * (x / 2 ^ k) ≡ x % 2 ^ k + 2 ^ k * (x / 2 ^ k) [MOD (2 ^ k - c)] :=
    Nat.ModEq.add_left (x % 2 ^ k) hmul
  rwa [Nat.mod_add_div] at hadd

/-- Conditional subtraction preserves congruence modulo `p`. -/
theorem condSub_modEq (r p : ℕ) : condSub r p ≡ r [MOD p] := by
  unfold condSub
  split_ifs with h
  · rw [Nat.ModEq]
    have h1 : r - p + p = r := Nat.sub_add_cancel h
    calc (r - p) % p = (r - p + p) % p := (Nat.add_mod_right (r - p) p).symm
      _ = r % p := by rw [h1]
  · rfl

/-- Conditional subtraction produces a canonical representative `< p` whenever `r < 2 * p`. -/
theorem condSub_lt {r p : ℕ} (hr : r < 2 * p) : condSub r p < p := by
  unfold condSub
  split_ifs with h <;> omega

/-- Conditional subtraction computes the exact remainder `r % p` whenever `r < 2 * p`. -/
theorem condSub_eq_mod {r p : ℕ} (hr : r < 2 * p) : condSub r p = r % p := by
  have hmod : condSub r p ≡ r [MOD p] := condSub_modEq r p
  have hlt : condSub r p < p := condSub_lt hr
  rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod
  exact hmod

/-- `addMod1Limb` exactness: for `a < p` and `b < p`, `condSub (a + b) p = (a + b) % p`. -/
theorem addMod1Limb_eq {a b p : ℕ} (ha : a < p) (hb : b < p) :
    condSub (a + b) p = (a + b) % p :=
  condSub_eq_mod (by omega)

/-- `subMod1Limb` model matching `src/wide_arith.zig`. -/
def subMod1Limb (a b p : ℕ) : ℕ :=
  if a ≥ b then a - b else a + p - b

/-- `subMod1Limb` canonical range `< p` for `a < p`, `b < p`. -/
theorem subMod1Limb_lt {a b p : ℕ} (ha : a < p) (hb : b < p) :
    subMod1Limb a b p < p := by
  unfold subMod1Limb
  split_ifs <;> omega

/-- `subMod1Limb` exact integer congruence modulo `p`. -/
theorem subMod1Limb_modEq {a b p : ℕ} (hb : b < p) :
    (subMod1Limb a b p : ℤ) ≡ (a : ℤ) - (b : ℤ) [ZMOD (p : ℤ)] := by
  unfold subMod1Limb
  split_ifs with h
  · rw [Nat.cast_sub h]
  · have hle : b ≤ a + p := by omega
    rw [Nat.cast_sub hle, Nat.cast_add]
    rw [Int.modEq_iff_dvd]
    refine ⟨-1, ?_⟩
    ring

/-! ## 3. Hensel / Newton-Raphson Inversion Modulo `2^m` (6-Step Convergence) -/

/-- One Newton-Raphson / Hensel lifting step: `inv' = inv * (2 - p * inv)`. -/
def henselStep (p inv : ℤ) : ℤ :=
  inv * (2 - p * inv)

/-- Iterated integer Hensel lifting starting from `inv`. -/
def henselIter : ℕ → ℤ → ℤ → ℤ
  | 0, _, inv => inv
  | n + 1, p, inv => henselIter n p (henselStep p inv)

/-- Quadratic convergence of one Hensel lifting step:
    if `p * inv ≡ 1 [ZMOD 2^k]`, then `p * (inv * (2 - p * inv)) ≡ 1 [ZMOD 2^(2k)]`. -/
theorem henselStep_lift (p inv : ℤ) (k : ℕ)
    (h : p * inv ≡ 1 [ZMOD (2 ^ k : ℤ)]) :
    p * henselStep p inv ≡ 1 [ZMOD (2 ^ (2 * k) : ℤ)] := by
  rw [Int.modEq_iff_dvd] at h ⊢
  rcases h with ⟨q, hq⟩
  unfold henselStep
  have hid : 1 - p * (inv * (2 - p * inv)) = (1 - p * inv) ^ 2 := by ring
  rw [hid, hq]
  refine ⟨q ^ 2, ?_⟩
  rw [mul_pow, ← pow_mul, mul_comm k 2]

/-- `n` steps of Hensel lifting starting from `inv = 1` give an exact inverse modulo `2^(2^n)`
    for every odd integer `p`. -/
theorem henselIter_lift (n : ℕ) (p : ℤ) (hodd : p % 2 = 1) :
    p * henselIter n p 1 ≡ 1 [ZMOD (2 ^ (2 ^ n) : ℤ)] := by
  suffices ∀ m inv, p * inv ≡ 1 [ZMOD (2 ^ (2 ^ m) : ℤ)] →
      ∀ s, p * henselIter s p inv ≡ 1 [ZMOD (2 ^ (2 ^ (m + s)) : ℤ)] by
    have hbase : p * (1 : ℤ) ≡ 1 [ZMOD (2 ^ (2 ^ 0) : ℤ)] := by
      rw [Int.ModEq]
      simp [hodd]
    simpa using this 0 1 hbase n
  intro m inv hinv s
  induction s generalizing m inv with
  | zero => exact hinv
  | succ s ih =>
    have hnext : p * henselStep p inv ≡ 1 [ZMOD (2 ^ (2 ^ (m + 1)) : ℤ)] := by
      have h1 := henselStep_lift p inv (2 ^ m) hinv
      have hexp : 2 * 2 ^ m = 2 ^ (m + 1) := by ring
      rwa [hexp] at h1
    have hrec := ih (m + 1) (henselStep p inv) hnext
    have hidx : m + 1 + s = m + (s + 1) := by omega
    rw [hidx] at hrec
    exact hrec

/-- Wrapping `u64` Hensel iteration matching `src/wide_arith.zig` (`mont3ConstantsU256`) and
    `src/sparse_mont.zig` (`N0_INV`): `inv = (inv * (2 - p * inv)) mod 2^64`. -/
def henselU64 : ℕ → ℕ → ℕ → ℕ
  | 0, _, inv => inv % 2 ^ 64
  | n + 1, p, inv =>
    let step := (inv * ((2 ^ 64 + 2 - (p * inv) % 2 ^ 64) % 2 ^ 64)) % 2 ^ 64
    henselU64 n p step

/-- Helper: `henselU64` is congruent modulo `2^64` to exact integer `henselIter`. -/
theorem henselU64_modEq_henselIter (n : ℕ) (p inv : ℕ) :
    (henselU64 n p inv : ℤ) ≡ henselIter n (p : ℤ) (inv : ℤ) [ZMOD (2 ^ 64 : ℤ)] := by
  induction n generalizing inv with
  | zero =>
    unfold henselU64 henselIter
    rw [Int.ModEq]
    norm_cast
    exact Nat.mod_mod _ _
  | succ n ih =>
    unfold henselU64 henselIter
    dsimp only
    set step : ℕ := (inv * ((2 ^ 64 + 2 - (p * inv) % 2 ^ 64) % 2 ^ 64)) % 2 ^ 64
    have hstep : (step : ℤ) ≡ henselStep (p : ℤ) (inv : ℤ) [ZMOD (2 ^ 64 : ℤ)] := by
      have hlt : (p * inv) % 2 ^ 64 < 2 ^ 64 := Nat.mod_lt _ (by positivity)
      have hsub_le : (p * inv) % 2 ^ 64 ≤ 2 ^ 64 + 2 := by omega
      have h1 : (((2 ^ 64 + 2 - (p * inv) % 2 ^ 64) % 2 ^ 64 : ℕ) : ℤ) ≡
          2 - (p : ℤ) * (inv : ℤ) [ZMOD (2 ^ 64 : ℤ)] := by
        rw [Int.ModEq]
        have hmod : (((2 ^ 64 + 2 - (p * inv) % 2 ^ 64) % 2 ^ 64 : ℕ) : ℤ) % (2 ^ 64 : ℤ) =
            ((2 ^ 64 + 2 - (p * inv) % 2 ^ 64 : ℕ) : ℤ) % (2 ^ 64 : ℤ) := by
          norm_cast
          exact Nat.mod_mod _ _
        rw [hmod]
        rw [← Int.ModEq, Int.modEq_iff_dvd]
        have hcast : ((2 ^ 64 + 2 - (p * inv) % 2 ^ 64 : ℕ) : ℤ) =
            (2 ^ 64 : ℤ) + 2 - ((p * inv % 2 ^ 64 : ℕ) : ℤ) := by
          rw [Nat.cast_sub hsub_le]; push_cast; ring
        rw [hcast]
        have hdiv : ((p * inv : ℕ) : ℤ) =
            ((p * inv % 2 ^ 64 : ℕ) : ℤ) + (2 ^ 64 : ℤ) * ((p * inv / 2 ^ 64 : ℕ) : ℤ) := by
          norm_cast
          exact (Nat.mod_add_div (p * inv) (2 ^ 64)).symm
        refine ⟨-1 - ((p * inv / 2 ^ 64 : ℕ) : ℤ), ?_⟩
        have hpi : (p : ℤ) * (inv : ℤ) = ((p * inv : ℕ) : ℤ) := by push_cast; rfl
        rw [hpi, hdiv]
        ring
      have h2 : ((inv * ((2 ^ 64 + 2 - (p * inv) % 2 ^ 64) % 2 ^ 64) : ℕ) : ℤ) ≡
          (inv : ℤ) * (2 - (p : ℤ) * (inv : ℤ)) [ZMOD (2 ^ 64 : ℤ)] := by
        push_cast
        exact Int.ModEq.mul_left (inv : ℤ) h1
      have h3 : (step : ℤ) ≡ ((inv * ((2 ^ 64 + 2 - (p * inv) % 2 ^ 64) % 2 ^ 64) : ℕ) : ℤ)
          [ZMOD (2 ^ 64 : ℤ)] := by
        unfold step
        rw [Int.ModEq]
        norm_cast
        exact Nat.mod_mod _ _
      exact h3.trans h2
    have hcompat : ∀ m x y, x ≡ y [ZMOD (2 ^ 64 : ℤ)] →
        henselIter m (p : ℤ) x ≡ henselIter m (p : ℤ) y [ZMOD (2 ^ 64 : ℤ)] := by
      intro m
      induction m with
      | zero => intro x y hxy; exact hxy
      | succ m ihm =>
        intro x y hxy
        apply ihm
        unfold henselStep
        exact hxy.mul ((Int.ModEq.refl 2).sub ((Int.ModEq.refl (p : ℤ)).mul hxy))
    exact (ih step).trans (hcompat n (step : ℤ) (henselStep (p : ℤ) (inv : ℤ)) hstep)

/-- Full 6-step Hensel convergence modulo `2^64` for every odd natural number `p`. -/
theorem hensel6_mod_2pow64 (p : ℕ) (hodd : p % 2 = 1) :
    p * henselU64 6 p 1 ≡ 1 [MOD 2 ^ 64] := by
  have hoddZ : (p : ℤ) % 2 = 1 := by omega
  have h1 := henselIter_lift 6 (p : ℤ) hoddZ
  have h2 := henselU64_modEq_henselIter 6 p 1
  have h3 : (p : ℤ) * (henselU64 6 p 1 : ℤ) ≡ 1 [ZMOD (2 ^ 64 : ℤ)] := by
    have hmul := Int.ModEq.mul_left (p : ℤ) h2
    have h64 : (2 ^ (2 ^ 6) : ℤ) = (2 ^ 64 : ℤ) := by norm_num
    rw [h64] at h1
    exact hmul.trans h1
  rw [← Int.natCast_modEq_iff]
  simpa using h3

/-- Full 6-step Hensel convergence modulo `2^52` (exact `MASK52` width in `wide_arith.zig`). -/
theorem hensel6_mod_2pow52 (p : ℕ) (hodd : p % 2 = 1) :
    p * (henselU64 6 p 1 % 2 ^ 52) ≡ 1 [MOD 2 ^ 52] := by
  have h64 := hensel6_mod_2pow64 p hodd
  have hdvd : 2 ^ 52 ∣ 2 ^ 64 := pow_dvd_pow 2 (by norm_num)
  have h52 : p * henselU64 6 p 1 ≡ 1 [MOD 2 ^ 52] := Nat.ModEq.of_dvd hdvd h64
  have hmod : henselU64 6 p 1 % 2 ^ 52 ≡ henselU64 6 p 1 [MOD 2 ^ 52] :=
    Nat.mod_modEq _ _
  exact (Nat.ModEq.mul_left p hmod).trans h52

/-- Negated radix-52 Montgomery inverse `n0_inv = (-inv) mod 2^52` as computed by
    `mont3ConstantsU256` (`src/wide_arith.zig`) and `SparseMont.N0_INV` (`src/sparse_mont.zig`). -/
def montNegInv52 (p : ℕ) : ℕ :=
  (2 ^ 52 - henselU64 6 p 1 % 2 ^ 52) % 2 ^ 52

/-- Generic helper: if `p * inv ≡ 1 [MOD M]` and `inv < M`, then
    `(p * ((M - inv) % M) + 1) % M = 0`. -/
private theorem neg_inv_mod_spec {p inv M : ℕ} (hinv_lt : inv < M)
    (hspec : p * inv ≡ 1 [MOD M]) :
    (p * ((M - inv) % M) + 1) % M = 0 := by
  have h1 : (p * ((M - inv) % M) + 1) ≡ p * (M - inv) + 1 [MOD M] :=
    (Nat.ModEq.mul_left p (Nat.mod_modEq (M - inv) M)).add_right 1
  have h2 : p * (M - inv) + 1 + p * inv = p * M + 1 := by
    have hle : inv ≤ M := le_of_lt hinv_lt
    have : p * (M - inv) + p * inv = p * M := by
      rw [← Nat.mul_add, Nat.sub_add_cancel hle]
    omega
  have h3 : (p * (M - inv) + 1 + p * inv) % M = 1 % M := by
    rw [h2, Nat.mul_add_mod_self_right]
  have h4 : (p * (M - inv) + 1) % M = 0 := by
    have hmod_inv : (p * inv) % M = 1 % M := hspec
    have hadd : ((p * (M - inv) + 1) % M + 1 % M) % M = 1 % M := by
      calc ((p * (M - inv) + 1) % M + 1 % M) % M
          = ((p * (M - inv) + 1) % M + (p * inv) % M) % M := by rw [hmod_inv]
        _ = (p * (M - inv) + 1 + p * inv) % M := (Nat.add_mod _ _ _).symm
        _ = 1 % M := h3
    have hlt1 : (p * (M - inv) + 1) % M < M := Nat.mod_lt _ (by omega)
    have hlt2 : 1 % M < M := Nat.mod_lt _ (by omega)
    by_cases hsum : (p * (M - inv) + 1) % M + 1 % M < M
    · rw [Nat.mod_eq_of_lt hsum] at hadd; omega
    · have hsub : ((p * (M - inv) + 1) % M + 1 % M) % M =
          (p * (M - inv) + 1) % M + 1 % M - M := by
        rw [Nat.mod_eq_sub_mod (by omega)]
        exact Nat.mod_eq_of_lt (by omega)
      rw [hsub] at hadd; omega
  rw [Nat.ModEq] at h1
  rw [h1, h4]

/-- Exact specification of `montNegInv52`: `(p * montNegInv52 p + 1) % 2^52 = 0` for all odd `p`. -/
theorem montNegInv52_spec (p : ℕ) (hodd : p % 2 = 1) :
    (p * montNegInv52 p + 1) % 2 ^ 52 = 0 := by
  unfold montNegInv52
  exact neg_inv_mod_spec (Nat.mod_lt _ (by positivity)) (hensel6_mod_2pow52 p hodd)

/-! ## 4. Montgomery REDC & `mulMont` Exactness -/

/-- Montgomery REDC unreduced step: `(t + ((t * negInv) % R) * p) / R`. -/
def montRedc (p R negInv t : ℕ) : ℕ :=
  (t + ((t * negInv) % R) * p) / R

/-- Canonical Montgomery REDC with one conditional subtraction of `p`. -/
def montRedcCanon (p R negInv t : ℕ) : ℕ :=
  condSub (montRedc p R negInv t) p

/-- Montgomery representation `a * R mod p`. -/
def toMont (p R a : ℕ) : ℕ :=
  (a * R) % p

/-- Exit Montgomery form via canonical REDC. -/
def fromMont (p R negInv a : ℕ) : ℕ :=
  montRedcCanon p R negInv a

/-- Montgomery multiplication `REDC(a * b)` with canonical reduction. -/
def mulMont (p R negInv a b : ℕ) : ℕ :=
  montRedcCanon p R negInv (a * b)

/-- Key coprimality consequence of `(p * negInv + 1) % R = 0`: `Nat.Coprime p R`. -/
theorem coprime_of_mont_negInv {p R negInv : ℕ} (hinv : (p * negInv + 1) % R = 0) :
    Nat.Coprime p R := by
  rw [Nat.coprime_iff_gcd_eq_one]
  have hdvd : R ∣ p * negInv + 1 := Nat.dvd_of_mod_eq_zero hinv
  have h1 : Nat.gcd p R ∣ p * negInv + 1 := dvd_trans (Nat.gcd_dvd_right p R) hdvd
  have h2 : Nat.gcd p R ∣ p * negInv := dvd_mul_of_dvd_left (Nat.gcd_dvd_left p R) negInv
  exact Nat.dvd_one.mp ((Nat.dvd_add_right h2).mp h1)

/-- Exact divisibility of Montgomery REDC numerator:
    if `(p * negInv + 1) % R = 0`, then `R ∣ t + ((t * negInv) % R) * p`. -/
theorem montRedc_divisible {p R negInv : ℕ} (hinv : (p * negInv + 1) % R = 0) (t : ℕ) :
    R ∣ t + ((t * negInv) % R) * p := by
  have h1 : ((t * negInv) % R) * p ≡ (t * negInv) * p [MOD R] :=
    (Nat.mod_modEq (t * negInv) R).mul_right p
  have h2 : t + ((t * negInv) % R) * p ≡ t + (t * negInv) * p [MOD R] :=
    Nat.ModEq.add_left t h1
  have h3 : t + (t * negInv) * p = t * (p * negInv + 1) := by ring
  rw [h3] at h2
  have h4 : (t * (p * negInv + 1)) % R = 0 := by
    rw [Nat.mul_mod, hinv, mul_zero, Nat.zero_mod]
  rw [Nat.ModEq, h4] at h2
  exact Nat.dvd_of_mod_eq_zero h2

/-- Fundamental Montgomery REDC congruence: `REDC(t) * R ≡ t [MOD p]`. -/
theorem montRedc_mul_R_modEq {p R negInv : ℕ} (hinv : (p * negInv + 1) % R = 0) (t : ℕ) :
    montRedc p R negInv t * R ≡ t [MOD p] := by
  unfold montRedc
  have hdvd := montRedc_divisible hinv t
  rw [Nat.div_mul_cancel hdvd]
  rw [Nat.ModEq, Nat.add_mul_mod_self_right]

/-- Upper bound on unreduced REDC: if `t < p * R` and `R > 0`, then `REDC(t) < 2 * p`. -/
theorem montRedc_lt_two_mul {p R negInv t : ℕ} (hR : 0 < R) (ht : t < p * R) :
    montRedc p R negInv t < 2 * p := by
  unfold montRedc
  have hm : (t * negInv) % R < R := Nat.mod_lt _ hR
  have hnum : t + ((t * negInv) % R) * p < 2 * p * R := by
    have h1 : ((t * negInv) % R) * p ≤ (R - 1) * p :=
      Nat.mul_le_mul_right p (Nat.le_sub_one_of_lt hm)
    have h2 : (R - 1) * p + p = R * p := by
      cases R with
      | zero => omega
      | succ r => simp [Nat.succ_mul]
    have h3 : t + ((t * negInv) % R) * p < p * R + R * p := by nlinarith
    linarith
  exact Nat.div_lt_of_lt_mul (by linarith)

/-- Tighter REDC bound justifying `montRed3Limb` in `src/wide_arith.zig` returning a
    canonical representative `< p` without conditional subtraction:
    if `t < p` and `R > 0`, then `REDC(t) < p`. -/
theorem montRedc_lt_p_of_lt {p R negInv t : ℕ} (hR : 0 < R) (ht : t < p) :
    montRedc p R negInv t < p := by
  unfold montRedc
  have hm : (t * negInv) % R < R := Nat.mod_lt _ hR
  have hnum : t + ((t * negInv) % R) * p < p * R := by
    have h1 : ((t * negInv) % R) * p ≤ (R - 1) * p :=
      Nat.mul_le_mul_right p (Nat.le_sub_one_of_lt hm)
    cases R with
    | zero => omega
    | succ r =>
      have : (r + 1 - 1) * p = r * p := by simp
      nlinarith
  exact Nat.div_lt_of_lt_mul (by linarith)

/-- Canonical REDC produces `< p` whenever `t < p * R` and `R > 0`. -/
theorem montRedcCanon_lt {p R negInv t : ℕ} (hR : 0 < R) (ht : t < p * R) :
    montRedcCanon p R negInv t < p :=
  condSub_lt (montRedc_lt_two_mul hR ht)

/-- Canonical REDC satisfies `montRedcCanon(t) * R ≡ t [MOD p]`. -/
theorem montRedcCanon_mul_R_modEq {p R negInv : ℕ} (hinv : (p * negInv + 1) % R = 0) (t : ℕ) :
    montRedcCanon p R negInv t * R ≡ t [MOD p] := by
  unfold montRedcCanon
  exact ((condSub_modEq _ p).mul_right R).trans (montRedc_mul_R_modEq hinv t)

/-- Montgomery multiplication homomorphism:
    `REDC(toMont(a) * toMont(b)) ≡ toMont(a * b) [MOD p]`. -/
theorem mulMont_modEq {p R negInv : ℕ} (hinv : (p * negInv + 1) % R = 0) (a b : ℕ) :
    mulMont p R negInv (toMont p R a) (toMont p R b) ≡ toMont p R (a * b) [MOD p] := by
  have hcop : Nat.Coprime p R := coprime_of_mont_negInv hinv
  apply Nat.ModEq.cancel_right_of_coprime hcop
  unfold mulMont toMont
  have h1 := montRedcCanon_mul_R_modEq hinv ((a * R % p) * (b * R % p))
  have h2 : (a * R % p) * (b * R % p) ≡ (a * R) * (b * R) [MOD p] :=
    (Nat.mod_modEq (a * R) p).mul (Nat.mod_modEq (b * R) p)
  have h3 : (a * b * R % p) * R ≡ (a * b * R) * R [MOD p] :=
    (Nat.mod_modEq (a * b * R) p).mul_right R
  have heq : (a * R) * (b * R) = (a * b * R) * R := by ring
  rw [heq] at h2
  exact (h1.trans h2).trans h3.symm

/-- Exact round-trip identity `fromMont(toMont(a)) = a % p`. -/
theorem fromMont_toMont {p R negInv : ℕ} (hp : 0 < p) (hR : 0 < R)
    (hinv : (p * negInv + 1) % R = 0) (a : ℕ) :
    fromMont p R negInv (toMont p R a) = a % p := by
  have hcop : Nat.Coprime p R := coprime_of_mont_negInv hinv
  have hmod : fromMont p R negInv (toMont p R a) ≡ a [MOD p] := by
    apply Nat.ModEq.cancel_right_of_coprime hcop
    unfold fromMont toMont
    exact (montRedcCanon_mul_R_modEq hinv (a * R % p)).trans (Nat.mod_modEq (a * R) p)
  have hlt : fromMont p R negInv (toMont p R a) < p := by
    unfold fromMont toMont
    have ha : a * R % p < p := Nat.mod_lt _ hp
    have hlt_pr : a * R % p < p * R := lt_of_lt_of_le ha (Nat.le_mul_of_pos_right p hR)
    exact montRedcCanon_lt hR hlt_pr
  rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod
  exact hmod

/-- Entering Montgomery form via `REDC(a * (R^2 mod p))` equals `toMont(a) = (a * R) % p`
    for `a < p`, matching `toMont` in `src/wide_arith.zig` / `src/sparse_mont.zig`. -/
theorem toMont_via_redc {p R negInv a : ℕ} (hp : 0 < p) (hR : 0 < R) (hpR : p ≤ R)
    (hinv : (p * negInv + 1) % R = 0) (ha : a < p) :
    montRedcCanon p R negInv (a * (R * R % p)) = toMont p R a := by
  have hcop : Nat.Coprime p R := coprime_of_mont_negInv hinv
  have hmod : montRedcCanon p R negInv (a * (R * R % p)) ≡ a * R [MOD p] := by
    apply Nat.ModEq.cancel_right_of_coprime hcop
    have h1 := montRedcCanon_mul_R_modEq hinv (a * (R * R % p))
    have h2 : a * (R * R % p) ≡ a * (R * R) [MOD p] :=
      Nat.ModEq.mul_left a (Nat.mod_modEq (R * R) p)
    have h3 : a * (R * R) = (a * R) * R := by ring
    rw [h3] at h2
    exact h1.trans h2
  have hprod_lt : a * (R * R % p) < p * R := by
    have hr2 : R * R % p < p := Nat.mod_lt _ hp
    have h1 : a * (R * R % p) < p * p := Nat.mul_lt_mul'' ha hr2
    exact lt_of_lt_of_le h1 (Nat.mul_le_mul_left p hpR)
  have hlt : montRedcCanon p R negInv (a * (R * R % p)) < p :=
    montRedcCanon_lt hR hprod_lt
  unfold toMont
  rw [Nat.ModEq, Nat.mod_eq_of_lt hlt] at hmod
  exact hmod

end Exact.WideArith
