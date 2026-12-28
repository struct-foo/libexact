import Mathlib.Data.Fin.Basic
import Mathlib.Data.Fintype.Card
import Mathlib.Tactic.Linarith

/-!
# Formal Verification of `src/groupoid.zig` (`Exact.Groupoid`)

Rigorous Lean 4.37.1 + Mathlib formal proofs verifying the backtrackable F₂-affine
union-find (`UndoGroupoidF2`) in `src/groupoid.zig`:
1. Well-founded forest model (union-by-size without path compression) with parent pointers,
   edge parities (`Bool`), root pins (`Option Bool`), component sizes, unsolved-component
   counters, explicit undo trail, and decision-level stack.
2. **Path-parity soundness**: if `find(u) = (r, p)` and an assignment `α : Fin n → Bool`
   satisfies all forest edges (`α u ⊕ α (parent u) = parity u`), then `α u ⊕ α r = p`.
3. **Resolution & equivalence soundness**: `resolve` and `equivalent` return only values
   logically entailed by every satisfying assignment `α`.
4. **Conflict / UNSAT certificate soundness**:
   - If `addXor2(u, v, rel)` returns `.holonomyConflict` (same root `r`, `p_u ⊕ p_v ≠ rel`),
     then NO assignment `α` can simultaneously satisfy the forest edges and `α u ⊕ α v = rel`.
   - If `addXor2(u, v, rel)` returns `.pinConflict`, then NO assignment `α` can simultaneously
     satisfy the forest edges, root pins, and `α u ⊕ α v = rel`.
   - If `pin(u, val)` returns `.pinConflict`, then NO assignment `α` can simultaneously
     satisfy the forest edges, root pins, and `α u = val`.
5. **Exact trail backtracking (`pushLevel` / `popLevel` / `undoTo`)**:
   unwinding trail entries in reverse LIFO order restores the EXACT pre-push forest & pin
   state after any finite sequence of `addXor2` and `pin` operations.

## Authoritative References
- **Disjoint-Set Union (Union-Find)**:
  R. E. Tarjan (1975), *Efficiency of a Good But Not Linear Set Union Algorithm*,
  Journal of the ACM 22(2):215-225 (<https://doi.org/10.1145/321879.321884>).
- **Proof-Producing & Backtrackable Union-Find**:
  R. Nieuwenhuis & A. Oliveras (2005), *Proof-Producing Congruence Closure*,
  RTA 2005, LNCS 3467:453-468 (<https://doi.org/10.1007/978-3-540-32033-3_33>).
- **CDCL(XOR) / GF(2) Parity Reasoning in SAT Solvers**:
  M. Soos, K. Nohl & C. Castelluccia (2009), *Extending SAT Solvers to Cryptographic Problems*,
  SAT 2009, LNCS 5584:244-257 (<https://doi.org/10.1007/978-3-642-02777-2_24>);
  J. P. Marques-Silva & K. A. Sakallah (1999), *GRASP: A Search Algorithm for Propositional
  Satisfiability*, IEEE Transactions on Computers 48(5):506-521
  (<https://doi.org/10.1109/12.769433>).
-/

namespace Exact.Groupoid

/-! ## 1. F₂-Affine Forest State & Well-Foundedness -/

/-- Core F₂-affine union-find forest state on `n` Boolean variables, matching `UndoGroupoidF2`
    in `src/groupoid.zig` (parent pointers, edge parities, component sizes, root pins,
    and unsolved-component counter). -/
structure ForestState (n : ℕ) where
  parent : Fin n → Fin n
  parity : Fin n → Bool
  size : Fin n → ℕ
  pinVal : Fin n → Option Bool
  unsolved : ℕ

/-- Initial discrete forest state (`n` singleton unpinned roots) matching `UndoGroupoidF2.init`. -/
def ForestState.init (n : ℕ) : ForestState n where
  parent := fun u => u
  parity := fun _ => false
  size := fun _ => 1
  pinVal := fun _ => none
  unsolved := n

/-- Predicate stating that `u` is a root in forest `s`. -/
def ForestState.isRoot {n : ℕ} (s : ForestState n) (u : Fin n) : Prop :=
  s.parent u = u

/-- Well-foundedness invariant for `ForestState`:
    1. Every root has zero edge parity (`parity r = false`).
    2. There exists a strict parent-decreasing rank bounded by `n` (acyclic forest). -/
structure ForestState.WF {n : ℕ} (s : ForestState n) : Prop where
  root_parity : ∀ u, s.parent u = u → s.parity u = false
  acyclic : ∃ rank : Fin n → ℕ, ∀ u, s.parent u ≠ u → rank (s.parent u) < rank u

/-- `ForestState.init` is well-founded. -/
theorem ForestState.init_wf (n : ℕ) : (ForestState.init n).WF where
  root_parity := fun _ _ => rfl
  acyclic := ⟨fun _ => 0, fun _ h => absurd rfl h⟩

/-! ## 2. Path-Parity `find` (No Path Compression) & Exact Unfolding -/

/-- Bounded-fuel parent traversal matching `UndoGroupoidF2.find` in `src/groupoid.zig`. -/
def findFuel {n : ℕ} : ℕ → ForestState n → Fin n → Fin n × Bool
  | 0, _, u => (u, false)
  | fuel + 1, s, u =>
    if s.parent u = u then
      (u, false)
    else
      let res := findFuel fuel s (s.parent u)
      (res.1, xor (s.parity u) res.2)

private theorem findFuel_succ {n : ℕ} (fuel : ℕ) (s : ForestState n) (u : Fin n) :
    findFuel (fuel + 1) s u =
      if s.parent u = u then (u, false)
      else let res := findFuel fuel s (s.parent u); (res.1, xor (s.parity u) res.2) := rfl

/-- In any acyclic forest on `Fin n`, every node reaches a root in `< n` steps
    (by pigeonhole on the `n + 1` nodes along a path of length `n`). -/
private theorem iter_parent_reaches_root {n : ℕ} (s : ForestState n) (hwf : s.WF) :
    ∀ u : Fin n, ∃ d < n, s.parent^[d] u = s.parent^[d + 1] u := by
  rcases hwf.acyclic with ⟨rank, hrank⟩
  intro u
  by_contra hno
  push Not at hno
  have hnot_root : ∀ d < n, s.parent (s.parent^[d] u) ≠ s.parent^[d] u := by
    intro d hd heq
    have hstep : s.parent^[d + 1] u = s.parent (s.parent^[d] u) := Function.iterate_succ_apply' s.parent d u
    exact hno d hd (hstep.symm ▸ heq.symm)
  have hdec : ∀ i j, i < j → j ≤ n → rank (s.parent^[j] u) < rank (s.parent^[i] u) := by
    intro i j hij hjn
    induction j with
    | zero => omega
    | succ j ihj =>
      have hstep : s.parent^[j + 1] u = s.parent (s.parent^[j] u) := Function.iterate_succ_apply' s.parent j u
      have hlt_step : rank (s.parent^[j + 1] u) < rank (s.parent^[j] u) := by
        rw [hstep]
        exact hrank (s.parent^[j] u) (hnot_root j (by omega))
      by_cases hij' : i = j
      · subst hij'; exact hlt_step
      · exact lt_trans hlt_step (ihj (by omega) (by omega))
  have hinj : Function.Injective (fun i : Fin (n + 1) => s.parent^[i.val] u) := by
    intro i j hij
    dsimp only at hij
    by_contra hne
    rcases lt_or_gt_of_ne (Fin.val_ne_of_ne hne) with hlt | hgt
    · have h1 := hdec i.val j.val hlt (by omega)
      rw [hij] at h1
      exact lt_irrefl _ h1
    · have h1 := hdec j.val i.val hgt (by omega)
      rw [hij] at h1
      exact lt_irrefl _ h1
  have hcard := Fintype.card_le_of_injective _ hinj
  simp at hcard

/-- Canonical parent-traversal `find s u` using fuel `n`, matching `UndoGroupoidF2.find`. -/
def find {n : ℕ} (s : ForestState n) (u : Fin n) : Fin n × Bool :=
  findFuel n s u

/-- Helper: once `s.parent^[d] u` is a root, `findFuel k s u` stabilizes for all `k > d`. -/
private theorem findFuel_of_iter_root {n : ℕ} (s : ForestState n) :
    ∀ d u, s.parent^[d] u = s.parent^[d + 1] u →
      ∀ k, d < k →
        s.parent (findFuel k s u).1 = (findFuel k s u).1 ∧
        ∀ k', d < k' → findFuel k' s u = findFuel k s u := by
  intro d
  induction d with
  | zero =>
    intro u hroot k hk
    have hpu : s.parent u = u := by simpa using hroot.symm
    cases k with
    | zero => omega
    | succ k =>
      rw [findFuel_succ]; simp only [hpu, ↓reduceIte]
      refine ⟨trivial, ?_⟩
      intro k' hk'
      cases k' with
      | zero => omega
      | succ k' => rw [findFuel_succ]; simp only [hpu, ↓reduceIte]
  | succ d ih =>
    intro u hiter k hk
    cases k with
    | zero => omega
    | succ k =>
      by_cases hpu : s.parent u = u
      · rw [findFuel_succ]; simp only [hpu, ↓reduceIte]
        refine ⟨trivial, ?_⟩
        intro k' hk'
        cases k' with
        | zero => omega
        | succ k' => rw [findFuel_succ]; simp only [hpu, ↓reduceIte]
      · have hiter' : s.parent^[d] (s.parent u) = s.parent^[d + 1] (s.parent u) := by
          simpa [Function.iterate_succ_apply] using hiter
        obtain ⟨hroot, hstab⟩ := ih (s.parent u) hiter' k (by omega)
        rw [findFuel_succ]; simp only [hpu, ↓reduceIte]
        refine ⟨hroot, ?_⟩
        intro k' hk'
        cases k' with
        | zero => omega
        | succ k' =>
          rw [findFuel_succ]; simp only [hpu, ↓reduceIte]
          rw [hstab k' (by omega)]

/-- In any well-founded forest, `find s u` returns a root. -/
theorem find_isRoot {n : ℕ} {s : ForestState n} (hwf : s.WF) (u : Fin n) :
    s.parent (find s u).1 = (find s u).1 := by
  rcases iter_parent_reaches_root s hwf u with ⟨d, hd, hiter⟩
  exact (findFuel_of_iter_root s d u hiter n hd).1

/-- Exact recursive unfolding equation for `find` on well-founded forests. -/
theorem find_eq_step {n : ℕ} {s : ForestState n} (hwf : s.WF) (u : Fin n) :
    find s u =
      if s.parent u = u then (u, false)
      else let res := find s (s.parent u); (res.1, xor (s.parity u) res.2) := by
  rcases iter_parent_reaches_root s hwf u with ⟨d, hd, hiter⟩
  have hstab := (findFuel_of_iter_root s d u hiter n hd).2 (n + 1) (by omega)
  unfold find
  rw [← hstab, findFuel_succ]

/-- For a root `r`, `find s r = (r, false)`. -/
theorem find_root {n : ℕ} {s : ForestState n} (hwf : s.WF) {r : Fin n} (hr : s.parent r = r) :
    find s r = (r, false) := by
  rw [find_eq_step hwf r]
  simp [hr]

/-! ## 3. Assignment Satisfaction & Path-Parity Soundness -/

/-- An assignment `α : Fin n → Bool` satisfies all tree-edge parities of forest `s`. -/
def SatisfiesEdges {n : ℕ} (s : ForestState n) (α : Fin n → Bool) : Prop :=
  ∀ u : Fin n, s.parent u ≠ u → xor (α u) (α (s.parent u)) = s.parity u

/-- An assignment `α : Fin n → Bool` satisfies all root pins of forest `s`. -/
def SatisfiesPins {n : ℕ} (s : ForestState n) (α : Fin n → Bool) : Prop :=
  ∀ (r : Fin n) (b : Bool), s.parent r = r → s.pinVal r = some b → α r = b

/-- Full semantic satisfaction of a forest state (all tree edges and all root pins). -/
def Satisfies {n : ℕ} (s : ForestState n) (α : Fin n → Bool) : Prop :=
  SatisfiesEdges s α ∧ SatisfiesPins s α

/-- **Path-Parity Soundness Theorem**:
    If `s` is well-founded, `α` satisfies all forest edges, and `find s u = (r, p)`,
    then `α u ⊕ α r = p`. -/
theorem find_parity_sound {n : ℕ} {s : ForestState n} {α : Fin n → Bool}
    (_hwf : s.WF) (hsat : SatisfiesEdges s α) (u : Fin n) :
    xor (α u) (α (find s u).1) = (find s u).2 := by
  suffices ∀ fuel (v : Fin n),
      xor (α v) (α (findFuel fuel s v).1) = (findFuel fuel s v).2 by
    exact this n u
  intro fuel
  induction fuel with
  | zero =>
    intro v
    simp only [findFuel]
    cases α v <;> rfl
  | succ fuel ih =>
    intro v
    rw [findFuel_succ]
    by_cases hroot : s.parent v = v
    · simp only [hroot, ↓reduceIte]
      cases α v <;> rfl
    · simp only [hroot, ↓reduceIte]
      have hedge : xor (α v) (α (s.parent v)) = s.parity v := hsat v hroot
      have hpar := ih (s.parent v)
      rw [← hedge, ← hpar]
      cases α v <;> cases α (s.parent v) <;> cases α (findFuel fuel s (s.parent v)).1 <;> rfl

/-- Resolution query matching `UndoGroupoidF2.resolve` in `src/groupoid.zig`. -/
def resolve {n : ℕ} (s : ForestState n) (u : Fin n) : Option Bool :=
  let fu := find s u
  (s.pinVal fu.1).map (fun pv => xor pv fu.2)

/-- Pairwise equivalence query matching `UndoGroupoidF2.equivalent` in `src/groupoid.zig`. -/
def equivalent {n : ℕ} (s : ForestState n) (u v : Fin n) : Option Bool :=
  let fu := find s u
  let fv := find s v
  if fu.1 = fv.1 then
    some (xor fu.2 fv.2)
  else
    match s.pinVal fu.1, s.pinVal fv.1 with
    | some pu, some pv => some (xor (xor pu fu.2) (xor pv fv.2))
    | _, _ => none

/-- Soundness of `resolve`: every resolved value holds in every satisfying assignment `α`. -/
theorem resolve_sound {n : ℕ} {s : ForestState n} {α : Fin n → Bool}
    (hwf : s.WF) (hsat : Satisfies s α) {u : Fin n} {b : Bool}
    (hres : resolve s u = some b) :
    α u = b := by
  unfold resolve at hres
  dsimp only at hres
  cases hpin : s.pinVal (find s u).1 with
  | none => simp [hpin] at hres
  | some pv =>
    simp [hpin] at hres
    have hroot := find_isRoot hwf u
    have hpv : α (find s u).1 = pv := hsat.2 _ pv hroot hpin
    have hpar := find_parity_sound hwf hsat.1 u
    rw [hpv] at hpar
    rw [← hres, ← hpar]
    cases α u <;> cases pv <;> rfl

/-- Soundness of `equivalent`: every reported equivalence parity holds in every satisfying `α`. -/
theorem equivalent_sound {n : ℕ} {s : ForestState n} {α : Fin n → Bool}
    (hwf : s.WF) (hsat : Satisfies s α) {u v : Fin n} {p : Bool}
    (heq : equivalent s u v = some p) :
    xor (α u) (α v) = p := by
  unfold equivalent at heq
  dsimp only at heq
  have hpu := find_parity_sound hwf hsat.1 u
  have hpv := find_parity_sound hwf hsat.1 v
  split_ifs at heq with hsame
  · simp only [Option.some.injEq] at heq
    rw [← heq, ← hpu, ← hpv, hsame]
    cases α u <;> cases α v <;> cases α (find s v).1 <;> rfl
  · cases h1 : s.pinVal (find s u).1 <;> cases h2 : s.pinVal (find s v).1 <;> simp [h1, h2] at heq
    rename_i pu pv
    have hru : α (find s u).1 = pu := hsat.2 _ pu (find_isRoot hwf u) h1
    have hrv : α (find s v).1 = pv := hsat.2 _ pv (find_isRoot hwf v) h2
    rw [hru] at hpu
    rw [hrv] at hpv
    rw [← heq, ← hpu, ← hpv]
    cases α u <;> cases α v <;> cases pu <;> cases pv <;> rfl

/-! ## 4. Undo Trail, Operations (`pin`, `addXor2`), and Conflict UNSAT Soundness -/

/-- Exact undo trail entry matching `UndoGroupoidF2.UndoEntry` in `src/groupoid.zig`. -/
inductive UndoEntry (n : ℕ) where
  | unionEdge (child parent : Fin n) (prevParentSize : ℕ)
      (prevParentPin : Option Bool) (prevUnsolved : ℕ)
  | pinRoot (root : Fin n) (prevUnsolved : ℕ)
  deriving DecidableEq

/-- Full backtrackable groupoid state matching `UndoGroupoidF2`. -/
structure UndoState (n : ℕ) where
  forest : ForestState n
  trail : List (UndoEntry n)
  levelMarks : List ℕ

/-- Initial backtrackable state at decision level 0. -/
def UndoState.init (n : ℕ) : UndoState n where
  forest := ForestState.init n
  trail := []
  levelMarks := []

/-- Operation outcome matching `UndoGroupoidF2.Outcome` in `src/groupoid.zig`. -/
inductive Outcome (n : ℕ) where
  | merged (newRoot childRoot : Fin n)
  | pinned (root : Fin n) (rootVal : Bool)
  | consistentCycle
  | holonomyConflict (u v : Fin n) (expectedParity observedParity : Bool)
  | pinConflict (u v : Fin n)
  deriving DecidableEq

/-- Functional update helper for `Fin n → α`. -/
def upd {n : ℕ} {α : Type*} (f : Fin n → α) (idx : Fin n) (val : α) : Fin n → α :=
  fun x => if x = idx then val else f x

/-- Pin `x_u = val` matching `UndoGroupoidF2.pin` in `src/groupoid.zig`. -/
def pin {n : ℕ} (st : UndoState n) (u : Fin n) (val : Bool) : Outcome n × UndoState n :=
  let fu := find st.forest u
  let rootVal := xor val fu.2
  match st.forest.pinVal fu.1 with
  | some existing =>
    if existing = rootVal then
      (.consistentCycle, st)
    else
      (.pinConflict u fu.1, st)
  | none =>
    let entry : UndoEntry n := .pinRoot fu.1 st.forest.unsolved
    let forest' : ForestState n := {
      st.forest with
      pinVal := upd st.forest.pinVal fu.1 (some rootVal)
      unsolved := st.forest.unsolved - 1
    }
    (.pinned fu.1 rootVal, { st with forest := forest', trail := entry :: st.trail })

/-- Assert `x_u ⊕ x_v = rel` matching `UndoGroupoidF2.addXor2` in `src/groupoid.zig`. -/
def addXor2 {n : ℕ} (st : UndoState n) (u v : Fin n) (rel : Bool) : Outcome n × UndoState n :=
  let fu := find st.forest u
  let fv := find st.forest v
  if fu.1 = fv.1 then
    let pathParity := xor fu.2 fv.2
    if pathParity = rel then
      (.consistentCycle, st)
    else
      (.holonomyConflict u v pathParity rel, st)
  else
    let bridgeParity := xor (xor fu.2 fv.2) rel
    let pu := st.forest.pinVal fu.1
    let pv := st.forest.pinVal fv.1
    match pu, pv with
    | some puVal, some pvVal =>
      if xor puVal pvVal = bridgeParity then
        (.consistentCycle, st)
      else
        (.pinConflict u v, st)
    | _, _ =>
      let swap := st.forest.size fu.1 < st.forest.size fv.1
      let par := if swap then fv.1 else fu.1
      let chd := if swap then fu.1 else fv.1
      let parPin := st.forest.pinVal par
      let chdPin := st.forest.pinVal chd
      let entry : UndoEntry n :=
        .unionEdge chd par (st.forest.size par) parPin st.forest.unsolved
      let newParPin : Option Bool :=
        match parPin, chdPin with
        | none, some cv => some (xor cv bridgeParity)
        | _, _ => parPin
      let forest' : ForestState n := {
        parent := upd st.forest.parent chd par
        parity := upd st.forest.parity chd bridgeParity
        size := upd st.forest.size par (st.forest.size par + st.forest.size chd)
        pinVal := upd st.forest.pinVal par newParPin
        unsolved := st.forest.unsolved - 1
      }
      let out : Outcome n :=
        match parPin, chdPin with
        | none, some cv => .pinned par (xor cv bridgeParity)
        | some pv', none => .pinned par pv'
        | _, _ => .merged par chd
      (out, { st with forest := forest', trail := entry :: st.trail })

/-- **Holonomy Conflict UNSAT Soundness Theorem**:
    If `addXor2 st u v rel` returns `.holonomyConflict`, then NO Boolean assignment `α`
    can simultaneously satisfy all existing forest edges and `α u ⊕ α v = rel`. -/
theorem addXor2_holonomy_conflict_unsat {n : ℕ} {st : UndoState n}
    (hwf : st.forest.WF) {u v : Fin n} {rel exp obs : Bool}
    (hconf : (addXor2 st u v rel).1 = .holonomyConflict u v exp obs) :
    ¬ ∃ α : Fin n → Bool, SatisfiesEdges st.forest α ∧ xor (α u) (α v) = rel := by
  rintro ⟨α, hsat, hrel⟩
  unfold addXor2 at hconf
  dsimp only at hconf
  by_cases hsame : (find st.forest u).1 = (find st.forest v).1
  · simp only [hsame, ↓reduceIte] at hconf
    by_cases hpar : xor (find st.forest u).2 (find st.forest v).2 = rel
    · simp [hpar] at hconf
    · have hpu := find_parity_sound hwf hsat u
      have hpv := find_parity_sound hwf hsat v
      rw [hsame] at hpu
      have heq : xor (α u) (α v) = xor (find st.forest u).2 (find st.forest v).2 := by
        rw [← hpu, ← hpv]
        cases α u <;> cases α v <;> cases α (find st.forest v).1 <;> rfl
      exact hpar (heq.symm.trans hrel)
  · simp only [hsame, ↓reduceIte] at hconf
    cases hpu : st.forest.pinVal (find st.forest u).1 <;>
    cases hpv : st.forest.pinVal (find st.forest v).1 <;>
    simp only [hpu, hpv] at hconf
    · split_ifs at hconf <;> simp [hpu, hpv] at hconf
    · split_ifs at hconf <;> simp [hpu, hpv] at hconf
    · split_ifs at hconf <;> simp [hpu, hpv] at hconf
    · split_ifs at hconf

/-- **Cross-Component Pin Conflict UNSAT Soundness Theorem**:
    If `addXor2 st u v rel` returns `.pinConflict`, then NO Boolean assignment `α`
    can simultaneously satisfy the forest edges, root pins, and `α u ⊕ α v = rel`. -/
theorem addXor2_pin_conflict_unsat {n : ℕ} {st : UndoState n}
    (hwf : st.forest.WF) {u v : Fin n} {rel : Bool}
    (hconf : (addXor2 st u v rel).1 = .pinConflict u v) :
    ¬ ∃ α : Fin n → Bool, Satisfies st.forest α ∧ xor (α u) (α v) = rel := by
  rintro ⟨α, hsat, hrel⟩
  unfold addXor2 at hconf
  dsimp only at hconf
  by_cases hsame : (find st.forest u).1 = (find st.forest v).1
  · simp only [hsame, ↓reduceIte] at hconf
    split_ifs at hconf
  · simp only [hsame, ↓reduceIte] at hconf
    cases hpu : st.forest.pinVal (find st.forest u).1 with
    | none =>
      simp only [hpu] at hconf
      cases hpv : st.forest.pinVal (find st.forest v).1 <;>
      · split_ifs at hconf <;> simp [hpu, hpv] at hconf
    | some puVal =>
      cases hpv : st.forest.pinVal (find st.forest v).1 with
      | none =>
        simp only [hpu, hpv] at hconf
        split_ifs at hconf <;> simp [hpu, hpv] at hconf
      | some pvVal =>
        simp only [hpu, hpv] at hconf
        by_cases hok : xor puVal pvVal = xor (xor (find st.forest u).2 (find st.forest v).2) rel
        · simp [hok] at hconf
        · have hru : α (find st.forest u).1 = puVal := hsat.2 _ puVal (find_isRoot hwf u) hpu
          have hrv : α (find st.forest v).1 = pvVal := hsat.2 _ pvVal (find_isRoot hwf v) hpv
          have hparu := find_parity_sound hwf hsat.1 u
          have hparv := find_parity_sound hwf hsat.1 v
          rw [hru] at hparu
          rw [hrv] at hparv
          apply hok
          rw [← hparu, ← hparv, ← hrel]
          cases α u <;> cases α v <;> cases puVal <;> cases pvVal <;> rfl

/-- **Pin Conflict UNSAT Soundness Theorem**:
    If `pin st u val` returns `.pinConflict`, then NO Boolean assignment `α`
    can simultaneously satisfy the forest edges, root pins, and `α u = val`. -/
theorem pin_conflict_unsat {n : ℕ} {st : UndoState n}
    (hwf : st.forest.WF) {u r : Fin n} {val : Bool}
    (hconf : (pin st u val).1 = .pinConflict u r) :
    ¬ ∃ α : Fin n → Bool, Satisfies st.forest α ∧ α u = val := by
  rintro ⟨α, hsat, hval⟩
  unfold pin at hconf
  dsimp only at hconf
  cases hpin : st.forest.pinVal (find st.forest u).1 with
  | none => simp [hpin] at hconf
  | some existing =>
    simp only [hpin] at hconf
    by_cases heq : existing = xor val (find st.forest u).2
    · simp [heq] at hconf
    · have hroot : α (find st.forest u).1 = existing := hsat.2 _ existing (find_isRoot hwf u) hpin
      have hpar := find_parity_sound hwf hsat.1 u
      rw [hroot, hval] at hpar
      apply heq
      rw [← hpar]
      cases val <;> cases existing <;> rfl

/-! ## 5. Preservation of Well-Foundedness & Satisfying Assignments -/

/-- `pin` preserves forest well-foundedness `WF`. -/
theorem pin_preserves_wf {n : ℕ} {st : UndoState n} (hwf : st.forest.WF) (u : Fin n) (val : Bool) :
    (pin st u val).2.forest.WF := by
  unfold pin
  dsimp only
  cases hpin : st.forest.pinVal (find st.forest u).1 with
  | some existing =>
    dsimp only
    split_ifs <;> exact hwf
  | none =>
    exact ⟨hwf.root_parity, hwf.acyclic⟩

/-- Helper: attaching a root `chd` under a distinct root `par` preserves acyclicity. -/
private theorem attach_root_preserves_wf {n : ℕ} {s : ForestState n} (hwf : s.WF)
    {chd par : Fin n} (hchd : s.parent chd = chd) (hpar : s.parent par = par)
    (hne : chd ≠ par) (p : Bool) (sz : Fin n → ℕ) (pv : Fin n → Option Bool) (uns : ℕ) :
    ({ parent := upd s.parent chd par
       parity := upd s.parity chd p
       size := sz
       pinVal := pv
       unsolved := uns } : ForestState n).WF := by
  refine ⟨?_, ?_⟩
  · intro u hu
    unfold upd at hu ⊢
    by_cases huc : u = chd
    · subst huc
      simp only [↓reduceIte] at hu
      exact absurd hu.symm hne
    · simp only [huc, ↓reduceIte] at hu ⊢
      exact hwf.root_parity u hu
  · rcases hwf.acyclic with ⟨rank, hrank⟩
    -- Shift ranks in `chd`'s tree upward by `rank par + 1` so `rank' par < rank' chd`
    refine ⟨fun u => if (find s u).1 = chd then rank u + rank par + 1 else rank u, ?_⟩
    intro u hu
    unfold upd at hu ⊢
    by_cases huc : u = chd
    · rcases huc with rfl
      simp only [↓reduceIte]
      have hf_chd : (find s u).1 = u := by rw [find_root hwf hchd]
      have hf_par : (find s par).1 = par := by rw [find_root hwf hpar]
      simp only [hf_chd, hf_par, ↓reduceIte]
      have hne' : ¬ (par = u) := hne.symm
      simp only [hne', ↓reduceIte]
      omega
    · simp only [huc, ↓reduceIte] at hu ⊢
      have hf_same : (find s (s.parent u)).1 = (find s u).1 := by
        have hstep := find_eq_step hwf u
        simp only [hu, ↓reduceIte] at hstep
        rw [hstep]
      rw [hf_same]
      split_ifs
      · have := hrank u hu; omega
      · exact hrank u hu

/-- `addXor2` preserves forest well-foundedness `WF`. -/
theorem addXor2_preserves_wf {n : ℕ} {st : UndoState n} (hwf : st.forest.WF)
    (u v : Fin n) (rel : Bool) :
    (addXor2 st u v rel).2.forest.WF := by
  unfold addXor2
  dsimp only
  by_cases hsame : (find st.forest u).1 = (find st.forest v).1
  · simp only [hsame, ↓reduceIte]
    split_ifs <;> exact hwf
  · simp only [hsame, ↓reduceIte]
    have hru := find_isRoot hwf u
    have hrv := find_isRoot hwf v
    cases hpu : st.forest.pinVal (find st.forest u).1 <;>
    cases hpv : st.forest.pinVal (find st.forest v).1
    · dsimp only
      split_ifs
      · exact attach_root_preserves_wf hwf hru hrv hsame _ _ _ _
      · exact attach_root_preserves_wf hwf hrv hru (Ne.symm hsame) _ _ _ _
    · dsimp only
      split_ifs
      · exact attach_root_preserves_wf hwf hru hrv hsame _ _ _ _
      · exact attach_root_preserves_wf hwf hrv hru (Ne.symm hsame) _ _ _ _
    · dsimp only
      split_ifs
      · exact attach_root_preserves_wf hwf hru hrv hsame _ _ _ _
      · exact attach_root_preserves_wf hwf hrv hru (Ne.symm hsame) _ _ _ _
    · dsimp only
      split_ifs <;> exact hwf

/-- Positive soundness of `pin`: if `α` satisfies `st.forest` and `α u = val`, then
    `α` still satisfies `(pin st u val).2.forest`. -/
theorem pin_preserves_satisfies {n : ℕ} {st : UndoState n} {α : Fin n → Bool}
    (hwf : st.forest.WF) (hsat : Satisfies st.forest α) {u : Fin n} {val : Bool}
    (hval : α u = val) :
    Satisfies (pin st u val).2.forest α := by
  unfold pin
  dsimp only
  cases hpin : st.forest.pinVal (find st.forest u).1 with
  | some existing =>
    dsimp only
    split_ifs <;> exact hsat
  | none =>
    refine ⟨hsat.1, ?_⟩
    intro r b hroot hp
    dsimp only at hp
    unfold upd at hp
    by_cases hreq : r = (find st.forest u).1
    · subst hreq
      simp only [↓reduceIte, Option.some.injEq] at hp
      have hpar := find_parity_sound hwf hsat.1 u
      rw [hval] at hpar
      rw [← hp, ← hpar]
      cases val <;> cases α (find st.forest u).1 <;> rfl
    · simp only [hreq, ↓reduceIte] at hp
      exact hsat.2 r b hroot hp

/-! ## 6. Exact Trail Backtracking (`pushLevel` / `undoStep` / `undoTo` / `popLevel`) -/

/-- Push a new backtrackable decision level matching `UndoGroupoidF2.pushLevel`. -/
def pushLevel {n : ℕ} (st : UndoState n) : UndoState n :=
  { st with levelMarks := st.trail.length :: st.levelMarks }

/-- Unwind a single `UndoEntry` from `forest`, matching `UndoGroupoidF2.undoTo`. -/
def undoStep {n : ℕ} (f : ForestState n) : UndoEntry n → ForestState n
  | .unionEdge chd par prevParSize prevParPin prevUnsolved =>
    { parent := upd f.parent chd chd
      parity := upd f.parity chd false
      size := upd f.size par prevParSize
      pinVal := upd f.pinVal par prevParPin
      unsolved := prevUnsolved }
  | .pinRoot root prevUnsolved =>
    { f with
      pinVal := upd f.pinVal root none
      unsolved := prevUnsolved }

/-- Unwind trail entries down to target trail length `mark`, matching `UndoGroupoidF2.undoTo`. -/
def undoTo {n : ℕ} (st : UndoState n) (mark : ℕ) : UndoState n :=
  let rec go (f : ForestState n) : List (UndoEntry n) → ForestState n × List (UndoEntry n)
    | [] => (f, [])
    | e :: es =>
      if es.length + 1 > mark then
        go (undoStep f e) es
      else
        (f, e :: es)
  let res := go st.forest st.trail
  { st with forest := res.1, trail := res.2 }

/-- Pop one decision level matching `UndoGroupoidF2.popLevel` (no-op at level 0). -/
def popLevel {n : ℕ} (st : UndoState n) : UndoState n :=
  match st.levelMarks with
  | [] => st
  | m :: ms => undoTo { st with levelMarks := ms } m

/-- Popping at decision level 0 (`levelMarks = []`) preserves all base facts unchanged. -/
theorem popLevel_level0_noop {n : ℕ} (st : UndoState n) (h : st.levelMarks = []) :
    popLevel st = st := by
  simp [popLevel, h]

/-- Helper: updating a function at `k` and then restoring `f k` recovers `f` identically. -/
private theorem upd_restore {n : ℕ} {α : Type*} (f : Fin n → α) (k : Fin n) (v : α) :
    upd (upd f k v) k (f k) = f := by
  funext x
  unfold upd
  split_ifs with h
  · subst h; rfl
  · rfl

/-- Single-step exact rollback of `pin`: whenever `pin` pushes a trail entry,
    `undoStep` restores the EXACT pre-`pin` `ForestState`. -/
theorem undoStep_pin {n : ℕ} (st : UndoState n) (u : Fin n) (val : Bool) :
    let res := pin st u val
    (res.2.trail = st.trail ∧ res.2.forest = st.forest) ∨
    (∃ e, res.2.trail = e :: st.trail ∧ undoStep res.2.forest e = st.forest) := by
  unfold pin
  dsimp only
  cases hpin : st.forest.pinVal (find st.forest u).1 with
  | some existing =>
    dsimp only
    split_ifs
    · left; exact ⟨rfl, rfl⟩
    · left; exact ⟨rfl, rfl⟩
  | none =>
    right
    refine ⟨.pinRoot (find st.forest u).1 st.forest.unsolved, rfl, ?_⟩
    unfold undoStep
    cases st with
    | mk forest trail marks =>
      cases forest with
      | mk parent parity size pinVal unsolved =>
        dsimp only at hpin ⊢
        congr 1
        conv_lhs => arg 3; rw [← hpin]
        exact upd_restore pinVal (find _ u).1 _

/-- Single-step exact rollback of `addXor2`: whenever `addXor2` pushes a trail entry,
    `undoStep` restores the EXACT pre-`addXor2` `ForestState`. -/
theorem undoStep_addXor2 {n : ℕ} (st : UndoState n) (hwf : st.forest.WF) (u v : Fin n) (rel : Bool) :
    let res := addXor2 st u v rel
    (res.2.trail = st.trail ∧ res.2.forest = st.forest) ∨
    (∃ e, res.2.trail = e :: st.trail ∧ undoStep res.2.forest e = st.forest) := by
  have hrestore : ∀ (chd par : Fin n) (p : Bool) (newParPin : Option Bool),
      st.forest.parent chd = chd →
      undoStep
        { parent := upd st.forest.parent chd par
          parity := upd st.forest.parity chd p
          size := upd st.forest.size par (st.forest.size par + st.forest.size chd)
          pinVal := upd st.forest.pinVal par newParPin
          unsolved := st.forest.unsolved - 1 }
        (.unionEdge chd par (st.forest.size par) (st.forest.pinVal par) st.forest.unsolved) =
      st.forest := by
    intro chd par p newParPin hroot
    have hpar0 : st.forest.parity chd = false := hwf.root_parity chd hroot
    unfold undoStep
    cases st with
    | mk forest trail marks =>
      cases forest with
      | mk parent parity size pinVal unsolved =>
        dsimp only at hroot hpar0 ⊢
        congr 1
        · conv_lhs => arg 3; rw [← hroot]
          exact upd_restore parent chd par
        · conv_lhs => arg 3; rw [← hpar0]
          exact upd_restore parity chd p
        · exact upd_restore size par _
        · exact upd_restore pinVal par _
  unfold addXor2
  dsimp only
  by_cases hsame : (find st.forest u).1 = (find st.forest v).1
  · simp only [hsame, ↓reduceIte]
    split_ifs <;> exact Or.inl ⟨rfl, rfl⟩
  · simp only [hsame, ↓reduceIte]
    have hru := find_isRoot hwf u
    have hrv := find_isRoot hwf v
    cases hpu : st.forest.pinVal (find st.forest u).1 <;>
    cases hpv : st.forest.pinVal (find st.forest v).1
    · right
      dsimp only
      split_ifs
      · exact ⟨_, rfl, hrestore _ _ _ _ hru⟩
      · exact ⟨_, rfl, hrestore _ _ _ _ hrv⟩
    · right
      dsimp only
      split_ifs
      · exact ⟨_, rfl, hrestore _ _ _ _ hru⟩
      · exact ⟨_, rfl, hrestore _ _ _ _ hrv⟩
    · right
      dsimp only
      split_ifs
      · exact ⟨_, rfl, hrestore _ _ _ _ hru⟩
      · exact ⟨_, rfl, hrestore _ _ _ _ hrv⟩
    · dsimp only
      split_ifs <;> exact Or.inl ⟨rfl, rfl⟩

/-- Scripted groupoid operation (`addXor2` or `pin`) for arbitrary-length rollback proofs. -/
inductive GroupoidOp (n : ℕ) where
  | addXor2 (u v : Fin n) (rel : Bool)
  | pin (u : Fin n) (val : Bool)

/-- Execute a single operation on `UndoState`. -/
def execOp {n : ℕ} (st : UndoState n) : GroupoidOp n → UndoState n
  | .addXor2 u v rel => (addXor2 st u v rel).2
  | .pin u val => (pin st u val).2

/-- Execute a finite sequence of operations in order. -/
def execOps {n : ℕ} : List (GroupoidOp n) → UndoState n → UndoState n
  | [], st => st
  | op :: ops, st => execOps ops (execOp st op)

/-- Unwinding the trail to `st.trail.length` on `st` is a no-op. -/
private theorem undoTo_go_nil {n : ℕ} (mark : ℕ) (f : ForestState n) :
    undoTo.go mark f [] = (f, []) := rfl

private theorem undoTo_go_step {n : ℕ} (mark : ℕ) (f : ForestState n)
    (e : UndoEntry n) (es : List (UndoEntry n)) :
    undoTo.go mark f (e :: es) =
      if es.length + 1 > mark then undoTo.go mark (undoStep f e) es else (f, e :: es) := rfl

private theorem undoTo_go_self {n : ℕ} (f : ForestState n) (t : List (UndoEntry n)) :
    undoTo.go t.length f t = (f, t) := by
  cases t with
  | nil => rfl
  | cons e es =>
    rw [undoTo_go_step]
    have hnot : ¬ (es.length + 1 > (e :: es).length) := by simp
    simp only [hnot, ↓reduceIte]

/-- Unwinding `(e :: t)` down to `mark ≤ t.length` steps once via `undoStep` and recurses on `t`. -/
private theorem undoTo_go_cons {n : ℕ} (mark : ℕ) (f : ForestState n)
    (e : UndoEntry n) (t : List (UndoEntry n)) (h : mark ≤ t.length) :
    undoTo.go mark f (e :: t) = undoTo.go mark (undoStep f e) t := by
  rw [undoTo_go_step]
  have hgt : t.length + 1 > mark := by omega
  simp only [hgt, ↓reduceIte]

/-- **Exact Trail Backtracking Theorem (`pushLevel` / `popLevel`)**:
    Starting from ANY well-founded state `st`, pushing a decision level, executing ANY finite
    sequence `ops` of `addXor2` and `pin` operations, and calling `popLevel` restores the
    EXACT pre-push state `st` (identical `forest`, `trail`, and `levelMarks`)! -/
theorem popLevel_restores_exact {n : ℕ} (st : UndoState n) (hwf : st.forest.WF)
    (ops : List (GroupoidOp n)) :
    popLevel (execOps ops (pushLevel st)) = st := by
  suffices ∀ (base : UndoState n), base.forest.WF →
      ∀ (os : List (GroupoidOp n)),
        let fin := execOps os base
        fin.levelMarks = base.levelMarks ∧
        base.trail.length ≤ fin.trail.length ∧
        undoTo.go base.trail.length fin.forest fin.trail = (base.forest, base.trail) by
    have hpush_wf : (pushLevel st).forest.WF := hwf
    obtain ⟨hmarks, _, hgo⟩ := this (pushLevel st) hpush_wf ops
    unfold popLevel
    rw [hmarks]
    unfold undoTo
    dsimp only [pushLevel] at hgo ⊢
    rw [hgo]
  intro base hbwf os
  induction os generalizing base with
  | nil =>
    exact ⟨rfl, le_refl _, undoTo_go_self base.forest base.trail⟩
  | cons op rest ih =>
    simp only [execOps]
    have hstep_wf : (execOp base op).forest.WF := by
      cases op with
      | addXor2 u v rel => exact addXor2_preserves_wf hbwf u v rel
      | pin u val => exact pin_preserves_wf hbwf u val
    have hstep_marks : (execOp base op).levelMarks = base.levelMarks := by
      cases op with
      | addXor2 u v rel =>
        unfold execOp addXor2; dsimp only
        by_cases hsame : (find base.forest u).1 = (find base.forest v).1
        · simp only [hsame, ↓reduceIte]
          split_ifs <;> rfl
        · simp only [hsame, ↓reduceIte]
          cases base.forest.pinVal (find base.forest u).1 <;>
          cases base.forest.pinVal (find base.forest v).1
          · rfl
          · rfl
          · rfl
          · dsimp only; split_ifs <;> rfl
      | pin u val =>
        unfold execOp pin; dsimp only
        cases base.forest.pinVal (find base.forest u).1 with
        | none => rfl
        | some _ => dsimp only; split_ifs <;> rfl
    have hstep_undo :
        ((execOp base op).trail = base.trail ∧ (execOp base op).forest = base.forest) ∨
        (∃ e, (execOp base op).trail = e :: base.trail ∧ undoStep (execOp base op).forest e = base.forest) := by
      cases op with
      | addXor2 u v rel => exact undoStep_addXor2 base hbwf u v rel
      | pin u val => exact undoStep_pin base u val
    obtain ⟨hrm, hrlen, hrgo⟩ := ih (execOp base op) hstep_wf
    have hgo_trans : ∀ (m1 m2 : ℕ) (f2 f1 : ForestState n) (t2 t1 : List (UndoEntry n)),
        m1 ≤ m2 → undoTo.go m2 f2 t2 = (f1, t1) →
        undoTo.go m1 f2 t2 = undoTo.go m1 f1 t1 := by
      intro m1 m2 f2 f1 t2 t1 hle h
      induction t2 generalizing f2 with
      | nil =>
        rw [undoTo_go_nil] at h
        injection h with hf ht
        subst hf ht
        rfl
      | cons e es ihes =>
        by_cases hgt : es.length + 1 > m2
        · rw [undoTo_go_step] at h
          simp only [hgt, ↓reduceIte] at h
          rw [undoTo_go_cons m1 f2 e es (by omega)]
          exact ihes (undoStep f2 e) h
        · rw [undoTo_go_step] at h
          simp only [hgt, ↓reduceIte] at h
          injection h with hf ht
          subst hf ht
          rfl
    rcases hstep_undo with ⟨hteq, hfeq⟩ | ⟨e, hteq, hundo⟩
    · rw [hteq] at hrlen
      refine ⟨hrm.trans hstep_marks, hrlen, ?_⟩
      rw [hteq, hfeq] at hrgo
      exact hrgo
    · have hlen_le : base.trail.length ≤ (execOp base op).trail.length := by
        rw [hteq]; simp
      refine ⟨hrm.trans hstep_marks, le_trans hlen_le hrlen, ?_⟩
      have h1 := hgo_trans base.trail.length (execOp base op).trail.length _ _ _ _ hlen_le hrgo
      rw [h1, hteq, undoTo_go_cons base.trail.length _ e base.trail (le_refl _), hundo]
      exact undoTo_go_self base.forest base.trail

end Exact.Groupoid
