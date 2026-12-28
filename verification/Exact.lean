import Exact.WideArith
import Exact.CurvesAndMont
import Exact.CrandallRnsFwht
import Exact.LatticeAndEllipsoid
import Exact.Groupoid
import Exact.BfuseAndSimd
import Exact.DspCore
import Exact.DspFourier
import Exact.DspSignalProcessing
import Exact.DspStatsCodingLinalg

/-!
# `libexact` Formal Verification Facade (`Exact.lean`)

Lean 4.37.1 + Mathlib formal proofs verifying `libexact`'s exact arithmetic,
elliptic-curve/Montgomery reduction, 24×50-bit Crandall RNS & FWHT, lattice &
ellipsoid geometry, F₂-affine union-find groupoid, BinaryFuse8 & SIMD kernels,
and all 14 DSP categories + 10 fused SDR kernels.

Every top-level theorem is audited by `Exact/AxiomAudit.lean` to depend strictly
on Lean 4 core's standard axioms (subset of `[propext, Classical.choice, Quot.sound]`),
with zero `sorryAx`, zero `Lean.ofReduceBool`, zero `Lean.trustCompiler`, and
zero custom axioms.
-/
