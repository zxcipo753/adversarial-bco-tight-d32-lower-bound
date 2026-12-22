module

public import ML2BCOLean.GaussianFrame

/-!
# Section 7.1a: Fine Smoothing, Moreau Envelope, Majority Blend, and Globally Convex `C^{1,1}` Cutoff

Formalizes the first half of Section 7 (`sec:sampler` and `sec:cutoff`) of `main.tex`:
1. Scaled smoothed functions `F_σ(z) = E[e(m + A(R z + σ W))]`, `P_σ(z) = E[P(m + A(R z + σ W))]`,
   `U_σ = F_σ - P_σ`, with exact first/second Fréchet derivatives, convexity, monotonicity in `σ`,
   `0 ≤ U_σ ≤ 1 + (δ/2) P_σ`, and derivative bounds on `{P_σ ≤ 8}`.
2. Countable-rational supporting-plane envelope `p_c`, Moreau envelope `Q(z) = inf_x (p_c(x) + ‖z - x‖²/(2ℓ))`,
   and `B_c = 2 Q - 4`, with exact gradient `(z - x_z)/ℓ`, `1/ℓ`-Lipschitz gradient, `p_c - 0.01 ≤ Q ≤ p_c`,
   and unconditional joint measurability in `(m, A, z)`.
3. Majority blend `b(s)`, `w_0(s)`, `ρ(s) = ∫_{-1}^s w_0(t) dt` with exact binomial telescoping derivative,
   symmetry `b(-s) = 1 - b(s)`, exponential tail `b(-1) ≤ exp(-L^4 / 40000)`, and `O(L^6)` Lipschitz bound.
4. Globally convex `C^{1,1}` cutoff `H` (`eq:cutoff`) and `H_1 = (H - f_0) / G` satisfying all items of
   Section 7.1 (`H = F` on `p ≤ 1`, `H ≥ F` on `p ≤ 8`, `H ≥ 11` outside, `H ≥ f ∘ π`, `H ≥ f_0`,
   `‖∇ H‖ ≤ C a L^3`, `Lip(∇ H) ≤ C a^2 L^{10}`).
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

section ScaledSmoothing

variable {d : ℕ}

private lemma radPenalty_lip4 {G : ℝ} (hG0 : 0 < G) (hG1 : G ≤ 1) (x y : EuclideanSpace ℝ (Fin d)) :
    |radPenalty G x - radPenalty G y| ≤ (4 / radDelta G) * ‖x - y‖ := by
  have h1 := radPenalty_lipschitz hG0 hG1 x y
  have hb : (1 / 2 : ℝ) ≤ radBase G := by unfold radBase radDelta; linarith
  have hδ := radDelta_pos hG0
  have hle : 2 / (radBase G * radDelta G) ≤ 4 / radDelta G := by
    rw [div_le_div_iff₀ (by positivity) hδ]; nlinarith
  exact le_trans h1 (mul_le_mul_of_nonneg_right hle (norm_nonneg _))

private lemma hasDerivAt_line (x v : EuclideanSpace ℝ (Fin d)) (t : ℝ) :
    HasDerivAt (fun r : ℝ => x + r • v) v t := by
  have h := ((hasDerivAt_id t).smul_const v).const_add x
  simpa [one_smul] using h

/-- Scaled fine-smoothed radial extension `F_σ(z) = E[e(m + A(R z + σ W))]`. -/
noncomputable def scaledF (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) ∂stdGauss d

/-- Scaled fine-smoothed radial penalty `P_σ(z) = E[P(m + A(R z + σ W))]`. -/
noncomputable def scaledP (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) ∂stdGauss d

/-- Unknown part `U_σ(z) = F_σ(z) - P_σ(z)`. -/
noncomputable def scaledU (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  scaledF P f m A σ z - scaledP P m A σ z

/-- Exact gradient of `F_σ` at `z`: `(R / σ) E[e(m + A(R z + σ W)) • W]`. -/
noncomputable def scaledFGrad (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (P.R / σ) • ∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d

/-- Exact gradient of `P_σ` at `z`: `(R / σ) E[P(m + A(R z + σ W)) • W]`. -/
noncomputable def scaledPGrad (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (P.R / σ) • ∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d

/-- Exact gradient of `U_σ` at `z`: `∇ F_σ(z) - ∇ P_σ(z)`. -/
noncomputable def scaledUGrad (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  scaledFGrad P f m A σ z - scaledPGrad P m A σ z

/-- Fine smoothing parameter `σ = 1 / κ`. -/
noncomputable def fineSigma (P : StageParams d) : ℝ := 1 / P.κ

/-- Fine scale factor `a = R * κ`. -/
noncomputable def fineA (P : StageParams d) : ℝ := P.R * P.κ

lemma fineSigma_pos (P : StageParams d) : 0 < fineSigma P :=
  div_pos zero_lt_one (lt_of_lt_of_le (by norm_num) P.κ_ge_1000)

lemma fineSigma_le_one (P : StageParams d) : fineSigma P ≤ 1 := by
  unfold fineSigma; rw [div_le_one (lt_of_lt_of_le (by norm_num) P.κ_ge_1000)]
  linarith [P.κ_ge_1000]

lemma fineA_pos (P : StageParams d) : 0 < fineA P :=
  mul_pos P.R_pos (lt_of_lt_of_le (by norm_num) P.κ_ge_1000)

lemma fineA_ge_one (P : StageParams d) : 1 ≤ fineA P := by
  unfold fineA
  have hR : 1 ≤ P.R := by
    unfold StageParams.R; rw [Real.le_sqrt (by norm_num) (Nat.cast_nonneg _)]; norm_num; exact P.hd
  have hκ := P.κ_ge_1000
  nlinarith

lemma div_fineSigma_eq_fineA (P : StageParams d) : P.R / fineSigma P = fineA P := by
  unfold fineSigma fineA
  have hκ : P.κ ≠ 0 := (lt_of_lt_of_le (by norm_num) P.κ_ge_1000).ne'
  field_simp [hκ]

private lemma scaledF_eq_gaussSmooth (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0)
    (z : EuclideanSpace ℝ (Fin d)) :
    scaledF P f m A σ z =
      gaussSmooth (fun u => radExt f P.G (m + matApply A (σ • u))) ((P.R / σ) • z) := by
  unfold scaledF gaussSmooth
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  refine congrArg (fun v => radExt f P.G (m + matApply A v)) ?_
  rw [smul_add, smul_smul, mul_div_cancel₀ _ hσ]

private lemma scaledP_eq_gaussSmooth (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0)
    (z : EuclideanSpace ℝ (Fin d)) :
    scaledP P m A σ z =
      gaussSmooth (fun u => radPenalty P.G (m + matApply A (σ • u))) ((P.R / σ) • z) := by
  unfold scaledP gaussSmooth
  refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  refine congrArg (fun v => radPenalty P.G (m + matApply A v)) ?_
  rw [smul_add, smul_smul, mul_div_cancel₀ _ hσ]

private lemma scaledFGrad_eq_gaussGrad (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0)
    (z : EuclideanSpace ℝ (Fin d)) :
    scaledFGrad P f m A σ z =
      (P.R / σ) • gaussGrad (fun u => radExt f P.G (m + matApply A (σ • u))) ((P.R / σ) • z) := by
  unfold scaledFGrad gaussGrad
  congr 1; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  refine congrArg (fun v => radExt f P.G (m + matApply A v) • w) ?_
  rw [smul_add, smul_smul, mul_div_cancel₀ _ hσ]

private lemma scaledPGrad_eq_gaussGrad (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0)
    (z : EuclideanSpace ℝ (Fin d)) :
    scaledPGrad P m A σ z =
      (P.R / σ) • gaussGrad (fun u => radPenalty P.G (m + matApply A (σ • u))) ((P.R / σ) • z) := by
  unfold scaledPGrad gaussGrad
  congr 1; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
  refine congrArg (fun v => radPenalty P.G (m + matApply A v) • w) ?_
  rw [smul_add, smul_smul, mul_div_cancel₀ _ hσ]

private lemma hasPolyGrowth_radExt_affine (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (σ : ℝ) :
    HasPolyGrowth (fun u => radExt f P.G (m + matApply A (σ • u))) := by
  have hK : 0 ≤ (10 / radDelta P.G) * (matOpNorm A * |σ|) :=
    mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))
  refine hasPolyGrowth_of_lipschitz hK fun x y => ?_
  calc |radExt f P.G (m + matApply A (σ • x)) - radExt f P.G (m + matApply A (σ • y))|
      ≤ (10 / radDelta P.G) * ‖(m + matApply A (σ • x)) - (m + matApply A (σ • y))‖ :=
        radExt_lipschitz hf P.hG0 P.hG1 _ _
    _ = (10 / radDelta P.G) * ‖matApply A (σ • (x - y))‖ := by
        rw [add_sub_add_left_eq_sub, ← matApply_sub, smul_sub]
    _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖σ • (x - y)‖) :=
        mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
    _ = (10 / radDelta P.G) * (matOpNorm A * |σ|) * ‖x - y‖ := by
        rw [norm_smul, Real.norm_eq_abs]; ring

private lemma hasPolyGrowth_radPenalty_affine (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) :
    HasPolyGrowth (fun u => radPenalty P.G (m + matApply A (σ • u))) := by
  have hK : 0 ≤ (4 / radDelta P.G) * (matOpNorm A * |σ|) :=
    mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))
  refine hasPolyGrowth_of_lipschitz hK fun x y => ?_
  calc |radPenalty P.G (m + matApply A (σ • x)) - radPenalty P.G (m + matApply A (σ • y))|
      ≤ (4 / radDelta P.G) * ‖(m + matApply A (σ • x)) - (m + matApply A (σ • y))‖ :=
        radPenalty_lip4 P.hG0 P.hG1 _ _
    _ = (4 / radDelta P.G) * ‖matApply A (σ • (x - y))‖ := by
        rw [add_sub_add_left_eq_sub, ← matApply_sub, smul_sub]
    _ ≤ (4 / radDelta P.G) * (matOpNorm A * ‖σ • (x - y)‖) :=
        mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
    _ = (4 / radDelta P.G) * (matOpNorm A * |σ|) * ‖x - y‖ := by
        rw [norm_smul, Real.norm_eq_abs]; ring

lemma hasFDerivAt_scaledF (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    {σ : ℝ} (hσ : σ ≠ 0) (z : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (scaledF P f m A σ) (innerSL ℝ (scaledFGrad P f m A σ z)) z := by
  have hfun : scaledF P f m A σ = fun x =>
      gaussSmooth (fun u => radExt f P.G (m + matApply A (σ • u))) ((P.R / σ) • x) :=
    funext fun x => scaledF_eq_gaussSmooth P f m A hσ x
  rw [hfun]
  have h1 := hasFDerivAt_gaussSmooth (hasPolyGrowth_radExt_affine P hf m A σ) ((P.R / σ) • z)
  have hlin : HasFDerivAt (fun x : EuclideanSpace ℝ (Fin d) => (P.R / σ) • x)
      ((P.R / σ) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z :=
    (hasFDerivAt_id z).const_smul (P.R / σ)
  refine (h1.comp z hlin).congr_fderiv ?_
  ext v; rw [scaledFGrad_eq_gaussGrad P f m A hσ z]
  simp only [ContinuousLinearMap.comp_apply, smul_apply,
    ContinuousLinearMap.id_apply, innerSL_apply_apply, real_inner_smul_left, real_inner_smul_right]

lemma hasFDerivAt_scaledP (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    {σ : ℝ} (hσ : σ ≠ 0) (z : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (scaledP P m A σ) (innerSL ℝ (scaledPGrad P m A σ z)) z := by
  have hfun : scaledP P m A σ = fun x =>
      gaussSmooth (fun u => radPenalty P.G (m + matApply A (σ • u))) ((P.R / σ) • x) :=
    funext fun x => scaledP_eq_gaussSmooth P m A hσ x
  rw [hfun]
  have h1 := hasFDerivAt_gaussSmooth (hasPolyGrowth_radPenalty_affine P m A σ) ((P.R / σ) • z)
  have hlin : HasFDerivAt (fun x : EuclideanSpace ℝ (Fin d) => (P.R / σ) • x)
      ((P.R / σ) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z :=
    (hasFDerivAt_id z).const_smul (P.R / σ)
  refine (h1.comp z hlin).congr_fderiv ?_
  ext v; rw [scaledPGrad_eq_gaussGrad P m A hσ z]
  simp only [ContinuousLinearMap.comp_apply, smul_apply,
    ContinuousLinearMap.id_apply, innerSL_apply_apply, real_inner_smul_left, real_inner_smul_right]

lemma continuous_scaledP (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0) :
    Continuous (scaledP P m A σ) :=
  continuous_iff_continuousAt.mpr fun z => (hasFDerivAt_scaledP P m A hσ z).continuousAt

lemma continuous_scaledF (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0) :
    Continuous (scaledF P f m A σ) :=
  continuous_iff_continuousAt.mpr fun z => (hasFDerivAt_scaledF P hf m A hσ z).continuousAt

lemma hasFDerivAt_scaledPGrad_inner (P : StageParams d)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    {σ : ℝ} (hσ : σ ≠ 0) (z u : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun x => inner ℝ (scaledPGrad P m A σ x) u)
      ((P.R / σ) ^ 2 • (innerSL ℝ (∫ w, (radPenalty P.G (m + matApply A (P.R • z + σ • w)) * inner ℝ u w) • w ∂stdGauss d) -
        scaledP P m A σ z • innerSL ℝ u)) z := by
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun y => radPenalty P.G (m + matApply A (σ • y))
  have hfun : (fun x => inner ℝ (scaledPGrad P m A σ x) u) =
      fun x => (P.R / σ) * inner ℝ (gaussGrad φ ((P.R / σ) • x)) u := by
    funext x; rw [scaledPGrad_eq_gaussGrad P m A hσ x, real_inner_smul_left]
  rw [hfun]
  have h1 := hasFDerivAt_gaussGrad_inner (hasPolyGrowth_radPenalty_affine P m A σ) ((P.R / σ) • z) u
  have hlin : HasFDerivAt (fun x : EuclideanSpace ℝ (Fin d) => (P.R / σ) • x)
      ((P.R / σ) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z :=
    (hasFDerivAt_id z).const_smul (P.R / σ)
  refine ((h1.comp z hlin).const_mul (P.R / σ)).congr_fderiv ?_
  ext v
  simp only [smul_apply, ContinuousLinearMap.comp_apply,
    sub_apply, ContinuousLinearMap.id_apply, innerSL_apply_apply,
    smul_eq_mul, real_inner_smul_right, scaledP_eq_gaussSmooth P m A hσ z]
  have hint_eq : ∫ w, (φ ((P.R / σ) • z + w) * inner ℝ u w) • w ∂stdGauss d =
      ∫ w, (radPenalty P.G (m + matApply A (P.R • z + σ • w)) * inner ℝ u w) • w ∂stdGauss d := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp [φ]; refine congrArg (fun x => (radPenalty P.G (m + matApply A x) * inner ℝ u w) • w) ?_
    rw [smul_add, smul_smul, mul_div_cancel₀ _ hσ]
  rw [hint_eq]; ring

lemma hasFDerivAt_scaledFGrad_inner (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    {σ : ℝ} (hσ : σ ≠ 0) (z u : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun x => inner ℝ (scaledFGrad P f m A σ x) u)
      ((P.R / σ) ^ 2 • (innerSL ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • z + σ • w)) * inner ℝ u w) • w ∂stdGauss d) -
        scaledF P f m A σ z • innerSL ℝ u)) z := by
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun y => radExt f P.G (m + matApply A (σ • y))
  have hfun : (fun x => inner ℝ (scaledFGrad P f m A σ x) u) =
      fun x => (P.R / σ) * inner ℝ (gaussGrad φ ((P.R / σ) • x)) u := by
    funext x; rw [scaledFGrad_eq_gaussGrad P f m A hσ x, real_inner_smul_left]
  rw [hfun]
  have h1 := hasFDerivAt_gaussGrad_inner (hasPolyGrowth_radExt_affine P hf m A σ) ((P.R / σ) • z) u
  have hlin : HasFDerivAt (fun x : EuclideanSpace ℝ (Fin d) => (P.R / σ) • x)
      ((P.R / σ) • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))) z :=
    (hasFDerivAt_id z).const_smul (P.R / σ)
  refine ((h1.comp z hlin).const_mul (P.R / σ)).congr_fderiv ?_
  ext v
  simp only [smul_apply, ContinuousLinearMap.comp_apply,
    sub_apply, ContinuousLinearMap.id_apply, innerSL_apply_apply,
    smul_eq_mul, real_inner_smul_right, scaledF_eq_gaussSmooth P f m A hσ z]
  have hint_eq : ∫ w, (φ ((P.R / σ) • z + w) * inner ℝ u w) • w ∂stdGauss d =
      ∫ w, (radExt f P.G (m + matApply A (P.R • z + σ • w)) * inner ℝ u w) • w ∂stdGauss d := by
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp [φ]; refine congrArg (fun x => (radExt f P.G (m + matApply A x) * inner ℝ u w) • w) ?_
    rw [smul_add, smul_smul, mul_div_cancel₀ _ hσ]
  rw [hint_eq]; ring

lemma continuous_scaledPGrad (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0) :
    Continuous (scaledPGrad P m A σ) := by
  have hrew : scaledPGrad P m A σ = (EuclideanSpace.equiv (Fin d) ℝ).symm ∘ fun x i => scaledPGrad P m A σ x i :=
    funext fun x => by ext i; simp
  rw [hrew]
  refine (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp (continuous_pi fun i => ?_)
  have h1 := continuous_iff_continuousAt.mpr fun z =>
    (hasFDerivAt_scaledPGrad_inner P m A hσ z (EuclideanSpace.single i (1 : ℝ))).continuousAt
  refine h1.congr fun x => ?_
  rw [EuclideanSpace.inner_single_right]; simp

lemma continuous_scaledFGrad (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0) :
    Continuous (scaledFGrad P f m A σ) := by
  have hrew : scaledFGrad P f m A σ = (EuclideanSpace.equiv (Fin d) ℝ).symm ∘ fun x i => scaledFGrad P f m A σ x i :=
    funext fun x => by ext i; simp
  rw [hrew]
  refine (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.comp (continuous_pi fun i => ?_)
  have h1 := continuous_iff_continuousAt.mpr fun z =>
    (hasFDerivAt_scaledFGrad_inner P hf m A hσ z (EuclideanSpace.single i (1 : ℝ))).continuousAt
  refine h1.congr fun x => ?_
  rw [EuclideanSpace.inner_single_right]; simp

lemma scaledP_nonneg (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    0 ≤ scaledP P m A σ z :=
  integral_nonneg fun _ => radPenalty_nonneg P.hG0 _

lemma scaledP_convexOn (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) :
    ConvexOn ℝ Set.univ (scaledP P m A σ) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have hint : ∀ u : EuclideanSpace ℝ (Fin d),
      Integrable (fun w => radPenalty P.G (m + matApply A (P.R • u + σ • w))) (stdGauss d) := fun u => by
    have hK : 0 ≤ (4 / radDelta P.G) * (matOpNorm A * |σ|) :=
      mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))
    have hpg : HasPolyGrowth (fun w => radPenalty P.G (m + matApply A (P.R • u + σ • w))) :=
      hasPolyGrowth_of_lipschitz hK fun w₁ w₂ => by
        calc |radPenalty P.G (m + matApply A (P.R • u + σ • w₁)) - radPenalty P.G (m + matApply A (P.R • u + σ • w₂))|
            ≤ (4 / radDelta P.G) * ‖(m + matApply A (P.R • u + σ • w₁)) - (m + matApply A (P.R • u + σ • w₂))‖ :=
              radPenalty_lip4 P.hG0 P.hG1 _ _
          _ = (4 / radDelta P.G) * ‖matApply A (σ • (w₁ - w₂))‖ := by
              rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
          _ ≤ (4 / radDelta P.G) * (matOpNorm A * ‖σ • (w₁ - w₂)‖) :=
              mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
          _ = _ := by rw [norm_smul, Real.norm_eq_abs]; ring
    simpa using integrable_hasPolyGrowth_shift hpg 0
  unfold scaledP
  simp only [smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((hint x).const_mul a) ((hint y).const_mul b)]
  refine integral_mono (hint (a • x + b • y)) (((hint x).const_mul a).add ((hint y).const_mul b)) fun w => ?_
  have hlin : m + matApply A (P.R • (a • x + b • y) + σ • w) =
      a • (m + matApply A (P.R • x + σ • w)) + b • (m + matApply A (P.R • y + σ • w)) := by
    rw [smul_add, smul_add, smul_add, ← add_add_add_comm, ← add_smul, hab, one_smul,
      ← matApply_smul, ← matApply_smul, ← matApply_add]
    congr 2; conv_lhs => rw [show σ • w = (a + b) • (σ • w) by rw [hab, one_smul], add_smul]
    module
  rw [hlin]
  exact (radPenalty_convexOn P.hG0 P.hG1).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab

lemma scaledF_convexOn (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) :
    ConvexOn ℝ Set.univ (scaledF P f m A σ) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have hint : ∀ u : EuclideanSpace ℝ (Fin d),
      Integrable (fun w => radExt f P.G (m + matApply A (P.R • u + σ • w))) (stdGauss d) := fun u => by
    have hK : 0 ≤ (10 / radDelta P.G) * (matOpNorm A * |σ|) :=
      mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))
    have hpg : HasPolyGrowth (fun w => radExt f P.G (m + matApply A (P.R • u + σ • w))) :=
      hasPolyGrowth_of_lipschitz hK fun w₁ w₂ => by
        calc |radExt f P.G (m + matApply A (P.R • u + σ • w₁)) - radExt f P.G (m + matApply A (P.R • u + σ • w₂))|
            ≤ (10 / radDelta P.G) * ‖(m + matApply A (P.R • u + σ • w₁)) - (m + matApply A (P.R • u + σ • w₂))‖ :=
              radExt_lipschitz hf P.hG0 P.hG1 _ _
          _ = (10 / radDelta P.G) * ‖matApply A (σ • (w₁ - w₂))‖ := by
              rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
          _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖σ • (w₁ - w₂)‖) :=
              mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
          _ = _ := by rw [norm_smul, Real.norm_eq_abs]; ring
    simpa using integrable_hasPolyGrowth_shift hpg 0
  unfold scaledF
  simp only [smul_eq_mul]
  rw [← integral_const_mul, ← integral_const_mul, ← integral_add ((hint x).const_mul a) ((hint y).const_mul b)]
  refine integral_mono (hint (a • x + b • y)) (((hint x).const_mul a).add ((hint y).const_mul b)) fun w => ?_
  have hlin : m + matApply A (P.R • (a • x + b • y) + σ • w) =
      a • (m + matApply A (P.R • x + σ • w)) + b • (m + matApply A (P.R • y + σ • w)) := by
    rw [smul_add, smul_add, smul_add, ← add_add_add_comm, ← add_smul, hab, one_smul,
      ← matApply_smul, ← matApply_smul, ← matApply_add]
    congr 2; conv_lhs => rw [show σ • w = (a + b) • (σ • w) by rw [hab, one_smul], add_smul]
    module
  rw [hlin]
  exact (radExt_convexOn hf P.hG0 P.hG1).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab

/-- Exact bounds on `U_σ = F_σ - P_σ`: `0 ≤ U_σ ≤ 1 + (δ / 2) P_σ`, plus `F_σ ≥ f_0 + P_σ`. -/
lemma scaledU_bounds (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    0 ≤ scaledU P f m A σ z ∧
    scaledU P f m A σ z ≤ 1 + (radDelta P.G / 2) * scaledP P m A σ z ∧
    radMin f P.G + scaledP P m A σ z ≤ scaledF P f m A σ z := by
  have hpgF : HasPolyGrowth (fun w => radExt f P.G (m + matApply A (P.R • z + σ • w))) :=
    hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm A * |σ|))
      (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
        (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))) fun w₁ w₂ => by
      calc |radExt f P.G (m + matApply A (P.R • z + σ • w₁)) - radExt f P.G (m + matApply A (P.R • z + σ • w₂))|
          ≤ (10 / radDelta P.G) * ‖(m + matApply A (P.R • z + σ • w₁)) - (m + matApply A (P.R • z + σ • w₂))‖ :=
            radExt_lipschitz hf P.hG0 P.hG1 _ _
        _ = (10 / radDelta P.G) * ‖matApply A (σ • (w₁ - w₂))‖ := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
        _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖σ • (w₁ - w₂)‖) :=
            mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
        _ = (10 / radDelta P.G) * (matOpNorm A * |σ|) * ‖w₁ - w₂‖ := by rw [norm_smul, Real.norm_eq_abs]; ring
  have hpgP : HasPolyGrowth (fun w => radPenalty P.G (m + matApply A (P.R • z + σ • w))) :=
    hasPolyGrowth_of_lipschitz (K := (4 / radDelta P.G) * (matOpNorm A * |σ|))
      (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
        (mul_nonneg (matOpNorm_nonneg A) (abs_nonneg σ))) fun w₁ w₂ => by
      calc |radPenalty P.G (m + matApply A (P.R • z + σ • w₁)) - radPenalty P.G (m + matApply A (P.R • z + σ • w₂))|
          ≤ (4 / radDelta P.G) * ‖(m + matApply A (P.R • z + σ • w₁)) - (m + matApply A (P.R • z + σ • w₂))‖ :=
            radPenalty_lip4 P.hG0 P.hG1 _ _
        _ = (4 / radDelta P.G) * ‖matApply A (σ • (w₁ - w₂))‖ := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
        _ ≤ (4 / radDelta P.G) * (matOpNorm A * ‖σ • (w₁ - w₂)‖) :=
            mul_le_mul_of_nonneg_left (norm_matApply_le A _) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
        _ = (4 / radDelta P.G) * (matOpNorm A * |σ|) * ‖w₁ - w₂‖ := by rw [norm_smul, Real.norm_eq_abs]; ring
  have hintF : Integrable (fun w => radExt f P.G (m + matApply A (P.R • z + σ • w))) (stdGauss d) := by
    simpa using integrable_hasPolyGrowth_shift hpgF 0
  have hintP : Integrable (fun w => radPenalty P.G (m + matApply A (P.R • z + σ • w))) (stdGauss d) := by
    simpa using integrable_hasPolyGrowth_shift hpgP 0
  have hU_eq : scaledU P f m A σ z =
      ∫ w, radScale P.G (m + matApply A (P.R • z + σ • w)) *
        f (radProj P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d := by
    unfold scaledU scaledF scaledP
    rw [← integral_sub hintF hintP]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    unfold radExt; ring
  have hU_nn : 0 ≤ scaledU P f m A σ z := by
    rw [hU_eq]
    exact integral_nonneg fun w => mul_nonneg (radScale_pos _ _).le
      (hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 _)).1
  have hU_le : scaledU P f m A σ z ≤ 1 + (radDelta P.G / 2) * scaledP P m A σ z := by
    rw [hU_eq]
    have hδ0 := radDelta_pos P.hG0
    have hmono := integral_mono (hintF.sub hintP)
      ((integrable_const (1 : ℝ)).add (hintP.const_mul (radDelta P.G / 2))) fun w => by
        dsimp only [Pi.sub_apply, Pi.add_apply]
        have hfb := (hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 (m + matApply A (P.R • z + σ • w)))).2
        have h1 : radScale P.G (m + matApply A (P.R • z + σ • w)) *
            f (radProj P.G (m + matApply A (P.R • z + σ • w))) ≤
            radScale P.G (m + matApply A (P.R • z + σ • w)) := by
          have := radScale_pos P.G (m + matApply A (P.R • z + σ • w))
          nlinarith
        have hsc : radScale P.G (m + matApply A (P.R • z + σ • w)) =
            1 + (radDelta P.G / 2) * radPenalty P.G (m + matApply A (P.R • z + σ • w)) := by
          unfold radPenalty; field_simp [hδ0.ne']; ring
        have hsub : radExt f P.G (m + matApply A (P.R • z + σ • w)) -
            radPenalty P.G (m + matApply A (P.R • z + σ • w)) =
            radScale P.G (m + matApply A (P.R • z + σ • w)) *
              f (radProj P.G (m + matApply A (P.R • z + σ • w))) := by unfold radExt; ring
        rw [hsub]; linarith only [h1, hsc]
    have hL_eq : ∫ w, (radExt f P.G (m + matApply A (P.R • z + σ • w)) -
          radPenalty P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d =
        ∫ w, radScale P.G (m + matApply A (P.R • z + σ • w)) *
          f (radProj P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d := by
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_); unfold radExt; ring
    have hR_eq : ∫ w, ((1 : ℝ) + (radDelta P.G / 2) * radPenalty P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d =
        1 + (radDelta P.G / 2) * scaledP P m A σ z := by
      rw [integral_add (integrable_const _) (hintP.const_mul _), integral_const, integral_const_mul,
        probReal_univ, one_smul]; rfl
    change ∫ w, (radExt f P.G (m + matApply A (P.R • z + σ • w)) -
      radPenalty P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d ≤
      ∫ w, ((1 : ℝ) + (radDelta P.G / 2) * radPenalty P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d at hmono
    rw [hL_eq, hR_eq] at hmono; exact hmono
  have hF_ge : radMin f P.G + scaledP P m A σ z ≤ scaledF P f m A σ z := by
    have hmono := integral_mono ((integrable_const (radMin f P.G)).add hintP) hintF fun w =>
      radMin_add_penalty_le_radExt hf P.hG0 P.hG1 _
    have hL : ∫ w, (radMin f P.G + radPenalty P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d =
        radMin f P.G + scaledP P m A σ z := by
      rw [integral_add (integrable_const _) hintP, integral_const, probReal_univ, one_smul]; rfl
    change ∫ w, (radMin f P.G + radPenalty P.G (m + matApply A (P.R • z + σ • w))) ∂stdGauss d ≤ _ at hmono
    rwa [hL] at hmono
  exact ⟨hU_nn, hU_le, hF_ge⟩

/-- Jensen's inequality for centered Gaussian smoothing of any globally convex Lipschitz function:
`φ(x) ≤ ∫ φ(x + v(w)) ∂stdGauss d` when `v` is linear (hence `v(-w) = -v(w)` and `stdGauss` is symmetric). -/
lemma convex_le_stdGauss_linear_shift {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hconv : ConvexOn ℝ Set.univ φ) {K : ℝ} (hK : 0 ≤ K) (hlip : ∀ x y, |φ x - φ y| ≤ K * ‖x - y‖)
    (x : EuclideanSpace ℝ (Fin d)) (L : EuclideanSpace ℝ (Fin d) →ₗ[ℝ] EuclideanSpace ℝ (Fin d)) :
    φ x ≤ ∫ w, φ (x + L w) ∂stdGauss d := by
  have hsymm : (stdGauss d).map (fun w : EuclideanSpace ℝ (Fin d) => -w) = stdGauss d := by
    simpa using stdGauss_map_linearIsometryEquiv (LinearIsometryEquiv.neg ℝ (E := EuclideanSpace ℝ (Fin d)))
  let C : ℝ := ‖L.toContinuousLinearMap‖
  have hC : 0 ≤ C := norm_nonneg _
  have hL_bd : ∀ w, ‖L w‖ ≤ C * ‖w‖ := fun w => L.toContinuousLinearMap.le_opNorm w
  have hpg_p : HasPolyGrowth (fun w => φ (x + L w)) :=
    hasPolyGrowth_of_lipschitz (mul_nonneg hK hC) fun w₁ w₂ => by
      calc |φ (x + L w₁) - φ (x + L w₂)| ≤ K * ‖(x + L w₁) - (x + L w₂)‖ := hlip _ _
        _ = K * ‖L (w₁ - w₂)‖ := by rw [add_sub_add_left_eq_sub, ← map_sub]
        _ ≤ K * (C * ‖w₁ - w₂‖) := mul_le_mul_of_nonneg_left (hL_bd _) hK
        _ = K * C * ‖w₁ - w₂‖ := by ring
  have hint_p : Integrable (fun w => φ (x + L w)) (stdGauss d) := by
    simpa using integrable_hasPolyGrowth_shift hpg_p 0
  have hint_m : Integrable (fun w => φ (x - L w)) (stdGauss d) := by
    have hmap := MeasureTheory.integrable_map_measure
      (by rw [hsymm]; exact hint_p.aestronglyMeasurable) continuous_neg.measurable.aemeasurable
    rw [hsymm] at hmap
    exact (hmap.mp hint_p).congr (Filter.Eventually.of_forall fun w => by simp [map_neg, sub_eq_add_neg])
  have heq_neg : ∫ w, φ (x - L w) ∂stdGauss d = ∫ w, φ (x + L w) ∂stdGauss d := by
    have hmap := MeasureTheory.integral_map (μ := stdGauss d) (φ := fun w => -w)
      continuous_neg.measurable.aemeasurable (by rw [hsymm]; exact hint_p.aestronglyMeasurable)
    rw [hsymm] at hmap
    rw [hmap]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => by simp [map_neg, sub_eq_add_neg])
  have hpt : ∀ w, φ x ≤ (1 / 2 : ℝ) * φ (x + L w) + (1 / 2 : ℝ) * φ (x - L w) := fun w => by
    have hmid : x = (1 / 2 : ℝ) • (x + L w) + (1 / 2 : ℝ) • (x - L w) := by module
    conv_lhs => rw [hmid]
    exact hconv.2 (Set.mem_univ _) (Set.mem_univ _) (by norm_num) (by norm_num) (by norm_num)
  have hmono := integral_mono (integrable_const (φ x)) ((hint_p.const_mul (1 / 2 : ℝ)).add (hint_m.const_mul (1 / 2 : ℝ))) hpt
  rw [integral_const, probReal_univ, one_smul] at hmono
  have hadd : ∫ w, ((1 / 2 : ℝ) * φ (x + L w) + (1 / 2 : ℝ) * φ (x - L w)) ∂stdGauss d =
      ∫ w, φ (x + L w) ∂stdGauss d := by
    rw [integral_add (hint_p.const_mul _) (hint_m.const_mul _), integral_const_mul, integral_const_mul, heq_neg]; ring
  change φ x ≤ ∫ w, ((1 / 2 : ℝ) * φ (x + L w) + (1 / 2 : ℝ) * φ (x - L w)) ∂stdGauss d at hmono
  rwa [hadd] at hmono

lemma radPenalty_le_scaledP (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    radPenalty P.G (m + matApply A (P.R • z)) ≤ scaledP P m A σ z := by
  let L : EuclideanSpace ℝ (Fin d) →ₗ[ℝ] EuclideanSpace ℝ (Fin d) :=
    { toFun := fun w => matApply A (σ • w)
      map_add' := fun u v => by rw [smul_add, matApply_add]
      map_smul' := fun r u => by rw [smul_comm, matApply_smul]; rfl }
  have h := convex_le_stdGauss_linear_shift (radPenalty_convexOn P.hG0 P.hG1)
    (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (radPenalty_lip4 P.hG0 P.hG1)
    (m + matApply A (P.R • z)) L
  refine le_trans h (le_of_eq (integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)))
  dsimp [L]; rw [add_assoc, ← matApply_add]

lemma radExt_le_scaledF (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    radExt f P.G (m + matApply A (P.R • z)) ≤ scaledF P f m A σ z := by
  let L : EuclideanSpace ℝ (Fin d) →ₗ[ℝ] EuclideanSpace ℝ (Fin d) :=
    { toFun := fun w => matApply A (σ • w)
      map_add' := fun u v => by rw [smul_add, matApply_add]
      map_smul' := fun r u => by rw [smul_comm, matApply_smul]; rfl }
  have h := convex_le_stdGauss_linear_shift (radExt_convexOn hf P.hG0 P.hG1)
    (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (radExt_lipschitz hf P.hG0 P.hG1)
    (m + matApply A (P.R • z)) L
  refine le_trans h (le_of_eq (integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)))
  dsimp [L]; rw [add_assoc, ← matApply_add]

lemma f_radProj_le_scaledF (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    f (radProj P.G (m + matApply A (P.R • z))) ≤ scaledF P f m A σ z :=
  le_trans (f_radProj_le_radExt hf P.hG0 P.hG1 _) (radExt_le_scaledF P hf m A σ z)

lemma norm_center_le_two_of_scaledP_le_eight (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (σ : ℝ) (z : EuclideanSpace ℝ (Fin d))
    (hp : scaledP P m A σ z ≤ 8) :
    ‖m + matApply A (P.R • z)‖ ≤ 2 :=
  norm_le_two_of_radPenalty_le P.hG0 P.hG1 (le_trans (radPenalty_le_scaledP P m A σ z) (by linarith))

/-- Monotonicity of Gaussian smoothing in noise scale `0 < σ ≤ 1` (`F_σ(0) ≤ F_1(0)`, `P_σ(0) ≤ P_1(0)`). -/
lemma scaled_zero_le_unit {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hconv : ConvexOn ℝ Set.univ φ) {K : ℝ} (hK : 0 ≤ K) (hlip : ∀ x y, |φ x - φ y| ≤ K * ‖x - y‖)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) :
    ∫ w, φ (m + matApply A (σ • w)) ∂stdGauss d ≤ ∫ w, φ (m + matApply A w) ∂stdGauss d := by
  let b : ℝ := Real.sqrt (1 - σ ^ 2)
  have hab : σ ^ 2 + b ^ 2 = 1 := by
    dsimp [b]; rw [Real.sq_sqrt (by nlinarith)]; ring
  have hlaw := stdGauss_add_indep (d := d) hab
  have hφ_int1 : Integrable (fun w => φ (m + matApply A w)) (stdGauss d) := by
    have hpg : HasPolyGrowth (fun w => φ (m + matApply A w)) :=
      hasPolyGrowth_of_lipschitz (mul_nonneg hK (matOpNorm_nonneg A)) fun w₁ w₂ => by
        calc |φ (m + matApply A w₁) - φ (m + matApply A w₂)| ≤ K * ‖(m + matApply A w₁) - (m + matApply A w₂)‖ := hlip _ _
          _ ≤ K * (matOpNorm A * ‖w₁ - w₂‖) := by
              rw [add_sub_add_left_eq_sub, ← matApply_sub]
              exact mul_le_mul_of_nonneg_left (norm_matApply_le A _) hK
          _ = _ := by ring
    simpa using integrable_hasPolyGrowth_shift hpg 0
  have hcomb_meas : Measurable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => σ • p.1 + b • p.2) :=
    (measurable_fst.const_smul σ).add (measurable_snd.const_smul b)
  have hmap := MeasureTheory.integral_map (μ := (stdGauss d).prod (stdGauss d))
    hcomb_meas.aemeasurable (by rw [hlaw]; exact hφ_int1.aestronglyMeasurable)
  rw [hlaw] at hmap; rw [hmap]
  have hint_prod : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      φ (m + matApply A (σ • p.1 + b • p.2))) ((stdGauss d).prod (stdGauss d)) := by
    have := (MeasureTheory.integrable_map_measure (by rw [hlaw]; exact hφ_int1.aestronglyMeasurable)
      hcomb_meas.aemeasurable).mp (by rw [hlaw]; exact hφ_int1)
    exact this
  rw [MeasureTheory.integral_prod _ hint_prod]
  have hinner : ∀ w₁ : EuclideanSpace ℝ (Fin d),
      φ (m + matApply A (σ • w₁)) ≤ ∫ w₂, φ (m + matApply A (σ • w₁ + b • w₂)) ∂stdGauss d := fun w₁ => by
    let L : EuclideanSpace ℝ (Fin d) →ₗ[ℝ] EuclideanSpace ℝ (Fin d) :=
      { toFun := fun w₂ => matApply A (b • w₂)
        map_add' := fun u v => by rw [smul_add, matApply_add]
        map_smul' := fun r u => by rw [smul_comm, matApply_smul]; rfl }
    have h := convex_le_stdGauss_linear_shift hconv hK hlip (m + matApply A (σ • w₁)) L
    refine le_trans h (le_of_eq (integral_congr_ae (Filter.Eventually.of_forall fun w₂ => ?_)))
    dsimp [L]; rw [add_assoc, ← matApply_add]
  have hpg_s : HasPolyGrowth (fun w₁ => φ (m + matApply A (σ • w₁))) :=
    hasPolyGrowth_of_lipschitz (mul_nonneg hK (mul_nonneg (matOpNorm_nonneg A) hσ0)) fun w₁ w₂ => by
      calc |φ (m + matApply A (σ • w₁)) - φ (m + matApply A (σ • w₂))|
          ≤ K * ‖(m + matApply A (σ • w₁)) - (m + matApply A (σ • w₂))‖ := hlip _ _
        _ = K * ‖matApply A (σ • (w₁ - w₂))‖ := by rw [add_sub_add_left_eq_sub, ← matApply_sub, smul_sub]
        _ ≤ K * (matOpNorm A * (σ * ‖w₁ - w₂‖)) := by
            refine mul_le_mul_of_nonneg_left (le_trans (norm_matApply_le A _) ?_) hK
            rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hσ0]
        _ = _ := by ring
  exact integral_mono (by simpa using integrable_hasPolyGrowth_shift hpg_s 0) hint_prod.integral_prod_left hinner

lemma scaledF_zero_le_of_goodFrame (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A) {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) :
    scaledF P f m A σ 0 ≤ radMin f P.G + P.h := by
  have h1 := scaled_zero_le_unit (radExt_convexOn hf P.hG0 P.hG1)
    (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (radExt_lipschitz hf P.hG0 P.hG1) m A hσ0 hσ1
  have heq : scaledF P f m A σ 0 = ∫ w, radExt f P.G (m + matApply A (σ • w)) ∂stdGauss d := by
    unfold scaledF; simp
  rw [heq]; exact le_trans h1 hgf.mean_le

lemma scaledP_zero_le_of_goodFrame (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hgf : GoodFrame P f c m A) {σ : ℝ} (hσ0 : 0 ≤ σ) (hσ1 : σ ≤ 1) :
    scaledP P m A σ 0 ≤ P.h := by
  have hF := scaledF_zero_le_of_goodFrame P hf hgf hσ0 hσ1
  have h3 := (scaledU_bounds P hf m A σ 0).2.2
  linarith only [hF, h3]

/-- Reusable quadratic Hessian bound from `abs_gaussHessBilin_le_of_nonneg_mean`. -/
private lemma scaled_hess_quad_bound {φ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hφ_meas : Measurable φ) (hφ_nn : ∀ w, 0 ≤ φ w) {M B0 L : ℝ}
    (hB0_nn : 0 ≤ B0) (hL1 : 1 ≤ L) (hmean : ∫ w, φ w ∂stdGauss d ≤ M)
    (hbd : ∀ w, φ w ≤ B0 * (1 + ‖w‖))
    (htail : 2048 * B0 * ((d : ℝ) + 1) ^ 2 * Real.exp (-L ^ 2 / 4) ≤ 1)
    (u : EuclideanSpace ℝ (Fin d)) :
    |inner ℝ (∫ w, (φ w * inner ℝ u w) • w ∂stdGauss d) u - (∫ w, φ w ∂stdGauss d) * inner ℝ u u| ≤
      (M + 2) * L ^ 2 * ‖u‖ ^ 2 := by
  by_cases hu0 : u = 0
  · simp [hu0]
  · have hun : 0 < ‖u‖ := norm_pos_iff.mpr hu0
    let u1 := (‖u‖⁻¹) • u
    have hu1 : ‖u1‖ ≤ 1 := by
      dsimp [u1]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hun), inv_mul_cancel₀ hun.ne']
    have hb := abs_gaussHessBilin_le_of_nonneg_mean hφ_meas hφ_nn hB0_nn hL1 hmean hbd hu1
    have hφ_poly : HasPolyGrowth φ :=
      ⟨hφ_meas, B0, 1, hB0_nn, fun w => by rw [abs_of_nonneg (hφ_nn w), pow_one]; exact hbd w⟩
    have hrew : gaussHessBilin φ 0 u1 u1 =
        inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 - (∫ w, φ w ∂stdGauss d) * inner ℝ u1 u1 := by
      unfold gaussHessBilin; simp only [zero_add]
      have hint1 : Integrable (fun w => (φ w * inner ℝ u1 w) • w) (stdGauss d) := by
        refine Integrable.mono' ((integrable_pow_one_add_norm d 3).const_mul B0)
          ((hφ_meas.mul (innerSL ℝ u1).continuous.measurable).smul measurable_id).aestronglyMeasurable ?_
        filter_upwards with w
        rw [norm_smul, Real.norm_eq_abs, abs_mul, abs_of_nonneg (hφ_nn w)]
        have h1 : |inner ℝ u1 w| ≤ 1 + ‖w‖ := by have := abs_real_inner_le_norm u1 w; nlinarith [norm_nonneg w]
        calc φ w * |inner ℝ u1 w| * ‖w‖ ≤ (B0 * (1 + ‖w‖)) * (1 + ‖w‖) * (1 + ‖w‖) :=
              mul_le_mul (mul_le_mul (hbd w) h1 (abs_nonneg _) (by positivity)) (by linarith) (norm_nonneg w) (by positivity)
          _ = B0 * (1 + ‖w‖) ^ 3 := by ring
      have hint_a : Integrable (fun w => φ w * (inner ℝ u1 w * inner ℝ u1 w)) (stdGauss d) := by
        have := ((innerSL ℝ).flip u1).integrable_comp hint1
        refine this.congr (Filter.Eventually.of_forall fun w => ?_)
        simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left,
          real_inner_comm w u1]; ring
      have hint_b : Integrable (fun w => φ w * inner ℝ u1 u1) (stdGauss d) :=
        (by simpa using integrable_hasPolyGrowth_shift hφ_poly 0 : Integrable φ (stdGauss d)).mul_const _
      have hsub : (fun w => φ w * (inner ℝ u1 w * inner ℝ u1 w - inner ℝ u1 u1)) =
          fun w => φ w * (inner ℝ u1 w * inner ℝ u1 w) - φ w * inner ℝ u1 u1 := funext fun w => by ring
      rw [hsub, integral_sub hint_a hint_b, integral_mul_const]
      congr 1
      have hcomm := (((innerSL ℝ).flip u1).integral_comp_comm hint1).symm
      change inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 = _ at hcomm
      rw [hcomm]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left, real_inner_comm w u1]; ring
    rw [hrew] at hb
    have hscale : inner ℝ (∫ w, (φ w * inner ℝ u w) • w ∂stdGauss d) u - (∫ w, φ w ∂stdGauss d) * inner ℝ u u =
        ‖u‖ ^ 2 * (inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 - (∫ w, φ w ∂stdGauss d) * inner ℝ u1 u1) := by
      have hu_eq : u = ‖u‖ • u1 := by dsimp [u1]; rw [smul_smul, mul_inv_cancel₀ hun.ne', one_smul]
      have h1 : (fun w => (φ w * inner ℝ u w) • w) = fun w => ‖u‖ • ((φ w * inner ℝ u1 w) • w) :=
        funext fun w => by
          conv_lhs => rw [hu_eq]
          rw [real_inner_smul_left, smul_smul]; congr 1; ring
      rw [h1, integral_smul]
      have hi1 : inner ℝ (‖u‖ • ∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u =
          ‖u‖ ^ 2 * inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 := by
        have h' : inner ℝ (‖u‖ • ∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) (‖u‖ • u1) =
            ‖u‖ ^ 2 * inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 := by
          rw [real_inner_smul_left, real_inner_smul_right]; ring
        rwa [← hu_eq] at h'
      have hi2 : inner ℝ u u = ‖u‖ ^ 2 * inner ℝ u1 u1 := by
        have h' : inner ℝ (‖u‖ • u1) (‖u‖ • u1) = ‖u‖ ^ 2 * inner ℝ u1 u1 := by
          rw [real_inner_smul_left, real_inner_smul_right]; ring
        rwa [← hu_eq] at h'
      rw [hi1, hi2]; ring
    rw [hscale, abs_mul, abs_of_nonneg (sq_nonneg _)]
    have hL2 : (1 : ℝ) ≤ L ^ 2 := one_le_pow₀ hL1
    have hbdM : |inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 - (∫ w, φ w ∂stdGauss d) * inner ℝ u1 u1| ≤ (M + 2) * L ^ 2 := by
      have heq : L ^ 2 * M + 2 * L ^ 2 = (M + 2) * L ^ 2 := by ring
      linarith only [hb, htail, hL2, heq]
    calc ‖u‖ ^ 2 * |inner ℝ (∫ w, (φ w * inner ℝ u1 w) • w ∂stdGauss d) u1 - (∫ w, φ w ∂stdGauss d) * inner ℝ u1 u1|
        ≤ ‖u‖ ^ 2 * ((M + 2) * L ^ 2) := mul_le_mul_of_nonneg_left hbdM (sq_nonneg _)
      _ = (M + 2) * L ^ 2 * ‖u‖ ^ 2 := by ring

/-- Helper preparing linear growth and Gaussian tail bounds for `scaled_deriv_bounds_on_sublevel`. -/
private lemma scaled_deriv_prep (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hA : matOpNorm A ≤ 2 / Real.sqrt d) {σ : ℝ} (hσ0 : 0 < σ) (hσ1 : σ ≤ 1)
    {z : EuclideanSpace ℝ (Fin d)} (hp8 : scaledP P m A σ z ≤ 8) :
    (∀ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) ≤ (50 / radDelta P.G) * (1 + ‖w‖)) ∧
    (∀ w, 0 ≤ radExt f P.G (m + matApply A (P.R • z + σ • w))) ∧
    (∀ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) ≤ (50 / radDelta P.G) * (1 + ‖w‖)) ∧
    scaledF P f m A σ z ≤ 10 := by
  have hG0 := P.hG0; have hG1 := P.hG1; have hδ0 := radDelta_pos hG0
  have hA2 : matOpNorm A ≤ 2 := by
    have hs1 : (1 : ℝ) ≤ Real.sqrt d := by rw [Real.le_sqrt (by norm_num) (Nat.cast_nonneg _)]; norm_num; exact P.hd
    calc matOpNorm A ≤ 2 / Real.sqrt d := hA
      _ ≤ 2 / 1 := div_le_div_of_nonneg_left (by norm_num) zero_lt_one hs1
      _ = 2 := div_one 2
  have hcent2 := norm_center_le_two_of_scaledP_le_eight P m A σ z hp8
  have hP0 : radPenalty P.G (0 : EuclideanSpace ℝ (Fin d)) = 0 :=
    radPenalty_eq_zero_of_le hG1 (by rw [norm_zero]; exact (radBase_pos hG1).le)
  have hφP_raw : ∀ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) ≤ (8 / radDelta P.G) * (1 + ‖w‖) := fun w => by
    have hlip := radPenalty_lip4 hG0 hG1 (m + matApply A (P.R • z + σ • w)) 0
    rw [hP0, sub_zero, abs_of_nonneg (radPenalty_nonneg hG0 _), sub_zero] at hlip
    have hnorm : ‖m + matApply A (P.R • z + σ • w)‖ ≤ 2 + 2 * ‖w‖ := by
      have heq : m + matApply A (P.R • z + σ • w) = (m + matApply A (P.R • z)) + matApply A (σ • w) := by
        rw [matApply_add, add_assoc]
      rw [heq]
      have h1 : ‖matApply A (σ • w)‖ ≤ 2 * ‖w‖ := by
        calc ‖matApply A (σ • w)‖ ≤ matOpNorm A * ‖σ • w‖ := norm_matApply_le A _
          _ = matOpNorm A * (σ * ‖w‖) := by rw [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0]
          _ ≤ 2 * (1 * ‖w‖) := mul_le_mul hA2 (mul_le_mul_of_nonneg_right hσ1 (norm_nonneg w)) (by positivity) (by norm_num)
          _ = 2 * ‖w‖ := by ring
      linarith only [norm_add_le (m + matApply A (P.R • z)) (matApply A (σ • w)), hcent2, h1]
    calc radPenalty P.G (m + matApply A (P.R • z + σ • w))
        ≤ (4 / radDelta P.G) * (2 + 2 * ‖w‖) := le_trans hlip (mul_le_mul_of_nonneg_left hnorm (by positivity))
      _ = (8 / radDelta P.G) * (1 + ‖w‖) := by ring
  have hφP_bd : ∀ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) ≤ (50 / radDelta P.G) * (1 + ‖w‖) := fun w => by
    have h1 := hφP_raw w
    have hnn : 0 ≤ (1 + ‖w‖) / radDelta P.G := by positivity
    have heq1 : (8 / radDelta P.G) * (1 + ‖w‖) = 8 * ((1 + ‖w‖) / radDelta P.G) := by ring
    have heq2 : (50 / radDelta P.G) * (1 + ‖w‖) = 50 * ((1 + ‖w‖) / radDelta P.G) := by ring
    linarith only [h1, hnn, heq1, heq2]
  have hφF_nn : ∀ w, 0 ≤ radExt f P.G (m + matApply A (P.R • z + σ • w)) := fun w =>
    le_trans (radMin_bounds hf hG0 hG1).1 (radMin_le_radExt hf hG0 hG1 _)
  have hφF_bd : ∀ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) ≤ (50 / radDelta P.G) * (1 + ‖w‖) := fun w => by
    have hU : radExt f P.G (m + matApply A (P.R • z + σ • w)) - radPenalty P.G (m + matApply A (P.R • z + σ • w)) ≤
        1 + (radDelta P.G / 2) * radPenalty P.G (m + matApply A (P.R • z + σ • w)) := by
      have hsub : radExt f P.G (m + matApply A (P.R • z + σ • w)) - radPenalty P.G (m + matApply A (P.R • z + σ • w)) =
          radScale P.G (m + matApply A (P.R • z + σ • w)) *
            f (radProj P.G (m + matApply A (P.R • z + σ • w))) := by unfold radExt; ring
      rw [hsub]
      have hfb := (hf.2.2 (radProj P.G (m + matApply A (P.R • z + σ • w)))
        (radProj_mem_unitBall hG0 hG1 (m + matApply A (P.R • z + σ • w)))).2
      have hsc : radScale P.G (m + matApply A (P.R • z + σ • w)) =
          1 + (radDelta P.G / 2) * radPenalty P.G (m + matApply A (P.R • z + σ • w)) := by
        unfold radPenalty; field_simp [hδ0.ne']; ring
      have hsp := radScale_pos P.G (m + matApply A (P.R • z + σ • w))
      nlinarith only [hfb, hsc, hsp]
    have hδ_le : radDelta P.G ≤ 1 := by unfold radDelta; linarith only [hG1]
    have h1_le : (1 : ℝ) ≤ (1 + ‖w‖) / radDelta P.G := by
      rw [one_le_div hδ0]; linarith only [hδ_le, norm_nonneg w]
    have h2 : radExt f P.G (m + matApply A (P.R • z + σ • w)) ≤
        1 + (3 / 2 : ℝ) * radPenalty P.G (m + matApply A (P.R • z + σ • w)) := by
      have hnn := radPenalty_nonneg hG0 (m + matApply A (P.R • z + σ • w))
      nlinarith only [hU, hδ_le, hnn]
    have hP_raw := hφP_raw w
    have hnn : 0 ≤ (1 + ‖w‖) / radDelta P.G := by positivity
    have heq1 : (8 / radDelta P.G) * (1 + ‖w‖) = 8 * ((1 + ‖w‖) / radDelta P.G) := by ring
    have heq2 : (50 / radDelta P.G) * (1 + ‖w‖) = 50 * ((1 + ‖w‖) / radDelta P.G) := by ring
    linarith only [h2, h1_le, hP_raw, hnn, heq1, heq2]
  have hF_mean : scaledF P f m A σ z ≤ 10 := by
    have ⟨_, hU_le, _⟩ := scaledU_bounds P hf m A σ z
    have hδ_le : radDelta P.G ≤ 1 / 100 := by unfold radDelta; linarith only [hG1]
    have hU_def : scaledU P f m A σ z = scaledF P f m A σ z - scaledP P m A σ z := rfl
    have hp_nn := scaledP_nonneg P m A σ z
    nlinarith only [hU_le, hδ_le, hp8, hU_def, hp_nn]
  exact ⟨hφP_bd, hφF_nn, hφF_bd, hF_mean⟩

private lemma scaled_deriv_tail_le {d : ℕ} (P : StageParams d)
    (hkill : ((d : ℝ) / P.G) ^ 3 * Real.exp (-P.L ^ 2 / 4) ≤ (10 ^ 13 : ℝ)⁻¹) :
    2048 * (50 / radDelta P.G) * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) ≤ 1 := by
  have hd1 := P.d_ge_one; have hG0 := P.hG0; have hG1 := P.hG1
  have hB_eq : (50 : ℝ) / radDelta P.G = 5000000 / P.G := by
    unfold radDelta; field_simp [hG0.ne']; ring
  have hfac : 2048 * (50 / radDelta P.G) * ((d : ℝ) + 1) ^ 2 ≤ 10 ^ 12 * ((d : ℝ) / P.G) ^ 3 := by
    rw [hB_eq]
    have hd_plus : (d : ℝ) + 1 ≤ 2 * (d : ℝ) := by linarith only [hd1]
    have hd_sq : ((d : ℝ) + 1) ^ 2 ≤ 4 * (d : ℝ) ^ 2 := by nlinarith only [hd_plus, hd1]
    have hG_inv : (1 : ℝ) ≤ (d : ℝ) / P.G ^ 2 := by
      rw [one_le_div (sq_pos_of_pos hG0)]; nlinarith only [hd1, hG0, hG1]
    have h1 : (1 / P.G) * (d : ℝ) ^ 2 ≤ ((d : ℝ) / P.G) ^ 3 := by
      have heq : ((d : ℝ) / P.G) ^ 3 = ((1 / P.G) * (d : ℝ) ^ 2) * ((d : ℝ) / P.G ^ 2) := by field_simp [hG0.ne']
      rw [heq]; exact le_mul_of_one_le_right (by positivity) hG_inv
    have h2 : 2048 * (5000000 / P.G) * ((d : ℝ) + 1) ^ 2 ≤ 2048 * 5000000 * 4 * ((1 / P.G) * (d : ℝ) ^ 2) := by
      have heq1 : 2048 * (5000000 / P.G) * ((d : ℝ) + 1) ^ 2 = (2048 * 5000000 / P.G) * ((d : ℝ) + 1) ^ 2 := by ring
      have heq2 : 2048 * 5000000 * 4 * ((1 / P.G) * (d : ℝ) ^ 2) = (2048 * 5000000 / P.G) * (4 * (d : ℝ) ^ 2) := by ring
      rw [heq1, heq2]; exact mul_le_mul_of_nonneg_left hd_sq (by positivity)
    have h3 : (2048 * 5000000 * 4 : ℝ) * ((1 / P.G) * (d : ℝ) ^ 2) ≤ (2048 * 5000000 * 4 : ℝ) * ((d : ℝ) / P.G) ^ 3 :=
      mul_le_mul_of_nonneg_left h1 (by norm_num)
    have h4 : (2048 * 5000000 * 4 : ℝ) * ((d : ℝ) / P.G) ^ 3 ≤ 10 ^ 12 * ((d : ℝ) / P.G) ^ 3 :=
      mul_le_mul_of_nonneg_right (by norm_num) (by positivity)
    exact le_trans h2 (le_trans h3 h4)
  calc 2048 * (50 / radDelta P.G) * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)
      ≤ 10 ^ 12 * ((d : ℝ) / P.G) ^ 3 * Real.exp (-P.L ^ 2 / 4) :=
        mul_le_mul_of_nonneg_right hfac (Real.exp_pos _).le
    _ = 10 ^ 12 * (((d : ℝ) / P.G) ^ 3 * Real.exp (-P.L ^ 2 / 4)) := by ring
    _ ≤ 10 ^ 12 * (10 ^ 13 : ℝ)⁻¹ := mul_le_mul_of_nonneg_left hkill (by norm_num)
    _ ≤ 1 := by norm_num

private lemma scaled_norm_le_of_dir (v : EuclideanSpace ℝ (Fin d)) {M : ℝ} (hM : 0 ≤ M)
    (hdir : ∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 → |inner ℝ v u| ≤ M) : ‖v‖ ≤ M := by
  by_cases hv : v = 0
  · simp [hv, hM]
  · have hvpos : 0 < ‖v‖ := norm_pos_iff.mpr hv
    have hu : ‖(‖v‖⁻¹) • v‖ ≤ 1 := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hvpos), inv_mul_cancel₀ hvpos.ne']
    have h1 := hdir ((‖v‖⁻¹) • v) hu
    rw [real_inner_smul_right, real_inner_self_eq_norm_sq, inv_mul_eq_div, sq, mul_div_cancel_left₀ _ hvpos.ne',
      abs_of_pos hvpos] at h1
    exact h1

/-- First and second derivative bounds for `P_σ` and `F_σ` on `{P_σ ≤ 8}` whenever `‖A‖ ≤ 2 / √d`
and `0 < σ ≤ 1`. Uses `abs_gaussGrad_inner_le_of_nonneg_mean` and `abs_gaussHessBilin_le_of_nonneg_mean`. -/
theorem scaled_deriv_bounds_on_sublevel :
    ∃ C₀_sd : ℝ, 500000 ≤ C₀_sd ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_sd ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            matOpNorm A ≤ 2 / Real.sqrt d →
            ∀ {σ : ℝ}, 0 < σ → σ ≤ 1 →
              ∀ {z : EuclideanSpace ℝ (Fin d)}, scaledP P m A σ z ≤ 8 →
                ‖scaledPGrad P m A σ z‖ ≤ 10 * (P.R / σ) * P.L ∧
                ‖scaledFGrad P f m A σ z‖ ≤ 12 * (P.R / σ) * P.L ∧
                (∀ u : EuclideanSpace ℝ (Fin d),
                  |inner ℝ (∫ w, (radPenalty P.G (m + matApply A (P.R • z + σ • w)) * inner ℝ u w) • w ∂stdGauss d) u -
                    scaledP P m A σ z * inner ℝ u u| ≤ 10 * P.L ^ 2 * ‖u‖ ^ 2) ∧
                (∀ u : EuclideanSpace ℝ (Fin d),
                  |inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • z + σ • w)) * inner ℝ u w) • w ∂stdGauss d) u -
                    scaledF P f m A σ z * inner ℝ u u| ≤ 12 * P.L ^ 2 * ‖u‖ ^ 2) := by
  obtain ⟨C_t, _, ht⟩ := poly_mul_exp_neg_L_sq_le (c := 1 / 4) (ε := (10 ^ 13 : ℝ)⁻¹)
    (by norm_num) (by positivity) 0 3
  refine ⟨max 500000 C_t, le_max_left _ _, fun {d} P hC₀ {f} hf {m} {A} hA {σ} hσ0 hσ1 {z} hp8 => ?_⟩
  have hC_t : C_t ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL1 := P.L_ge_one; have hG0 := P.hG0; have hG1 := P.hG1; have hR0 := P.R_pos
  have hkill : ((d : ℝ) / P.G) ^ 3 * Real.exp (-P.L ^ 2 / 4) ≤ (10 ^ 13 : ℝ)⁻¹ := by
    have hk := ht P.C₀ hC_t d P.hd P.G hG0 hG1
    rw [pow_zero, one_mul] at hk
    change ((d : ℝ) / P.G) ^ 3 * Real.exp (-(1 / 4 : ℝ) * P.L ^ 2) ≤ (10 ^ 13 : ℝ)⁻¹ at hk
    rwa [show -(1 / 4 : ℝ) * P.L ^ 2 = -P.L ^ 2 / 4 by ring] at hk
  have htail_le := scaled_deriv_tail_le P hkill
  have ⟨hφP_bd, hφF_nn, hφF_bd, hF_mean⟩ := scaled_deriv_prep P hf hA hσ0 hσ1 hp8
  have hB0_nn : 0 ≤ (50 : ℝ) / radDelta P.G := div_nonneg (by norm_num) (radDelta_pos hG0).le
  have h128 : 128 * (50 / radDelta P.G) * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) ≤ 1 := by
    have hnn : 0 ≤ (50 / radDelta P.G) * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) := by positivity
    linarith only [htail_le, hnn]
  have haff : Continuous (fun w : EuclideanSpace ℝ (Fin d) => m + matApply A (P.R • z + σ • w)) :=
    continuous_const.add ((continuous_matApply A).comp (continuous_const.add (continuous_const_smul σ)))
  have hφP_meas : Measurable (fun w => radPenalty P.G (m + matApply A (P.R • z + σ • w))) :=
    continuous_radPenalty.measurable.comp haff.measurable
  have hφF_meas : Measurable (fun w => radExt f P.G (m + matApply A (P.R • z + σ • w))) :=
    (continuous_radExt hf hG0 hG1).measurable.comp haff.measurable
  refine ⟨?_, ?_, fun u => ?_, fun u => ?_⟩
  · rw [scaledPGrad, norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hR0 hσ0)]
    have h1 : ‖∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d‖ ≤ 10 * P.L := by
      refine scaled_norm_le_of_dir _ (by positivity) fun u hu => ?_
      have hb := abs_gaussGrad_inner_le_of_nonneg_mean hφP_meas (fun w => radPenalty_nonneg hG0 _)
        hB0_nn hL1 (show ∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) ∂stdGauss d ≤ 8 from hp8) hφP_bd hu
      have hrew : gaussGrad (fun w => radPenalty P.G (m + matApply A (P.R • z + σ • w))) 0 =
          ∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d := by unfold gaussGrad; simp only [zero_add]
      rw [hrew] at hb
      linarith only [hb, h128, hL1]
    calc (P.R / σ) * ‖∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d‖
        ≤ (P.R / σ) * (10 * P.L) := mul_le_mul_of_nonneg_left h1 (div_pos hR0 hσ0).le
      _ = 10 * (P.R / σ) * P.L := by ring
  · rw [scaledFGrad, norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hR0 hσ0)]
    have h1 : ‖∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d‖ ≤ 12 * P.L := by
      refine scaled_norm_le_of_dir _ (by positivity) fun u hu => ?_
      have hb := abs_gaussGrad_inner_le_of_nonneg_mean hφF_meas hφF_nn
        hB0_nn hL1 (show ∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) ∂stdGauss d ≤ 10 from hF_mean) hφF_bd hu
      have hrew : gaussGrad (fun w => radExt f P.G (m + matApply A (P.R • z + σ • w))) 0 =
          ∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d := by unfold gaussGrad; simp only [zero_add]
      rw [hrew] at hb
      linarith only [hb, h128, hL1]
    calc (P.R / σ) * ‖∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) • w ∂stdGauss d‖
        ≤ (P.R / σ) * (12 * P.L) := mul_le_mul_of_nonneg_left h1 (div_pos hR0 hσ0).le
      _ = 12 * (P.R / σ) * P.L := by ring
  · have h := scaled_hess_quad_bound hφP_meas (fun w => radPenalty_nonneg hG0 _) hB0_nn hL1
      (show ∫ w, radPenalty P.G (m + matApply A (P.R • z + σ • w)) ∂stdGauss d ≤ 8 from hp8) hφP_bd htail_le u
    rw [show (8 : ℝ) + 2 = 10 by norm_num] at h
    exact h
  · have h := scaled_hess_quad_bound hφF_meas hφF_nn hB0_nn hL1
      (show ∫ w, radExt f P.G (m + matApply A (P.R • z + σ • w)) ∂stdGauss d ≤ 10 from hF_mean) hφF_bd htail_le u
    rw [show (10 : ℝ) + 2 = 12 by norm_num] at h
    exact h

/-- Joint measurability of `scaledP` and `scaledPGrad` in `(m, A, z)`. -/
lemma measurable_scaledP_joint (P : StageParams d) (σ : ℝ) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      scaledP P q.1 q.2.1 σ q.2.2) := by
  have hm : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => p.1.1) := measurable_fst.comp measurable_fst
  have hA : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => p.1.2.1) := measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hz : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => p.1.2.2) := measurable_snd.comp (measurable_snd.comp measurable_fst)
  have hvec : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => P.R • p.1.2.2 + σ • p.2) :=
    (hz.const_smul P.R).add (measurable_snd.const_smul σ)
  have hjoint : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => radPenalty P.G (p.1.1 + matApply p.1.2.1 (P.R • p.1.2.2 + σ • p.2))) :=
    continuous_radPenalty.measurable.comp (hm.add (measurable_matApply_pair.comp (hA.prodMk hvec)))
  exact hjoint.stronglyMeasurable.integral_prod_right.measurable

lemma measurable_scaledPGrad_joint (P : StageParams d) (σ : ℝ) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      scaledPGrad P q.1 q.2.1 σ q.2.2) := by
  have hm : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => p.1.1) := measurable_fst.comp measurable_fst
  have hA : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => p.1.2.1) := measurable_fst.comp (measurable_snd.comp measurable_fst)
  have hz : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => p.1.2.2) := measurable_snd.comp (measurable_snd.comp measurable_fst)
  have hvec : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => P.R • p.1.2.2 + σ • p.2) :=
    (hz.const_smul P.R).add (measurable_snd.const_smul σ)
  have hjoint : Measurable (fun p : (EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d)) ×
      EuclideanSpace ℝ (Fin d) => radPenalty P.G (p.1.1 + matApply p.1.2.1 (P.R • p.1.2.2 + σ • p.2)) • p.2) :=
    (continuous_radPenalty.measurable.comp (hm.add (measurable_matApply_pair.comp (hA.prodMk hvec)))).smul measurable_snd
  exact hjoint.stronglyMeasurable.integral_prod_right.measurable.const_smul (P.R / σ)

end ScaledSmoothing

/-! ### Part 2: Supporting-Plane Envelope `p_c`, Moreau Envelope `Q`, and `B_c = 2 Q - 4` -/

section MoreauEnvelope

variable {d : ℕ}

/-- Canonical embedding of rational coordinate tuples `Fin d → ℚ` into `EuclideanSpace ℝ (Fin d)`. -/
noncomputable def ratVec (q : Fin d → ℚ) : EuclideanSpace ℝ (Fin d) :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm (fun i => (q i : ℝ))

lemma denseRange_ratVec : DenseRange (ratVec (d := d)) := by
  rw [Metric.denseRange_iff]
  intro x ε hε
  have hδ : 0 < ε / (Real.sqrt d + 1) := by positivity
  have hex : ∀ i : Fin d, ∃ r : ℚ, |(r : ℝ) - x i| < ε / (Real.sqrt d + 1) := fun i => by
    obtain ⟨r, hr1, hr2⟩ := exists_rat_btwn (show x i - ε / (Real.sqrt d + 1) < x i + ε / (Real.sqrt d + 1) by linarith)
    exact ⟨r, abs_lt.mpr ⟨by linarith, by linarith⟩⟩
  choose q hq using hex
  refine ⟨q, ?_⟩
  rw [dist_eq_norm]
  have hsq : ‖x - ratVec q‖ ^ 2 ≤ (d : ℝ) * (ε / (Real.sqrt d + 1)) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    calc ∑ i : Fin d, ‖(x - ratVec q) i‖ ^ 2
        ≤ ∑ _i : Fin d, (ε / (Real.sqrt d + 1)) ^ 2 := Finset.sum_le_sum fun i _ => by
          rw [Real.norm_eq_abs, PiLp.sub_apply]
          have h1 : |x i - ratVec q i| < ε / (Real.sqrt d + 1) := by
            simpa [ratVec, abs_sub_comm] using hq i
          exact pow_le_pow_left₀ (abs_nonneg _) h1.le 2
      _ = (d : ℝ) * (ε / (Real.sqrt d + 1)) ^ 2 := by simp
  have hlt : ‖x - ratVec q‖ ≤ Real.sqrt d * (ε / (Real.sqrt d + 1)) := by
    have h1 := Real.sqrt_le_sqrt hsq
    rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_mul (Nat.cast_nonneg _), Real.sqrt_sq hδ.le] at h1
    exact h1
  have hfrac : Real.sqrt d * (ε / (Real.sqrt d + 1)) < ε := by
    rw [mul_div_assoc', div_lt_iff₀ (by positivity)]
    nlinarith [Real.sqrt_nonneg d]
  exact lt_of_le_of_lt hlt hfrac

/-- Slope cap `K_p = 10 a L` for the supporting-plane envelope `p_c` (inactive on every `GoodFrame`). -/
noncomputable def cutoffKp (P : StageParams d) : ℝ := 10 * fineA P * P.L

/-- Moreau parameter `ℓ = (a² L⁸)⁻¹` (`main.tex` Section 7.1). -/
noncomputable def cutoffEll (P : StageParams d) : ℝ := (fineA P ^ 2 * P.L ^ 8)⁻¹

lemma cutoffKp_pos (P : StageParams d) : 0 < cutoffKp P :=
  mul_pos (mul_pos (by norm_num) (fineA_pos P)) P.L_pos

lemma cutoffEll_pos (P : StageParams d) : 0 < cutoffEll P :=
  inv_pos.mpr (mul_pos (sq_pos_of_pos (fineA_pos P)) (pow_pos P.L_pos 8))

/-- Single supporting-plane term indexed by `q : Option (Fin d → ℚ)` (`none` gives `0`). -/
noncomputable def cutoffPlane (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (q : Option (Fin d → ℚ)) (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  match q with
  | none => 0
  | some r =>
      let x := ratVec r
      if scaledP P m A (fineSigma P) x ≤ 8 ∧ ‖scaledPGrad P m A (fineSigma P) x‖ ≤ cutoffKp P then
        max 0 (scaledP P m A (fineSigma P) x + inner ℝ (scaledPGrad P m A (fineSigma P) x) (z - x))
      else 0

/-- Supporting-plane envelope `p_c(z) = sup_q cutoffPlane q z`: unconditionally convex, nonnegative,
`K_p`-Lipschitz, `≤ P_{1/κ}(z)`, and jointly measurable in `(m, A, z)`. -/
noncomputable def cutoffPc (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ⨆ q : Option (Fin d → ℚ), cutoffPlane P m A q z

/-- Convex first-order supporting inequality for `scaledP`: `p(x) + ⟨∇p(x), z - x⟩ ≤ p(z)`. -/
lemma scaledP_support_le (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) {σ : ℝ} (hσ : σ ≠ 0) (x z : EuclideanSpace ℝ (Fin d)) :
    scaledP P m A σ x + inner ℝ (scaledPGrad P m A σ x) (z - x) ≤ scaledP P m A σ z := by
  let g : ℝ → ℝ := fun t => scaledP P m A σ (x + t • (z - x))
  have hg_d : HasDerivAt g (inner ℝ (scaledPGrad P m A σ x) (z - x)) 0 := by
    have h1 : HasFDerivAt (scaledP P m A σ) (innerSL ℝ (scaledPGrad P m A σ x))
        ((fun r : ℝ => x + r • (z - x)) 0) := by simpa using hasFDerivAt_scaledP P m A hσ x
    have h2 : HasDerivAt (fun t : ℝ => x + t • (z - x)) (z - x) 0 := hasDerivAt_line x (z - x) 0
    have hc := h1.comp_hasDerivAt (0 : ℝ) h2
    exact hc.congr_deriv (by simp [innerSL_apply_apply])
  have hslope : ∀ t : ℝ, 0 < t → t ≤ 1 → (g t - g 0) / t ≤ g 1 - g 0 := fun t ht0 ht1 => by
    have hcv := (scaledP_convexOn P m A σ).2 (Set.mem_univ x) (Set.mem_univ z)
      (show 0 ≤ 1 - t by linarith) ht0.le (by ring)
    simp only [smul_eq_mul] at hcv
    have hpt : (1 - t) • x + t • z = x + t • (z - x) := by module
    rw [hpt] at hcv
    have h0 : g 0 = scaledP P m A σ x := by simp [g]
    have h1 : g 1 = scaledP P m A σ z := by simp [g]
    rw [div_le_iff₀ ht0, h0, h1]
    change scaledP P m A σ (x + t • (z - x)) - scaledP P m A σ x ≤ (scaledP P m A σ z - scaledP P m A σ x) * t
    nlinarith only [hcv]
  have htend : Tendsto (fun t : ℝ => (g t - g 0) / t) (nhdsWithin 0 (Set.Ioi 0))
      (nhds (inner ℝ (scaledPGrad P m A σ x) (z - x))) := by
    have h1 := hg_d.tendsto_slope_zero_right
    refine h1.congr' (Filter.Eventually.of_forall fun t => by simp [smul_eq_mul, div_eq_inv_mul])
  have hev : ∀ᶠ t in nhdsWithin (0 : ℝ) (Set.Ioi 0), (g t - g 0) / t ≤ g 1 - g 0 := by
    filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with t ht
    exact hslope t ht.1 ht.2.le
  have hle := le_of_tendsto htend hev
  have h0 : g 0 = scaledP P m A σ x := by simp [g]
  have h1 : g 1 = scaledP P m A σ z := by simp [g]
  linarith only [hle, h0, h1]

lemma cutoffPlane_le_scaledP (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (q : Option (Fin d → ℚ)) (z : EuclideanSpace ℝ (Fin d)) :
    cutoffPlane P m A q z ≤ scaledP P m A (fineSigma P) z := by
  cases q with
  | none => exact scaledP_nonneg P m A _ z
  | some r =>
      dsimp [cutoffPlane]
      split_ifs
      · exact max_le (scaledP_nonneg P m A _ z)
          (scaledP_support_le P m A (fineSigma_pos P).ne' (ratVec r) z)
      · exact scaledP_nonneg P m A _ z

lemma cutoffPlane_nonneg (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (q : Option (Fin d → ℚ)) (z : EuclideanSpace ℝ (Fin d)) :
    0 ≤ cutoffPlane P m A q z := by
  cases q with
  | none => exact le_rfl
  | some r => dsimp [cutoffPlane]; split_ifs; exact le_max_left _ _; exact le_rfl

lemma cutoffPlane_lipschitz (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (q : Option (Fin d → ℚ)) (z₁ z₂ : EuclideanSpace ℝ (Fin d)) :
    |cutoffPlane P m A q z₁ - cutoffPlane P m A q z₂| ≤ cutoffKp P * ‖z₁ - z₂‖ := by
  cases q with
  | none => simp [cutoffPlane]; exact mul_nonneg (cutoffKp_pos P).le (norm_nonneg _)
  | some r =>
      dsimp [cutoffPlane]
      split_ifs with h
      · rw [max_comm (0 : ℝ) _, max_comm (0 : ℝ) _]
        have h1 := abs_max_sub_max_le_abs
          (scaledP P m A (fineSigma P) (ratVec r) + inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z₁ - ratVec r))
          (scaledP P m A (fineSigma P) (ratVec r) + inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z₂ - ratVec r))
          (0 : ℝ)
        have hdiff : (scaledP P m A (fineSigma P) (ratVec r) + inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z₁ - ratVec r)) -
            (scaledP P m A (fineSigma P) (ratVec r) + inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z₂ - ratVec r)) =
            inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z₁ - z₂) := by
          rw [add_sub_add_left_eq_sub, ← inner_sub_right]; congr 1; abel
        calc |max _ 0 - max _ 0| ≤ |inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z₁ - z₂)| := by
              simpa [hdiff] using h1
          _ ≤ ‖scaledPGrad P m A (fineSigma P) (ratVec r)‖ * ‖z₁ - z₂‖ := abs_real_inner_le_norm _ _
          _ ≤ cutoffKp P * ‖z₁ - z₂‖ := mul_le_mul_of_nonneg_right h.2 (norm_nonneg _)
      · simp; exact mul_nonneg (cutoffKp_pos P).le (norm_nonneg _)

lemma cutoffPc_bddAbove (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    BddAbove (Set.range fun q => cutoffPlane P m A q z) :=
  ⟨scaledP P m A (fineSigma P) z, by rintro _ ⟨q, rfl⟩; exact cutoffPlane_le_scaledP P m A q z⟩

lemma cutoffPc_nonneg (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    0 ≤ cutoffPc P m A z :=
  le_ciSup_of_le (cutoffPc_bddAbove P m A z) none le_rfl

lemma cutoffPc_le_scaledP (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    cutoffPc P m A z ≤ scaledP P m A (fineSigma P) z :=
  ciSup_le fun q => cutoffPlane_le_scaledP P m A q z

lemma cutoffPc_lipschitz (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z₁ z₂ : EuclideanSpace ℝ (Fin d)) :
    |cutoffPc P m A z₁ - cutoffPc P m A z₂| ≤ cutoffKp P * ‖z₁ - z₂‖ := by
  have h1 : ∀ a b : EuclideanSpace ℝ (Fin d), cutoffPc P m A a - cutoffPc P m A b ≤ cutoffKp P * ‖a - b‖ := fun a b => by
    have hle : cutoffPc P m A a ≤ cutoffPc P m A b + cutoffKp P * ‖a - b‖ :=
      ciSup_le fun q => by
        have hq := (abs_le.mp (cutoffPlane_lipschitz P m A q a b)).2
        have hqb : cutoffPlane P m A q b ≤ cutoffPc P m A b := le_ciSup (cutoffPc_bddAbove P m A b) q
        linarith only [hq, hqb]
    linarith only [hle]
  rw [abs_le]
  exact ⟨by have := h1 z₂ z₁; rw [norm_sub_rev] at this; linarith, h1 z₁ z₂⟩

lemma continuous_cutoffPc (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) : Continuous (cutoffPc P m A) := by
  have hKp := cutoffKp_pos P
  rw [Metric.continuous_iff]
  intro x ε hε
  refine ⟨ε / (cutoffKp P + 1), by positivity, fun y hy => ?_⟩
  rw [Real.dist_eq]; rw [dist_eq_norm] at hy
  calc |cutoffPc P m A y - cutoffPc P m A x| ≤ cutoffKp P * ‖y - x‖ := cutoffPc_lipschitz P m A y x
    _ ≤ (cutoffKp P + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
    _ < (cutoffKp P + 1) * (ε / (cutoffKp P + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
    _ = ε := mul_div_cancel₀ ε (by positivity)

lemma cutoffPc_convexOn (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) : ConvexOn ℝ Set.univ (cutoffPc P m A) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  simp only [smul_eq_mul]
  refine ciSup_le fun q => ?_
  have hplane_conv : cutoffPlane P m A q (a • x + b • y) ≤
      a * cutoffPlane P m A q x + b * cutoffPlane P m A q y := by
    cases q with
    | none => simp [cutoffPlane]
    | some r =>
        dsimp [cutoffPlane]
        split_ifs
        · have haff : scaledP P m A (fineSigma P) (ratVec r) +
              inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (a • x + b • y - ratVec r) =
              a * (scaledP P m A (fineSigma P) (ratVec r) +
                inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (x - ratVec r)) +
              b * (scaledP P m A (fineSigma P) (ratVec r) +
                inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (y - ratVec r)) := by
            have hsub : a • x + b • y - ratVec r = a • (x - ratVec r) + b • (y - ratVec r) := by
              rw [smul_sub, smul_sub, ← add_sub_add_comm, ← add_smul, hab, one_smul]
            rw [hsub, inner_add_right, real_inner_smul_right, real_inner_smul_right]
            have : scaledP P m A (fineSigma P) (ratVec r) =
                (a + b) * scaledP P m A (fineSigma P) (ratVec r) := by rw [hab, one_mul]
            linarith
          rw [haff]
          refine max_le (by positivity) ?_
          exact add_le_add (mul_le_mul_of_nonneg_left (le_max_right _ _) ha)
            (mul_le_mul_of_nonneg_left (le_max_right _ _) hb)
        · simp
  have hqx := le_ciSup (cutoffPc_bddAbove P m A x) q
  have hqy := le_ciSup (cutoffPc_bddAbove P m A y) q
  calc cutoffPlane P m A q (a • x + b • y)
      ≤ a * cutoffPlane P m A q x + b * cutoffPlane P m A q y := hplane_conv
    _ ≤ a * cutoffPc P m A x + b * cutoffPc P m A y :=
        add_le_add (mul_le_mul_of_nonneg_left hqx ha) (mul_le_mul_of_nonneg_left hqy hb)

/-- Exact agreement `p_c(z) = p(z)` on `p(z) ≤ 8` and lower bound `p_c(z) ≥ 8` on `p(z) > 8`,
whenever `p(0) < 8` and `‖∇p‖ ≤ K_p` on `{p ≤ 8}`. -/
lemma cutoffPc_exact_of_sublevel (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ)
    (hp0 : scaledP P m A (fineSigma P) 0 < 8)
    (hgrad : ∀ x, scaledP P m A (fineSigma P) x ≤ 8 → ‖scaledPGrad P m A (fineSigma P) x‖ ≤ cutoffKp P) :
    (∀ z, scaledP P m A (fineSigma P) z ≤ 8 → cutoffPc P m A z = scaledP P m A (fineSigma P) z) ∧
    (∀ z, 8 < scaledP P m A (fineSigma P) z → 8 ≤ cutoffPc P m A z) := by
  have hσ := (fineSigma_pos P).ne'
  have hp_cont := continuous_scaledP P m A hσ
  have hg_cont := continuous_scaledPGrad P m A hσ
  -- First show `cutoffPc z ≥ p(x) + ⟨∇p(x), z - x⟩` for EVERY `x` with `p(x) ≤ 8`!
  have hplane_any : ∀ x z, scaledP P m A (fineSigma P) x ≤ 8 →
      scaledP P m A (fineSigma P) x + inner ℝ (scaledPGrad P m A (fineSigma P) x) (z - x) ≤ cutoffPc P m A z := by
    intro x z hpx
    by_contra hlt; push Not at hlt
    set ε := (scaledP P m A (fineSigma P) x + inner ℝ (scaledPGrad P m A (fineSigma P) x) (z - x) - cutoffPc P m A z) / 2
    have hε : 0 < ε := by dsimp [ε]; linarith
    have hcont_val : Continuous (fun y : EuclideanSpace ℝ (Fin d) =>
        scaledP P m A (fineSigma P) y + inner ℝ (scaledPGrad P m A (fineSigma P) y) (z - y)) :=
      hp_cont.add (Continuous.inner hg_cont (continuous_const.sub continuous_id))
    obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp (hcont_val.continuousAt (x := x)) ε hε
    -- Pick `t ∈ (0, 1]` close to `1` so `x' := t • x` has `p(x') < 8` and `‖x' - x‖ < δ / 2`:
    let t : ℝ := if x = 0 then 0 else max (1 / 2) (1 - δ / (4 * (‖x‖ + 1)))
    have ht0 : 0 ≤ t := by dsimp [t]; split_ifs; exact le_rfl; exact le_trans (by norm_num) (le_max_left _ _)
    have ht1 : t < 1 := by
      dsimp [t]; split_ifs
      · norm_num
      · have hpos : 0 < δ / (4 * (‖x‖ + 1)) := by positivity
        exact max_lt (by norm_num) (by linarith only [hpos])
    let x' := t • x
    have hpx' : scaledP P m A (fineSigma P) x' < 8 := by
      have hcv := (scaledP_convexOn P m A (fineSigma P)).2 (Set.mem_univ (0 : EuclideanSpace ℝ (Fin d)))
        (Set.mem_univ x) (show 0 ≤ 1 - t by linarith) ht0 (by ring)
      simp only [smul_zero, zero_add, smul_eq_mul] at hcv
      have hlt8 : (1 - t) * scaledP P m A (fineSigma P) 0 + t * scaledP P m A (fineSigma P) x < (1 - t) * 8 + t * 8 := by
        nlinarith only [hpx, hp0, ht0, ht1]
      change scaledP P m A (fineSigma P) (t • x) < 8
      linarith only [hcv, hlt8]
    have hx'x : dist x' x < δ / 2 := by
      rw [dist_eq_norm]
      by_cases hx0 : x = 0
      · simp [x', hx0]; linarith
      · have h1t : 1 - t ≤ δ / (4 * (‖x‖ + 1)) := by
          dsimp [t]; simp only [hx0, ↓reduceIte]
          have := le_max_right (1 / 2 : ℝ) (1 - δ / (4 * (‖x‖ + 1)))
          linarith
        have heq : x' - x = (-(1 - t)) • x := by dsimp [x']; module
        rw [heq, norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos (by linarith)]
        calc (1 - t) * ‖x‖ ≤ (δ / (4 * (‖x‖ + 1))) * ‖x‖ := mul_le_mul_of_nonneg_right h1t (norm_nonneg x)
          _ < (δ / (4 * (‖x‖ + 1))) * (‖x‖ + 1) := mul_lt_mul_of_pos_left (by linarith) (by positivity)
          _ = δ / 4 := by field_simp [show ‖x‖ + 1 ≠ 0 by positivity]
          _ < δ / 2 := by linarith
    -- Open ball around `x'` contained in `{p < 8} ∩ ball x δ`:
    obtain ⟨δ', hδ', hsub8⟩ := Metric.continuousAt_iff.mp (hp_cont.continuousAt (x := x')) (8 - scaledP P m A (fineSigma P) x') (by linarith)
    obtain ⟨r, hr⟩ := Metric.denseRange_iff.mp (denseRange_ratVec (d := d)) x' (min δ' (δ / 2)) (lt_min hδ' (by linarith))
    have hr_lt8 : scaledP P m A (fineSigma P) (ratVec r) ≤ 8 := by
      have h1 := hsub8 (lt_of_lt_of_le (by rwa [dist_comm]) (min_le_left _ _))
      rw [Real.dist_eq] at h1; linarith [(abs_lt.mp h1).2]
    have hr_dist : dist (ratVec r) x < δ := by
      calc dist (ratVec r) x ≤ dist (ratVec r) x' + dist x' x := dist_triangle _ _ _
        _ < δ / 2 + δ / 2 := add_lt_add (lt_of_lt_of_le (by rwa [dist_comm]) (min_le_right _ _)) hx'x
        _ = δ := by ring
    have hr_close := hball hr_dist
    rw [Real.dist_eq] at hr_close
    have hpc_ge : cutoffPlane P m A (some r) z ≤ cutoffPc P m A z := le_ciSup (cutoffPc_bddAbove P m A z) (some r)
    have hpl : scaledP P m A (fineSigma P) (ratVec r) +
        inner ℝ (scaledPGrad P m A (fineSigma P) (ratVec r)) (z - ratVec r) ≤ cutoffPlane P m A (some r) z := by
      dsimp [cutoffPlane]
      simp only [hr_lt8, hgrad _ hr_lt8, and_self, ↓reduceIte]
      exact le_max_right _ _
    have hcr := (abs_lt.mp hr_close).1
    dsimp [ε] at hcr
    linarith only [hcr, hpc_ge, hpl, hlt]
  refine ⟨fun z hz => le_antisymm (cutoffPc_le_scaledP P m A z) (by
    have := hplane_any z z hz; simp at this; exact this), fun z hz => ?_⟩
  -- For `p(z) > 8`, IVT along `t ↦ p(t • z)` gives `t0 ∈ (0, 1)` with `p(t0 • z) = 8`:
  let g : ℝ → ℝ := fun t => scaledP P m A (fineSigma P) (t • z)
  have hg_cont' : ContinuousOn g (Set.Icc 0 1) :=
    (hp_cont.comp (continuous_id.smul continuous_const)).continuousOn
  have h8_mem : (8 : ℝ) ∈ Set.Icc (g 0) (g 1) := ⟨by simpa [g] using hp0.le, by simpa [g] using hz.le⟩
  obtain ⟨t0, ht0_mem, ht0_eq⟩ := intermediate_value_Icc (by norm_num : (0 : ℝ) ≤ 1) hg_cont' h8_mem
  have ht0_pos : 0 < t0 := by
    rcases eq_or_lt_of_le ht0_mem.1 with rfl | hpos
    · exfalso; simp [g] at ht0_eq; linarith
    · exact hpos
  let x0 := t0 • z
  have hpx0 : scaledP P m A (fineSigma P) x0 = 8 := ht0_eq
  -- By supporting inequality at `x0` evaluated at `0`: `8 + ⟨∇p(x0), -x0⟩ ≤ p(0) < 8`, so `⟨∇p(x0), x0⟩ > 0`!
  have hsup0 := scaledP_support_le P m A hσ x0 0
  rw [hpx0, zero_sub, inner_neg_right] at hsup0
  have hpos_in : 0 < inner ℝ (scaledPGrad P m A (fineSigma P) x0) x0 := by linarith
  have hdir : 0 ≤ inner ℝ (scaledPGrad P m A (fineSigma P) x0) (z - x0) := by
    have hzx : z - x0 = ((1 - t0) / t0) • x0 := by
      dsimp [x0]; rw [smul_smul, div_mul_cancel₀ _ ht0_pos.ne']; module
    rw [hzx, real_inner_smul_right]
    exact mul_nonneg (div_nonneg (by linarith [ht0_mem.2]) ht0_pos.le) hpos_in.le
  have hpl := hplane_any x0 z hpx0.le
  linarith only [hpl, hpx0, hdir]

/-- Moreau envelope `Q(z) = ⨅ r : ℚ^d, (p_c(ratVec r) + ‖z - ratVec r‖² / (2 ℓ))`. -/
noncomputable def cutoffQ (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ⨅ r : Fin d → ℚ, (cutoffPc P m A (ratVec r) + ‖z - ratVec r‖ ^ 2 / (2 * cutoffEll P))

/-- Shifted cutoff barrier `B_c(z) = 2 Q(z) - 4`. -/
noncomputable def cutoffBc (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  2 * cutoffQ P m A z - 4

/-- Exact Moreau minimizer existence, uniqueness, value bounds, and Fréchet gradient! -/
lemma cutoffQ_minimizer_spec (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    ∃! x_z : EuclideanSpace ℝ (Fin d),
      cutoffQ P m A z = cutoffPc P m A x_z + ‖z - x_z‖ ^ 2 / (2 * cutoffEll P) ∧
      ∀ x : EuclideanSpace ℝ (Fin d),
        cutoffPc P m A x_z + ‖z - x_z‖ ^ 2 / (2 * cutoffEll P) ≤
          cutoffPc P m A x + ‖z - x‖ ^ 2 / (2 * cutoffEll P) := by
  let ℓ := cutoffEll P
  have hℓ : 0 < ℓ := cutoffEll_pos P
  let Φ : EuclideanSpace ℝ (Fin d) → ℝ := fun x => cutoffPc P m A x + ‖z - x‖ ^ 2 / (2 * ℓ)
  have hΦ_cont : Continuous Φ :=
    (continuous_cutoffPc P m A).add (((continuous_const.sub continuous_id).norm.pow 2).div_const _)
  -- Coercivity: for `‖x - z‖ > 2 ℓ K_p + 1`, `Φ x > Φ z`!
  let R0 : ℝ := 2 * ℓ * cutoffKp P + 1
  have hR0 : 0 < R0 := by dsimp [R0]; have := cutoffKp_pos P; positivity
  have hcoerc : ∀ x, R0 < ‖x - z‖ → Φ z < Φ x := fun x hx => by
    have hlip := (abs_le.mp (cutoffPc_lipschitz P m A z x)).2
    have h1 : cutoffPc P m A z - cutoffKp P * ‖x - z‖ ≤ cutoffPc P m A x := by
      rw [norm_sub_rev] at hlip; linarith
    have h2 : cutoffKp P * ‖x - z‖ < ‖z - x‖ ^ 2 / (2 * ℓ) := by
      rw [norm_sub_rev z x, lt_div_iff₀ (by positivity : 0 < 2 * ℓ)]
      have hpos : 0 < ‖x - z‖ := lt_trans hR0 hx
      dsimp [R0] at hx
      have hmul : cutoffKp P * ‖x - z‖ * (2 * ℓ) = (2 * ℓ * cutoffKp P) * ‖x - z‖ := by ring
      nlinarith only [hx, hpos, hmul, hℓ, cutoffKp_pos P]
    dsimp [Φ]; simp only [sub_self, norm_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, add_zero]
    linarith only [h1, h2]
  have hcomp : IsCompact (Metric.closedBall z R0) := isCompact_closedBall z R0
  have hne : (Metric.closedBall z R0).Nonempty := ⟨z, Metric.mem_closedBall_self hR0.le⟩
  obtain ⟨x_z, _, hx_min⟩ := hcomp.exists_isMinOn hne hΦ_cont.continuousOn
  have hmin_all : ∀ x, Φ x_z ≤ Φ x := fun x => by
    by_cases hmem : x ∈ Metric.closedBall z R0
    · exact hx_min hmem
    · have hgt : R0 < ‖x - z‖ := by simpa [Metric.mem_closedBall, dist_eq_norm, not_le] using hmem
      exact le_trans (hx_min (Metric.mem_closedBall_self hR0.le)) (hcoerc x hgt).le
  -- `cutoffQ z = Φ x_z` because `ratVec` is dense and `Φ` is continuous!
  have hQ_eq : cutoffQ P m A z = Φ x_z := by
    have hbdd : BddBelow (Set.range fun r : Fin d → ℚ => Φ (ratVec r)) :=
      ⟨Φ x_z, by rintro _ ⟨r, rfl⟩; exact hmin_all (ratVec r)⟩
    refine le_antisymm ?_ (le_ciInf fun r => hmin_all (ratVec r))
    by_contra hlt; push Not at hlt
    obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp (hΦ_cont.continuousAt (x := x_z))
      ((cutoffQ P m A z - Φ x_z) / 2) (by linarith)
    obtain ⟨r, hr⟩ := Metric.denseRange_iff.mp (denseRange_ratVec (d := d)) x_z δ hδ
    have hr1 := hball (by rwa [dist_comm])
    rw [Real.dist_eq] at hr1
    have hr2 : cutoffQ P m A z ≤ Φ (ratVec r) := ciInf_le hbdd r
    linarith [(abs_lt.mp hr1).2]
  -- Uniqueness by strong convexity of `Φ`:
  refine ⟨x_z, ⟨hQ_eq, hmin_all⟩, fun y ⟨_, hy_min⟩ => ?_⟩
  by_contra hne_xy
  let mid := (1 / 2 : ℝ) • y + (1 / 2 : ℝ) • x_z
  have hpc_mid := (cutoffPc_convexOn P m A).2 (Set.mem_univ y) (Set.mem_univ x_z)
    (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num : (1 / 2 : ℝ) + 1 / 2 = 1)
  simp only [smul_eq_mul] at hpc_mid
  have hpar : ‖z - mid‖ ^ 2 = (1 / 2 : ℝ) * ‖z - y‖ ^ 2 + (1 / 2 : ℝ) * ‖z - x_z‖ ^ 2 - (1 / 4 : ℝ) * ‖y - x_z‖ ^ 2 := by
    have h1 : z - mid = (1 / 2 : ℝ) • ((z - y) + (z - x_z)) := by dsimp [mid]; module
    have h2 : (z - y) - (z - x_z) = x_z - y := by abel
    rw [h1, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2), mul_pow,
      norm_add_sq_real]
    have hsub := norm_sub_sq_real (z - y) (z - x_z)
    rw [h2, norm_sub_rev] at hsub
    linarith
  have hpos_d : 0 < ‖y - x_z‖ ^ 2 / (8 * ℓ) := div_pos (sq_pos_of_pos (norm_pos_iff.mpr (sub_ne_zero.mpr hne_xy))) (by positivity)
  have hmid_lt : Φ mid < (1 / 2 : ℝ) * Φ y + (1 / 2 : ℝ) * Φ x_z := by
    dsimp [Φ]; rw [hpar]
    have : ((1 / 2 : ℝ) * ‖z - y‖ ^ 2 + (1 / 2 : ℝ) * ‖z - x_z‖ ^ 2 - (1 / 4 : ℝ) * ‖y - x_z‖ ^ 2) / (2 * ℓ) =
        (1 / 2 : ℝ) * (‖z - y‖ ^ 2 / (2 * ℓ)) + (1 / 2 : ℝ) * (‖z - x_z‖ ^ 2 / (2 * ℓ)) - ‖y - x_z‖ ^ 2 / (8 * ℓ) := by ring
    linarith only [hpc_mid, this, hpos_d]
  have hle1 : Φ x_z ≤ Φ mid := hmin_all mid
  have hle2 : Φ y ≤ Φ x_z := hy_min x_z
  have hle3 : Φ x_z ≤ Φ y := hmin_all y
  linarith only [hmid_lt, hle1, hle2, hle3]

/-- Moreau proximal point `x_z`. -/
noncomputable def cutoffProx (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  Classical.choose (cutoffQ_minimizer_spec P m A z)

/-- Moreau gradient `∇ Q(z) = (z - x_z) / ℓ`, defined canonically via directional difference limits
so it is unconditionally jointly measurable in `(m, A, z)`! -/
noncomputable def cutoffQGrad (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (EuclideanSpace.equiv (Fin d) ℝ).symm fun i =>
    limUnder atTop fun n : ℕ =>
      ((n : ℝ) + 1) * (cutoffQ P m A (z + (((n : ℝ) + 1)⁻¹) • EuclideanSpace.single i (1 : ℝ)) - cutoffQ P m A z)

/-- Gradient of `B_c = 2 Q - 4`: `∇ B_c(z) = 2 • ∇ Q(z)`. -/
noncomputable def cutoffBcGrad (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (2 : ℝ) • cutoffQGrad P m A z

lemma cutoffQ_bounds (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    cutoffPc P m A z - (1 / 2 : ℝ) * cutoffEll P * cutoffKp P ^ 2 ≤ cutoffQ P m A z ∧
    cutoffQ P m A z ≤ cutoffPc P m A z := by
  have ⟨hQ_eq, hmin⟩ := (Classical.choose_spec (cutoffQ_minimizer_spec P m A z)).1
  set x_z := cutoffProx P m A z
  set ℓ := cutoffEll P
  have hℓ : 0 < ℓ := cutoffEll_pos P
  change cutoffQ P m A z = cutoffPc P m A x_z + ‖z - x_z‖ ^ 2 / (2 * ℓ) at hQ_eq
  refine ⟨?_, ?_⟩
  · rw [hQ_eq]
    have hlip := (abs_le.mp (cutoffPc_lipschitz P m A z x_z)).2
    have hquad : cutoffKp P * ‖z - x_z‖ ≤ ‖z - x_z‖ ^ 2 / (2 * ℓ) + (1 / 2 : ℝ) * ℓ * cutoffKp P ^ 2 := by
      have h1 : 0 ≤ (‖z - x_z‖ - ℓ * cutoffKp P) ^ 2 / (2 * ℓ) := by positivity
      have h2 : (‖z - x_z‖ - ℓ * cutoffKp P) ^ 2 / (2 * ℓ) =
          ‖z - x_z‖ ^ 2 / (2 * ℓ) + (1 / 2 : ℝ) * ℓ * cutoffKp P ^ 2 - cutoffKp P * ‖z - x_z‖ := by
        field_simp [hℓ.ne']; ring
      linarith only [h1, h2]
    linarith only [hlip, hquad]
  · rw [hQ_eq]
    have hm := hmin z
    change cutoffPc P m A x_z + ‖z - x_z‖ ^ 2 / (2 * ℓ) ≤ cutoffPc P m A z + ‖z - z‖ ^ 2 / (2 * ℓ) at hm
    simpa using hm

/-- First-order optimality subgradient inequality at `x_z`:
`p_c(y) ≥ p_c(x_z) + ⟨(z - x_z)/ℓ, y - x_z⟩` for all `y`. -/
lemma cutoffProx_subgrad (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z y : EuclideanSpace ℝ (Fin d)) :
    cutoffPc P m A (cutoffProx P m A z) +
      inner ℝ ((cutoffEll P)⁻¹ • (z - cutoffProx P m A z)) (y - cutoffProx P m A z) ≤
      cutoffPc P m A y := by
  set x_z := cutoffProx P m A z
  set ℓ := cutoffEll P
  have hℓ := cutoffEll_pos P
  have ⟨_, hmin⟩ := (Classical.choose_spec (cutoffQ_minimizer_spec P m A z)).1
  have hfor_t : ∀ t : ℝ, 0 < t → t ≤ 1 →
      inner ℝ (ℓ⁻¹ • (z - x_z)) (y - x_z) - (t / (2 * ℓ)) * ‖y - x_z‖ ^ 2 ≤
        cutoffPc P m A y - cutoffPc P m A x_z := fun t ht0 ht1 => by
    let xt := (1 - t) • x_z + t • y
    have hpc := (cutoffPc_convexOn P m A).2 (Set.mem_univ x_z) (Set.mem_univ y)
      (show 0 ≤ 1 - t by linarith) ht0.le (by ring)
    simp only [smul_eq_mul] at hpc
    have hmin_t := hmin xt
    have hnorm : ‖z - xt‖ ^ 2 = ‖z - x_z‖ ^ 2 - 2 * t * inner ℝ (z - x_z) (y - x_z) + t ^ 2 * ‖y - x_z‖ ^ 2 := by
      have heq : z - xt = (z - x_z) - t • (y - x_z) := by dsimp [xt]; module
      rw [heq, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_pos ht0, mul_pow]; ring
    rw [hnorm] at hmin_t
    have hcomb : 0 ≤ t * (cutoffPc P m A y - cutoffPc P m A x_z) +
        (-2 * t * inner ℝ (z - x_z) (y - x_z) + t ^ 2 * ‖y - x_z‖ ^ 2) / (2 * ℓ) := by
      have hdiv : (‖z - x_z‖ ^ 2 - 2 * t * inner ℝ (z - x_z) (y - x_z) + t ^ 2 * ‖y - x_z‖ ^ 2) / (2 * ℓ) -
          ‖z - x_z‖ ^ 2 / (2 * ℓ) =
          (-2 * t * inner ℝ (z - x_z) (y - x_z) + t ^ 2 * ‖y - x_z‖ ^ 2) / (2 * ℓ) := by ring
      change cutoffPc P m A x_z + ‖z - x_z‖ ^ 2 / (2 * ℓ) ≤
        cutoffPc P m A xt + (‖z - x_z‖ ^ 2 - 2 * t * inner ℝ (z - x_z) (y - x_z) + t ^ 2 * ‖y - x_z‖ ^ 2) / (2 * ℓ) at hmin_t
      change cutoffPc P m A xt ≤ (1 - t) * cutoffPc P m A x_z + t * cutoffPc P m A y at hpc
      linarith only [hpc, hmin_t, hdiv]
    have hdiv_t : t * (cutoffPc P m A y - cutoffPc P m A x_z -
        inner ℝ (ℓ⁻¹ • (z - x_z)) (y - x_z) + (t / (2 * ℓ)) * ‖y - x_z‖ ^ 2) =
        t * (cutoffPc P m A y - cutoffPc P m A x_z) +
          (-2 * t * inner ℝ (z - x_z) (y - x_z) + t ^ 2 * ‖y - x_z‖ ^ 2) / (2 * ℓ) := by
      rw [real_inner_smul_left]; field_simp [hℓ.ne']; ring
    rw [← hdiv_t] at hcomb
    have := nonneg_of_mul_nonneg_right hcomb ht0
    linarith only [this]
  by_contra hlt; push Not at hlt
  set gap := cutoffPc P m A x_z + inner ℝ (ℓ⁻¹ • (z - x_z)) (y - x_z) - cutoffPc P m A y
  have hgap : 0 < gap := by dsimp [gap]; linarith
  let t : ℝ := min 1 (ℓ * gap / (‖y - x_z‖ ^ 2 + 1))
  have ht0 : 0 < t := lt_min zero_lt_one (by positivity)
  have ht1 : t ≤ 1 := min_le_left _ _
  have ht_le : t ≤ ℓ * gap / (‖y - x_z‖ ^ 2 + 1) := min_le_right _ _
  have hstep := hfor_t t ht0 ht1
  have htiny : (t / (2 * ℓ)) * ‖y - x_z‖ ^ 2 ≤ gap / 2 := by
    have h1 : t * ‖y - x_z‖ ^ 2 ≤ (ℓ * gap / (‖y - x_z‖ ^ 2 + 1)) * ‖y - x_z‖ ^ 2 :=
      mul_le_mul_of_nonneg_right ht_le (sq_nonneg _)
    have h2 : (ℓ * gap / (‖y - x_z‖ ^ 2 + 1)) * ‖y - x_z‖ ^ 2 ≤ ℓ * gap := by
      rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity : (0 : ℝ) < ‖y - x_z‖ ^ 2 + 1)]
      nlinarith [sq_nonneg ‖y - x_z‖, mul_pos hℓ hgap]
    have heq : (t / (2 * ℓ)) * ‖y - x_z‖ ^ 2 = (t * ‖y - x_z‖ ^ 2) / (2 * ℓ) := by ring
    rw [heq, div_le_iff₀ (by positivity : 0 < 2 * ℓ)]
    linarith only [h1, h2]
  dsimp only [gap] at htiny
  linarith only [hstep, htiny, hgap]

/-- Exact Fréchet derivative, gradient identity, norm bound, and `(1/ℓ)`-Lipschitz gradient of `Q`. -/
theorem cutoffQ_fderiv_and_lipschitz (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) :
    (∀ z, HasFDerivAt (cutoffQ P m A) (innerSL ℝ ((cutoffEll P)⁻¹ • (z - cutoffProx P m A z))) z) ∧
    (∀ z, cutoffQGrad P m A z = (cutoffEll P)⁻¹ • (z - cutoffProx P m A z)) ∧
    (∀ z, ‖cutoffQGrad P m A z‖ ≤ cutoffKp P) ∧
    (∀ z v, ‖cutoffQGrad P m A z - cutoffQGrad P m A v‖ ≤ (cutoffEll P)⁻¹ * ‖z - v‖) ∧
    ConvexOn ℝ Set.univ (cutoffQ P m A) := by
  set ℓ := cutoffEll P
  have hℓ := cutoffEll_pos P
  -- Upper and lower quadratic sandwich for `Q(v) - Q(z)`:
  have hupper : ∀ z v, cutoffQ P m A v ≤
      cutoffQ P m A z + inner ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)) (v - z) + ‖v - z‖ ^ 2 / (2 * ℓ) := fun z v => by
    have ⟨hQz, _⟩ := (Classical.choose_spec (cutoffQ_minimizer_spec P m A z)).1
    have ⟨hQv, hmin_v⟩ := (Classical.choose_spec (cutoffQ_minimizer_spec P m A v)).1
    have h1 := hmin_v (cutoffProx P m A z)
    rw [← hQv] at h1
    have hsq : ‖v - cutoffProx P m A z‖ ^ 2 =
        ‖z - cutoffProx P m A z‖ ^ 2 + 2 * inner ℝ (z - cutoffProx P m A z) (v - z) + ‖v - z‖ ^ 2 := by
      have heq : v - cutoffProx P m A z = (z - cutoffProx P m A z) + (v - z) := by abel
      rw [heq, norm_add_sq_real]
    rw [hsq] at h1
    have hdiv : (‖z - cutoffProx P m A z‖ ^ 2 + 2 * inner ℝ (z - cutoffProx P m A z) (v - z) + ‖v - z‖ ^ 2) / (2 * ℓ) =
        ‖z - cutoffProx P m A z‖ ^ 2 / (2 * ℓ) + inner ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)) (v - z) + ‖v - z‖ ^ 2 / (2 * ℓ) := by
      rw [real_inner_smul_left]; field_simp [hℓ.ne']
    change cutoffQ P m A z = cutoffPc P m A (cutoffProx P m A z) + ‖z - cutoffProx P m A z‖ ^ 2 / (2 * ℓ) at hQz
    change cutoffQ P m A v ≤ cutoffPc P m A (cutoffProx P m A z) +
      (‖z - cutoffProx P m A z‖ ^ 2 + 2 * inner ℝ (z - cutoffProx P m A z) (v - z) + ‖v - z‖ ^ 2) / (2 * ℓ) at h1
    linarith only [hQz, h1, hdiv]
  have hlower : ∀ z v, cutoffQ P m A z + inner ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)) (v - z) ≤
      cutoffQ P m A v := fun z v => by
    set xz := cutoffProx P m A z
    set xv := cutoffProx P m A v
    have ⟨hQz, _⟩ := (Classical.choose_spec (cutoffQ_minimizer_spec P m A z)).1
    have ⟨hQv, _⟩ := (Classical.choose_spec (cutoffQ_minimizer_spec P m A v)).1
    have hsub : cutoffPc P m A xz + inner ℝ (ℓ⁻¹ • (z - xz)) (xv - xz) ≤ cutoffPc P m A xv :=
      cutoffProx_subgrad P m A z xv
    have hsq : 0 ≤ ‖(v - xv) - (z - xz)‖ ^ 2 / (2 * ℓ) := by positivity
    have hexp : ‖v - xv‖ ^ 2 - ‖z - xz‖ ^ 2 - 2 * inner ℝ (z - xz) ((v - z) - (xv - xz)) =
        ‖(v - xv) - (z - xz)‖ ^ 2 := by
      have h1 : (v - z) - (xv - xz) = (v - xv) - (z - xz) := by abel
      rw [h1, inner_sub_right, real_inner_self_eq_norm_sq, norm_sub_sq_real (v - xv) (z - xz),
        real_inner_comm (v - xv) (z - xz)]
      ring
    have hcomb : ‖z - xz‖ ^ 2 / (2 * ℓ) + inner ℝ (ℓ⁻¹ • (z - xz)) (v - z) ≤
        inner ℝ (ℓ⁻¹ • (z - xz)) (xv - xz) + ‖v - xv‖ ^ 2 / (2 * ℓ) := by
      rw [real_inner_smul_left, real_inner_smul_left]
      have : (‖v - xv‖ ^ 2 - ‖z - xz‖ ^ 2 - 2 * inner ℝ (z - xz) ((v - z) - (xv - xz))) / (2 * ℓ) =
          (inner ℝ (z - xz) (xv - xz) * ℓ⁻¹ + ‖v - xv‖ ^ 2 / (2 * ℓ)) -
            (‖z - xz‖ ^ 2 / (2 * ℓ) + inner ℝ (z - xz) (v - z) * ℓ⁻¹) := by
        rw [inner_sub_right]; field_simp [hℓ.ne']; ring
      rw [hexp] at this
      have hsub1 : inner ℝ (z - xz) (xv - xz) * ℓ⁻¹ = ℓ⁻¹ * inner ℝ (z - xz) (xv - xz) := mul_comm _ _
      have hsub2 : inner ℝ (z - xz) (v - z) * ℓ⁻¹ = ℓ⁻¹ * inner ℝ (z - xz) (v - z) := mul_comm _ _
      linarith only [hsq, this, hsub1, hsub2]
    change cutoffQ P m A z = cutoffPc P m A xz + ‖z - xz‖ ^ 2 / (2 * ℓ) at hQz
    change cutoffQ P m A v = cutoffPc P m A xv + ‖v - xv‖ ^ 2 / (2 * ℓ) at hQv
    linarith only [hQz, hQv, hsub, hcomb]
  have hfderiv : ∀ z, HasFDerivAt (cutoffQ P m A) (innerSL ℝ (ℓ⁻¹ • (z - cutoffProx P m A z))) z := fun z => by
    rw [hasFDerivAt_iff_isLittleO_nhds_zero]
    refine Asymptotics.IsLittleO.of_bound fun c hc => ?_
    filter_upwards [Metric.ball_mem_nhds (0 : EuclideanSpace ℝ (Fin d)) (show 0 < 2 * ℓ * c by positivity)] with h hh
    have hhlt : ‖h‖ < 2 * ℓ * c := by simpa [Metric.mem_ball, dist_zero_right] using hh
    have hu := hupper z (z + h)
    have hl := hlower z (z + h)
    simp only [add_sub_cancel_left] at hu hl
    rw [innerSL_apply_apply, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
    have hle : cutoffQ P m A (z + h) - cutoffQ P m A z - inner ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)) h ≤ ‖h‖ ^ 2 / (2 * ℓ) := by linarith
    have h2 : ‖h‖ ^ 2 / (2 * ℓ) ≤ c * ‖h‖ := by
      rw [div_le_iff₀ (by positivity)]; nlinarith [norm_nonneg h]
    linarith only [hle, h2]
  have hgrad_eq : ∀ z, cutoffQGrad P m A z = ℓ⁻¹ • (z - cutoffProx P m A z) := fun z => by
    ext i
    unfold cutoffQGrad
    change limUnder atTop (fun n : ℕ => ((n : ℝ) + 1) *
        (cutoffQ P m A (z + (((n : ℝ) + 1)⁻¹) • EuclideanSpace.single i (1 : ℝ)) - cutoffQ P m A z)) = _
    have hfd := hfderiv z
    have hdir : HasDerivAt (fun t : ℝ => cutoffQ P m A (z + t • EuclideanSpace.single i (1 : ℝ)))
        (inner ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)) (EuclideanSpace.single i (1 : ℝ))) 0 := by
      have hfd' : HasFDerivAt (cutoffQ P m A) (innerSL ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)))
          ((fun t : ℝ => z + t • EuclideanSpace.single i (1 : ℝ)) 0) := by simpa using hfd
      have hc := hfd'.comp_hasDerivAt (0 : ℝ) (hasDerivAt_line z (EuclideanSpace.single i (1 : ℝ)) 0)
      exact hc.congr_deriv (by rw [innerSL_apply_apply])
    have htend : Tendsto (fun n : ℕ => ((n : ℝ) + 1) *
        (cutoffQ P m A (z + (((n : ℝ) + 1)⁻¹) • EuclideanSpace.single i (1 : ℝ)) - cutoffQ P m A z))
        atTop (nhds (inner ℝ (ℓ⁻¹ • (z - cutoffProx P m A z)) (EuclideanSpace.single i (1 : ℝ)))) := by
      have h1 := hdir.tendsto_slope_zero_right
      have hinv : Tendsto (fun n : ℕ => ((n : ℝ) + 1)⁻¹) atTop (nhdsWithin 0 (Set.Ioi 0)) :=
        tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
          (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds))
          (Filter.Eventually.of_forall fun n => show (0 : ℝ) < ((n : ℝ) + 1)⁻¹ by positivity)
      refine (h1.comp hinv).congr fun n => ?_
      simp [Function.comp_apply, smul_eq_mul, inv_inv]
    rw [htend.limUnder_eq, EuclideanSpace.inner_single_right]; simp
  have hnorm : ∀ z, ‖cutoffQGrad P m A z‖ ≤ cutoffKp P := fun z => by
    rw [hgrad_eq z]
    set g := ℓ⁻¹ • (z - cutoffProx P m A z)
    by_cases hg : g = 0
    · simp [hg, (cutoffKp_pos P).le]
    · have hsub := cutoffProx_subgrad P m A z (cutoffProx P m A z + g)
      simp only [add_sub_cancel_left] at hsub
      have hlip := (abs_le.mp (cutoffPc_lipschitz P m A (cutoffProx P m A z + g) (cutoffProx P m A z))).2
      simp only [add_sub_cancel_left] at hlip
      have hsq : ‖g‖ ^ 2 ≤ cutoffKp P * ‖g‖ := by
        have : inner ℝ g g = ‖g‖ ^ 2 := real_inner_self_eq_norm_sq g
        linarith only [hsub, hlip, this]
      have hgpos : 0 < ‖g‖ := norm_pos_iff.mpr hg
      nlinarith
  have hlip_g : ∀ z v, ‖cutoffQGrad P m A z - cutoffQGrad P m A v‖ ≤ ℓ⁻¹ * ‖z - v‖ := fun z v => by
    rw [hgrad_eq z, hgrad_eq v]
    set xz := cutoffProx P m A z
    set xv := cutoffProx P m A v
    have h1 := cutoffProx_subgrad P m A z xv
    have h2 := cutoffProx_subgrad P m A v xz
    have hmon : 0 ≤ inner ℝ ((z - xz) - (v - xv)) (xz - xv) := by
      have hsum : 0 ≤ inner ℝ (ℓ⁻¹ • (z - xz)) (xz - xv) - inner ℝ (ℓ⁻¹ • (v - xv)) (xz - xv) := by
        have h1' : inner ℝ (ℓ⁻¹ • (z - xz)) (xv - xz) = -inner ℝ (ℓ⁻¹ • (z - xz)) (xz - xv) := by
          rw [← inner_neg_right, neg_sub]
        linarith only [h1, h2, h1']
      rw [real_inner_smul_left, real_inner_smul_left, ← mul_sub, ← inner_sub_left] at hsum
      exact nonneg_of_mul_nonneg_right hsum (inv_pos.mpr hℓ)
    have hsq : ‖(z - xz) - (v - xv)‖ ^ 2 ≤ ‖z - v‖ ^ 2 := by
      have hsplit : z - v = ((z - xz) - (v - xv)) + (xz - xv) := by abel
      rw [hsplit, norm_add_sq_real]
      nlinarith [sq_nonneg ‖xz - xv‖, hmon]
    have hle : ‖(z - xz) - (v - xv)‖ ≤ ‖z - v‖ := by
      have := Real.sqrt_le_sqrt hsq
      rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (norm_nonneg _)] at this
    rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hℓ)]
    exact mul_le_mul_of_nonneg_left hle (inv_pos.mpr hℓ).le
  have hconv : ConvexOn ℝ Set.univ (cutoffQ P m A) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    set w := a • x + b • y
    have h1 := hlower w x
    have h2 := hlower w y
    have hlin : a * inner ℝ (ℓ⁻¹ • (w - cutoffProx P m A w)) (x - w) +
        b * inner ℝ (ℓ⁻¹ • (w - cutoffProx P m A w)) (y - w) = 0 := by
      rw [← real_inner_smul_right, ← real_inner_smul_right, ← inner_add_right]
      have h0 : a • (x - w) + b • (y - w) = 0 := by
        rw [smul_sub, smul_sub, ← add_sub_add_comm, ← add_smul, hab, one_smul]
        dsimp [w]; exact sub_self _
      rw [h0, inner_zero_right]
    have hsum : (a + b) * cutoffQ P m A w ≤ a * cutoffQ P m A x + b * cutoffQ P m A y := by
      have := add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
      linarith only [this, hlin]
    simp only [smul_eq_mul]; rwa [hab, one_mul] at hsum
  exact ⟨hfderiv, hgrad_eq, hnorm, hlip_g, hconv⟩

lemma hasFDerivAt_cutoffBc (P : StageParams d) (m : EuclideanSpace ℝ (Fin d))
    (A : Matrix (Fin d) (Fin d) ℝ) (z : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (cutoffBc P m A) (innerSL ℝ (cutoffBcGrad P m A z)) z := by
  have ⟨hfd, hgeq, _, _, _⟩ := cutoffQ_fderiv_and_lipschitz P m A
  have h1 := ((hfd z).const_mul 2).sub (hasFDerivAt_const (4 : ℝ) z)
  refine h1.congr_fderiv ?_
  ext v; unfold cutoffBcGrad; rw [hgeq z]
  simp only [smul_apply, sub_zero, innerSL_apply_apply, real_inner_smul_left, smul_eq_mul]

/-- Unconditional joint measurability of `(m, A, z) ↦ cutoffPc`, `cutoffQ`, `cutoffQGrad`, `cutoffBc`, `cutoffBcGrad`! -/
lemma measurable_cutoffPc_joint (P : StageParams d) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffPc P q.1 q.2.1 q.2.2) := by
  refine Measurable.iSup fun r => ?_
  cases r with
  | none => exact measurable_const
  | some q =>
      dsimp [cutoffPlane]
      have hproj : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
          (p.1, p.2.1, ratVec q)) :=
        measurable_fst.prodMk ((measurable_fst.comp measurable_snd).prodMk measurable_const)
      have hp := (measurable_scaledP_joint P (fineSigma P)).comp hproj
      dsimp only [Function.comp_def] at hp
      have hg := (measurable_scaledPGrad_joint P (fineSigma P)).comp hproj
      dsimp only [Function.comp_def] at hg
      have hcond : MeasurableSet {p : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) |
          scaledP P p.1 p.2.1 (fineSigma P) (ratVec q) ≤ 8 ∧ ‖scaledPGrad P p.1 p.2.1 (fineSigma P) (ratVec q)‖ ≤ cutoffKp P} :=
        (measurableSet_le hp measurable_const).inter (measurableSet_le (continuous_norm.measurable.comp hg) measurable_const)
      have hinner : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
          inner ℝ (scaledPGrad P p.1 p.2.1 (fineSigma P) (ratVec q)) (p.2.2 - ratVec q)) :=
        (continuous_inner.measurable.comp (hg.prodMk ((measurable_snd.comp measurable_snd).sub measurable_const)))
      exact Measurable.ite hcond (measurable_const.max (hp.add hinner)) measurable_const

lemma measurable_cutoffQ_joint (P : StageParams d) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffQ P q.1 q.2.1 q.2.2) := by
  refine Measurable.iInf fun r => ?_
  have hpc : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffPc P p.1 p.2.1 (ratVec r)) :=
    (measurable_cutoffPc_joint P).comp (measurable_fst.prodMk ((measurable_fst.comp measurable_snd).prodMk measurable_const))
  have hsq : Measurable (fun p : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      ‖p.2.2 - ratVec r‖ ^ 2 / (2 * cutoffEll P)) :=
    ((((measurable_snd.comp measurable_snd).sub measurable_const).norm.pow_const 2).div_const _)
  exact hpc.add hsq

lemma measurable_cutoffQGrad_joint (P : StageParams d) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffQGrad P q.1 q.2.1 q.2.2) := by
  have hcoord : ∀ i : Fin d, Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffQGrad P q.1 q.2.1 q.2.2 i) := fun i => by
    let F : ℕ → EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) → ℝ :=
      fun n q => ((n : ℝ) + 1) * (cutoffQ P q.1 q.2.1 (q.2.2 + (((n : ℝ) + 1)⁻¹) • EuclideanSpace.single i (1 : ℝ)) -
        cutoffQ P q.1 q.2.1 q.2.2)
    have hF_meas : ∀ n, Measurable (F n) := fun n =>
      (((measurable_cutoffQ_joint P).comp (measurable_fst.prodMk
          ((measurable_fst.comp measurable_snd).prodMk ((measurable_snd.comp measurable_snd).add measurable_const)))).sub
          (measurable_cutoffQ_joint P)).const_mul ((n : ℝ) + 1)
    have hF_lim : ∀ q, Tendsto (fun n => F n q) atTop (nhds (cutoffQGrad P q.1 q.2.1 q.2.2 i)) := fun q => by
      have ⟨hfd, hgeq, _, _, _⟩ := cutoffQ_fderiv_and_lipschitz P q.1 q.2.1
      rw [hgeq q.2.2]
      have hdir : HasDerivAt (fun t : ℝ => cutoffQ P q.1 q.2.1 (q.2.2 + t • EuclideanSpace.single i (1 : ℝ)))
          (((cutoffEll P)⁻¹ • (q.2.2 - cutoffProx P q.1 q.2.1 q.2.2)) i) 0 := by
        have hfd' : HasFDerivAt (cutoffQ P q.1 q.2.1)
            (innerSL ℝ ((cutoffEll P)⁻¹ • (q.2.2 - cutoffProx P q.1 q.2.1 q.2.2)))
            ((fun t : ℝ => q.2.2 + t • EuclideanSpace.single i (1 : ℝ)) 0) := by simpa using hfd q.2.2
        have hc := hfd'.comp_hasDerivAt (0 : ℝ) (hasDerivAt_line q.2.2 (EuclideanSpace.single i (1 : ℝ)) 0)
        exact hc.congr_deriv (by simp [innerSL_apply_apply, EuclideanSpace.inner_single_right])
      have hinv : Tendsto (fun n : ℕ => ((n : ℝ) + 1)⁻¹) atTop (nhdsWithin 0 (Set.Ioi 0)) :=
        tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
          (tendsto_inv_atTop_zero.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds))
          (Filter.Eventually.of_forall fun n => show (0 : ℝ) < ((n : ℝ) + 1)⁻¹ by positivity)
      refine (hdir.tendsto_slope_zero_right.comp hinv).congr fun n => ?_
      simp [F, Function.comp_apply, smul_eq_mul, inv_inv]
    exact measurable_of_tendsto_metrizable hF_meas (tendsto_pi_nhds.mpr hF_lim)
  have hvec : (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffQGrad P q.1 q.2.1 q.2.2) =
      (EuclideanSpace.equiv (Fin d) ℝ).symm ∘ fun q i => cutoffQGrad P q.1 q.2.1 q.2.2 i :=
    funext fun q => by ext i; simp
  rw [hvec]
  exact (EuclideanSpace.equiv (Fin d) ℝ).symm.continuous.measurable.comp (measurable_pi_iff.mpr hcoord)

lemma measurable_cutoffBc_joint (P : StageParams d) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffBc P q.1 q.2.1 q.2.2) :=
  ((measurable_cutoffQ_joint P).const_mul 2).sub measurable_const

lemma measurable_cutoffBcGrad_joint (P : StageParams d) :
    Measurable (fun q : EuclideanSpace ℝ (Fin d) × Matrix (Fin d) (Fin d) ℝ × EuclideanSpace ℝ (Fin d) =>
      cutoffBcGrad P q.1 q.2.1 q.2.2) :=
  (continuous_const_smul (2 : ℝ)).measurable.comp (measurable_cutoffQGrad_joint P)

end MoreauEnvelope

/-! ### Part 3: Majority Blend `b(s)`, `w_0(s)`, `ρ(s)` -/

section MajorityBlend

variable {d : ℕ}

/-- Half-width `M_0 = 100 L` for the majority blend (`main.tex` line 1417). -/
noncomputable def majScale (P : StageParams d) : ℝ := 100 * P.L

/-- Half-index `r_0 = ⌈L⁶ / 2⌉` so `m_0 = 2 r_0 + 1` is an odd integer `≥ L⁶`. -/
noncomputable def majHalf (P : StageParams d) : ℕ := Nat.ceil (P.L ^ 6 / 2)

/-- Odd trial count `m_0 = 2 r_0 + 1` for the majority blend (`main.tex` line 1417). -/
noncomputable abbrev majM0 (P : StageParams d) : ℕ := 2 * majHalf P + 1

lemma majScale_pos (P : StageParams d) : 0 < majScale P := mul_pos (by norm_num) P.L_pos

lemma majHalf_ge (P : StageParams d) : P.L ^ 6 / 2 ≤ (majHalf P : ℝ) := Nat.le_ceil _

lemma majM0_ge (P : StageParams d) : P.L ^ 6 ≤ (majM0 P : ℝ) := by
  have h := majHalf_ge P
  have : (majM0 P : ℝ) = 2 * (majHalf P : ℝ) + 1 := by unfold majM0; push_cast; ring
  linarith

lemma majM0_le (P : StageParams d) : (majM0 P : ℝ) ≤ P.L ^ 6 + 3 := by
  have h1 : (majHalf P : ℝ) < P.L ^ 6 / 2 + 1 := Nat.ceil_lt_add_one (by positivity)
  have heq : (majM0 P : ℝ) = 2 * (majHalf P : ℝ) + 1 := by unfold majM0; push_cast; ring
  linarith

lemma majM0_le_two_pow (P : StageParams d) : (majM0 P : ℝ) ≤ 4 * P.L ^ 6 := by
  have h1 := majM0_le P
  have hL6 : (1 : ℝ) ≤ P.L ^ 6 := one_le_pow₀ P.L_ge_one
  linarith

/-- Binomial strict-majority tail probability `b_r(q) = ∑_{k=r+1}^{2r+1} C(2r+1, k) q^k (1-q)^{2r+1-k}`. -/
noncomputable def majPoly (r : ℕ) (q : ℝ) : ℝ :=
  ∑ k ∈ Finset.Icc (r + 1) (2 * r + 1),
    (Nat.choose (2 * r + 1) k : ℝ) * (q ^ k * (1 - q) ^ (2 * r + 1 - k))

/-- Exact telescoping derivative of `majPoly r`:
`d/dq majPoly r q = (2r + 1) * C(2r, r) * (q (1 - q))^r`. -/
lemma hasDerivAt_majPoly (r : ℕ) (q : ℝ) :
    HasDerivAt (majPoly r) ((2 * r + 1 : ℝ) * (Nat.choose (2 * r) r : ℝ) * (q * (1 - q)) ^ r) q := by
  let m := 2 * r + 1
  -- Termwise derivative:
  have hterm : ∀ k ∈ Finset.Icc (r + 1) m,
      HasDerivAt (fun x : ℝ => (Nat.choose m k : ℝ) * (x ^ k * (1 - x) ^ (m - k)))
        ((Nat.choose m k : ℝ) * ((k : ℝ) * q ^ (k - 1) * (1 - q) ^ (m - k) -
          (m - k : ℕ) * q ^ k * (1 - q) ^ (m - k - 1))) q := fun k _ => by
    have h1 : HasDerivAt (fun x : ℝ => x ^ k) ((k : ℝ) * q ^ (k - 1)) q := hasDerivAt_pow k q
    have h2 : HasDerivAt (fun x : ℝ => (1 - x) ^ (m - k))
        ((m - k : ℕ) * (1 - q) ^ (m - k - 1) * (-1)) q := by
      have hlin : HasDerivAt (fun x : ℝ => 1 - x) (-1 : ℝ) q := by
        simpa using (hasDerivAt_id q).const_sub (1 : ℝ)
      have hc := (hasDerivAt_pow (m - k) (1 - q)).comp q hlin
      exact hc
    have hprod := (h1.mul h2).const_mul (Nat.choose m k : ℝ)
    refine hprod.congr_deriv ?_
    ring
  have hsum_raw := HasDerivAt.sum hterm
  have hsum_eq : (∑ k ∈ Finset.Icc (r + 1) m, fun x : ℝ => (Nat.choose m k : ℝ) * (x ^ k * (1 - x) ^ (m - k))) = majPoly r :=
    funext fun x => by simp [majPoly, Finset.sum_apply, m]
  rw [hsum_eq] at hsum_raw
  have hsum := hsum_raw
  -- Telescope! Define `A j = m * C(2r, j) * q^j * (1-q)^{2r - j}` for `j ∈ {r, ..., 2r + 1}` (with `C(2r, 2r+1) = 0`)!
  let A : ℕ → ℝ := fun j => (m : ℝ) * (Nat.choose (2 * r) j : ℝ) * q ^ j * (1 - q) ^ (2 * r - j)
  have hterm_eq : ∀ k ∈ Finset.Icc (r + 1) m,
      (Nat.choose m k : ℝ) * ((k : ℝ) * q ^ (k - 1) * (1 - q) ^ (m - k) -
        (m - k : ℕ) * q ^ k * (1 - q) ^ (m - k - 1)) = A (k - 1) - A k := fun k hk => by
    have hk1 : r + 1 ≤ k := (Finset.mem_Icc.mp hk).1
    have hkm : k ≤ 2 * r + 1 := (Finset.mem_Icc.mp hk).2
    have hbin1 : k * Nat.choose (2 * r + 1) k = (2 * r + 1) * Nat.choose (2 * r) (k - 1) := by
      have h := Nat.add_one_mul_choose_eq (2 * r) (k - 1)
      have hk_eq : k - 1 + 1 = k := by omega
      rw [hk_eq] at h; linarith
    have hbin1_r : (Nat.choose m k : ℝ) * (k : ℝ) = (m : ℝ) * (Nat.choose (2 * r) (k - 1) : ℝ) := by
      have : (k * Nat.choose (2 * r + 1) k : ℝ) = ((2 * r + 1) * Nat.choose (2 * r) (k - 1) : ℝ) := by exact_mod_cast hbin1
      dsimp [m]; push_cast at this ⊢; linarith
    have hexp1 : m - k = 2 * r - (k - 1) := by dsimp [m]; omega
    have hfirst : (Nat.choose m k : ℝ) * ((k : ℝ) * q ^ (k - 1) * (1 - q) ^ (m - k)) = A (k - 1) := by
      dsimp [A]; rw [← hexp1]
      have : (Nat.choose m k : ℝ) * ((k : ℝ) * q ^ (k - 1) * (1 - q) ^ (m - k)) =
          ((Nat.choose m k : ℝ) * (k : ℝ)) * q ^ (k - 1) * (1 - q) ^ (m - k) := by ring
      rw [this, hbin1_r]
    have hsecond : (Nat.choose m k : ℝ) * ((m - k : ℕ) * q ^ k * (1 - q) ^ (m - k - 1)) = A k := by
      by_cases hkeq : k = 2 * r + 1
      · subst hkeq
        have hch0 : Nat.choose (2 * r) (2 * r + 1) = 0 := Nat.choose_eq_zero_of_lt (by omega)
        dsimp [A, m]; simp
      · have hk_le : k ≤ 2 * r := by omega
        have hbin2 : (2 * r + 1 - k) * Nat.choose (2 * r + 1) k = (2 * r + 1) * Nat.choose (2 * r) k := by
          have h1 := Nat.choose_succ_right_eq (2 * r + 1) k
          have h2 := Nat.add_one_mul_choose_eq (2 * r) k
          linarith
        have hbin2_r : (Nat.choose m k : ℝ) * ((m - k : ℕ) : ℝ) = (m : ℝ) * (Nat.choose (2 * r) k : ℝ) := by
          have hcast : (((2 * r + 1 - k : ℕ) : ℝ) * (Nat.choose (2 * r + 1) k : ℝ)) =
              ((2 * r + 1 : ℕ) : ℝ) * (Nat.choose (2 * r) k : ℝ) := by exact_mod_cast hbin2
          dsimp [m]; linarith only [hcast]
        have hexp2 : m - k - 1 = 2 * r - k := by dsimp [m]; omega
        dsimp [A]; rw [← hexp2]
        have : (Nat.choose m k : ℝ) * ((m - k : ℕ) * q ^ k * (1 - q) ^ (m - k - 1)) =
            ((Nat.choose m k : ℝ) * ((m - k : ℕ) : ℝ)) * q ^ k * (1 - q) ^ (m - k - 1) := by ring
        rw [this, hbin2_r]
    rw [mul_sub, hfirst, hsecond]
  refine hsum.congr_deriv ?_
  rw [Finset.sum_congr rfl hterm_eq]
  -- Telescope `∑ k ∈ Icc (r+1) (2r+1), (A (k-1) - A k) = A r - A (2r+1) = A r`!
  have htel : ∀ n : ℕ, ∑ j ∈ Finset.range n, (A (r + j) - A (r + j + 1)) = A r - A (r + n) := by
    intro n; induction n with
    | zero => simp
    | succ n ih => rw [Finset.sum_range_succ, ih, show r + (n + 1) = r + n + 1 by omega]; ring
  have hreindex : ∑ k ∈ Finset.Icc (r + 1) m, (A (k - 1) - A k) =
      ∑ j ∈ Finset.range (r + 1), (A (r + j) - A (r + j + 1)) := by
    refine Finset.sum_nbij (fun k => k - (r + 1)) ?_ ?_ ?_ ?_
    · intro k hk; rw [Finset.mem_range]; have := Finset.mem_Icc.mp hk; dsimp [m] at this; omega
    · intro k₁ hk₁ k₂ hk₂ heq
      simp only [Finset.mem_coe, Finset.mem_Icc] at hk₁ hk₂
      dsimp only at heq; omega
    · intro j hj; simp only [Finset.mem_coe, Finset.mem_range] at hj
      exact ⟨r + 1 + j, Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨by omega, by dsimp [m]; omega⟩), by dsimp only; omega⟩
    · intro k hk; have := Finset.mem_Icc.mp hk
      have h1 : r + (k - (r + 1)) = k - 1 := by omega
      have h2 : r + (k - (r + 1)) + 1 = k := by omega
      rw [h2, h1]
  rw [hreindex, htel (r + 1)]
  have htop : A (r + (r + 1)) = 0 := by
    dsimp [A]
    have hch0 : Nat.choose (2 * r) (r + (r + 1)) = 0 := Nat.choose_eq_zero_of_lt (by omega)
    simp [hch0]
  rw [htop, sub_zero]
  dsimp [A, m]
  have hsub : 2 * r - r = r := by omega
  rw [hsub, mul_pow]; push_cast; ring

lemma majPoly_symm (r : ℕ) (q : ℝ) : majPoly r (1 - q) = 1 - majPoly r q := by
  let m := 2 * r + 1
  have hbinom : ∑ k ∈ Finset.range (m + 1),
      (Nat.choose m k : ℝ) * (q ^ k * (1 - q) ^ (m - k)) = 1 := by
    have h := add_pow q (1 - q) m
    rw [add_sub_cancel, one_pow] at h
    exact (Finset.sum_congr rfl fun k _ => by ring).trans h.symm
  have hsplit : Finset.range (m + 1) = Finset.Icc 0 r ∪ Finset.Icc (r + 1) m := by
    ext k; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Icc]; dsimp [m]; omega
  have hdisj : Disjoint (Finset.Icc 0 r) (Finset.Icc (r + 1) m) := by
    rw [Finset.disjoint_left]; intro k h1 h2; simp only [Finset.mem_Icc] at h1 h2; omega
  rw [hsplit, Finset.sum_union hdisj] at hbinom
  have hlow : majPoly r (1 - q) =
      ∑ k ∈ Finset.Icc 0 r, (Nat.choose m k : ℝ) * (q ^ k * (1 - q) ^ (m - k)) := by
    unfold majPoly
    refine Finset.sum_nbij (fun k => m - k) ?_ ?_ ?_ ?_
    · intro k hk; simp only [Finset.mem_Icc] at hk ⊢; dsimp [m] at hk ⊢; omega
    · intro k₁ hk₁ k₂ hk₂ heq; simp only [Finset.mem_coe, Finset.mem_Icc] at hk₁ hk₂; dsimp only at heq; omega
    · intro j hj; simp only [Finset.mem_coe, Finset.mem_Icc] at hj
      exact ⟨m - j, Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨by dsimp [m]; omega, by dsimp [m]; omega⟩), by dsimp [m]; omega⟩
    · intro k hk; simp only [Finset.mem_Icc] at hk
      have hkm : k ≤ m := hk.2
      rw [Nat.choose_symm hkm]
      have h1 : m - (m - k) = k := by omega
      rw [h1, sub_sub_cancel]; ring
  have hhi : majPoly r q = ∑ k ∈ Finset.Icc (r + 1) m, (Nat.choose m k : ℝ) * (q ^ k * (1 - q) ^ (m - k)) := rfl
  linarith only [hbinom, hlow, hhi]

/-- Elementary binomial tail: for `0 ≤ q ≤ 1/2`, `majPoly r q ≤ (4 q (1 - q))^r`. -/
lemma majPoly_le_pow (r : ℕ) {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q ≤ 1 / 2) :
    majPoly r q ≤ (4 * q * (1 - q)) ^ r := by
  let m := 2 * r + 1
  have h1q : 1 / 2 ≤ 1 - q := by linarith
  have h1q_pos : 0 < 1 - q := by linarith
  have hq_le : q ≤ 1 - q := by linarith
  have hterm : ∀ k ∈ Finset.Icc (r + 1) m,
      q ^ k * (1 - q) ^ (m - k) ≤ q ^ r * (1 - q) ^ r := fun k hk => by
    have hk1 : r + 1 ≤ k := (Finset.mem_Icc.mp hk).1
    have hkm : k ≤ m := (Finset.mem_Icc.mp hk).2
    have hsplit : q ^ k * (1 - q) ^ (m - k) = q ^ r * (1 - q) ^ (m - k) * q ^ (k - r) := by
      rw [mul_right_comm, ← pow_add, Nat.add_sub_cancel' (by omega)]
    rw [hsplit]
    have hpow : q ^ (k - r) ≤ (1 - q) ^ (k - r) := pow_le_pow_left₀ hq0 hq_le (k - r)
    have hle1 : q ^ r * (1 - q) ^ (m - k) * q ^ (k - r) ≤ q ^ r * (1 - q) ^ (r + 1) := by
      calc q ^ r * (1 - q) ^ (m - k) * q ^ (k - r)
          ≤ q ^ r * (1 - q) ^ (m - k) * (1 - q) ^ (k - r) := mul_le_mul_of_nonneg_left hpow (by positivity)
        _ = q ^ r * ((1 - q) ^ (m - k) * (1 - q) ^ (k - r)) := mul_assoc _ _ _
        _ = q ^ r * (1 - q) ^ (r + 1) := by rw [← pow_add]; congr 2; dsimp [m]; omega
    have hsub1 : (1 - q) ^ (r + 1) ≤ (1 - q) ^ r := by
      rw [pow_succ]; exact mul_le_of_le_one_right (by positivity) (by linarith)
    exact le_trans hle1 (mul_le_mul_of_nonneg_left hsub1 (by positivity))
  have hsum_ch : (∑ k ∈ Finset.Icc (r + 1) m, (Nat.choose m k : ℝ)) ≤ (4 : ℝ) ^ r := by
    have htot : ∑ k ∈ Finset.range (m + 1), (Nat.choose m k : ℝ) = (2 : ℝ) ^ m := by
      have h := Nat.sum_range_choose m; exact_mod_cast h
    have hsplit : Finset.range (m + 1) = Finset.Icc 0 r ∪ Finset.Icc (r + 1) m := by
      ext k; simp only [Finset.mem_range, Finset.mem_union, Finset.mem_Icc]; dsimp [m]; omega
    have hdisj : Disjoint (Finset.Icc 0 r) (Finset.Icc (r + 1) m) := by
      rw [Finset.disjoint_left]; intro k h1 h2; simp only [Finset.mem_Icc] at h1 h2; omega
    rw [hsplit, Finset.sum_union hdisj] at htot
    have hsym : ∑ k ∈ Finset.Icc 0 r, (Nat.choose m k : ℝ) = ∑ k ∈ Finset.Icc (r + 1) m, (Nat.choose m k : ℝ) := by
      refine Finset.sum_nbij (fun k => m - k) ?_ ?_ ?_ ?_
      · intro k hk; simp only [Finset.mem_Icc] at hk ⊢; dsimp [m] at hk ⊢; omega
      · intro k₁ hk₁ k₂ hk₂ heq; simp only [Finset.mem_coe, Finset.mem_Icc] at hk₁ hk₂; dsimp only at heq; omega
      · intro j hj; simp only [Finset.mem_coe, Finset.mem_Icc] at hj
        exact ⟨m - j, Finset.mem_coe.mpr (Finset.mem_Icc.mpr ⟨by dsimp [m]; omega, by dsimp [m]; omega⟩), by dsimp [m]; omega⟩
      · intro k hk; simp only [Finset.mem_Icc] at hk; rw [Nat.choose_symm (by dsimp [m]; omega)]
    have hpow2 : (2 : ℝ) ^ m = 2 * (4 : ℝ) ^ r := by
      dsimp [m]; rw [pow_succ, pow_mul]; norm_num; ring
    linarith only [htot, hsym, hpow2]
  calc majPoly r q ≤ ∑ k ∈ Finset.Icc (r + 1) m, (Nat.choose m k : ℝ) * (q ^ r * (1 - q) ^ r) :=
        Finset.sum_le_sum fun k hk => mul_le_mul_of_nonneg_left (hterm k hk) (Nat.cast_nonneg _)
    _ = (∑ k ∈ Finset.Icc (r + 1) m, (Nat.choose m k : ℝ)) * (q ^ r * (1 - q) ^ r) := (Finset.sum_mul _ _ _).symm
    _ ≤ (4 : ℝ) ^ r * (q ^ r * (1 - q) ^ r) := mul_le_mul_of_nonneg_right hsum_ch (by positivity)
    _ = (4 * q * (1 - q)) ^ r := by rw [mul_pow, mul_pow]; ring

/-- Majority blend probability `b(s) = majPoly r_0 (1/2 + s / (2 M_0))`. -/
noncomputable def majB (P : StageParams d) (s : ℝ) : ℝ :=
  majPoly (majHalf P) (1 / 2 + s / (2 * majScale P))

lemma majB_symm (P : StageParams d) (s : ℝ) : majB P (-s) = 1 - majB P s := by
  unfold majB
  have heq : 1 / 2 + -s / (2 * majScale P) = 1 - (1 / 2 + s / (2 * majScale P)) := by ring
  rw [heq, majPoly_symm]

lemma majB_neg_one_le (P : StageParams d) :
    majB P (-1) ≤ Real.exp (-P.L ^ 4 / 40000) := by
  unfold majB
  have hM : 0 < majScale P := majScale_pos P
  have hM_ge : 100 ≤ majScale P := by unfold majScale; linarith [P.L_ge_one]
  set q := 1 / 2 + (-1 : ℝ) / (2 * majScale P)
  have hq0 : 0 ≤ q := by
    dsimp [q]; rw [show (1 / 2 : ℝ) + -1 / (2 * majScale P) = (majScale P - 1) / (2 * majScale P) by field_simp [hM.ne']; ring]
    exact div_nonneg (by linarith) (by positivity)
  have hq1 : q ≤ 1 / 2 := by
    dsimp [q]; have hpos : (0 : ℝ) < 1 / (2 * majScale P) := by positivity
    linarith only [hpos, show (-1 : ℝ) / (2 * majScale P) = -(1 / (2 * majScale P)) by ring]
  have h4q : 4 * q * (1 - q) = 1 - 1 / majScale P ^ 2 := by dsimp [q]; field_simp [hM.ne']; ring
  have h4q_nn : 0 ≤ 4 * q * (1 - q) := mul_nonneg (mul_nonneg (by norm_num) hq0) (by linarith)
  have hexp1 : 1 - 1 / majScale P ^ 2 ≤ Real.exp (-1 / majScale P ^ 2) := by
    have h := Real.add_one_le_exp (-1 / majScale P ^ 2)
    have heq : 1 - 1 / majScale P ^ 2 = -1 / majScale P ^ 2 + 1 := by ring
    linarith only [h, heq]
  calc majPoly (majHalf P) q ≤ (4 * q * (1 - q)) ^ majHalf P := majPoly_le_pow (majHalf P) hq0 hq1
    _ ≤ (Real.exp (-1 / majScale P ^ 2)) ^ majHalf P := by
        rw [h4q]; exact pow_le_pow_left₀ (by rw [← h4q]; exact h4q_nn) hexp1 _
    _ = Real.exp ((majHalf P : ℝ) * (-1 / majScale P ^ 2)) := (Real.exp_nat_mul _ _).symm
    _ ≤ Real.exp (-P.L ^ 4 / 40000) := by
        refine Real.exp_le_exp.mpr ?_
        have hr := majHalf_ge P
        have hM_eq : majScale P ^ 2 = 10000 * P.L ^ 2 := by unfold majScale; ring
        rw [hM_eq]
        have h1 : (P.L ^ 6 / 2) * (1 / (10000 * P.L ^ 2)) ≤ (majHalf P : ℝ) * (1 / (10000 * P.L ^ 2)) :=
          mul_le_mul_of_nonneg_right hr (by positivity)
        have h2 : (P.L ^ 6 / 2) * (1 / (10000 * P.L ^ 2)) = P.L ^ 4 / 20000 := by
          have hL0 := P.L_pos; field_simp [hL0.ne']; ring
        have h3 : (majHalf P : ℝ) * (-1 / (10000 * P.L ^ 2)) = -((majHalf P : ℝ) * (1 / (10000 * P.L ^ 2))) := by ring
        have hnn : 0 ≤ P.L ^ 4 / 40000 := by positivity
        linarith only [h1, h2, h3, hnn]

lemma hasDerivAt_majB_bounds (P : StageParams d) {s : ℝ} (hs : |s| ≤ majScale P) :
    ∃ D : ℝ, HasDerivAt (majB P) D s ∧ 0 ≤ D ∧ D ≤ (majM0 P : ℝ) / (2 * majScale P) := by
  have hM := majScale_pos P
  set q := 1 / 2 + s / (2 * majScale P)
  have hq0 : 0 ≤ q := by
    have h1 := (abs_le.mp hs).1
    dsimp [q]; rw [show (1 / 2 : ℝ) + s / (2 * majScale P) = (majScale P + s) / (2 * majScale P) by field_simp [hM.ne']]
    exact div_nonneg (by linarith) (by positivity)
  have hq1 : q ≤ 1 := by
    have h2 := (abs_le.mp hs).2
    dsimp [q]; rw [show (1 / 2 : ℝ) + s / (2 * majScale P) = (majScale P + s) / (2 * majScale P) by field_simp [hM.ne']]
    rw [div_le_one (by positivity)]; linarith
  have hlin : HasDerivAt (fun t : ℝ => 1 / 2 + t / (2 * majScale P)) (1 / (2 * majScale P)) s := by
    simpa using ((hasDerivAt_id s).div_const (2 * majScale P)).const_add (1 / 2 : ℝ)
  have hd := (hasDerivAt_majPoly (majHalf P) q).comp s hlin
  refine ⟨_, hd, ?_, ?_⟩
  · have : 0 ≤ q * (1 - q) := mul_nonneg hq0 (by linarith)
    positivity
  · -- `(2r+1) * C(2r, r) * (q(1-q))^r / (2 M_0) ≤ (2r+1) / (2 M_0)` because `C(2r, r) * (q(1-q))^r ≤ 4^r * (1/4)^r = 1`!
    have hq_prod : q * (1 - q) ≤ 1 / 4 := by nlinarith [sq_nonneg (q - 1 / 2)]
    have hq_nn : 0 ≤ q * (1 - q) := mul_nonneg hq0 (by linarith)
    have hch_le : (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) ≤ (4 : ℝ) ^ majHalf P := by
      have h1 : Nat.choose (2 * majHalf P) (majHalf P) ≤ ∑ k ∈ Finset.range (2 * majHalf P + 1), Nat.choose (2 * majHalf P) k :=
        Finset.single_le_sum (fun _ _ => Nat.zero_le _) (Finset.mem_range.mpr (by omega))
      rw [Nat.sum_range_choose] at h1
      have h1r : (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) ≤ (2 : ℝ) ^ (2 * majHalf P) := by exact_mod_cast h1
      rwa [pow_mul, show (2 : ℝ) ^ 2 = 4 by norm_num] at h1r
    have hprod1 : (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) * (q * (1 - q)) ^ majHalf P ≤ 1 := by
      calc (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) * (q * (1 - q)) ^ majHalf P
          ≤ (4 : ℝ) ^ majHalf P * (1 / 4 : ℝ) ^ majHalf P :=
            mul_le_mul hch_le (pow_le_pow_left₀ hq_nn hq_prod _) (by positivity) (by positivity)
        _ = (4 * (1 / 4 : ℝ)) ^ majHalf P := (mul_pow _ _ _).symm
        _ = 1 := by norm_num
    have heq_m0 : (2 * (majHalf P : ℝ) + 1) = (majM0 P : ℝ) := by unfold majM0; push_cast; ring
    rw [heq_m0]
    have hmul : (majM0 P : ℝ) * (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) * (q * (1 - q)) ^ majHalf P ≤ (majM0 P : ℝ) := by
      rw [mul_assoc]; exact mul_le_of_le_one_right (Nat.cast_nonneg _) hprod1
    calc (majM0 P : ℝ) * (Nat.choose (2 * majHalf P) (majHalf P) : ℝ) * (q * (1 - q)) ^ majHalf P * (1 / (2 * majScale P))
        ≤ (majM0 P : ℝ) * (1 / (2 * majScale P)) := mul_le_mul_of_nonneg_right hmul (by positivity)
      _ = (majM0 P : ℝ) / (2 * majScale P) := by ring

/-- Clamped smooth weight `w_0(s) = clamp_{[0, 1]}((b(s) - b(-1)) / (1 - 2 b(-1)))` extended by 0/1. -/
noncomputable def blendW0 (P : StageParams d) (s : ℝ) : ℝ :=
  if s ≤ -1 then 0
  else if 1 ≤ s then 1
  else max 0 (min 1 ((majB P s - majB P (-1)) / (1 - 2 * majB P (-1))))

/-- Convex smooth hinge `ρ(s) = ∫_{-1}^s w_0(t) dt` (`main.tex` lines 1422–1428). -/
noncomputable def blendRho (P : StageParams d) (s : ℝ) : ℝ :=
  ∫ t in (-1 : ℝ)..s, blendW0 P t

lemma majB_neg_one_lt_quarter (P : StageParams d) (hL20 : 20 ≤ P.L) :
    majB P (-1) ≤ 1 / 4 := by
  have h1 := majB_neg_one_le P
  have hexp : P.L ^ 4 / 40000 ≥ 4 := by
    have : (20 : ℝ) ^ 4 ≤ P.L ^ 4 := pow_le_pow_left₀ (by norm_num) hL20 4
    linarith
  have he : (4 : ℝ) ≤ Real.exp (P.L ^ 4 / 40000) := by linarith [Real.add_one_le_exp (P.L ^ 4 / 40000)]
  have h2 : Real.exp (-P.L ^ 4 / 40000) ≤ 1 / 4 := by
    rw [show -P.L ^ 4 / 40000 = -(P.L ^ 4 / 40000) by ring, Real.exp_neg,
      inv_le_comm₀ (Real.exp_pos _) (by norm_num)]
    linarith
  exact le_trans h1 h2

lemma blendW0_properties (P : StageParams d) (hL20 : 20 ≤ P.L) :
    (∀ s, 0 ≤ blendW0 P s ∧ blendW0 P s ≤ 1) ∧
    (∀ s, blendW0 P (-s) = 1 - blendW0 P s) ∧
    Monotone (blendW0 P) ∧
    (∀ s₁ s₂, |blendW0 P s₁ - blendW0 P s₂| ≤ P.L ^ 6 * |s₁ - s₂|) ∧
    Continuous (blendW0 P) ∧
    (∀ s, |s| ≤ majScale P → |blendW0 P s - majB P s| ≤ 4 * majB P (-1)) := by
  have hb4 := majB_neg_one_lt_quarter P hL20
  have hden_ge : (1 / 2 : ℝ) ≤ 1 - 2 * majB P (-1) := by linarith
  have hden_pos : 0 < 1 - 2 * majB P (-1) := by linarith
  have hM_ge : 1 ≤ majScale P := by unfold majScale; linarith [P.L_ge_one]
  -- `majB P` is monotone and `((majM0 P) / (2 M_0))`-Lipschitz on `[-M_0, M_0]`:
  have hb_mono_lip : ∀ s₁ s₂ : ℝ, -majScale P ≤ s₁ → s₁ ≤ s₂ → s₂ ≤ majScale P →
      0 ≤ majB P s₂ - majB P s₁ ∧
      majB P s₂ - majB P s₁ ≤ ((majM0 P : ℝ) / (2 * majScale P)) * (s₂ - s₁) := by
    intro s₁ s₂ hs1 hs12 hs2
    rcases eq_or_lt_of_le hs12 with rfl | hlt
    · simp
    · have hcont : ContinuousOn (majB P) (Set.Icc s₁ s₂) := fun x hx =>
        (let ⟨_, hd, _, _⟩ := hasDerivAt_majB_bounds P (abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩); hd.continuousAt.continuousWithinAt)
      have hdiff : ∀ x ∈ Set.Ioo s₁ s₂, HasDerivAt (majB P) (deriv (majB P) x) x := fun x hx => by
        obtain ⟨D, hd, _, _⟩ := hasDerivAt_majB_bounds P (s := x) (abs_le.mpr ⟨by linarith [hx.1], by linarith [hx.2]⟩)
        rw [hd.deriv]; exact hd
      obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (majB P) (deriv (majB P)) hlt hcont hdiff
      obtain ⟨D, hd, hD0, hDle⟩ := hasDerivAt_majB_bounds P (s := c) (abs_le.mpr ⟨by linarith [hc.1], by linarith [hc.2]⟩)
      rw [hd.deriv] at hslope
      have heq : majB P s₂ - majB P s₁ = D * (s₂ - s₁) := by
        have hpos : 0 < s₂ - s₁ := sub_pos.mpr hlt
        field_simp [hpos.ne'] at hslope; linarith
      rw [heq]
      exact ⟨mul_nonneg hD0 (sub_nonneg.mpr hs12), mul_le_mul_of_nonneg_right hDle (sub_nonneg.mpr hs12)⟩
  -- For `|s| ≤ 1`, `0 ≤ (majB s - majB (-1)) / (1 - 2 majB (-1)) ≤ 1`, so `blendW0` has no jump at `±1`!
  have hw0_eq_on_Icc : ∀ s : ℝ, -1 ≤ s → s ≤ 1 →
      blendW0 P s = (majB P s - majB P (-1)) / (1 - 2 * majB P (-1)) := fun s hs1 hs2 => by
    have hb_ge := (hb_mono_lip (-1) s (by linarith) hs1 (by linarith)).1
    have hb_le := (hb_mono_lip s 1 (by linarith) hs2 (by linarith)).1
    have hb1 : majB P 1 = 1 - majB P (-1) := by have := majB_symm P 1; linarith
    have h0 : 0 ≤ (majB P s - majB P (-1)) / (1 - 2 * majB P (-1)) := div_nonneg (by linarith) hden_pos.le
    have h1 : (majB P s - majB P (-1)) / (1 - 2 * majB P (-1)) ≤ 1 := by
      rw [div_le_one hden_pos]; linarith
    unfold blendW0
    by_cases hneg : s ≤ -1
    · have : s = -1 := le_antisymm hneg hs1; subst this; simp
    · by_cases hpos : 1 ≤ s
      · have : s = 1 := le_antisymm hs2 hpos; subst this
        simp only [hneg, hpos, ↓reduceIte, hb1]
        have : 1 - majB P (-1) - majB P (-1) = 1 - 2 * majB P (-1) := by ring
        rw [this, div_self hden_pos.ne']
      · simp only [hneg, hpos, ↓reduceIte, min_eq_right h1, max_eq_right h0]
  have hbd : ∀ s, 0 ≤ blendW0 P s ∧ blendW0 P s ≤ 1 := fun s => by
    unfold blendW0; split_ifs
    · exact ⟨le_rfl, zero_le_one⟩
    · exact ⟨zero_le_one, le_rfl⟩
    · exact ⟨le_max_left _ _, max_le zero_le_one (min_le_left _ _)⟩
  have hsymm : ∀ s, blendW0 P (-s) = 1 - blendW0 P s := fun s => by
    by_cases h1 : s ≤ -1
    · have h2 : 1 ≤ -s := by linarith
      have h3 : ¬(-s ≤ -1) := by linarith
      unfold blendW0; simp [h1, h2, h3]
    · by_cases h2 : 1 ≤ s
      · have h3 : -s ≤ -1 := by linarith
        unfold blendW0; simp [h1, h2, h3]
      · have hm1 : -1 ≤ s := by linarith
        have hp1 : s ≤ 1 := by linarith
        rw [hw0_eq_on_Icc s hm1 hp1, hw0_eq_on_Icc (-s) (by linarith) (by linarith), majB_symm]
        rw [eq_sub_iff_add_eq, ← add_div,
          show (1 - majB P s - majB P (-1)) + (majB P s - majB P (-1)) = 1 - 2 * majB P (-1) by ring,
          div_self hden_pos.ne']
  have hmono : Monotone (blendW0 P) := fun s₁ s₂ hle => by
    by_cases h2 : s₂ ≤ -1
    · have h1 : s₁ ≤ -1 := le_trans hle h2
      simp [blendW0, h1, h2]
    · by_cases h1 : 1 ≤ s₁
      · have h2' : 1 ≤ s₂ := le_trans h1 hle
        simp [blendW0, h1, h2', show ¬(s₁ ≤ -1) by linarith, show ¬(s₂ ≤ -1) by linarith]
      · by_cases h1' : s₁ ≤ -1
        · rw [show blendW0 P s₁ = 0 by simp [blendW0, h1']]; exact (hbd s₂).1
        · by_cases h2' : 1 ≤ s₂
          · rw [show blendW0 P s₂ = 1 by simp [blendW0, h2', show ¬(s₂ ≤ -1) by linarith]]; exact (hbd s₁).2
          · rw [hw0_eq_on_Icc s₁ (by linarith) (by linarith), hw0_eq_on_Icc s₂ (by linarith) (by linarith)]
            exact div_le_div_of_nonneg_right (by linarith [(hb_mono_lip s₁ s₂ (by linarith) hle (by linarith)).1]) hden_pos.le
  have hslope_le : (majM0 P : ℝ) / (2 * majScale P) / (1 - 2 * majB P (-1)) ≤ P.L ^ 6 := by
    have hM0_le := majM0_le_two_pow P
    have hM_eq : 2 * majScale P = 200 * P.L := by unfold majScale; ring
    rw [hM_eq]
    have h1 : (majM0 P : ℝ) / (200 * P.L) ≤ (4 * P.L ^ 6) / 200 := by
      have hL1 := P.L_ge_one
      calc (majM0 P : ℝ) / (200 * P.L) ≤ (4 * P.L ^ 6) / (200 * P.L) :=
            div_le_div_of_nonneg_right hM0_le (by positivity)
        _ ≤ (4 * P.L ^ 6) / 200 := div_le_div_of_nonneg_left (by positivity) (by norm_num) (by linarith)
    calc (majM0 P : ℝ) / (200 * P.L) / (1 - 2 * majB P (-1))
        ≤ ((4 * P.L ^ 6) / 200) / (1 / 2) := div_le_div₀ (by positivity) h1 (by norm_num) hden_ge
      _ = P.L ^ 6 / 25 := by ring
      _ ≤ P.L ^ 6 := by
        have hnn : 0 ≤ P.L ^ 6 := by positivity
        linarith only [hnn]
  have hlip : ∀ s₁ s₂, |blendW0 P s₁ - blendW0 P s₂| ≤ P.L ^ 6 * |s₁ - s₂| := by
    have hord : ∀ a b : ℝ, a ≤ b → blendW0 P b - blendW0 P a ≤ P.L ^ 6 * (b - a) := fun a b hab => by
      let a' := max (-1 : ℝ) (min 1 a)
      let b' := max (-1 : ℝ) (min 1 b)
      have ha_eq : blendW0 P a = blendW0 P a' := by
        dsimp [a']
        by_cases h1 : a ≤ -1
        · rw [min_eq_right (by linarith), max_eq_left h1]; simp [blendW0, h1]
        · by_cases h2 : 1 ≤ a
          · rw [min_eq_left h2, max_eq_right (by norm_num : (-1 : ℝ) ≤ 1)]
            simp [blendW0, h1, h2]
          · rw [min_eq_right (by linarith), max_eq_right (by linarith)]
      have hb_eq : blendW0 P b = blendW0 P b' := by
        dsimp [b']
        by_cases h1 : b ≤ -1
        · rw [min_eq_right (by linarith), max_eq_left h1]; simp [blendW0, h1]
        · by_cases h2 : 1 ≤ b
          · rw [min_eq_left h2, max_eq_right (by norm_num : (-1 : ℝ) ≤ 1)]
            simp [blendW0, h1, h2]
          · rw [min_eq_right (by linarith), max_eq_right (by linarith)]
      have ha'1 : -1 ≤ a' := le_max_left _ _
      have ha'2 : a' ≤ 1 := max_le (by norm_num) (min_le_left _ _)
      have hb'1 : -1 ≤ b' := le_max_left _ _
      have hb'2 : b' ≤ 1 := max_le (by norm_num) (min_le_left _ _)
      have hab' : a' ≤ b' := max_le_max_left _ (min_le_min_left _ hab)
      have hdiff_le : b' - a' ≤ b - a := by
        dsimp [a', b']
        simp only [max_def, min_def]; split_ifs <;> linarith
      rw [ha_eq, hb_eq, hw0_eq_on_Icc a' ha'1 ha'2, hw0_eq_on_Icc b' hb'1 hb'2, ← sub_div,
        sub_sub_sub_cancel_right]
      have hmb := (hb_mono_lip a' b' (by linarith) hab' (by linarith)).2
      calc (majB P b' - majB P a') / (1 - 2 * majB P (-1))
          ≤ ((majM0 P : ℝ) / (2 * majScale P) * (b' - a')) / (1 - 2 * majB P (-1)) :=
            div_le_div_of_nonneg_right hmb hden_pos.le
        _ = ((majM0 P : ℝ) / (2 * majScale P) / (1 - 2 * majB P (-1))) * (b' - a') := by ring
        _ ≤ P.L ^ 6 * (b - a) := mul_le_mul hslope_le hdiff_le (sub_nonneg.mpr hab') (by positivity)
    intro s₁ s₂
    rcases le_total s₁ s₂ with h | h
    · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr (hmono h)), abs_sub_comm, abs_of_nonneg (sub_nonneg.mpr h)]
      exact hord s₁ s₂ h
    · rw [abs_of_nonneg (sub_nonneg.mpr (hmono h)), abs_of_nonneg (sub_nonneg.mpr h)]
      exact hord s₂ s₁ h
  have hcont : Continuous (blendW0 P) := by
    rw [Metric.continuous_iff]; intro s ε hε
    refine ⟨ε / (P.L ^ 6 + 1), by positivity, fun t ht => ?_⟩
    rw [Real.dist_eq] at ht ⊢
    calc |blendW0 P t - blendW0 P s| ≤ P.L ^ 6 * |t - s| := hlip t s
      _ ≤ (P.L ^ 6 + 1) * |t - s| := mul_le_mul_of_nonneg_right (by linarith) (abs_nonneg _)
      _ < (P.L ^ 6 + 1) * (ε / (P.L ^ 6 + 1)) := mul_lt_mul_of_pos_left ht (by positivity)
      _ = ε := mul_div_cancel₀ ε (by positivity)
  have hclose : ∀ s, |s| ≤ majScale P → |blendW0 P s - majB P s| ≤ 4 * majB P (-1) := fun s hs => by
    have hb_nn : 0 ≤ majB P (-1) := by
      unfold majB majPoly
      refine Finset.sum_nonneg fun k _ => mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (pow_nonneg ?_ _) (pow_nonneg ?_ _))
      · have := majScale_pos P
        rw [show (1 / 2 : ℝ) + -1 / (2 * majScale P) = (majScale P - 1) / (2 * majScale P) by field_simp [this.ne']; ring]
        exact div_nonneg (by linarith) (by positivity)
      · have := majScale_pos P
        rw [show 1 - ((1 / 2 : ℝ) + -1 / (2 * majScale P)) = (majScale P + 1) / (2 * majScale P) by field_simp [this.ne']; ring]
        exact div_nonneg (by linarith) (by positivity)
    have hb_ge0 : 0 ≤ majB P s := by
      unfold majB majPoly
      have hM := majScale_pos P
      refine Finset.sum_nonneg fun k _ => mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (pow_nonneg ?_ _) (pow_nonneg ?_ _))
      · rw [show (1 / 2 : ℝ) + s / (2 * majScale P) = (majScale P + s) / (2 * majScale P) by field_simp [hM.ne']]
        exact div_nonneg (by linarith [(abs_le.mp hs).1]) (by positivity)
      · rw [show 1 - ((1 / 2 : ℝ) + s / (2 * majScale P)) = (majScale P - s) / (2 * majScale P) by field_simp [hM.ne']; ring]
        exact div_nonneg (by linarith [(abs_le.mp hs).2]) (by positivity)
    have hb_le1 : majB P s ≤ 1 := by
      have hsym := majB_symm P s
      have hneg : 0 ≤ majB P (-s) := by
        unfold majB majPoly; have hM := majScale_pos P
        refine Finset.sum_nonneg fun k _ => mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (pow_nonneg ?_ _) (pow_nonneg ?_ _))
        · rw [show (1 / 2 : ℝ) + -s / (2 * majScale P) = (majScale P - s) / (2 * majScale P) by field_simp [hM.ne']; ring]
          exact div_nonneg (by linarith [(abs_le.mp hs).2]) (by positivity)
        · rw [show 1 - ((1 / 2 : ℝ) + -s / (2 * majScale P)) = (majScale P + s) / (2 * majScale P) by field_simp [hM.ne']; ring]
          exact div_nonneg (by linarith [(abs_le.mp hs).1]) (by positivity)
      linarith
    by_cases hneg : s ≤ -1
    · rw [show blendW0 P s = 0 by simp [blendW0, hneg], zero_sub, abs_neg, abs_of_nonneg hb_ge0]
      have h1 := (hb_mono_lip s (-1) (abs_le.mp hs).1 hneg (by linarith)).1
      linarith
    · by_cases hpos : 1 ≤ s
      · rw [show blendW0 P s = 1 by simp [blendW0, hneg, hpos], abs_of_nonneg (by linarith)]
        have h1 := (hb_mono_lip 1 s (by linarith) hpos (abs_le.mp hs).2).1
        have hb1 : majB P 1 = 1 - majB P (-1) := by have := majB_symm P 1; linarith
        linarith
      · rw [hw0_eq_on_Icc s (by linarith) (by linarith)]
        have heq : (majB P s - majB P (-1)) / (1 - 2 * majB P (-1)) - majB P s =
            majB P (-1) * (2 * majB P s - 1) / (1 - 2 * majB P (-1)) := by
          apply mul_right_cancel₀ hden_pos.ne'
          rw [sub_mul, div_mul_cancel₀ _ hden_pos.ne', div_mul_cancel₀ _ hden_pos.ne']; ring
        rw [heq, abs_div, abs_mul, abs_of_nonneg hb_nn, abs_of_pos hden_pos]
        have h2b : |2 * majB P s - 1| ≤ 1 := abs_le.mpr ⟨by linarith, by linarith⟩
        calc majB P (-1) * |2 * majB P s - 1| / (1 - 2 * majB P (-1))
            ≤ (majB P (-1) * 1) / (1 / 2) := div_le_div₀ (mul_nonneg hb_nn zero_le_one) (mul_le_mul_of_nonneg_left h2b hb_nn) (by norm_num) hden_ge
          _ = 2 * majB P (-1) := by ring
          _ ≤ 4 * majB P (-1) := by linarith
  exact ⟨hbd, hsymm, hmono, hlip, hcont, hclose⟩

private lemma blendRho_convexOn (P : StageParams d)
    (hd : ∀ s, HasDerivAt (blendRho P) (blendW0 P s) s) (hmono : Monotone (blendW0 P)) :
    ConvexOn ℝ Set.univ (blendRho P) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have hsup : ∀ z u, blendRho P z + blendW0 P z * (u - z) ≤ blendRho P u := fun z u => by
    rcases lt_trichotomy z u with hlt | rfl | hgt
    · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (blendRho P) (blendW0 P) hlt
        (fun t _ => (hd t).continuousAt.continuousWithinAt) (fun t _ => hd t)
      have h1 : blendW0 P z ≤ blendW0 P c := hmono hc.1.le
      have hpos : 0 < u - z := sub_pos.mpr hlt
      have heq : blendRho P u - blendRho P z = blendW0 P c * (u - z) := by
        field_simp [hpos.ne'] at hslope; linarith
      nlinarith
    · simp
    · obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope (blendRho P) (blendW0 P) hgt
        (fun t _ => (hd t).continuousAt.continuousWithinAt) (fun t _ => hd t)
      have h1 : blendW0 P c ≤ blendW0 P z := hmono hc.2.le
      have hpos : 0 < z - u := sub_pos.mpr hgt
      have heq : blendRho P z - blendRho P u = blendW0 P c * (z - u) := by
        field_simp [hpos.ne'] at hslope; linarith
      nlinarith
  let z := a * x + b * y
  have h1 := hsup z x
  have h2 := hsup z y
  have hlin : a * (x - z) + b * (y - z) = 0 := by
    have hz1 : (a + b) * z = z := by rw [hab, one_mul]
    dsimp [z] at hz1 ⊢; linarith only [hz1]
  have hcomb := add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
  have hsum : (a + b) * blendRho P z + blendW0 P z * (a * (x - z) + b * (y - z)) ≤
      a * blendRho P x + b * blendRho P y := by linarith only [hcomb]
  rw [hab, one_mul, hlin, mul_zero, add_zero] at hsum
  simp only [smul_eq_mul]; exact hsum

lemma blendRho_properties (P : StageParams d) (hL20 : 20 ≤ P.L) :
    (∀ s, HasDerivAt (blendRho P) (blendW0 P s) s) ∧
    (∀ s, s ≤ -1 → blendRho P s = 0) ∧
    (∀ s, 1 ≤ s → blendRho P s = s) ∧
    (∀ s, max 0 s ≤ blendRho P s) ∧
    ConvexOn ℝ Set.univ (blendRho P) := by
  have ⟨hbd, hsymm, hmono, _, hcont, _⟩ := blendW0_properties P hL20
  have hd : ∀ s, HasDerivAt (blendRho P) (blendW0 P s) s := fun s =>
    intervalIntegral.integral_hasDerivAt_right (hcont.intervalIntegrable (-1) s)
      (hcont.stronglyMeasurableAtFilter _ _) hcont.continuousAt
  have hzero : ∀ s, s ≤ -1 → blendRho P s = 0 := fun s hs => by
    unfold blendRho
    rw [intervalIntegral.integral_symm, neg_eq_zero]
    have hz : ∀ t ∈ Set.Icc s (-1), blendW0 P t = 0 := fun t ht => by
      unfold blendW0; simp [ht.2]
    have h0 : ∫ t in s..(-1 : ℝ), blendW0 P t = ∫ _t in s..(-1 : ℝ), (0 : ℝ) :=
      intervalIntegral.integral_congr fun t ht => by
        rw [Set.uIcc_of_le hs] at ht; exact hz t ht
    rw [h0]; simp
  have hone : blendRho P 1 = 1 := by
    unfold blendRho
    have hcomp : ∫ t in (-1 : ℝ)..1, blendW0 P (-t) = ∫ t in (-1 : ℝ)..1, blendW0 P t := by
      have h := intervalIntegral.integral_comp_neg (blendW0 P) (a := (-1 : ℝ)) (b := 1)
      rw [neg_neg] at h; exact h
    have hcont_neg : Continuous (fun t : ℝ => blendW0 P (-t)) := hcont.comp continuous_neg
    have hsum : (∫ t in (-1 : ℝ)..1, blendW0 P t) + (∫ t in (-1 : ℝ)..1, blendW0 P (-t)) = 2 := by
      rw [← intervalIntegral.integral_add (hcont.intervalIntegrable _ _) (hcont_neg.intervalIntegrable _ _)]
      have h1 : ∀ t, blendW0 P t + blendW0 P (-t) = 1 := fun t => by rw [hsymm t]; ring
      simp_rw [h1]; norm_num
    linarith only [hcomp, hsum]
  have hge1 : ∀ s, 1 ≤ s → blendRho P s = s := fun s hs => by
    unfold blendRho
    rw [← intervalIntegral.integral_add_adjacent_intervals (b := (1 : ℝ))
      (hcont.intervalIntegrable (-1) 1) (hcont.intervalIntegrable 1 s)]
    have h1 : ∫ t in (1 : ℝ)..s, blendW0 P t = ∫ _t in (1 : ℝ)..s, (1 : ℝ) := by
      refine intervalIntegral.integral_congr fun t ht => ?_
      rw [Set.uIcc_of_le hs] at ht
      have ht1 : 1 ≤ t := ht.1
      have ht_not : ¬(t ≤ -1) := by linarith
      simp [blendW0, ht1, ht_not]
    rw [h1, intervalIntegral.integral_const, smul_eq_mul, mul_one]
    change blendRho P 1 + (s - 1) = s
    rw [hone]; ring
  have hge_max : ∀ s, max 0 s ≤ blendRho P s := fun s => by
    refine max_le ?_ ?_
    · by_cases h : s ≤ -1
      · rw [hzero s h]
      · unfold blendRho
        exact intervalIntegral.integral_nonneg (by linarith) fun t _ => (hbd t).1
    · by_cases h : 1 ≤ s
      · rw [hge1 s h]
      · have hdiff : blendRho P 1 - blendRho P s = ∫ t in s..1, blendW0 P t := by
          unfold blendRho
          have := intervalIntegral.integral_add_adjacent_intervals (μ := volume) (a := (-1 : ℝ)) (b := s) (c := 1)
            (hcont.intervalIntegrable _ _) (hcont.intervalIntegrable _ _)
          linarith
        have hle : ∫ t in s..1, blendW0 P t ≤ 1 - s := by
          calc ∫ t in s..1, blendW0 P t ≤ ∫ _t in s..1, (1 : ℝ) :=
                intervalIntegral.integral_mono_on (by linarith) (hcont.intervalIntegrable _ _)
                  intervalIntegrable_const fun t _ => (hbd t).2
            _ = 1 - s := by simp
        linarith only [hdiff, hle, hone]
  exact ⟨hd, hzero, hge1, hge_max, blendRho_convexOn P hd hmono⟩

end MajorityBlend

/-! ### Part 4: Globally Convex `C^{1,1}` Cutoff `H` (`eq:cutoff`) and `H_1 = (H - f_0) / G` -/

section CutoffH

variable {d : ℕ}

/-- Globally convex `C^{1,1}` cutoff `H` (`eq:cutoff`, `main.tex` line 1430). -/
noncomputable def cutoffH (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  if scaledP P m A (fineSigma P) z ≤ 8 then
    cutoffBc P m A z + blendRho P (scaledF P f m A (fineSigma P) z - cutoffBc P m A z)
  else cutoffBc P m A z

/-- Exact gradient `∇ H(z)` (`main.tex` Section 7.1). -/
noncomputable def cutoffHGrad (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  if scaledP P m A (fineSigma P) z ≤ 8 then
    let w := blendW0 P (scaledF P f m A (fineSigma P) z - cutoffBc P m A z)
    (1 - w) • cutoffBcGrad P m A z + w • scaledFGrad P f m A (fineSigma P) z
  else cutoffBcGrad P m A z

/-- Normalized potential objective `H_1(z) = (H(z) - f_0) / G` (`main.tex` line 1440). -/
noncomputable def cutoffH1 (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : ℝ :=
  (cutoffH P f m A z - radMin f P.G) / P.G

/-- Exact gradient `∇ H_1(z) = ∇ H(z) / G`. -/
noncomputable def cutoffH1Grad (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (z : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (P.G)⁻¹ • cutoffHGrad P f m A z

/-- Auxiliary convexity lemma for a `C^1` function on `ℝ^d` that is locally convex on an open cover
(specifically, on `U₁ = {p < 8}` and `U₂ = {p > 6.5}`): monotonicity of the 1D directional
derivative along every segment implies global convexity! -/
private lemma convexOn_of_two_open_convex {g : EuclideanSpace ℝ (Fin d) → ℝ}
    {Dg : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)}
    (hfd : ∀ z, HasFDerivAt g (innerSL ℝ (Dg z)) z)
    {U₁ U₂ : Set (EuclideanSpace ℝ (Fin d))} (hU₁ : IsOpen U₁) (hU₂ : IsOpen U₂)
    (hcov : U₁ ∪ U₂ = Set.univ)
    (hmon₁ : ∀ x ∈ U₁, ∀ y ∈ U₁, (∀ t ∈ Set.Icc (0 : ℝ) 1, (1 - t) • x + t • y ∈ U₁) →
      0 ≤ inner ℝ (Dg y - Dg x) (y - x))
    (hmon₂ : ∀ x ∈ U₂, ∀ y ∈ U₂, (∀ t ∈ Set.Icc (0 : ℝ) 1, (1 - t) • x + t • y ∈ U₂) →
      0 ≤ inner ℝ (Dg y - Dg x) (y - x)) :
    ConvexOn ℝ Set.univ g := by
  -- First show directional derivative `φ(t) = ⟨Dg(x + t v), v⟩` is monotone on `[0, 1]` for any `x, y`!
  have hmono_seg : ∀ x y : EuclideanSpace ℝ (Fin d),
      let φ : ℝ → ℝ := fun t => inner ℝ (Dg (x + t • (y - x))) (y - x)
      ∀ s₁ s₂, 0 ≤ s₁ → s₁ ≤ s₂ → s₂ ≤ 1 → φ s₁ ≤ φ s₂ := by
    intro x y φ s₁ s₂ hs1 hs12 hs2
    -- Use compactness of `[s₁, s₂]` + Lebesgue number / local monotonicity!
    -- Even simpler: let `S = {t ∈ [s₁, s₂] | ∀ u ∈ [s₁, t], φ s₁ ≤ φ u}`? Even better:
    -- `t ↦ x + t • (y - x)` is continuous, so preimages `V₁, V₂` are open and cover `[s₁, s₂]`.
    -- Every point `t ∈ [s₁, s₂]` has an open neighborhood `Ioo (t - r) (t + r)` contained in `V₁` or `V₂`,
    -- on which `φ` is monotone! Hence `φ` is globally monotone on `[s₁, s₂]` by supremum argument!
    have hloc : ∀ t ∈ Set.Icc s₁ s₂, ∃ δ > 0, ∀ a b,
        t - δ < a → a ≤ b → b < t + δ → φ a ≤ φ b := fun t _ => by
      have hseg_cont : Continuous (fun r : ℝ => x + r • (y - x)) :=
        continuous_const.add (continuous_id.smul continuous_const)
      have hmem : x + t • (y - x) ∈ U₁ ∪ U₂ := by rw [hcov]; trivial
      rcases hmem with h1 | h2
      · obtain ⟨δ, hδ, hsub⟩ := Metric.isOpen_iff.mp (hU₁.preimage hseg_cont) t h1
        refine ⟨δ, hδ, fun a b ha hab hb => ?_⟩
        rcases eq_or_lt_of_le hab with rfl | hlt
        · exact le_rfl
        · have hxa : x + a • (y - x) ∈ U₁ := hsub (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith)
          have hxb : x + b • (y - x) ∈ U₁ := hsub (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith)
          have hall : ∀ r ∈ Set.Icc (0 : ℝ) 1, (1 - r) • (x + a • (y - x)) + r • (x + b • (y - x)) ∈ U₁ := fun r hr => by
            have heq : (1 - r) • (x + a • (y - x)) + r • (x + b • (y - x)) = x + ((1 - r) * a + r * b) • (y - x) := by module
            rw [heq]; refine hsub ?_
            rw [Metric.mem_ball, Real.dist_eq, abs_lt]
            have hlow : a ≤ (1 - r) * a + r * b := by nlinarith [hr.1, hr.2, hab]
            have hhi : (1 - r) * a + r * b ≤ b := by nlinarith [hr.1, hr.2, hab]
            constructor <;> linarith
          have hm := hmon₁ _ hxa _ hxb hall
          have hdiff : (x + b • (y - x)) - (x + a • (y - x)) = (b - a) • (y - x) := by module
          rw [hdiff, real_inner_smul_right, inner_sub_left] at hm
          have hpos : 0 < b - a := sub_pos.mpr hlt
          have := nonneg_of_mul_nonneg_right hm hpos
          dsimp [φ]; linarith
      · obtain ⟨δ, hδ, hsub⟩ := Metric.isOpen_iff.mp (hU₂.preimage hseg_cont) t h2
        refine ⟨δ, hδ, fun a b ha hab hb => ?_⟩
        rcases eq_or_lt_of_le hab with rfl | hlt
        · exact le_rfl
        · have hxa : x + a • (y - x) ∈ U₂ := hsub (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith)
          have hxb : x + b • (y - x) ∈ U₂ := hsub (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith)
          have hall : ∀ r ∈ Set.Icc (0 : ℝ) 1, (1 - r) • (x + a • (y - x)) + r • (x + b • (y - x)) ∈ U₂ := fun r hr => by
            have heq : (1 - r) • (x + a • (y - x)) + r • (x + b • (y - x)) = x + ((1 - r) * a + r * b) • (y - x) := by module
            rw [heq]; refine hsub ?_
            rw [Metric.mem_ball, Real.dist_eq, abs_lt]
            have hlow : a ≤ (1 - r) * a + r * b := by nlinarith [hr.1, hr.2, hab]
            have hhi : (1 - r) * a + r * b ≤ b := by nlinarith [hr.1, hr.2, hab]
            constructor <;> linarith
          have hm := hmon₂ _ hxa _ hxb hall
          have hdiff : (x + b • (y - x)) - (x + a • (y - x)) = (b - a) • (y - x) := by module
          rw [hdiff, real_inner_smul_right, inner_sub_left] at hm
          have hpos : 0 < b - a := sub_pos.mpr hlt
          have := nonneg_of_mul_nonneg_right hm hpos
          dsimp [φ]; linarith
    -- Standard supremum connectedness proof: `S = {t ∈ [s₁, s₂] | φ s₁ ≤ φ t}` reaches `s₂`!
    let S : Set ℝ := {t | s₁ ≤ t ∧ t ≤ s₂ ∧ ∀ u, s₁ ≤ u → u ≤ t → φ s₁ ≤ φ u}
    have hS_ne : S.Nonempty := ⟨s₁, le_rfl, hs12, fun u h1 h2 => by rw [le_antisymm h2 h1]⟩
    have hS_bdd : BddAbove S := ⟨s₂, fun _ ht => ht.2.1⟩
    set sStar := sSup S
    have hs1_le : s₁ ≤ sStar := le_csSup hS_bdd ⟨le_rfl, hs12, fun u h1 h2 => by rw [le_antisymm h2 h1]⟩
    have hs_le2 : sStar ≤ s₂ := csSup_le hS_ne fun _ ht => ht.2.1
    obtain ⟨δ, hδ, hδ_mon⟩ := hloc sStar ⟨hs1_le, hs_le2⟩
    have hStar_mem : sStar ∈ S := by
      refine ⟨hs1_le, hs_le2, fun u hu1 hu2 => ?_⟩
      by_cases hlt : u < sStar
      · obtain ⟨t, htS, hut⟩ := (lt_csSup_iff hS_bdd hS_ne).mp hlt
        exact htS.2.2 u hu1 hut.le
      · have heq : u = sStar := le_antisymm hu2 (not_lt.mp hlt)
        subst heq
        by_cases h0 : s₁ = sStar
        · rw [h0]
        · obtain ⟨t, htS, htl⟩ := (lt_csSup_iff hS_bdd hS_ne).mp (show max s₁ (sStar - δ / 2) < sStar from
            max_lt (lt_of_le_of_ne hs1_le h0) (by linarith))
          have ht_ge : sStar - δ < t := by linarith [le_max_right s₁ (sStar - δ / 2)]
          have ht_le : t ≤ sStar := le_csSup hS_bdd htS
          exact le_trans (htS.2.2 t htS.1 le_rfl) (hδ_mon t sStar ht_ge ht_le (by linarith))
    by_cases heq2 : sStar = s₂
    · rw [← heq2]; exact hStar_mem.2.2 sStar hs1_le le_rfl
    · exfalso
      set s' := min s₂ (sStar + δ / 2)
      have hs'_gt : sStar < s' := lt_min (lt_of_le_of_ne hs_le2 heq2) (by linarith)
      have hs'_mem : s' ∈ S := by
        refine ⟨le_trans hs1_le hs'_gt.le, min_le_left _ _, fun u hu1 hu2 => ?_⟩
        by_cases hu : u ≤ sStar
        · exact hStar_mem.2.2 u hu1 hu
        · have hu_gt : sStar < u := not_le.mp hu
          exact le_trans (hStar_mem.2.2 sStar hs1_le le_rfl)
            (hδ_mon sStar u (by linarith) hu_gt.le (by linarith [min_le_right s₂ (sStar + δ / 2)]))
      have := le_csSup hS_bdd hs'_mem
      linarith
  -- Now prove supporting inequality `g(z) + ⟨Dg(z), u - z⟩ ≤ g(u)` from `hmono_seg`, then convexity!
  have hsup : ∀ z u, g z + inner ℝ (Dg z) (u - z) ≤ g u := fun z u => by
    let ψ : ℝ → ℝ := fun t => g (z + t • (u - z))
    let φ : ℝ → ℝ := fun t => inner ℝ (Dg (z + t • (u - z))) (u - z)
    have hψ_d : ∀ t, HasDerivAt ψ (φ t) t := fun t => by
      have hc := (hfd (z + t • (u - z))).comp_hasDerivAt t (hasDerivAt_line z (u - z) t)
      exact hc.congr_deriv (by simp [φ, innerSL_apply_apply])
    obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope ψ φ zero_lt_one
      (fun t _ => (hψ_d t).continuousAt.continuousWithinAt) (fun t _ => hψ_d t)
    have hm := hmono_seg z u 0 c le_rfl hc.1.le hc.2.le
    have h0 : ψ 0 = g z := by simp [ψ]
    have h1 : ψ 1 = g u := by simp [ψ]
    have hφ0 : φ 0 = inner ℝ (Dg z) (u - z) := by simp [φ]
    rw [sub_zero, div_one, h0, h1] at hslope
    linarith only [hm, hslope, hφ0]
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  set w := a • x + b • y
  have h1 := hsup w x
  have h2 := hsup w y
  have hlin : a * inner ℝ (Dg w) (x - w) + b * inner ℝ (Dg w) (y - w) = 0 := by
    rw [← real_inner_smul_right, ← real_inner_smul_right, ← inner_add_right]
    have h0 : a • (x - w) + b • (y - w) = 0 := by
      rw [smul_sub, smul_sub, ← add_sub_add_comm, ← add_smul, hab, one_smul]
      dsimp [w]; exact sub_self _
    rw [h0, inner_zero_right]
  have hcomb := add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
  have hsum : (a + b) * g w ≤ a * g x + b * g y := by linarith only [hcomb, hlin]
  simp only [smul_eq_mul]; rwa [hab, one_mul] at hsum

/-- Helper: global Lipschitz bound of `∇H` (`≤ 500 a² L¹⁰`) from sublevel derivative bounds and `∇H = ∇B_c` on `{p > 6.5}`. -/
private lemma cutoffH_grad_lipschitz (P : StageParams d) (hL_ge : 500000 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (m : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ)
    (hF_grad_bd : ∀ z, scaledP P m A (fineSigma P) z ≤ 8 →
      ‖scaledFGrad P f m A (fineSigma P) z‖ ≤ 12 * fineA P * P.L)
    (hF_hess_bd : ∀ z, scaledP P m A (fineSigma P) z ≤ 8 →
      ∀ u : EuclideanSpace ℝ (Fin d),
        |inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • z + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) u -
          scaledF P f m A (fineSigma P) z * inner ℝ u u| ≤ 12 * P.L ^ 2 * ‖u‖ ^ 2)
    (hQ_norm : ∀ z, ‖cutoffQGrad P m A z‖ ≤ cutoffKp P)
    (hQ_lip : ∀ z v, ‖cutoffQGrad P m A z - cutoffQGrad P m A v‖ ≤ (cutoffEll P)⁻¹ * ‖z - v‖)
    (hw0_bd : ∀ s, 0 ≤ blendW0 P s ∧ blendW0 P s ≤ 1)
    (hw0_lip : ∀ s₁ s₂, |blendW0 P s₁ - blendW0 P s₂| ≤ P.L ^ 6 * |s₁ - s₂|)
    (h_gt65 : ∀ z, 6.5 < scaledP P m A (fineSigma P) z →
      cutoffH P f m A z = cutoffBc P m A z ∧ cutoffHGrad P f m A z = cutoffBcGrad P m A z) :
    ∀ z₁ z₂, ‖cutoffHGrad P f m A z₁ - cutoffHGrad P f m A z₂‖ ≤
      500 * fineA P ^ 2 * P.L ^ 10 * ‖z₁ - z₂‖ := by
  have hL1 := P.L_ge_one
  have hσ0 := fineSigma_pos P
  have ha0 := fineA_pos P
  have hRσ : P.R / fineSigma P = fineA P := div_fineSigma_eq_fineA P
  have hp_cont := continuous_scaledP P m A hσ0.ne'
  have hBc_norm : ∀ z, ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L := fun z => by
    unfold cutoffBcGrad; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have h1 := hQ_norm z; unfold cutoffKp at h1; linarith
  have hBc_lip : ∀ z₁ z₂, ‖cutoffBcGrad P m A z₁ - cutoffBcGrad P m A z₂‖ ≤
      2 * fineA P ^ 2 * P.L ^ 8 * ‖z₁ - z₂‖ := fun z₁ z₂ => by
    unfold cutoffBcGrad; rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have h1 := hQ_lip z₁ z₂
    unfold cutoffEll at h1; rw [inv_inv] at h1
    linarith
  have hF_lip_on_sub : ∀ x y, (∀ t ∈ Set.Icc (0 : ℝ) 1, scaledP P m A (fineSigma P) (x + t • (y - x)) ≤ 8) →
      ‖scaledFGrad P f m A (fineSigma P) y - scaledFGrad P f m A (fineSigma P) x‖ ≤
        24 * fineA P ^ 2 * P.L ^ 2 * ‖y - x‖ := fun x y hall => by
    set v := scaledFGrad P f m A (fineSigma P) y - scaledFGrad P f m A (fineSigma P) x
    by_cases hv : v = 0
    · simp [hv]; positivity
    · have hvpos : 0 < ‖v‖ := norm_pos_iff.mpr hv
      set u := (‖v‖⁻¹) • v
      have hu1 : ‖u‖ = 1 := by dsimp [u]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hvpos), inv_mul_cancel₀ hvpos.ne']
      let ψ : ℝ → ℝ := fun t => inner ℝ (scaledFGrad P f m A (fineSigma P) (x + t • (y - x))) u
      have hψ_d : ∀ t : ℝ, HasDerivAt ψ
          (fineA P ^ 2 * (inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • (x + t • (y - x)) + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) (y - x) -
            scaledF P f m A (fineSigma P) (x + t • (y - x)) * inner ℝ u (y - x))) t := fun t => by
        have hc := (hasFDerivAt_scaledFGrad_inner P hf m A hσ0.ne' (x + t • (y - x)) u).comp_hasDerivAt t (hasDerivAt_line x (y - x) t)
        rw [hRσ] at hc
        exact hc.congr_deriv (by simp only [smul_apply, sub_apply, innerSL_apply_apply, smul_eq_mul])
      obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope ψ _ zero_lt_one
        (fun t _ => (hψ_d t).continuousAt.continuousWithinAt) (fun t _ => hψ_d t)
      have hpc := hall c ⟨hc.1.le, hc.2.le⟩
      have hbilin := hF_hess_bd (x + c • (y - x)) hpc
      set zc := x + c • (y - x)
      let B : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ := fun a b =>
        inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * inner ℝ a w) • w ∂stdGauss d) b -
          scaledF P f m A (fineSigma P) zc * inner ℝ a b
      have hB_pol : ∀ a b, B a b = (1 / 4 : ℝ) * (B (a + b) (a + b) - B (a - b) (a - b)) := fun a b => by
        have hint : ∀ r : EuclideanSpace ℝ (Fin d), Integrable (fun w =>
            (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * inner ℝ r w) • w) (stdGauss d) := fun r => by
          have hpg_z : HasPolyGrowth (fun w => radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w))) :=
            hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * (matOpNorm A * fineSigma P))
              (mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
                (mul_nonneg (matOpNorm_nonneg A) hσ0.le)) fun w₁ w₂ => by
              calc |radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w₁)) - radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w₂))|
                  ≤ (10 / radDelta P.G) * ‖(m + matApply A (P.R • zc + fineSigma P • w₁)) - (m + matApply A (P.R • zc + fineSigma P • w₂))‖ :=
                    radExt_lipschitz hf P.hG0 P.hG1 _ _
                _ = (10 / radDelta P.G) * ‖matApply A (fineSigma P • (w₁ - w₂))‖ := by
                    rw [add_sub_add_left_eq_sub, ← matApply_sub, add_sub_add_left_eq_sub, smul_sub]
                _ ≤ (10 / radDelta P.G) * (matOpNorm A * (fineSigma P * ‖w₁ - w₂‖)) := by
                    refine mul_le_mul_of_nonneg_left (le_trans (norm_matApply_le A _) ?_) (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
                    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hσ0]
                _ = (10 / radDelta P.G) * (matOpNorm A * fineSigma P) * ‖w₁ - w₂‖ := by ring
          obtain ⟨hmz, Cz, kz, hCz, hbdz⟩ := hpg_z
          refine Integrable.mono' ((integrable_pow_one_add_norm d (kz + 2)).const_mul (Cz * (‖r‖ + 1)))
            ((hmz.mul (innerSL ℝ r).continuous.measurable).smul measurable_id).aestronglyMeasurable ?_
          filter_upwards with w
          rw [norm_smul, Real.norm_eq_abs, abs_mul]
          have h1 : |inner ℝ r w| ≤ (‖r‖ + 1) * (1 + ‖w‖) := by
            have := abs_real_inner_le_norm r w; nlinarith [norm_nonneg r, norm_nonneg w]
          calc |radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w))| * |inner ℝ r w| * ‖w‖
              ≤ (Cz * (1 + ‖w‖) ^ kz) * ((‖r‖ + 1) * (1 + ‖w‖)) * (1 + ‖w‖) :=
                mul_le_mul (mul_le_mul (hbdz w) h1 (abs_nonneg _) (by positivity)) (by linarith) (norm_nonneg w) (by positivity)
            _ = Cz * (‖r‖ + 1) * (1 + ‖w‖) ^ (kz + 2) := by rw [pow_succ, pow_succ]; ring
        have hB_eq : ∀ r s, B r s = ∫ w, (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) *
            (inner ℝ r w * inner ℝ s w)) ∂stdGauss d - scaledF P f m A (fineSigma P) zc * inner ℝ r s := fun r s => by
          dsimp [B]; congr 1
          have hcomm := (((innerSL ℝ).flip s).integral_comp_comm (hint r)).symm
          change inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * inner ℝ r w) • w ∂stdGauss d) s = _ at hcomm
          rw [hcomm]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
          simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left, real_inner_comm w s]; ring
        have hint_p : ∀ r s, Integrable (fun w => radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) *
            (inner ℝ r w * inner ℝ s w)) (stdGauss d) := fun r s => by
          have := ((innerSL ℝ).flip s).integrable_comp (hint r)
          refine this.congr (Filter.Eventually.of_forall fun w => ?_)
          simp only [ContinuousLinearMap.flip_apply, innerSL_apply_apply, real_inner_smul_left,
            real_inner_comm w s]; ring
        rw [hB_eq a b, hB_eq (a + b) (a + b), hB_eq (a - b) (a - b)]
        have hsub_int : (∫ w, radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * (inner ℝ (a + b) w * inner ℝ (a + b) w) ∂stdGauss d) -
            (∫ w, radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * (inner ℝ (a - b) w * inner ℝ (a - b) w) ∂stdGauss d) =
            4 * ∫ w, radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * (inner ℝ a w * inner ℝ b w) ∂stdGauss d := by
          rw [← integral_sub (hint_p (a + b) (a + b)) (hint_p (a - b) (a - b)), ← integral_const_mul]
          refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
          dsimp only; rw [inner_add_left, inner_sub_left]; ring
        have hin : inner ℝ (a + b) (a + b) - inner ℝ (a - b) (a - b) = 4 * inner ℝ a b := by
          rw [real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, norm_add_sq_real, norm_sub_sq_real]; ring
        have hin_s : scaledF P f m A (fineSigma P) zc * (inner ℝ (a + b) (a + b) - inner ℝ (a - b) (a - b)) =
            4 * (scaledF P f m A (fineSigma P) zc * inner ℝ a b) := by rw [hin]; ring
        linarith only [hsub_int, hin_s]
      by_cases hxy : y = x
      · simp [v, hxy] at hv
      · have hxy_pos : 0 < ‖y - x‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hxy)
        set e := (‖y - x‖⁻¹) • (y - x)
        have he1 : ‖e‖ = 1 := by dsimp [e]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hxy_pos), inv_mul_cancel₀ hxy_pos.ne']
        have hB_scale : B u (y - x) = ‖y - x‖ * B u e := by
          have hyx : y - x = ‖y - x‖ • e := by dsimp [e]; rw [smul_smul, mul_inv_cancel₀ hxy_pos.ne', one_smul]
          dsimp [B]
          have h1 : inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) (y - x) =
              ‖y - x‖ * inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) e := by
            have h' := real_inner_smul_right (∫ w, (radExt f P.G (m + matApply A (P.R • zc + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) e ‖y - x‖
            rwa [← hyx] at h'
          have h2 : inner ℝ u (y - x) = ‖y - x‖ * inner ℝ u e := by
            have h' := real_inner_smul_right u e ‖y - x‖
            rwa [← hyx] at h'
          rw [h1, h2]; ring
        have hB_bd : |B u e| ≤ 24 * P.L ^ 2 := by
          rw [hB_pol u e, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 4)]
          have h1 := hbilin (u + e)
          have h2 := hbilin (u - e)
          have hpar : ‖u + e‖ ^ 2 + ‖u - e‖ ^ 2 = 4 := by
            rw [norm_add_sq_real, norm_sub_sq_real, hu1, he1]; ring
          have htri := abs_sub (B (u + e) (u + e)) (B (u - e) (u - e))
          have h12 : |B (u + e) (u + e)| + |B (u - e) (u - e)| ≤ 48 * P.L ^ 2 := by
            have := add_le_add h1 h2
            calc |B (u + e) (u + e)| + |B (u - e) (u - e)|
                ≤ 12 * P.L ^ 2 * ‖u + e‖ ^ 2 + 12 * P.L ^ 2 * ‖u - e‖ ^ 2 := this
              _ = 12 * P.L ^ 2 * (‖u + e‖ ^ 2 + ‖u - e‖ ^ 2) := by ring
              _ = 48 * P.L ^ 2 := by rw [hpar]; ring
          linarith only [htri, h12, sq_nonneg P.L]
        have hnorm_v : ‖v‖ = ψ 1 - ψ 0 := by
          have h1 : ψ 1 - ψ 0 = inner ℝ v u := by
            dsimp [ψ, v]; simp only [one_smul, add_sub_cancel, zero_smul, add_zero, inner_sub_left]
          rw [h1]; dsimp [u]
          rw [real_inner_smul_right, real_inner_self_eq_norm_sq, inv_mul_eq_div, sq, mul_div_cancel_left₀ _ hvpos.ne']
        rw [sub_zero, div_one] at hslope
        change fineA P ^ 2 * B u (y - x) = ψ 1 - ψ 0 at hslope
        rw [hnorm_v, ← hslope, hB_scale]
        have h1 : fineA P ^ 2 * (‖y - x‖ * B u e) ≤ fineA P ^ 2 * (‖y - x‖ * |B u e|) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (le_abs_self _) hxy_pos.le) (sq_nonneg _)
        have h2 : fineA P ^ 2 * (‖y - x‖ * |B u e|) ≤ fineA P ^ 2 * (‖y - x‖ * (24 * P.L ^ 2)) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hB_bd hxy_pos.le) (sq_nonneg _)
        linarith only [h1, h2, show fineA P ^ 2 * (‖y - x‖ * (24 * P.L ^ 2)) = 24 * fineA P ^ 2 * P.L ^ 2 * ‖y - x‖ by ring]
  have hH_lip_sub : ∀ x y, (∀ t ∈ Set.Icc (0 : ℝ) 1, scaledP P m A (fineSigma P) (x + t • (y - x)) ≤ 8) →
      ‖cutoffHGrad P f m A y - cutoffHGrad P f m A x‖ ≤ 500 * fineA P ^ 2 * P.L ^ 10 * ‖y - x‖ := fun x y hall => by
    have hx8 : scaledP P m A (fineSigma P) x ≤ 8 := by simpa using hall 0 ⟨le_rfl, zero_le_one⟩
    have hy8 : scaledP P m A (fineSigma P) y ≤ 8 := by simpa using hall 1 ⟨zero_le_one, le_rfl⟩
    unfold cutoffHGrad; simp only [hy8, hx8, ↓reduceIte]
    set wx := blendW0 P (scaledF P f m A (fineSigma P) x - cutoffBc P m A x)
    set wy := blendW0 P (scaledF P f m A (fineSigma P) y - cutoffBc P m A y)
    have ⟨hwx0, hwx1⟩ := hw0_bd (scaledF P f m A (fineSigma P) x - cutoffBc P m A x)
    have ⟨hwy0, hwy1⟩ := hw0_bd (scaledF P f m A (fineSigma P) y - cutoffBc P m A y)
    have hFB_lip : |(scaledF P f m A (fineSigma P) y - cutoffBc P m A y) -
        (scaledF P f m A (fineSigma P) x - cutoffBc P m A x)| ≤ 32 * fineA P * P.L * ‖y - x‖ := by
      let φ : ℝ → ℝ := fun t => scaledF P f m A (fineSigma P) (x + t • (y - x)) - cutoffBc P m A (x + t • (y - x))
      have hφ_d : ∀ t, HasDerivAt φ
          (inner ℝ (scaledFGrad P f m A (fineSigma P) (x + t • (y - x)) - cutoffBcGrad P m A (x + t • (y - x))) (y - x)) t := fun t => by
        have h1 := ((hasFDerivAt_scaledF P hf m A hσ0.ne' _).sub (hasFDerivAt_cutoffBc P m A _)).comp_hasDerivAt t (hasDerivAt_line x (y - x) t)
        exact h1.congr_deriv (by simp only [sub_apply, innerSL_apply_apply, inner_sub_left])
      obtain ⟨c, hc, hslope⟩ := exists_hasDerivAt_eq_slope φ _ zero_lt_one
        (fun t _ => (hφ_d t).continuousAt.continuousWithinAt) (fun t _ => hφ_d t)
      have hpc := hall c ⟨hc.1.le, hc.2.le⟩
      have hFg := hF_grad_bd (x + c • (y - x)) hpc
      have hBg := hBc_norm (x + c • (y - x))
      rw [sub_zero, div_one] at hslope
      have hdiff : φ 1 - φ 0 = (scaledF P f m A (fineSigma P) y - cutoffBc P m A y) -
          (scaledF P f m A (fineSigma P) x - cutoffBc P m A x) := by simp [φ]
      rw [← hdiff, ← hslope]
      calc |inner ℝ _ (y - x)| ≤ ‖scaledFGrad P f m A (fineSigma P) (x + c • (y - x)) - cutoffBcGrad P m A (x + c • (y - x))‖ * ‖y - x‖ :=
            abs_real_inner_le_norm _ _
        _ ≤ (‖scaledFGrad P f m A (fineSigma P) (x + c • (y - x))‖ + ‖cutoffBcGrad P m A (x + c • (y - x))‖) * ‖y - x‖ :=
            mul_le_mul_of_nonneg_right (norm_sub_le _ _) (norm_nonneg _)
        _ ≤ (32 * fineA P * P.L) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
    have hw_diff : |wy - wx| ≤ 32 * fineA P * P.L ^ 7 * ‖y - x‖ := by
      calc |wy - wx| ≤ P.L ^ 6 * |(scaledF P f m A (fineSigma P) y - cutoffBc P m A y) -
              (scaledF P f m A (fineSigma P) x - cutoffBc P m A x)| := hw0_lip _ _
        _ ≤ P.L ^ 6 * (32 * fineA P * P.L * ‖y - x‖) := mul_le_mul_of_nonneg_left hFB_lip (by positivity)
        _ = 32 * fineA P * P.L ^ 7 * ‖y - x‖ := by ring
    set gBx := cutoffBcGrad P m A x; set gBy := cutoffBcGrad P m A y
    set gFx := scaledFGrad P f m A (fineSigma P) x; set gFy := scaledFGrad P f m A (fineSigma P) y
    have hsplit : ((1 - wy) • gBy + wy • gFy) - ((1 - wx) • gBx + wx • gFx) =
        (1 - wy) • (gBy - gBx) + wy • (gFy - gFx) + (wy - wx) • (gFx - gBx) := by module
    rw [hsplit]
    have h1 : ‖(1 - wy) • (gBy - gBx)‖ ≤ 2 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
      have hB := hBc_lip y x
      rw [norm_sub_rev] at hB
      exact le_trans (mul_le_of_le_one_left (norm_nonneg _) (by linarith)) (by rwa [norm_sub_rev])
    have h2 : ‖wy • (gFy - gFx)‖ ≤ 24 * fineA P ^ 2 * P.L ^ 2 * ‖y - x‖ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hwy0]
      exact le_trans (mul_le_of_le_one_left (norm_nonneg _) hwy1) (hF_lip_on_sub x y hall)
    have hFx_g := hF_grad_bd x hx8
    have h3 : ‖(wy - wx) • (gFx - gBx)‖ ≤ 1024 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ := by
      rw [norm_smul, Real.norm_eq_abs]
      have hdiff_g : ‖gFx - gBx‖ ≤ 32 * fineA P * P.L :=
        le_trans (norm_sub_le gFx gBx) (by linarith [hFx_g, hBc_norm x])
      calc |wy - wx| * ‖gFx - gBx‖ ≤ (32 * fineA P * P.L ^ 7 * ‖y - x‖) * (32 * fineA P * P.L) :=
            mul_le_mul hw_diff hdiff_g (norm_nonneg _) (by positivity)
        _ = 1024 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ := by ring
    have hL_pow : 1050 * P.L ^ 8 ≤ 500 * P.L ^ 10 := by
      have h2' : (1050 : ℝ) ≤ 500 * P.L ^ 2 := by
        have : (500000 : ℝ) ^ 2 ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2; linarith
      have h8 := pow_pos P.L_pos 8
      calc 1050 * P.L ^ 8 ≤ (500 * P.L ^ 2) * P.L ^ 8 := mul_le_mul_of_nonneg_right h2' h8.le
        _ = 500 * P.L ^ 10 := by ring
    have hL28 : P.L ^ 2 ≤ P.L ^ 8 := pow_le_pow_right₀ hL1 (by omega)
    have htri : ‖(1 - wy) • (gBy - gBx) + wy • (gFy - gFx) + (wy - wx) • (gFx - gBx)‖ ≤
        ‖(1 - wy) • (gBy - gBx)‖ + ‖wy • (gFy - gFx)‖ + ‖(wy - wx) • (gFx - gBx)‖ :=
      le_trans (norm_add_le _ _) (add_le_add (norm_add_le _ _) le_rfl)
    calc ‖(1 - wy) • (gBy - gBx) + wy • (gFy - gFx) + (wy - wx) • (gFx - gBx)‖
        ≤ 2 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ + 24 * fineA P ^ 2 * P.L ^ 2 * ‖y - x‖ +
            1024 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ := by linarith only [htri, h1, h2, h3]
      _ ≤ 1050 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ := by
          have : 24 * fineA P ^ 2 * P.L ^ 2 * ‖y - x‖ ≤ 24 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hL28 (by positivity)) (norm_nonneg _)
          linarith
      _ ≤ 500 * fineA P ^ 2 * P.L ^ 10 * ‖y - x‖ := by
          have hmul := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hL_pow (sq_nonneg (fineA P))) (norm_nonneg (y - x))
          linarith only [hmul, show fineA P ^ 2 * (1050 * P.L ^ 8) * ‖y - x‖ = 1050 * fineA P ^ 2 * P.L ^ 8 * ‖y - x‖ by ring,
            show fineA P ^ 2 * (500 * P.L ^ 10) * ‖y - x‖ = 500 * fineA P ^ 2 * P.L ^ 10 * ‖y - x‖ by ring]
  intro z₁ z₂
  set L_H := 500 * fineA P ^ 2 * P.L ^ 10
  have hBc_le_LH : ∀ a b, ‖cutoffBcGrad P m A a - cutoffBcGrad P m A b‖ ≤ L_H * ‖a - b‖ := fun a b => by
    have h1 := hBc_lip a b
    have h2 : 2 * fineA P ^ 2 * P.L ^ 8 ≤ L_H := by
      dsimp [L_H]
      have h8 : P.L ^ 8 ≤ P.L ^ 10 := pow_le_pow_right₀ hL1 (by omega)
      have hmul := mul_le_mul_of_nonneg_left h8 (show 0 ≤ 2 * fineA P ^ 2 by positivity)
      have hmul2 : 2 * fineA P ^ 2 * P.L ^ 10 ≤ 500 * fineA P ^ 2 * P.L ^ 10 :=
        mul_le_mul_of_nonneg_right (by linarith [sq_nonneg (fineA P)]) (by positivity)
      linarith only [hmul, hmul2]
    exact le_trans h1 (mul_le_mul_of_nonneg_right h2 (norm_nonneg _))
  let seg : ℝ → EuclideanSpace ℝ (Fin d) := fun t => z₁ + t • (z₂ - z₁)
  let pSeg : ℝ → ℝ := fun t => scaledP P m A (fineSigma P) (seg t)
  have hpSeg_cont : Continuous pSeg := hp_cont.comp (continuous_const.add (continuous_id.smul continuous_const))
  by_cases hnone : ∀ t ∈ Set.Icc (0 : ℝ) 1, 6.5 < pSeg t
  · rw [(h_gt65 z₁ (by simpa [pSeg, seg] using hnone 0 ⟨le_rfl, zero_le_one⟩)).2,
        (h_gt65 z₂ (by simpa [pSeg, seg] using hnone 1 ⟨zero_le_one, le_rfl⟩)).2]
    exact hBc_le_LH z₁ z₂
  · push Not at hnone
    obtain ⟨t0, ht0_mem, ht0_le⟩ := hnone
    let S : Set ℝ := {t ∈ Set.Icc (0 : ℝ) 1 | pSeg t ≤ 7}
    have hS_ne : S.Nonempty := ⟨t0, ht0_mem, by linarith⟩
    have hS_cl : IsClosed S := isClosed_Icc.inter (isClosed_le hpSeg_cont continuous_const)
    have hS_bddB : BddBelow S := ⟨0, fun _ ht => ht.1.1⟩
    have hS_bddA : BddAbove S := ⟨1, fun _ ht => ht.1.2⟩
    set tL := sInf S
    set tR := sSup S
    have htL_mem : tL ∈ S := hS_cl.csInf_mem hS_ne hS_bddB
    have htR_mem : tR ∈ S := hS_cl.csSup_mem hS_ne hS_bddA
    have htLR : tL ≤ tR := le_trans (csInf_le hS_bddB ⟨ht0_mem, by linarith⟩) (le_csSup hS_bddA ⟨ht0_mem, by linarith⟩)
    have hmid_le8 : ∀ r ∈ Set.Icc (0 : ℝ) 1, scaledP P m A (fineSigma P) (seg tL + r • (seg tR - seg tL)) ≤ 8 := fun r hr => by
      have hpt : seg tL + r • (seg tR - seg tL) = (1 - r) • seg tL + r • seg tR := by module
      rw [hpt]
      have hcv := (scaledP_convexOn P m A (fineSigma P)).2 (Set.mem_univ (seg tL)) (Set.mem_univ (seg tR))
        (show 0 ≤ 1 - r by linarith [hr.2]) hr.1 (by ring)
      simp only [smul_eq_mul] at hcv
      have h7 : (1 - r) * scaledP P m A (fineSigma P) (seg tL) + r * scaledP P m A (fineSigma P) (seg tR) ≤ 7 := by
        nlinarith [htL_mem.2, htR_mem.2, hr.1, hr.2]
      linarith
    have hpart_mid : ‖cutoffHGrad P f m A (seg tR) - cutoffHGrad P f m A (seg tL)‖ ≤ L_H * ‖seg tR - seg tL‖ :=
      hH_lip_sub (seg tL) (seg tR) hmid_le8
    have hpart_L : ‖cutoffHGrad P f m A (seg tL) - cutoffHGrad P f m A z₁‖ ≤ L_H * ‖seg tL - z₁‖ := by
      rcases eq_or_lt_of_le htL_mem.1.1 with h0 | hpos
      · have heq : seg tL = z₁ := by dsimp [seg]; rw [← h0, zero_smul, add_zero]
        rw [heq, sub_self, norm_zero, sub_self, norm_zero, mul_zero]
      · have hp0 : 7 < pSeg 0 := by
          by_contra hle; push Not at hle
          have := csInf_le hS_bddB ⟨⟨le_rfl, zero_le_one⟩, hle⟩; linarith
        have hp0' : 6.5 < scaledP P m A (fineSigma P) z₁ := by
          have h := hp0; simp [pSeg, seg] at h; linarith
        have hpL : pSeg tL = 7 := by
          refine le_antisymm htL_mem.2 ?_
          by_contra hlt; push Not at hlt
          obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp (hpSeg_cont.continuousAt (x := tL)) (7 - pSeg tL) (by linarith)
          set t' := max 0 (tL - δ / 2)
          have ht'_lt : t' < tL := max_lt hpos (by linarith)
          have ht'_dist : dist t' tL < δ := by
            rw [Real.dist_eq, abs_of_neg (sub_neg.mpr ht'_lt)]; dsimp [t']; linarith [le_max_right (0 : ℝ) (tL - δ / 2)]
          have ht'_p : pSeg t' ≤ 7 := by
            have h1 := hball ht'_dist; rw [Real.dist_eq] at h1; linarith [(abs_lt.mp h1).2]
          have := csInf_le hS_bddB ⟨⟨le_max_left _ _, le_trans ht'_lt.le htL_mem.1.2⟩, ht'_p⟩
          linarith
        rw [(h_gt65 (seg tL) (by linarith [hpL])).2, (h_gt65 z₁ hp0').2]
        exact hBc_le_LH (seg tL) z₁
    have hpart_R : ‖cutoffHGrad P f m A z₂ - cutoffHGrad P f m A (seg tR)‖ ≤ L_H * ‖z₂ - seg tR‖ := by
      rcases eq_or_lt_of_le htR_mem.1.2 with h1 | hlt1
      · have heq : seg tR = z₂ := by dsimp [seg]; rw [h1, one_smul, add_sub_cancel]
        rw [heq, sub_self, norm_zero, sub_self, norm_zero, mul_zero]
      · have hp1 : 7 < pSeg 1 := by
          by_contra hle; push Not at hle
          have := le_csSup hS_bddA ⟨⟨zero_le_one, le_rfl⟩, hle⟩; linarith
        have hp1' : 6.5 < scaledP P m A (fineSigma P) z₂ := by
          have h := hp1; simp [pSeg, seg] at h; linarith
        have hpR : pSeg tR = 7 := by
          refine le_antisymm htR_mem.2 ?_
          by_contra hlt; push Not at hlt
          obtain ⟨δ, hδ, hball⟩ := Metric.continuousAt_iff.mp (hpSeg_cont.continuousAt (x := tR)) (7 - pSeg tR) (by linarith)
          set t' := min 1 (tR + δ / 2)
          have ht'_gt : tR < t' := lt_min hlt1 (by linarith)
          have ht'_dist : dist t' tR < δ := by
            rw [Real.dist_eq, abs_of_pos (sub_pos.mpr ht'_gt)]; dsimp [t']; linarith [min_le_right (1 : ℝ) (tR + δ / 2)]
          have ht'_p : pSeg t' ≤ 7 := by
            have h1 := hball ht'_dist; rw [Real.dist_eq] at h1; linarith [(abs_lt.mp h1).2]
          have := le_csSup hS_bddA ⟨⟨le_trans htR_mem.1.1 ht'_gt.le, min_le_left _ _⟩, ht'_p⟩
          linarith
        rw [(h_gt65 z₂ hp1').2, (h_gt65 (seg tR) (by linarith [hpR])).2]
        exact hBc_le_LH z₂ (seg tR)
    have hseg_sum : ‖seg tL - z₁‖ + ‖seg tR - seg tL‖ + ‖z₂ - seg tR‖ = ‖z₁ - z₂‖ := by
      have d1 : seg tL - z₁ = tL • (z₂ - z₁) := by dsimp [seg]; module
      have d2 : seg tR - seg tL = (tR - tL) • (z₂ - z₁) := by dsimp [seg]; module
      have d3 : z₂ - seg tR = (1 - tR) • (z₂ - z₁) := by dsimp [seg]; module
      rw [d1, d2, d3, norm_smul, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, Real.norm_eq_abs,
        abs_of_nonneg htL_mem.1.1, abs_of_nonneg (sub_nonneg.mpr htLR), abs_of_nonneg (sub_nonneg.mpr htR_mem.1.2),
        norm_sub_rev z₁ z₂]
      ring
    have htri : ‖cutoffHGrad P f m A z₁ - cutoffHGrad P f m A z₂‖ ≤
        ‖cutoffHGrad P f m A (seg tL) - cutoffHGrad P f m A z₁‖ +
        ‖cutoffHGrad P f m A (seg tR) - cutoffHGrad P f m A (seg tL)‖ +
        ‖cutoffHGrad P f m A z₂ - cutoffHGrad P f m A (seg tR)‖ := by
      rw [norm_sub_rev (cutoffHGrad P f m A z₁)]
      have heq : cutoffHGrad P f m A z₂ - cutoffHGrad P f m A z₁ =
          (cutoffHGrad P f m A (seg tL) - cutoffHGrad P f m A z₁) +
          (cutoffHGrad P f m A (seg tR) - cutoffHGrad P f m A (seg tL)) +
          (cutoffHGrad P f m A z₂ - cutoffHGrad P f m A (seg tR)) := by abel
      rw [heq]; exact le_trans (norm_add_le _ _) (add_le_add (norm_add_le _ _) le_rfl)
    calc ‖cutoffHGrad P f m A z₁ - cutoffHGrad P f m A z₂‖
        ≤ L_H * ‖seg tL - z₁‖ + L_H * ‖seg tR - seg tL‖ + L_H * ‖z₂ - seg tR‖ := by linarith only [htri, hpart_L, hpart_mid, hpart_R]
      _ = L_H * (‖seg tL - z₁‖ + ‖seg tR - seg tL‖ + ‖z₂ - seg tR‖) := by ring
      _ = L_H * ‖z₁ - z₂‖ := by rw [hseg_sum]

/-- **Section 7.1a Master Theorem (`cutoffH_properties`)**:
For sufficiently large universal constant `C₀_cut`, on any `GoodFrame P f c m A`:
1. `H = F` on `p ≤ 1`, `H ≥ F` on `p ≤ 8`, `H ≥ 11` on `p > 8` (and `H = B_c` on `p > 6.5`),
2. `H(z) ≥ f(π(m + A R z))` and `H(z) ≥ f_0` everywhere (so `H_1 ≥ 0`),
3. `HasFDerivAt H (innerSL ℝ (∇ H(z))) z` everywhere,
4. `ConvexOn ℝ Set.univ H`,
5. `‖∇ H(z)‖ ≤ 20 a L` everywhere (hence `≤ 20 a L³`),
6. `‖∇ H(z₁) - ∇ H(z₂)‖ ≤ 500 a² L¹⁰ ‖z₁ - z₂‖` everywhere. -/
theorem cutoffH_properties :
    ∃ C₀_cut : ℝ, 500000 ≤ C₀_cut ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_cut ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ},
            GoodFrame P f c m A →
              (∀ z, scaledP P m A (fineSigma P) z ≤ 1 → cutoffH P f m A z = scaledF P f m A (fineSigma P) z) ∧
              (∀ z, scaledP P m A (fineSigma P) z ≤ 8 → scaledF P f m A (fineSigma P) z ≤ cutoffH P f m A z) ∧
              (∀ z, 8 < scaledP P m A (fineSigma P) z → 11 ≤ cutoffH P f m A z) ∧
              (∀ z, 6.5 < scaledP P m A (fineSigma P) z →
                cutoffH P f m A z = cutoffBc P m A z ∧ cutoffHGrad P f m A z = cutoffBcGrad P m A z) ∧
              (∀ z, f (radProj P.G (m + matApply A (P.R • z))) ≤ cutoffH P f m A z) ∧
              (∀ z, radMin f P.G ≤ cutoffH P f m A z) ∧
              (∀ z, HasFDerivAt (cutoffH P f m A) (innerSL ℝ (cutoffHGrad P f m A z)) z) ∧
              ConvexOn ℝ Set.univ (cutoffH P f m A) ∧
              (∀ z, ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L) ∧
              (∀ z₁ z₂, ‖cutoffHGrad P f m A z₁ - cutoffHGrad P f m A z₂‖ ≤
                500 * fineA P ^ 2 * P.L ^ 10 * ‖z₁ - z₂‖) := by
  obtain ⟨C₀_sd, hC_sd, hsd⟩ := scaled_deriv_bounds_on_sublevel
  refine ⟨C₀_sd, hC_sd, fun {d} P hC₀ {f} hf {c} {m} {A} hgf => ?_⟩
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_sd hC₀) P.L_ge_C0
  have hL1 := P.L_ge_one; have hL20 : 20 ≤ P.L := by linarith
  have hσ0 := fineSigma_pos P; have hσ1 := fineSigma_le_one P
  have ha0 := fineA_pos P; have ha1 := fineA_ge_one P
  have hRσ : P.R / fineSigma P = fineA P := div_fineSigma_eq_fineA P
  have hsd_use : ∀ {z : EuclideanSpace ℝ (Fin d)}, scaledP P m A (fineSigma P) z ≤ 8 →
      ‖scaledPGrad P m A (fineSigma P) z‖ ≤ 10 * (P.R / fineSigma P) * P.L ∧
      ‖scaledFGrad P f m A (fineSigma P) z‖ ≤ 12 * (P.R / fineSigma P) * P.L ∧
      (∀ u : EuclideanSpace ℝ (Fin d),
        |inner ℝ (∫ w, (radPenalty P.G (m + matApply A (P.R • z + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) u -
          scaledP P m A (fineSigma P) z * inner ℝ u u| ≤ 10 * P.L ^ 2 * ‖u‖ ^ 2) ∧
      (∀ u : EuclideanSpace ℝ (Fin d),
        |inner ℝ (∫ w, (radExt f P.G (m + matApply A (P.R • z + fineSigma P • w)) * inner ℝ u w) • w ∂stdGauss d) u -
          scaledF P f m A (fineSigma P) z * inner ℝ u u| ≤ 12 * P.L ^ 2 * ‖u‖ ^ 2) :=
    fun {z} hp8 => hsd P hC₀ hf hgf.opNorm_le hσ0 hσ1 hp8
  have hp0_le : scaledP P m A (fineSigma P) 0 ≤ P.h := scaledP_zero_le_of_goodFrame P hf hgf hσ0.le hσ1
  have hp0_lt8 : scaledP P m A (fineSigma P) 0 < 8 := by linarith [hp0_le, P.h_le_cent]
  have hgrad_p : ∀ x, scaledP P m A (fineSigma P) x ≤ 8 → ‖scaledPGrad P m A (fineSigma P) x‖ ≤ cutoffKp P := fun x hx => by
    have h1 := (hsd_use hx).1; rwa [hRσ] at h1
  have ⟨hpc_eq, hpc_gt8⟩ := cutoffPc_exact_of_sublevel P m A hp0_lt8 hgrad_p
  have ⟨hQ_fd, hQ_geq, hQ_norm, hQ_lip, hQ_conv⟩ := cutoffQ_fderiv_and_lipschitz P m A
  have ⟨hw0_bd, _, hw0_mono, hw0_lip, _, _⟩ := blendW0_properties P hL20
  have ⟨hρ_d, hρ_zero, hρ_ge1, hρ_max, hρ_conv⟩ := blendRho_properties P hL20
  -- Moreau slack `(1/2) ℓ K_p^2 = 50 / L^6 ≤ 0.01`:
  have hslack : (1 / 2 : ℝ) * cutoffEll P * cutoffKp P ^ 2 ≤ (1 / 100 : ℝ) := by
    unfold cutoffEll cutoffKp
    have heq : (1 / 2 : ℝ) * (fineA P ^ 2 * P.L ^ 8)⁻¹ * (10 * fineA P * P.L) ^ 2 = 50 / P.L ^ 6 := by
      have ha_ne : fineA P ≠ 0 := ha0.ne'; have hL_ne : P.L ≠ 0 := P.L_pos.ne'
      field_simp [ha_ne, hL_ne]; ring
    rw [heq, div_le_iff₀ (pow_pos P.L_pos 6)]
    have hL6 : (5000 : ℝ) ≤ P.L ^ 6 := by
      calc (5000 : ℝ) ≤ (500000 : ℝ) ^ 6 := by norm_num
        _ ≤ P.L ^ 6 := pow_le_pow_left₀ (by norm_num) hL_ge 6
    linarith
  have hQ_close : ∀ z, cutoffPc P m A z - 1 / 100 ≤ cutoffQ P m A z ∧ cutoffQ P m A z ≤ cutoffPc P m A z := fun z => by
    have ⟨h1, h2⟩ := cutoffQ_bounds P m A z; exact ⟨by linarith only [h1, hslack], h2⟩
  -- Key overlap property: on `6.5 < p(z) ≤ 8`, `F(z) - B_c(z) < -1`, so `ρ(F - B_c) = 0` and `w_0(F - B_c) = 0`!
  have hneg_overlap : ∀ z, 6.5 < scaledP P m A (fineSigma P) z → scaledP P m A (fineSigma P) z ≤ 8 →
      scaledF P f m A (fineSigma P) z - cutoffBc P m A z ≤ -1 := fun z hp65 hp8 => by
    have ⟨_, hU_le, _⟩ := scaledU_bounds P hf m A (fineSigma P) z
    have hQ_ge : scaledP P m A (fineSigma P) z - 1 / 100 ≤ cutoffQ P m A z := by
      rw [← hpc_eq z hp8]; exact (hQ_close z).1
    have hδ_le : radDelta P.G ≤ 1 / 100 := by unfold radDelta; linarith [P.hG1]
    have hU_eq : scaledF P f m A (fineSigma P) z = scaledP P m A (fineSigma P) z + scaledU P f m A (fineSigma P) z := by
      unfold scaledU; ring
    have hBc_def : cutoffBc P m A z = 2 * cutoffQ P m A z - 4 := rfl
    nlinarith [scaledP_nonneg P m A (fineSigma P) z]
  -- (1) `H = F` on `p ≤ 1`:
  have h_eq_F : ∀ z, scaledP P m A (fineSigma P) z ≤ 1 → cutoffH P f m A z = scaledF P f m A (fineSigma P) z := fun z hp1 => by
    have hp8 : scaledP P m A (fineSigma P) z ≤ 8 := by linarith
    unfold cutoffH; simp only [hp8, ↓reduceIte]
    have hBc_le : cutoffBc P m A z ≤ -2 := by
      have hQ_le := (hQ_close z).2
      rw [hpc_eq z hp8] at hQ_le
      unfold cutoffBc; linarith
    have hF_nn : 0 ≤ scaledF P f m A (fineSigma P) z := by
      have h3 := (scaledU_bounds P hf m A (fineSigma P) z).2.2
      have hf0 := (radMin_bounds hf P.hG0 P.hG1).1
      linarith [scaledP_nonneg P m A (fineSigma P) z]
    rw [hρ_ge1 _ (by linarith)]; ring
  -- (2) `H ≥ F` on `p ≤ 8`:
  have h_ge_F : ∀ z, scaledP P m A (fineSigma P) z ≤ 8 → scaledF P f m A (fineSigma P) z ≤ cutoffH P f m A z := fun z hp8 => by
    unfold cutoffH; simp only [hp8, ↓reduceIte]
    have h1 := le_trans (le_max_right 0 _) (hρ_max (scaledF P f m A (fineSigma P) z - cutoffBc P m A z))
    linarith
  -- (3) `H ≥ 11` on `p > 8`:
  have h_gt8 : ∀ z, 8 < scaledP P m A (fineSigma P) z → 11 ≤ cutoffH P f m A z := fun z hp8 => by
    unfold cutoffH; simp only [not_le.mpr hp8, ↓reduceIte]
    have hpc := hpc_gt8 z hp8
    have hQ := (hQ_close z).1
    unfold cutoffBc; linarith
  -- (4) `H = B_c` and `∇H = ∇B_c` on `p > 6.5`:
  have h_gt65 : ∀ z, 6.5 < scaledP P m A (fineSigma P) z →
      cutoffH P f m A z = cutoffBc P m A z ∧ cutoffHGrad P f m A z = cutoffBcGrad P m A z := fun z hp65 => by
    by_cases hp8 : scaledP P m A (fineSigma P) z ≤ 8
    · have hle := hneg_overlap z hp65 hp8
      constructor
      · unfold cutoffH; simp only [hp8, ↓reduceIte, hρ_zero _ hle, add_zero]
      · unfold cutoffHGrad; simp only [hp8, ↓reduceIte]
        have hw0 : blendW0 P (scaledF P f m A (fineSigma P) z - cutoffBc P m A z) = 0 := by
          unfold blendW0; simp [hle]
        simp [hw0]
    · constructor
      · unfold cutoffH; simp only [hp8, ↓reduceIte]
      · unfold cutoffHGrad; simp only [hp8, ↓reduceIte]
  -- (5) `H(z) ≥ f(π(m + A R z))` and (6) `H(z) ≥ f_0`:
  have h_ge_f : ∀ z, f (radProj P.G (m + matApply A (P.R • z))) ≤ cutoffH P f m A z := fun z => by
    by_cases hp8 : scaledP P m A (fineSigma P) z ≤ 8
    · exact le_trans (f_radProj_le_scaledF P hf m A (fineSigma P) z) (h_ge_F z hp8)
    · have hfb := (hf.2.2 (radProj P.G (m + matApply A (P.R • z)))
        (radProj_mem_unitBall P.hG0 P.hG1 (m + matApply A (P.R • z)))).2
      linarith [h_gt8 z (not_le.mp hp8)]
  have h_ge_f0 : ∀ z, radMin f P.G ≤ cutoffH P f m A z := fun z => by
    by_cases hp8 : scaledP P m A (fineSigma P) z ≤ 8
    · have h3 := (scaledU_bounds P hf m A (fineSigma P) z).2.2
      linarith [h_ge_F z hp8, scaledP_nonneg P m A (fineSigma P) z]
    · have hbd := radMin_bounds hf P.hG0 P.hG1
      have h1 : radMin f P.G ≤ 2 := by
        have hinf : ⨅ x : UnitBall d, f x.1 ≤ 1 := by
          have hbdd : BddBelow (Set.range fun x : UnitBall d => f x.1) := ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
          exact le_trans (ciInf_le hbdd ⟨0, zero_mem_unitBall⟩) (hf.2.2 0 zero_mem_unitBall).2
        unfold radDelta at hbd; linarith [hbd.2.2, P.hG1]
      linarith [h_gt8 z (not_le.mp hp8)]
  -- (7) Exact Fréchet derivative `HasFDerivAt (cutoffH P f m A) (innerSL ℝ (cutoffHGrad P f m A z)) z`:
  have hp_cont := continuous_scaledP P m A hσ0.ne'
  have h_fderiv : ∀ z, HasFDerivAt (cutoffH P f m A) (innerSL ℝ (cutoffHGrad P f m A z)) z := fun z => by
    by_cases hp7 : scaledP P m A (fineSigma P) z < 7.5
    · -- Open neighborhood `{p < 8}`: `H = B_c + ρ(F - B_c)` identically!
      have hU : IsOpen {x | scaledP P m A (fineSigma P) x < 8} := isOpen_lt hp_cont continuous_const
      have hev : cutoffH P f m A =ᶠ[nhds z] fun x =>
          cutoffBc P m A x + blendRho P (scaledF P f m A (fineSigma P) x - cutoffBc P m A x) := by
        filter_upwards [hU.mem_nhds (show scaledP P m A (fineSigma P) z < 8 by linarith)] with x hx
        unfold cutoffH; simp only [hx.le, ↓reduceIte]
      have hBc_fd := hasFDerivAt_cutoffBc P m A z
      have hF_fd := hasFDerivAt_scaledF P hf m A hσ0.ne' z
      have hcomp := (hρ_d (scaledF P f m A (fineSigma P) z - cutoffBc P m A z)).comp_hasFDerivAt z (hF_fd.sub hBc_fd)
      have hadd := hBc_fd.add hcomp
      refine (hadd.congr_of_eventuallyEq hev).congr_fderiv ?_
      ext v
      have hp8 : scaledP P m A (fineSigma P) z ≤ 8 := by linarith
      unfold cutoffHGrad; simp only [hp8, ↓reduceIte]
      simp only [add_apply, smul_apply, sub_apply, innerSL_apply_apply,
        inner_add_left, real_inner_smul_left]
      ring
    · -- Open neighborhood `{p > 6.5}`: `H = B_c` identically!
      have hp65 : 6.5 < scaledP P m A (fineSigma P) z := by linarith
      have hU : IsOpen {x | 6.5 < scaledP P m A (fineSigma P) x} := isOpen_lt continuous_const hp_cont
      have hev : cutoffH P f m A =ᶠ[nhds z] cutoffBc P m A := by
        filter_upwards [hU.mem_nhds hp65] with x hx
        exact (h_gt65 x hx).1
      rw [(h_gt65 z hp65).2]
      exact (hasFDerivAt_cutoffBc P m A z).congr_of_eventuallyEq hev
  -- (8) Global convexity via `convexOn_of_two_open_convex`!
  have h_conv : ConvexOn ℝ Set.univ (cutoffH P f m A) := by
    let U₁ := {x : EuclideanSpace ℝ (Fin d) | scaledP P m A (fineSigma P) x < 8}
    let U₂ := {x : EuclideanSpace ℝ (Fin d) | 6.5 < scaledP P m A (fineSigma P) x}
    have hU₁ : IsOpen U₁ := isOpen_lt hp_cont continuous_const
    have hU₂ : IsOpen U₂ := isOpen_lt continuous_const hp_cont
    have hcov : U₁ ∪ U₂ = Set.univ := by
      ext x; simp only [Set.mem_union, Set.mem_univ, iff_true, U₁, U₂, Set.mem_ofPred_eq]
      rcases lt_or_ge (scaledP P m A (fineSigma P) x) 8 with h | h; exact Or.inl h; exact Or.inr (by linarith)
    -- Helper: if `H` is convex on a segment `[x, y]`, then `0 ≤ ⟨∇H(y) - ∇H(x), y - x⟩`!
    have hmon_of_seg_conv : ∀ x y : EuclideanSpace ℝ (Fin d),
        (∀ a b : ℝ, 0 ≤ a → 0 ≤ b → a + b = 1 →
          cutoffH P f m A (a • x + b • y) ≤ a * cutoffH P f m A x + b * cutoffH P f m A y) →
        0 ≤ inner ℝ (cutoffHGrad P f m A y - cutoffHGrad P f m A x) (y - x) := fun x y hseg => by
      let g : ℝ → ℝ := fun t => cutoffH P f m A (x + t • (y - x))
      have hg0 : HasDerivAt g (inner ℝ (cutoffHGrad P f m A x) (y - x)) 0 := by
        have hfd' : HasFDerivAt (cutoffH P f m A) (innerSL ℝ (cutoffHGrad P f m A x))
            ((fun r : ℝ => x + r • (y - x)) 0) := by simpa using h_fderiv x
        exact (hfd'.comp_hasDerivAt (0 : ℝ) (hasDerivAt_line x (y - x) 0)).congr_deriv (by rw [innerSL_apply_apply])
      have hg1 : HasDerivAt g (inner ℝ (cutoffHGrad P f m A y) (y - x)) 1 := by
        have hfd' : HasFDerivAt (cutoffH P f m A) (innerSL ℝ (cutoffHGrad P f m A y))
            ((fun r : ℝ => x + r • (y - x)) 1) := by simpa using h_fderiv y
        exact (hfd'.comp_hasDerivAt (1 : ℝ) (hasDerivAt_line x (y - x) 1)).congr_deriv (by rw [innerSL_apply_apply])
      have hle0 : inner ℝ (cutoffHGrad P f m A x) (y - x) ≤ g 1 - g 0 := by
        have htend : Tendsto (fun t : ℝ => (g t - g 0) / t) (nhdsWithin 0 (Set.Ioi 0))
            (nhds (inner ℝ (cutoffHGrad P f m A x) (y - x))) :=
          hg0.tendsto_slope_zero_right.congr' (Filter.Eventually.of_forall fun t => by simp [smul_eq_mul, div_eq_inv_mul])
        refine le_of_tendsto htend ?_
        filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with t ht
        have hcv := hseg (1 - t) t (by linarith [ht.2]) ht.1.le (by ring)
        have hpt : (1 - t) • x + t • y = x + t • (y - x) := by module
        rw [hpt] at hcv
        have h0 : g 0 = cutoffH P f m A x := by simp [g]
        have h1 : g 1 = cutoffH P f m A y := by simp [g]
        rw [div_le_iff₀ ht.1, h0, h1]; nlinarith
      have hge1 : g 1 - g 0 ≤ inner ℝ (cutoffHGrad P f m A y) (y - x) := by
        have htend : Tendsto (fun t : ℝ => (g (1 - t) - g 1) / (-t)) (nhdsWithin 0 (Set.Ioi 0))
            (nhds (inner ℝ (cutoffHGrad P f m A y) (y - x))) := by
          have h1 := hg1.tendsto_slope_zero_left
          have hneg : Tendsto (fun t : ℝ => -t) (nhdsWithin 0 (Set.Ioi 0)) (nhdsWithin 0 (Set.Iio 0)) :=
            tendsto_nhdsWithin_of_tendsto_nhds_of_eventually_within _
              (by simpa using (continuous_neg.continuousAt (x := (0 : ℝ))).tendsto.mono_left nhdsWithin_le_nhds)
              (eventually_nhdsWithin_of_forall fun t ht => show -t < 0 by linarith [Set.mem_Ioi.mp ht])
          refine (h1.comp hneg).congr' (Filter.Eventually.of_forall fun t => by simp [Function.comp_apply, smul_eq_mul, div_eq_inv_mul, sub_eq_add_neg])
        refine ge_of_tendsto htend ?_
        filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with t ht
        have hcv := hseg t (1 - t) ht.1.le (by linarith [ht.2]) (by ring)
        have hpt : t • x + (1 - t) • y = x + (1 - t) • (y - x) := by module
        rw [hpt] at hcv
        have h0 : g 0 = cutoffH P f m A x := by simp [g]
        have h1 : g 1 = cutoffH P f m A y := by simp [g]
        have hneg_t : -t < 0 := by linarith [ht.1]
        rw [le_div_iff_of_neg hneg_t, h0, h1]; nlinarith
      rw [inner_sub_left]; linarith
    refine convexOn_of_two_open_convex h_fderiv hU₁ hU₂ hcov (fun x hx y hy hall => ?_) (fun x hx y hy hall => ?_)
    · -- On `U₁`: `H = B_c + ρ(F - B_c)` where `(b, f) ↦ b + ρ(f - b)` is convex and nondecreasing in BOTH inputs!
      refine hmon_of_seg_conv x y fun a b ha hb hab => ?_
      have hmid : a • x + b • y ∈ U₁ := by
        have heq : a • x + b • y = (1 - b) • x + b • y := by rw [show a = 1 - b by linarith]
        rw [heq]; exact hall b ⟨hb, by linarith⟩
      have hx8 : scaledP P m A (fineSigma P) x ≤ 8 := hx.le
      have hy8 : scaledP P m A (fineSigma P) y ≤ 8 := hy.le
      have hm8 : scaledP P m A (fineSigma P) (a • x + b • y) ≤ 8 := hmid.le
      unfold cutoffH; simp only [hm8, hx8, hy8, ↓reduceIte]
      -- Monotonicity of `b ↦ b + ρ(f - b)` (since `1 - w_0 ≥ 0`) and `f ↦ b + ρ(f - b)` (since `w_0 ≥ 0`):
      have hmon_b : ∀ f0 b₁ b₂, b₁ ≤ b₂ → b₁ + blendRho P (f0 - b₁) ≤ b₂ + blendRho P (f0 - b₂) := fun f0 b₁ b₂ hle => by
        rcases eq_or_lt_of_le hle with rfl | hlt
        · exact le_rfl
        · have hd : ∀ t, HasDerivAt (fun s : ℝ => s + blendRho P (f0 - s)) (1 - blendW0 P (f0 - t)) t := fun t => by
            have hlin : HasDerivAt (fun s : ℝ => f0 - s) (-1 : ℝ) t := by
              simpa using (hasDerivAt_id t).const_sub f0
            have h1 := (hasDerivAt_id t).add ((hρ_d (f0 - t)).comp t hlin)
            refine h1.congr_deriv ?_; ring
          obtain ⟨c, _, hslope⟩ := exists_hasDerivAt_eq_slope (fun s : ℝ => s + blendRho P (f0 - s))
            (fun t => 1 - blendW0 P (f0 - t)) hlt (fun t _ => (hd t).continuousAt.continuousWithinAt) (fun t _ => hd t)
          have hnn : 0 ≤ 1 - blendW0 P (f0 - c) := by linarith [(hw0_bd (f0 - c)).2]
          have hpos : 0 < b₂ - b₁ := sub_pos.mpr hlt
          have heq : (b₂ + blendRho P (f0 - b₂)) - (b₁ + blendRho P (f0 - b₁)) = (1 - blendW0 P (f0 - c)) * (b₂ - b₁) := by
            field_simp [hpos.ne'] at hslope; linarith
          nlinarith
      have hmon_f : ∀ b0 f₁ f₂, f₁ ≤ f₂ → b0 + blendRho P (f₁ - b0) ≤ b0 + blendRho P (f₂ - b0) := fun b0 f₁ f₂ hle => by
        rcases eq_or_lt_of_le hle with rfl | hlt
        · exact le_rfl
        · obtain ⟨c, _, hslope⟩ := exists_hasDerivAt_eq_slope (blendRho P) (blendW0 P)
            (show f₁ - b0 < f₂ - b0 by linarith) (fun t _ => (hρ_d t).continuousAt.continuousWithinAt) (fun t _ => hρ_d t)
          have hnn : 0 ≤ blendW0 P c := (hw0_bd c).1
          have hpos : 0 < (f₂ - b0) - (f₁ - b0) := by linarith
          have heq : blendRho P (f₂ - b0) - blendRho P (f₁ - b0) = blendW0 P c * ((f₂ - b0) - (f₁ - b0)) := by
            field_simp [hpos.ne'] at hslope; linarith
          nlinarith
      have hBc_conv : cutoffBc P m A (a • x + b • y) ≤ a * cutoffBc P m A x + b * cutoffBc P m A y := by
        unfold cutoffBc
        have hq := hQ_conv.2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
        simp only [smul_eq_mul] at hq
        have h4 : 4 = a * 4 + b * 4 := by linarith
        linarith
      have hF_conv := (scaledF_convexOn P hf m A (fineSigma P)).2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
      simp only [smul_eq_mul] at hF_conv
      set bM := a * cutoffBc P m A x + b * cutoffBc P m A y
      set fM := a * scaledF P f m A (fineSigma P) x + b * scaledF P f m A (fineSigma P) y
      calc cutoffBc P m A (a • x + b • y) + blendRho P (scaledF P f m A (fineSigma P) (a • x + b • y) - cutoffBc P m A (a • x + b • y))
          ≤ cutoffBc P m A (a • x + b • y) + blendRho P (fM - cutoffBc P m A (a • x + b • y)) :=
            hmon_f _ _ _ hF_conv
        _ ≤ bM + blendRho P (fM - bM) := hmon_b fM _ _ hBc_conv
        _ ≤ a * (cutoffBc P m A x + blendRho P (scaledF P f m A (fineSigma P) x - cutoffBc P m A x)) +
              b * (cutoffBc P m A y + blendRho P (scaledF P f m A (fineSigma P) y - cutoffBc P m A y)) := by
            have hlin : fM - bM = a * (scaledF P f m A (fineSigma P) x - cutoffBc P m A x) +
                b * (scaledF P f m A (fineSigma P) y - cutoffBc P m A y) := by dsimp [fM, bM]; ring
            rw [hlin]
            have hrc := hρ_conv.2
              (Set.mem_univ (scaledF P f m A (fineSigma P) x - cutoffBc P m A x))
              (Set.mem_univ (scaledF P f m A (fineSigma P) y - cutoffBc P m A y)) ha hb hab
            simp only [smul_eq_mul] at hrc
            dsimp [bM]; linarith
    · -- On `U₂`: `H = B_c`, which is convex!
      refine hmon_of_seg_conv x y fun a b ha hb hab => ?_
      have hmid : a • x + b • y ∈ U₂ := by
        have heq : a • x + b • y = (1 - b) • x + b • y := by rw [show a = 1 - b by linarith]
        rw [heq]; exact hall b ⟨hb, by linarith⟩
      rw [(h_gt65 _ hmid).1, (h_gt65 x hx).1, (h_gt65 y hy).1]
      unfold cutoffBc
      have hq := hQ_conv.2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
      simp only [smul_eq_mul] at hq
      have h4 : 4 = a * 4 + b * 4 := by linarith
      linarith
  -- (9) Gradient norm bound `‖∇ H(z)‖ ≤ 20 a L`:
  have hBc_norm : ∀ z, ‖cutoffBcGrad P m A z‖ ≤ 20 * fineA P * P.L := fun z => by
    unfold cutoffBcGrad; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    have h1 := hQ_norm z; unfold cutoffKp at h1; linarith
  have h_gnorm : ∀ z, ‖cutoffHGrad P f m A z‖ ≤ 20 * fineA P * P.L := fun z => by
    unfold cutoffHGrad; split_ifs with hp8
    · set w := blendW0 P (scaledF P f m A (fineSigma P) z - cutoffBc P m A z)
      have ⟨hw0, hw1⟩ := hw0_bd (scaledF P f m A (fineSigma P) z - cutoffBc P m A z)
      have hF_g : ‖scaledFGrad P f m A (fineSigma P) z‖ ≤ 12 * fineA P * P.L := by
        have := (hsd_use hp8).2.1; rwa [hRσ] at this
      calc ‖(1 - w) • cutoffBcGrad P m A z + w • scaledFGrad P f m A (fineSigma P) z‖
          ≤ ‖(1 - w) • cutoffBcGrad P m A z‖ + ‖w • scaledFGrad P f m A (fineSigma P) z‖ := norm_add_le _ _
        _ = (1 - w) * ‖cutoffBcGrad P m A z‖ + w * ‖scaledFGrad P f m A (fineSigma P) z‖ := by
            rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (by linarith), abs_of_nonneg hw0]
        _ ≤ (1 - w) * (20 * fineA P * P.L) + w * (20 * fineA P * P.L) :=
            add_le_add (mul_le_mul_of_nonneg_left (hBc_norm z) (by linarith))
              (mul_le_mul_of_nonneg_left (by linarith [hF_g, mul_pos ha0 P.L_pos]) hw0)
        _ = 20 * fineA P * P.L := by ring
    · exact hBc_norm z
  -- (10) Global gradient Lipschitz bound `‖∇ H(z₁) - ∇ H(z₂)‖ ≤ 500 a² L¹⁰ ‖z₁ - z₂‖`:
  have h_glip := cutoffH_grad_lipschitz P hL_ge hf m A
    (fun z hz => by have := (hsd_use hz).2.1; rwa [hRσ] at this)
    (fun z hz => (hsd_use hz).2.2.2) hQ_norm hQ_lip hw0_bd hw0_lip h_gt65
  exact ⟨h_eq_F, h_ge_F, h_gt8, h_gt65, h_ge_f, h_ge_f0, h_fderiv, h_conv, h_gnorm, h_glip⟩

/-- Normalized `H_1` corollaries on any `GoodFrame`. -/
lemma cutoffH1_properties {P : StageParams d} {f : EuclideanSpace ℝ (Fin d) → ℝ}
    {m : EuclideanSpace ℝ (Fin d)} {A : Matrix (Fin d) (Fin d) ℝ}
    (hf0 : ∀ z, radMin f P.G ≤ cutoffH P f m A z)
    (hfd : ∀ z, HasFDerivAt (cutoffH P f m A) (innerSL ℝ (cutoffHGrad P f m A z)) z)
    (hconv : ConvexOn ℝ Set.univ (cutoffH P f m A))
    {M₁ M₂ : ℝ} (hgn : ∀ z, ‖cutoffHGrad P f m A z‖ ≤ M₁)
    (hgl : ∀ z₁ z₂, ‖cutoffHGrad P f m A z₁ - cutoffHGrad P f m A z₂‖ ≤ M₂ * ‖z₁ - z₂‖) :
    (∀ z, 0 ≤ cutoffH1 P f m A z) ∧
    (∀ z, HasFDerivAt (cutoffH1 P f m A) (innerSL ℝ (cutoffH1Grad P f m A z)) z) ∧
    ConvexOn ℝ Set.univ (cutoffH1 P f m A) ∧
    (∀ z, ‖cutoffH1Grad P f m A z‖ ≤ M₁ / P.G) ∧
    (∀ z₁ z₂, ‖cutoffH1Grad P f m A z₁ - cutoffH1Grad P f m A z₂‖ ≤ (M₂ / P.G) * ‖z₁ - z₂‖) := by
  have hG0 := P.hG0
  refine ⟨fun z => div_nonneg (sub_nonneg.mpr (hf0 z)) hG0.le, fun z => ?_, ?_, fun z => ?_, fun z₁ z₂ => ?_⟩
  · have heq : cutoffH1 P f m A = fun x => (cutoffH P f m A x - radMin f P.G) * (P.G)⁻¹ :=
      funext fun x => by unfold cutoffH1; rw [div_eq_mul_inv]
    rw [heq]
    have h1 := ((hfd z).sub (hasFDerivAt_const (radMin f P.G) z)).mul_const (P.G)⁻¹
    refine h1.congr_fderiv ?_
    ext v; unfold cutoffH1Grad
    simp only [smul_apply, sub_zero, innerSL_apply_apply, real_inner_smul_left, smul_eq_mul]
  · refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    unfold cutoffH1
    have h1 := hconv.2 (Set.mem_univ x) (Set.mem_univ y) ha hb hab
    simp only [smul_eq_mul] at h1 ⊢
    have hr : radMin f P.G = a * radMin f P.G + b * radMin f P.G := by
      rw [← add_mul, hab, one_mul]
    rw [div_le_iff₀ hG0]
    have h2 : (a * ((cutoffH P f m A x - radMin f P.G) / P.G) + b * ((cutoffH P f m A y - radMin f P.G) / P.G)) * P.G =
        a * cutoffH P f m A x + b * cutoffH P f m A y - radMin f P.G := by
      field_simp [hG0.ne']; linarith
    rw [h2]; linarith
  · unfold cutoffH1Grad; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0), inv_mul_eq_div]
    exact div_le_div_of_nonneg_right (hgn z) hG0.le
  · unfold cutoffH1Grad; rw [← smul_sub, norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hG0)]
    calc P.G⁻¹ * ‖cutoffHGrad P f m A z₁ - cutoffHGrad P f m A z₂‖
        ≤ P.G⁻¹ * (M₂ * ‖z₁ - z₂‖) := mul_le_mul_of_nonneg_left (hgl z₁ z₂) (inv_pos.mpr hG0).le
      _ = (M₂ / P.G) * ‖z₁ - z₂‖ := by ring

end CutoffH

end ML2BCO

