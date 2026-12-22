module

public import ML2BCOLean.FrameConc

/-!
# Section 6.3: Focus Inequality, Depth/Bill Bounds, No Early Stop, Gaussian Width, and Run Cost

This module completes the deterministic and expected-cost analysis of `frameRunKernel` (Section 6.3
of `main.tex`), turning `FrameGoodEvent P f τ` into all geometric properties of `GoodFrame`:
1. **`frameStepExcess`** (`B_t = F_t - b_t ≥ 0`) and **`frame_focus_step`** (`eq:focus` applied to
   both real and virtual steps).
2. **`frame_bill_and_curv`** (`eq:bill` with retained `(3/2) β ∑ x_tᵀ M_t x_t` curvature term).
3. **`frame_no_stop_and_bill_bounds`**: on `FrameGoodEvent P f τ`, induction proves `‖x_j(x₀)‖ < D`,
   `‖μ_j‖ < 4 D`, hence NO early stop (`stopIdx = nFrame`, `stopped = false`), `‖x_j(b₀ c)‖ ≤ D`
   for any warm point `c ∈ UnitBall d` with `f c ≤ radMin f G + G`, and
   `∑_{t < n} B_t ≤ 5000 n h / L²`.
4. **`frame_width_le`** (`eq:width`, `eq:widthderiv`): for every `j ≤ nFrame`,
   `gaussWidth {u | ‖u‖ ≤ 2 D ∧ e(μ_j + A_j u) ≤ f₀ + 6 h} ≤ d L⁶`.
5. **`frame_good_at_index_of_mean_le`**: any index `j` with `E[e(μ_j + A_j W)] ≤ f₀ + h` yields a
   full `GoodFrame P f c μ_j A_j`.
6. **`frameRunKernel_expected_activeCost_le`**: expected active cost of `frameRunKernel` is at most
   `10 d³ L³⁴ / h`, using `integral_canMeasure_step_coin` and the measurable event split `E` from
   `frameGoodEvent_exists`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

private lemma matApply_neg_vec {d : ℕ} (A : Matrix (Fin d) (Fin d) ℝ) (v : EuclideanSpace ℝ (Fin d)) :
    matApply A (-v) = -matApply A v := by
  simpa [neg_one_smul] using matApply_smul A (-1) v

private lemma matLe_quad_le {d : ℕ} {A B : Matrix (Fin d) (Fin d) ℝ} (hAB : MatLe A B)
    (v : EuclideanSpace ℝ (Fin d)) :
    inner ℝ v (matApply A v) ≤ inner ℝ v (matApply B v) := by
  have h := ((posSemidef_iff_isHermitian_and_quad _).mp hAB).2 v
  rw [matApply_mat_sub, inner_sub_right] at h; linarith

private lemma matLe_smul_one_of_le {d : ℕ} {a b : ℝ} (hab : a ≤ b) :
    MatLe (a • (1 : Matrix (Fin d) (Fin d) ℝ)) (b • (1 : Matrix (Fin d) (Fin d) ℝ)) := by
  unfold MatLe; rw [← sub_smul]
  exact Matrix.PosSemidef.one.smul (sub_nonneg.mpr hab)

/-! ### Part 1: Stepwise Excess `B_t` and Focus Inequality (`eq:focus`) -/
section FocusAndBill

variable {d : ℕ}

/-- True population smoothed objective `F_t` on step `t : Fin P.nFrame` (1 on virtual, `E[e]` on real,
0 if frozen). -/
noncomputable def frameStepMean (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame) : ℝ :=
  let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  let Q := trajQ P τ t0
  let μ := trajMu P τ t0
  if trajActive P τ t0 = false then 0
  else if trajVirt P τ t0 = true then 1
  else gaussSmooth (fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0

/-- Stepwise nonnegative excess `B_t = F_t - b_t` (1 on virtual, `E[e] - f₀` on real, 0 if frozen). -/
noncomputable def frameStepExcess (P : StageParams d) (f : EuclideanSpace ℝ (Fin d) → ℝ)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame) : ℝ :=
  let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  let Q := trajQ P τ t0
  let μ := trajMu P τ t0
  if trajActive P τ t0 = false then 0
  else if trajVirt P τ t0 = true then 1
  else gaussSmooth (fun w => radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ w)) 0 - radMin f P.G

lemma frameStepExcess_nonneg (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) (τ : Transcript d P.nFrame) (t : Fin P.nFrame) :
    0 ≤ frameStepExcess P f τ t := by
  unfold frameStepExcess
  dsimp only
  split_ifs
  · exact le_rfl
  · exact zero_le_one
  · set Q := trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    set μ := trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    set A := (matSqrtSafe Q)⁻¹
    have hK : 0 ≤ (10 / radDelta P.G) * matOpNorm A :=
      mul_nonneg (div_nonneg (by norm_num) (radDelta_pos P.hG0).le) (matOpNorm_nonneg A)
    have hlip : ∀ x y, |radExt f P.G (μ + matApply A x) - radExt f P.G (μ + matApply A y)| ≤
        ((10 / radDelta P.G) * matOpNorm A) * ‖x - y‖ := fun x y => by
      calc _ ≤ (10 / radDelta P.G) * ‖(μ + matApply A x) - (μ + matApply A y)‖ :=
            radExt_lipschitz hf P.hG0 P.hG1 _ _
        _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖x - y‖) := by
            rw [add_sub_add_left_eq_sub, ← matApply_sub]
            exact mul_le_mul_of_nonneg_left (norm_matApply_le A _)
              (div_nonneg (by norm_num) (radDelta_pos P.hG0).le)
        _ = ((10 / radDelta P.G) * matOpNorm A) * ‖x - y‖ := by ring
    have hint : Integrable (fun w => radExt f P.G (μ + matApply A w)) (stdGauss d) := by
      simpa using integrable_hasPolyGrowth_shift (hasPolyGrowth_of_lipschitz hK hlip) 0
    have hge : radMin f P.G ≤ gaussSmooth (fun w => radExt f P.G (μ + matApply A w)) 0 := by
      dsimp [gaussSmooth]; simp only [zero_add]
      calc radMin f P.G = ∫ _w, radMin f P.G ∂stdGauss d := by rw [integral_const, probReal_univ, one_smul]
        _ ≤ ∫ w, radExt f P.G (μ + matApply A w) ∂stdGauss d :=
            integral_mono (integrable_const _) hint (fun w => radMin_le_radExt hf P.hG0 P.hG1 _)
    linarith only [hge]

/-- Helper: convex pullback `w ↦ ψ (μ + matApply A w)` inherits convexity from `ψ`. -/
private lemma convexOn_comp_affine {ψ : EuclideanSpace ℝ (Fin d) → ℝ}
    (hψ : ConvexOn ℝ Set.univ ψ) (μ : EuclideanSpace ℝ (Fin d)) (A : Matrix (Fin d) (Fin d) ℝ) :
    ConvexOn ℝ Set.univ (fun w => ψ (μ + matApply A w)) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  dsimp only
  have hcomb : μ + matApply A (a • x + b • y) = a • (μ + matApply A x) + b • (μ + matApply A y) := by
    have hμ : a • μ + b • μ = μ := by rw [← add_smul, hab, one_smul]
    calc μ + matApply A (a • x + b • y)
        = (a • μ + b • μ) + (a • matApply A x + b • matApply A y) := by
            rw [hμ, matApply_add, matApply_smul, matApply_smul]
      _ = a • (μ + matApply A x) + b • (μ + matApply A y) := by rw [smul_add, smul_add]; abel
  rw [hcomb]
  exact hψ.2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab

/-- Helper: Lipschitz constant and convexity of the normalized step function `l_t(w) = φ_t(μ_t + S_t⁻¹ w)`. -/
private lemma step_obj_props (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)}
    (hact : frameActiveProp P Q μ) :
    let A := (matSqrtSafe Q)⁻¹
    let K_step : ℝ := 2 * 10 ^ 6 / P.G
    (0 ≤ K_step) ∧
    (matOpNorm A ≤ 2 / Real.sqrt d) ∧
    (∀ x y, |radExt f P.G (μ + matApply A x) - radExt f P.G (μ + matApply A y)| ≤ K_step * ‖x - y‖) ∧
    ConvexOn ℝ Set.univ (fun w => radExt f P.G (μ + matApply A w)) ∧
    (1 < penMean P.G Q μ →
      (∀ x y, |(penMean P.G Q μ)⁻¹ * radPenalty P.G (μ + matApply A x) -
          (penMean P.G Q μ)⁻¹ * radPenalty P.G (μ + matApply A y)| ≤ K_step * ‖x - y‖) ∧
      ConvexOn ℝ Set.univ (fun w => (penMean P.G Q μ)⁻¹ * radPenalty P.G (μ + matApply A w))) := by
  dsimp only
  have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact
  have hA_le2 : matOpNorm (matSqrtSafe Q)⁻¹ ≤ 2 / Real.sqrt d := by
    rw [hS_eq]
    calc matOpNorm (matSqrt Q)⁻¹ ≤ Real.sqrt (2 / (d : ℝ)) := hA_op
      _ = Real.sqrt 2 / Real.sqrt d := Real.sqrt_div (by norm_num) (d : ℝ)
      _ ≤ 2 / Real.sqrt d := div_le_div_of_nonneg_right
            (by calc Real.sqrt 2 ≤ Real.sqrt (2 ^ 2) := Real.sqrt_le_sqrt (by norm_num)
                  _ = 2 := Real.sqrt_sq (by norm_num)) (Real.sqrt_nonneg _)
  have hA_le_two : matOpNorm (matSqrtSafe Q)⁻¹ ≤ 2 := by
    have hd1 : (1 : ℝ) ≤ Real.sqrt d := by
      calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
        _ ≤ Real.sqrt d := Real.sqrt_le_sqrt P.d_ge_one
    exact le_trans hA_le2 (div_le_self (by norm_num) hd1)
  have hK0 : 0 ≤ 2 * (10 : ℝ) ^ 6 / P.G := by have := P.hG0; positivity
  have h10δ : 10 / radDelta P.G = 10 ^ 6 / P.G := by unfold radDelta; field_simp [P.hG0.ne']; norm_num
  have hrad_lip : ∀ x y, |radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ x) -
      radExt f P.G (μ + matApply (matSqrtSafe Q)⁻¹ y)| ≤ (2 * 10 ^ 6 / P.G) * ‖x - y‖ := fun x y => by
    calc _ ≤ (10 / radDelta P.G) * ‖(μ + matApply (matSqrtSafe Q)⁻¹ x) - (μ + matApply (matSqrtSafe Q)⁻¹ y)‖ :=
          radExt_lipschitz hf P.hG0 P.hG1 _ _
      _ = (10 ^ 6 / P.G) * ‖matApply (matSqrtSafe Q)⁻¹ (x - y)‖ := by
          rw [h10δ, add_sub_add_left_eq_sub, ← matApply_sub]
      _ ≤ (10 ^ 6 / P.G) * (2 * ‖x - y‖) := mul_le_mul_of_nonneg_left
          (le_trans (norm_matApply_le _ _) (mul_le_mul_of_nonneg_right hA_le_two (norm_nonneg _)))
          (by have := P.hG0; positivity)
      _ = (2 * 10 ^ 6 / P.G) * ‖x - y‖ := by ring
  refine ⟨hK0, hA_le2, hrad_lip, convexOn_comp_affine (radExt_convexOn hf P.hG0 P.hG1) μ _, fun hgt => ?_⟩
  have hp0 : 0 < penMean P.G Q μ := lt_trans zero_lt_one hgt
  have hpinv1 : (penMean P.G Q μ)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hgt.le
  have hpen_c : 2 / (radBase P.G * radDelta P.G) ≤ 10 ^ 6 / P.G := by
    have hb : (1 / 2 : ℝ) ≤ radBase P.G := radBase_ge_half P.hG1
    have hδ := radDelta_pos P.hG0
    have hbd : (1 / 2 : ℝ) * radDelta P.G ≤ radBase P.G * radDelta P.G :=
      mul_le_mul_of_nonneg_right hb hδ.le
    calc 2 / (radBase P.G * radDelta P.G)
        ≤ 2 / ((1 / 2 : ℝ) * radDelta P.G) := div_le_div_of_nonneg_left (by norm_num) (by positivity) hbd
      _ = 4 * 10 ^ 5 / P.G := by unfold radDelta; field_simp [P.hG0.ne']; norm_num
      _ ≤ 10 ^ 6 / P.G := div_le_div_of_nonneg_right (by norm_num) P.hG0.le
  refine ⟨fun x y => ?_, (convexOn_comp_affine (radPenalty_convexOn P.hG0 P.hG1) μ _).smul (inv_nonneg.mpr hp0.le)⟩
  rw [← mul_sub, abs_mul, abs_of_pos (inv_pos.mpr hp0)]
  calc (penMean P.G Q μ)⁻¹ * |radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ x) -
        radPenalty P.G (μ + matApply (matSqrtSafe Q)⁻¹ y)|
      ≤ 1 * ((2 / (radBase P.G * radDelta P.G)) * ‖(μ + matApply (matSqrtSafe Q)⁻¹ x) -
          (μ + matApply (matSqrtSafe Q)⁻¹ y)‖) :=
        mul_le_mul hpinv1 (radPenalty_lipschitz P.hG0 P.hG1 _ _) (abs_nonneg _) zero_le_one
    _ ≤ (10 ^ 6 / P.G) * (2 * ‖x - y‖) := by
        rw [one_mul, add_sub_add_left_eq_sub, ← matApply_sub]
        exact mul_le_mul hpen_c
          (le_trans (norm_matApply_le _ _) (mul_le_mul_of_nonneg_right hA_le_two (norm_nonneg _)))
          (norm_nonneg _) (by have := P.hG0; positivity)
    _ = (2 * 10 ^ 6 / P.G) * ‖x - y‖ := by ring

/-- **Single-Step Focus Inequality (`eq:focus`, Section 6.3)** for both active real and active virtual
steps (and trivially 0 on frozen steps). -/
lemma frame_focus_step (P : StageParams d) (hL40 : 40 ≤ P.L)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    (τ : Transcript d P.nFrame) (t : Fin P.nFrame)
    {v : EuclideanSpace ℝ (Fin d)} {u : ℝ} (hu : 0 ≤ u)
    (hv_val : radExt f P.G v ≤ radMin f P.G + u)
    (hx_bd : ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ ≤ 10 * P.D) :
    let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    let x := trajX P τ t0 v
    frameStepExcess P f τ t - u - 2 * (trueM P f τ t).trace +
        (P.lam / 4) * inner ℝ x (matApply (trueM P f τ t) x) -
        (8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2) * (2 * 10 ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 16) ≤
      inner ℝ (trueG P f τ t) x := by
  dsimp only
  let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  set x := trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v
  have hlam0 := P.lam_pos
  have hlam1 : P.lam ≤ 1 := by
    unfold StageParams.lam
    rw [div_le_one (by have := P.d_pos; have := P.L_pos; positivity)]
    have hL1 := P.L_ge_one
    exact one_le_mul_of_one_le_of_one_le P.d_ge_one (one_le_pow₀ hL1)
  have htiny_nn : 0 ≤ (8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2) * (2 * 10 ^ 6 / P.G) *
      Real.exp (-P.L ^ 2 / 16) := by
    have := P.d_pos; have := P.D_pos; have := P.hG0; positivity
  by_cases hact_f : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
  · unfold frameStepExcess trueM trueG
    simp only [hact_f, ↓reduceIte, Matrix.trace_zero, matApply_zero_mat, inner_zero_right, inner_zero_left]
    linarith only [hu, htiny_nn]
  have hact_t : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true := by
    cases h : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩; exact absurd h hact_f; rfl
  have hlt := (trajActive_iff_lt_stopIdx P τ t).mp hact_t
  have hinv := (frameRunKernel_trajectory_spec P τ).1
  have hpre := hinv.2.2.2.2.1 t hlt
  set Q := trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  set μ := trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
  have hact_prop : frameActiveProp P Q μ := hpre.2.1
  have ⟨hQpd, hS_eq, _, hSpd, _, _⟩ := frameActive_matrix_bounds P hact_prop
  set S := matSqrtSafe Q
  set A := S⁻¹
  have hS_mul : A * S = 1 := by
    dsimp [A]; rw [hS_eq]
    exact Matrix.nonsing_inv_mul (matSqrt Q) (isUnit_iff_ne_zero.mpr hSpd.det_pos.ne')
  have hnegx_eq : μ + matApply A (-x) = v := by
    dsimp [x, trajX, trajS]
    rw [matApply_neg_vec, ← matApply_mul, hS_mul, matApply_one]
    abel
  have hlamx : P.lam * ‖x‖ ≤ 10 / P.L ^ 2 := by
    calc P.lam * ‖x‖ ≤ P.lam * (10 * P.D) := mul_le_mul_of_nonneg_left hx_bd hlam0.le
      _ = 10 / P.L ^ 2 := by
          unfold StageParams.lam StageParams.D
          have hd0 := P.d_pos; have hL0 := P.L_pos
          field_simp [hd0.ne', hL0.ne']
  have ⟨hK0, _, hrad_lip, hrad_conv, hvirt_props⟩ := step_obj_props P hf hact_prop
  have htiny_mono : (8 * (d : ℝ) + 2 * P.lam * ‖x‖ ^ 2) * (2 * 10 ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 16) ≤
      (8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2) * (2 * 10 ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 16) := by
    refine mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right ?_ hK0) (Real.exp_pos _).le
    have hxsq : ‖x‖ ^ 2 ≤ (10 * P.D) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hx_bd 2
    have hmul := mul_le_mul_of_nonneg_left hxsq (by positivity : 0 ≤ 2 * P.lam)
    linarith only [hmul]
  by_cases hvirt : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true
  · -- Active virtual step (`p > 1`, `l(w) = p⁻¹ * radPenalty (μ + A w)`):
    have hgt : 1 < penMean P.G Q μ := (hpre.2.2.1 hvirt).1
    have hp0 : 0 < penMean P.G Q μ := lt_trans zero_lt_one hgt
    obtain ⟨hl_lip, hl_conv⟩ := hvirt_props hgt
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => (penMean P.G Q μ)⁻¹ * radPenalty P.G (μ + matApply A w)
    have hl_poly := hasPolyGrowth_of_lipschitz hK0 hl_lip
    have hfoc := focus_ineq hK0 hL40 hlam0 hlam1 hl_lip hl_conv hlamx
    have hl_sm : gaussSmooth l 0 = 1 := by
      dsimp [gaussSmooth, l]; simp only [zero_add]
      rw [integral_const_mul, show (∫ w, radPenalty P.G (μ + matApply A w) ∂stdGauss d) = penMean P.G Q μ from rfl]
      exact inv_mul_cancel₀ hp0.ne'
    have hl_grad : gaussGrad l 0 = trueG P f τ t := by
      unfold trueG; dsimp only; simp only [hact_f, hvirt, ↓reduceIte]
      dsimp [gaussGrad, l]; simp only [zero_add]
      have hrew : (fun w : EuclideanSpace ℝ (Fin d) => ((penMean P.G Q μ)⁻¹ * radPenalty P.G (μ + matApply A w)) • w) =
          fun w => (penMean P.G Q μ)⁻¹ • (radPenalty P.G (μ + matApply A w) • w) := by
        funext w; rw [mul_smul]
      rw [hrew, integral_smul]; rfl
    have hl_hess : gaussHessMat l 0 = trueM P f τ t := by
      unfold trueM; dsimp only; simp only [hact_f, hvirt, ↓reduceIte]
      ext i j
      simp only [gaussHessMat, Matrix.of_apply, gaussHessBilin, l, zero_add]
      have hrew : (fun w : EuclideanSpace ℝ (Fin d) => (penMean P.G Q μ)⁻¹ * radPenalty P.G (μ + matApply A w) *
          (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w * inner ℝ (EuclideanSpace.single j (1 : ℝ)) w -
            inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)))) =
          fun w => (penMean P.G Q μ)⁻¹ * (radPenalty P.G (μ + matApply A w) *
            (inner ℝ (EuclideanSpace.single i (1 : ℝ)) w * inner ℝ (EuclideanSpace.single j (1 : ℝ)) w -
              inner ℝ (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ)))) := by
        funext w; ring
      rw [hrew, integral_const_mul]
      congr 1
      have hpen := congrFun (congrFun (penHess_eq_gaussHessMat P.G Q μ) i) j
      simpa [gaussHessMat, Matrix.of_apply, gaussHessBilin, A, S] using hpen.symm
    have hl_negx : l (-x) ≤ u := by
      dsimp [l]; rw [hnegx_eq]
      have hpen_le : radPenalty P.G v ≤ u := by
        have h1 := radMin_add_penalty_le_radExt hf P.hG0 P.hG1 v; linarith only [h1, hv_val]
      calc (penMean P.G Q μ)⁻¹ * radPenalty P.G v
          ≤ 1 * u := mul_le_mul (inv_le_one_of_one_le₀ hgt.le) hpen_le (radPenalty_nonneg P.hG0 v) zero_le_one
        _ = u := one_mul u
    have hbilin : gaussHessBilin l 0 x x = inner ℝ x (matApply (trueM P f τ t) x) := by
      rw [← hl_hess, inner_matApply_gaussHessMat hl_poly 0 x x]
    have hex_eq : frameStepExcess P f τ t = 1 := by
      unfold frameStepExcess; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]
    rw [hex_eq, ← hl_grad]
    rw [hl_sm, hl_hess, hbilin] at hfoc
    linarith only [hfoc, hl_negx, htiny_mono]
  · -- Active real step (`l(w) = radExt f P.G (μ + A w)`):
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply A w)
    have hl_poly := hasPolyGrowth_of_lipschitz hK0 hrad_lip
    have hfoc := focus_ineq hK0 hL40 hlam0 hlam1 hrad_lip hrad_conv hlamx
    have hl_grad : gaussGrad l 0 = trueG P f τ t := by
      unfold trueG; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]; rfl
    have hl_hess : gaussHessMat l 0 = trueM P f τ t := by
      unfold trueM; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]; rfl
    have hl_negx : l (-x) ≤ radMin f P.G + u := by dsimp [l]; rwa [hnegx_eq]
    have hbilin : gaussHessBilin l 0 x x = inner ℝ x (matApply (trueM P f τ t) x) := by
      rw [← hl_hess, inner_matApply_gaussHessMat hl_poly 0 x x]
    have hex_eq : frameStepExcess P f τ t = gaussSmooth l 0 - radMin f P.G := by
      unfold frameStepExcess; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]; rfl
    rw [hex_eq, ← hl_grad]
    rw [hl_hess, hbilin] at hfoc
    linarith only [hfoc, hl_negx, htiny_mono]

/-- **Depth & Bill + Curvature Inequality (`eq:bill`, Section 6.3)** on `FrameGoodEvent P f τ`!
Keeps the `(3/2) β ∑ x_tᵀ M_t x_t` curvature term on the LHS so both `eq:bill` and the Section 6.3
width bound follow immediately. -/
theorem frame_bill_and_curv :
    ∃ C₀_b : ℝ, 500000 ≤ C₀_b ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_b ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {τ : Transcript d P.nFrame}, FrameGoodEvent P f τ →
            ∀ (j : Fin (P.nFrame + 1)) (v : EuclideanSpace ℝ (Fin d)) (u : ℝ),
              ‖v‖ ≤ 3 → 0 ≤ u → radExt f P.G v ≤ radMin f P.G + u →
              (∀ t : Fin P.nFrame, t.1 < j.1 → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ ≤ 10 * P.D) →
              trajPhi P τ j v +
                P.α * (∑ t : Fin P.nFrame, if t.1 < j.1 then frameStepExcess P f τ t else 0) +
                (3 / 2 : ℝ) * P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
                  inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
                    (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) ≤
                trajPhi P τ ⟨0, Nat.succ_pos _⟩ v + P.α * (j.1 : ℝ) * u + 4000 * (d : ℝ) ^ 2 * P.L ^ 9 := by
  obtain ⟨C_exp, hC_e, hexp⟩ := poly_mul_exp_neg_L_sq_le (c := 1 / 16) (ε := 1 / 10 ^ 12) (by norm_num) (by norm_num) 25 5
  let C₀_b : ℝ := max 500000 C_exp
  refine ⟨C₀_b, le_max_left _ _, fun {d} P hC₀ {f} hf {τ} hgood j v u hv3 hu hv_val hx_bd => ?_⟩
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans (le_max_left _ _) hC₀) P.L_ge_C0
  have hL40 : 40 ≤ P.L := by linarith only [hL_ge]
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hG0 := P.hG0; have hG1 := P.hG1; have hα0 := P.α_pos; have hβ0 := P.β_pos
  have hgj := hgood j
  have htr_bd : P.β * ∑ t : Fin P.nFrame, (if t.1 < j.1 then (trueM P f τ t).trace else 0) ≤ 200 * (d : ℝ) * P.L :=
    hgj.2.2.2.2.2.1
  have hdepth := (abs_le.mp (hgj.2.2.2.2.2.2 v hv3 hx_bd)).2
  -- Step 1: Sum `frame_focus_step` over `t < j` and multiply by `P.α`:
  let tiny_step : ℝ := (8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2) * (2 * 10 ^ 6 / P.G) * Real.exp (-P.L ^ 2 / 16)
  have hsum_foc :
      (∑ t : Fin P.nFrame, if t.1 < j.1 then frameStepExcess P f τ t else 0) - (j.1 : ℝ) * u -
        2 * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
        (P.lam / 4) * (∑ t : Fin P.nFrame, if t.1 < j.1 then
          inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
            (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) -
        (P.nFrame : ℝ) * tiny_step ≤
      ∑ t : Fin P.nFrame, if t.1 < j.1 then
        inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0 := by
    have hcard_j : (∑ t : Fin P.nFrame, if t.1 < j.1 then (1 : ℝ) else 0) = (j.1 : ℝ) := by
      have hfilt : (Finset.univ.filter fun t : Fin P.nFrame => t.1 < j.1).card = j.1 := by
        have hbij : (Finset.univ.filter fun t : Fin P.nFrame => t.1 < j.1).card = (Finset.range j.1).card :=
          Finset.card_bij (fun t _ => t.1)
            (fun t ht => Finset.mem_range.mpr (Finset.mem_filter.mp ht).2)
            (fun _ _ _ _ h => Fin.ext h)
            (fun k hk => ⟨⟨k, lt_of_lt_of_le (Finset.mem_range.mp hk) (Nat.le_of_lt_succ j.2)⟩,
              Finset.mem_filter.mpr ⟨Finset.mem_univ _, Finset.mem_range.mp hk⟩, rfl⟩)
        simpa using hbij
      rw [← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul, mul_one, hfilt]
    have hcard_le : (j.1 : ℝ) ≤ (P.nFrame : ℝ) := Nat.cast_le.mpr (Nat.le_of_lt_succ j.2)
    have htiny_nn : 0 ≤ tiny_step := by dsimp [tiny_step]; have := P.D_pos; have := P.lam_pos; positivity
    have hpt := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin P.nFrame))) fun t _ => show
        (if t.1 < j.1 then
          frameStepExcess P f τ t - u - 2 * (trueM P f τ t).trace +
            (P.lam / 4) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) - tiny_step else 0) ≤
        (if t.1 < j.1 then inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) by
      split_ifs with ht
      · exact frame_focus_step P hL40 hf τ t hu hv_val (hx_bd t ht)
      · exact le_rfl
    have hsplit : (∑ t : Fin P.nFrame, if t.1 < j.1 then
          frameStepExcess P f τ t - u - 2 * (trueM P f τ t).trace +
            (P.lam / 4) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) - tiny_step else 0) =
        (∑ t : Fin P.nFrame, if t.1 < j.1 then frameStepExcess P f τ t else 0) - (j.1 : ℝ) * u -
          2 * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
          (P.lam / 4) * (∑ t : Fin P.nFrame, if t.1 < j.1 then
            inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) -
          (j.1 : ℝ) * tiny_step := by
      have h1 : ∀ t : Fin P.nFrame, (if t.1 < j.1 then
            frameStepExcess P f τ t - u - 2 * (trueM P f τ t).trace +
              (P.lam / 4) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
                (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) - tiny_step else 0) =
          (if t.1 < j.1 then frameStepExcess P f τ t else 0) -
            u * (if t.1 < j.1 then (1 : ℝ) else 0) -
            2 * (if t.1 < j.1 then (trueM P f τ t).trace else 0) +
            (P.lam / 4) * (if t.1 < j.1 then
              inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
                (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) -
            tiny_step * (if t.1 < j.1 then (1 : ℝ) else 0) := fun t => by split_ifs <;> ring
      simp only [h1, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hcard_j]; ring
    rw [hsplit] at hpt
    have hjt : (j.1 : ℝ) * tiny_step ≤ (P.nFrame : ℝ) * tiny_step :=
      mul_le_mul_of_nonneg_right hcard_le htiny_nn
    linarith only [hpt, hjt]
  -- Step 2: Bound the trace charge `2 α ∑ tr M_t ≤ 3200 d² L⁹`:
  have htr_charge : 2 * P.α * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) ≤
      3200 * (d : ℝ) ^ 2 * P.L ^ 9 := by
    have hα_eq : 2 * P.α = (16 * (d : ℝ) * P.L ^ 8) * P.β := by
      unfold StageParams.β StageParams.lam
      field_simp [hd0.ne', hL0.ne']; ring
    rw [hα_eq, mul_assoc]
    have hmul := mul_le_mul_of_nonneg_left htr_bd (show 0 ≤ 16 * (d : ℝ) * P.L ^ 8 by positivity)
    have hrhs : 16 * (d : ℝ) * P.L ^ 8 * (200 * (d : ℝ) * P.L) = 3200 * (d : ℝ) ^ 2 * P.L ^ 9 := by ring
    linarith only [hmul, hrhs]
  -- Step 3: Bound the tiny exponential error `α * n * tiny_step ≤ 1`:
  have htiny_tot : P.α * (P.nFrame : ℝ) * tiny_step ≤ 1 := by
    have hd_le_dG : (d : ℝ) ≤ (d : ℝ) / P.G := by rw [le_div_iff₀ hG0]; exact mul_le_of_le_one_right hd0.le hG1
    have hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G := le_trans hd1 hd_le_dG
    have hαn : P.α * (P.nFrame : ℝ) ≤ 200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2 := by
      have h1 := (le_div_iff₀ P.h_pos).mpr P.α_mul_n_mul_h_le
      have h2 : 2 * (d : ℝ) ^ 2 * P.L ^ 11 / P.h ≤ 2 * (d : ℝ) ^ 2 * P.L ^ 11 / (P.G / 100) :=
        div_le_div_of_nonneg_left (by positivity) (by positivity) P.h_ge_G_div_100
      have h3 : 2 * (d : ℝ) ^ 2 * P.L ^ 11 / (P.G / 100) = 200 * P.L ^ 11 * ((d : ℝ) ^ 2 / P.G) := by ring
      have h4 : (d : ℝ) ^ 2 / P.G ≤ ((d : ℝ) / P.G) ^ 2 := by
        rw [div_pow, div_le_div_iff₀ hG0 (sq_pos_of_pos hG0)]
        exact mul_le_mul_of_nonneg_left (by rw [sq]; exact mul_le_of_le_one_right hG0.le hG1) (sq_nonneg _)
      calc P.α * (P.nFrame : ℝ) ≤ 200 * P.L ^ 11 * ((d : ℝ) ^ 2 / P.G) := by linarith only [h1, h2, h3]
        _ ≤ 200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2 := mul_le_mul_of_nonneg_left h4 (by positivity)
    have hcoeff : 8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2 ≤ 208 * (d : ℝ) * P.L ^ 4 := by
      have heq : 2 * P.lam * (10 * P.D) ^ 2 = 200 * (d : ℝ) * P.L ^ 4 := by
        unfold StageParams.lam StageParams.D
        field_simp [hd0.ne', hL0.ne']; ring
      have h1 : (d : ℝ) ≤ (d : ℝ) * P.L ^ 4 := le_mul_of_one_le_right hd0.le (one_le_pow₀ hL1)
      linarith only [heq, h1]
    have h2G : 2 * 10 ^ 6 / P.G ≤ 2 * 10 ^ 6 * ((d : ℝ) / P.G) := by
      rw [show 2 * (10 : ℝ) ^ 6 / P.G = 2 * 10 ^ 6 * (1 / P.G) by ring]
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hd1 hG0.le) (by norm_num)
    have hpref : P.α * (P.nFrame : ℝ) * ((8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2) * (2 * 10 ^ 6 / P.G)) ≤
        10 ^ 11 * (P.L ^ 25 * ((d : ℝ) / P.G) ^ 5) := by
      have hL15 : P.L ^ 15 ≤ P.L ^ 25 := pow_le_pow_right₀ hL1 (by omega)
      have hdG4 : ((d : ℝ) / P.G) ^ 4 ≤ ((d : ℝ) / P.G) ^ 5 := pow_le_pow_right₀ hdG1 (by omega)
      have hcoeff2 : 8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2 ≤ 208 * P.L ^ 4 * ((d : ℝ) / P.G) := by
        have := mul_le_mul_of_nonneg_right hd_le_dG (show 0 ≤ 208 * P.L ^ 4 by positivity); linarith only [hcoeff, this]
      calc _ ≤ (200 * P.L ^ 11 * ((d : ℝ) / P.G) ^ 2) * ((208 * P.L ^ 4 * ((d : ℝ) / P.G)) * (2 * 10 ^ 6 * ((d : ℝ) / P.G))) :=
            mul_le_mul hαn (mul_le_mul hcoeff2 h2G (by positivity) (by positivity))
              (by have := P.D_pos; have := P.lam_pos; positivity) (by positivity)
        _ = 83200000000 * (P.L ^ 15 * ((d : ℝ) / P.G) ^ 4) := by ring
        _ ≤ 10 ^ 11 * (P.L ^ 25 * ((d : ℝ) / P.G) ^ 5) :=
            mul_le_mul (by norm_num) (mul_le_mul hL15 hdG4 (by positivity) (by positivity)) (by positivity) (by norm_num)
    have hexp_bd : P.L ^ 25 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-P.L ^ 2 / 16) ≤ 1 / 10 ^ 12 := by
      have h := hexp P.C₀ (le_trans (le_max_right _ _) hC₀) d P.hd P.G hG0 hG1
      have heq : -(1 / 16 : ℝ) * P.L ^ 2 = -P.L ^ 2 / 16 := by ring
      rwa [← heq]
    calc P.α * (P.nFrame : ℝ) * tiny_step
        = (P.α * (P.nFrame : ℝ) * ((8 * (d : ℝ) + 2 * P.lam * (10 * P.D) ^ 2) * (2 * 10 ^ 6 / P.G))) *
            Real.exp (-P.L ^ 2 / 16) := by dsimp [tiny_step]; ring
      _ ≤ 10 ^ 11 * (P.L ^ 25 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-P.L ^ 2 / 16)) := by
          simpa [mul_assoc] using mul_le_mul_of_nonneg_right hpref (Real.exp_pos (-P.L ^ 2 / 16)).le
      _ ≤ 10 ^ 11 * (1 / 10 ^ 12) := mul_le_mul_of_nonneg_left hexp_bd (by norm_num)
      _ ≤ 1 := by norm_num
  -- Step 4: Combine `hdepth`, `P.α * hsum_foc`, `htr_charge`, `htiny_tot`, and `10^6 d² L⁴ + 1 ≤ 800 d² L⁹`:
  have hα_foc := mul_le_mul_of_nonneg_left hsum_foc hα0.le
  have hcurv_coeff : P.α * (P.lam / 4) = 2 * P.β := by unfold StageParams.β; ring
  have hdepth_split : ∑ t : Fin P.nFrame, (if t.1 < j.1 then
        (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
          (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
            (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) =
      -P.α * (∑ t : Fin P.nFrame, if t.1 < j.1 then
          inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) +
      (P.β / 2) * (∑ t : Fin P.nFrame, if t.1 < j.1 then
          inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
            (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) := by
    have h1 : ∀ t : Fin P.nFrame, (if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) =
        (-P.α) * (if t.1 < j.1 then inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) +
        (P.β / 2) * (if t.1 < j.1 then inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
          (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) :=
      fun t => by split_ifs <;> ring
    simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hdepth_split] at hdepth
  have herr_absorb : 10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4 + 1 ≤ 800 * (d : ℝ) ^ 2 * P.L ^ 9 := by
    have hL5 : (10 ^ 6 : ℝ) ≤ P.L ^ 5 := by
      calc (10 ^ 6 : ℝ) ≤ (10 : ℝ) ^ 5 * 10 := by norm_num
        _ ≤ P.L ^ 5 := by
            have h1 : (100 : ℝ) ≤ P.L := by linarith only [hL_ge]
            calc (10 : ℝ) ^ 5 * 10 ≤ (100 : ℝ) ^ 5 := by norm_num
              _ ≤ P.L ^ 5 := pow_le_pow_left₀ (by norm_num) h1 5
    have h1 : 10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4 ≤ (d : ℝ) ^ 2 * P.L ^ 9 := by
      have h9 : P.L ^ 9 = P.L ^ 4 * P.L ^ 5 := by rw [← pow_add]
      rw [h9]
      have := mul_le_mul_of_nonneg_left hL5 (show 0 ≤ (d : ℝ) ^ 2 * P.L ^ 4 by positivity)
      linarith only [this]
    have hge1 : (1 : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 9 :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ hd1) (one_le_pow₀ hL1)
    linarith only [h1, hge1]
  -- Algebraic combination with `linarith only`:
  set S_B := ∑ t : Fin P.nFrame, if t.1 < j.1 then frameStepExcess P f τ t else 0
  set S_tr := ∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0
  set S_Q := ∑ t : Fin P.nFrame, if t.1 < j.1 then
    inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
      (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0
  set S_g := ∑ t : Fin P.nFrame, if t.1 < j.1 then
    inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0
  have hα_foc' : P.α * S_B - P.α * (j.1 : ℝ) * u - 2 * P.α * S_tr + 2 * P.β * S_Q -
      P.α * (P.nFrame : ℝ) * tiny_step ≤ P.α * S_g := by
    have hrew : P.α * (S_B - (j.1 : ℝ) * u - 2 * S_tr + (P.lam / 4) * S_Q - (P.nFrame : ℝ) * tiny_step) =
        P.α * S_B - P.α * (j.1 : ℝ) * u - 2 * P.α * S_tr + (P.α * (P.lam / 4)) * S_Q -
          P.α * (P.nFrame : ℝ) * tiny_step := by ring
    rw [hrew, hcurv_coeff] at hα_foc
    exact hα_foc
  linarith only [hdepth, hα_foc', htr_charge, htiny_tot, herr_absorb]

/-- Helper: `trajPhi P τ ⟨0, _⟩ v = (d / 2) * ‖v‖ ^ 2`. -/
lemma trajPhi_zero_eq (P : StageParams d) (τ : Transcript d P.nFrame) (v : EuclideanSpace ℝ (Fin d)) :
    trajPhi P τ ⟨0, Nat.succ_pos _⟩ v = ((d : ℝ) / 2) * ‖v‖ ^ 2 := by
  unfold trajPhi trajX trajS
  rw [trajQ_zero, trajMu_zero, zero_sub]
  have hd_pos := P.d_pos
  have hpd : ((d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)).PosDef :=
    posDef_of_matLe_smul_one hd_pos (matLe_refl _)
  rw [matSqrtSafe_eq_of_posSemidef hpd.posSemidef, matApply_neg_vec, norm_neg]
  have hsq : ‖matApply (matSqrt ((d : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ))) v‖ ^ 2 = (d : ℝ) * ‖v‖ ^ 2 := by
    rw [← real_inner_self_eq_norm_sq,
      ← inner_matApply_symm (matSqrt_isHermitian _), ← matApply_mul,
      matSqrt_mul_self hpd.posSemidef, matApply_mat_smul, matApply_one,
      inner_smul_right, real_inner_self_eq_norm_sq]
  rw [hsq]; ring

/-- Helper: if `‖v‖ ≤ 3`, `0 ≤ u`, `radExt f P.G v ≤ radMin f P.G + u`, and
`(d / 2) * ‖v‖^2 + P.α * n * u + 4000 d² L⁹ < D² / 2`, then on `FrameGoodEvent P f τ`,
`‖trajX P τ j v‖ < P.D` for ALL `j : Fin (P.nFrame + 1)`. -/
lemma trajX_lt_D_of_bill_budget {C₀_b : ℝ}
    (hbill : ∀ {d : ℕ} (P : StageParams d), C₀_b ≤ P.C₀ →
      ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
        ∀ {τ : Transcript d P.nFrame}, FrameGoodEvent P f τ →
          ∀ (j : Fin (P.nFrame + 1)) (v : EuclideanSpace ℝ (Fin d)) (u : ℝ),
            ‖v‖ ≤ 3 → 0 ≤ u → radExt f P.G v ≤ radMin f P.G + u →
            (∀ t : Fin P.nFrame, t.1 < j.1 → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ ≤ 10 * P.D) →
            trajPhi P τ j v +
              P.α * (∑ t : Fin P.nFrame, if t.1 < j.1 then frameStepExcess P f τ t else 0) +
              (3 / 2 : ℝ) * P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
                inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
                  (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) ≤
              trajPhi P τ ⟨0, Nat.succ_pos _⟩ v + P.α * (j.1 : ℝ) * u + 4000 * (d : ℝ) ^ 2 * P.L ^ 9)
    (P : StageParams d) (hC₀ : C₀_b ≤ P.C₀)
    {f : EuclideanSpace ℝ (Fin d) → ℝ} (hf : IsConvexBoundedLoss f)
    {τ : Transcript d P.nFrame} (hgood : FrameGoodEvent P f τ)
    {v : EuclideanSpace ℝ (Fin d)} {u : ℝ} (hv3 : ‖v‖ ≤ 3) (hu : 0 ≤ u)
    (hv_val : radExt f P.G v ≤ radMin f P.G + u)
    (hbudget : ((d : ℝ) / 2) * ‖v‖ ^ 2 + P.α * (P.nFrame : ℝ) * u + 4000 * (d : ℝ) ^ 2 * P.L ^ 9 < P.D ^ 2 / 2) :
    ∀ j : Fin (P.nFrame + 1), ‖trajX P τ j v‖ < P.D := by
  have hall : ∀ k : ℕ, (hk : k ≤ P.nFrame) → ‖trajX P τ ⟨k, Nat.lt_succ_of_le hk⟩ v‖ < P.D := by
    intro k
    induction k using Nat.strong_induction_on with
    | h k ih =>
        intro hk
        have hprev : ∀ t : Fin P.nFrame, t.1 < k → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ ≤ 10 * P.D := by
          intro t ht
          have hlt := ih t.1 ht t.2.le
          have hD0 := P.D_pos
          linarith only [hlt, hD0]
        have hb := hbill P hC₀ hf hgood ⟨k, Nat.lt_succ_of_le hk⟩ v u hv3 hu hv_val hprev
        have hB_nn : 0 ≤ P.α * (∑ t : Fin P.nFrame, if t.1 < k then frameStepExcess P f τ t else 0) :=
          mul_nonneg P.α_pos.le (Finset.sum_nonneg fun t _ => by split_ifs; exact frameStepExcess_nonneg P hf τ t; exact le_rfl)
        have hQ_nn : 0 ≤ (3 / 2 : ℝ) * P.β * (∑ t : Fin P.nFrame, if t.1 < k then
            inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) := by
          refine mul_nonneg (by have := P.β_pos; positivity) (Finset.sum_nonneg fun t _ => ?_)
          split_ifs
          · exact ((posSemidef_iff_isHermitian_and_quad _).mp (trueM_posSemidef P hf τ t)).2 _
          · exact le_rfl
        have hk_le : (k : ℝ) ≤ (P.nFrame : ℝ) := Nat.cast_le.mpr hk
        have hαku : P.α * (k : ℝ) * u ≤ P.α * (P.nFrame : ℝ) * u :=
          mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hk_le P.α_pos.le) hu
        rw [trajPhi_zero_eq] at hb
        have hphi_lt : trajPhi P τ ⟨k, Nat.lt_succ_of_le hk⟩ v < P.D ^ 2 / 2 := by
          linarith only [hb, hB_nn, hQ_nn, hαku, hbudget]
        unfold trajPhi at hphi_lt
        have hsq_lt : ‖trajX P τ ⟨k, Nat.lt_succ_of_le hk⟩ v‖ ^ 2 < P.D ^ 2 := by linarith only [hphi_lt]
        have hD0 := P.D_pos
        nlinarith [norm_nonneg (trajX P τ ⟨k, Nat.lt_succ_of_le hk⟩ v)]
  intro j
  exact hall j.1 (Nat.le_of_lt_succ j.2)

/-- **No Early Stop, Depth Bounds, and Total Excess Bill (`eq:bill`) on `FrameGoodEvent P f τ`!** -/
theorem frame_no_stop_and_bill_bounds :
    ∃ C₀_ns : ℝ, 500000 ≤ C₀_ns ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_ns ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {τ : Transcript d P.nFrame}, FrameGoodEvent P f τ →
            -- (1) No early stop: full `nFrame` steps completed with `stopped = false`
            ((frameFinalState P τ).1 = P.nFrame ∧ (frameFinalState P τ).2.1 = false) ∧
            -- (2) Depth `< D` for EVERY minimizer `x₀ ∈ b₀ B` of `f` on `b₀ B`
            (∀ x₀ ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G),
              f x₀ = radMin f P.G → ∀ j : Fin (P.nFrame + 1), ‖trajX P τ j x₀‖ < P.D) ∧
            -- (3) Depth `< D` for `b₀ • c` whenever `c ∈ UnitBall d` and `f c ≤ radMin f G + G`
            (∀ c ∈ UnitBall d, f c ≤ radMin f P.G + P.G →
              ∀ j : Fin (P.nFrame + 1), ‖trajX P τ j (radBase P.G • c)‖ < P.D) ∧
            -- (4) Total excess bill `∑ B_t ≤ 5000 n h / L²`
            (∑ t : Fin P.nFrame, frameStepExcess P f τ t ≤ 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2) ∧
            -- (5) At least `(3/4) n` indices are real active with `F_t ≤ f₀ + h/2`
            ((3 / 4 : ℝ) * (P.nFrame : ℝ) ≤
              ((Finset.univ.filter fun t : Fin P.nFrame =>
                trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧
                trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∧
                frameStepExcess P f τ t ≤ P.h / 2).card : ℝ)) := by
  obtain ⟨C₀_b, hC_b, hbill⟩ := frame_bill_and_curv
  refine ⟨C₀_b, hC_b, fun {d} P hC₀ {f} hf {τ} hgood => ?_⟩
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_b hC₀) P.L_ge_C0
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hD_sq : P.D ^ 2 / 2 = (1 / 2 : ℝ) * (d : ℝ) ^ 2 * P.L ^ 12 := by unfold StageParams.D; ring
  have hL9_12 : 4000 * (d : ℝ) ^ 2 * P.L ^ 9 + (d : ℝ) / 2 < P.D ^ 2 / 2 := by
    rw [hD_sq]
    have hL3 : (10000 : ℝ) < P.L ^ 3 := by
      have h100 : (100 : ℝ) ≤ P.L := by linarith only [hL_ge]
      calc (10000 : ℝ) < (100 : ℝ) ^ 3 := by norm_num
        _ ≤ P.L ^ 3 := pow_le_pow_left₀ (by norm_num) h100 3
    have h12 : P.L ^ 12 = P.L ^ 9 * P.L ^ 3 := by rw [← pow_add]
    have hmul := mul_lt_mul_of_pos_left hL3 (show 0 < (d : ℝ) ^ 2 * P.L ^ 9 by positivity)
    have hd_le : (d : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 9 := by
      have hd2 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
      exact le_trans hd2 (le_mul_of_one_le_right (sq_nonneg _) (one_le_pow₀ hL1))
    rw [h12]; linarith only [hmul, hd_le]
  -- (2) Depth `< D` for every minimizer `x₀ ∈ b₀ B`:
  have hx0_depth : ∀ x₀ ∈ Metric.closedBall (0 : EuclideanSpace ℝ (Fin d)) (radBase P.G),
      f x₀ = radMin f P.G → ∀ j : Fin (P.nFrame + 1), ‖trajX P τ j x₀‖ < P.D := by
    intro x₀ hx₀ hfx₀
    have hx₀_norm : ‖x₀‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx₀
    have hx₀_le1 : ‖x₀‖ ≤ 1 := le_trans hx₀_norm (radBase_lt_one P.hG0).le
    have hval : radExt f P.G x₀ ≤ radMin f P.G + 0 := by
      rw [radExt_eq_of_le P.hG1 hx₀_norm, add_zero, hfx₀]
    have hbud : ((d : ℝ) / 2) * ‖x₀‖ ^ 2 + P.α * (P.nFrame : ℝ) * 0 + 4000 * (d : ℝ) ^ 2 * P.L ^ 9 < P.D ^ 2 / 2 := by
      have hsq : ‖x₀‖ ^ 2 ≤ 1 := by
        calc ‖x₀‖ ^ 2 ≤ 1 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hx₀_le1 2
          _ = 1 := one_pow 2
      have h1 : ((d : ℝ) / 2) * ‖x₀‖ ^ 2 ≤ (d : ℝ) / 2 := mul_le_of_le_one_right (by positivity) hsq
      linarith only [h1, hL9_12]
    exact trajX_lt_D_of_bill_budget hbill P hC₀ hf hgood (by linarith only [hx₀_le1]) le_rfl hval hbud
  -- Pick one attained minimizer `x₀` to prove no early stop & total excess bill:
  obtain ⟨x₀, hx₀_mem, hfx₀⟩ := radMin_attained hf P.hG0 P.hG1
  have hx₀_norm : ‖x₀‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx₀_mem
  have hx₀_le1 : ‖x₀‖ ≤ 1 := le_trans hx₀_norm (radBase_lt_one P.hG0).le
  -- (1) Prove `frameActiveProp P (trajQ j) (trajMu j)` for ALL `j`, hence no stop!
  have hall_active : ∀ j : Fin (P.nFrame + 1), frameActiveProp P (trajQ P τ j) (trajMu P τ j) := by
    intro j
    have hgj := hgood j
    have hlo34 : MatLe (((3 / 4 : ℝ) * (d : ℝ)) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ j) := hgj.2.2.2.1
    have hhi2 : MatLe (trajQ P τ j) ((P.H0 / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)) := hgj.2.2.2.2.1
    have hQpd : (trajQ P τ j).PosDef := posDef_of_matLe_smul_one (by positivity : (0 : ℝ) < (3 / 4 : ℝ) * (d : ℝ)) hlo34
    have hS_eq : trajS P τ j = matSqrt (trajQ P τ j) := matSqrtSafe_eq_of_posSemidef hQpd.posSemidef
    have hSpd : (matSqrt (trajQ P τ j)).PosDef := matSqrt_posDef hQpd
    have hS_mul : (trajS P τ j)⁻¹ * trajS P τ j = 1 := by
      rw [hS_eq]; exact Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr hSpd.det_pos.ne')
    have hlo_half : MatLe (((d : ℝ) / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ j) :=
      matLe_trans (matLe_smul_one_of_le (by linarith only [hd0])) hlo34
    have hhi_H0 : MatLe (trajQ P τ j) (P.H0 • (1 : Matrix (Fin d) (Fin d) ℝ)) :=
      matLe_trans hhi2 (matLe_smul_one_of_le (by linarith only [P.H0_pos]))
    have hA_op : matOpNorm (trajS P τ j)⁻¹ ≤ 2 := by
      rw [hS_eq]
      have h1 := matOpNorm_matSqrt_inv_le (by positivity : (0 : ℝ) < (d : ℝ) / 2) hQpd.isHermitian hlo_half
      have hsq : 1 / Real.sqrt ((d : ℝ) / 2) ≤ 2 := by
        rw [div_le_iff₀ (Real.sqrt_pos.mpr (by positivity))]
        have h2 : (1 / 2 : ℝ) ≤ (d : ℝ) / 2 := by linarith only [hd1]
        have hrt : (1 / 2 : ℝ) ≤ Real.sqrt ((d : ℝ) / 2) := by
          calc (1 / 2 : ℝ) = Real.sqrt ((1 / 2 : ℝ) ^ 2) := (Real.sqrt_sq (by norm_num)).symm
            _ ≤ Real.sqrt ((d : ℝ) / 2) := Real.sqrt_le_sqrt (by linarith only [h2])
        linarith only [hrt]
      exact le_trans h1 hsq
    have hμ_eq : trajMu P τ j = x₀ + matApply (trajS P τ j)⁻¹ (trajX P τ j x₀) := by
      unfold trajX
      rw [← matApply_mul, hS_mul, matApply_one]; abel
    have hμ_bd : ‖trajMu P τ j‖ ≤ 4 * P.D := by
      have hxlt := hx0_depth x₀ hx₀_mem hfx₀ j
      have hD1 : (1 : ℝ) ≤ P.D := by
        unfold StageParams.D; exact one_le_mul_of_one_le_of_one_le hd1 (one_le_pow₀ hL1)
      calc ‖trajMu P τ j‖ ≤ ‖x₀‖ + ‖matApply (trajS P τ j)⁻¹ (trajX P τ j x₀)‖ := by
            rw [hμ_eq]; exact norm_add_le _ _
        _ ≤ 1 + 2 * P.D := add_le_add hx₀_le1 (le_trans (norm_matApply_le _ _)
            (mul_le_mul hA_op hxlt.le (norm_nonneg _) (by norm_num)))
        _ ≤ 4 * P.D := by linarith only [hD1]
    exact ⟨hQpd.isHermitian, hlo_half, hhi_H0, hμ_bd⟩
  have hno_stop : (frameFinalState P τ).1 = P.nFrame ∧ (frameFinalState P τ).2.1 = false := by
    have hspec := frameRunKernel_trajectory_spec P τ
    have hinv := hspec.1
    have hdone := hspec.2.1
    have hnot_stopped : (frameFinalState P τ).2.1 = false := by
      cases hs : (frameFinalState P τ).2.1
      · rfl
      · exfalso
        obtain ⟨hlt, hna⟩ := hinv.2.2.2.2.2 hs
        have hcurr := hinv.2.2.2.1 ⟨(frameFinalState P τ).1, Nat.lt_succ_of_lt hlt⟩ le_rfl
        have hact := hall_active ⟨(frameFinalState P τ).1, Nat.lt_succ_of_lt hlt⟩
        have hQeq : trajQ P τ ⟨(frameFinalState P τ).1, Nat.lt_succ_of_lt hlt⟩ = frameCurrQ (frameFinalState P τ) := hcurr.1
        have hμeq : trajMu P τ ⟨(frameFinalState P τ).1, Nat.lt_succ_of_lt hlt⟩ = frameCurrMu (frameFinalState P τ) := hcurr.2.1
        rw [hQeq, hμeq] at hact
        exact hna hact
    have hge : P.nFrame ≤ (frameFinalState P τ).1 := by
      rcases (frameIsDone_eq_true_iff P _).mp hdone with hst | hge
      · exact absurd (hnot_stopped.symm.trans hst) Bool.false_ne_true
      · exact hge
    exact ⟨le_antisymm hinv.1 hge, hnot_stopped⟩
  -- (3) Depth `< D` for `b₀ • c` whenever `c ∈ UnitBall d` and `f c ≤ radMin f G + G`:
  have hc'_depth : ∀ c ∈ UnitBall d, f c ≤ radMin f P.G + P.G →
      ∀ j : Fin (P.nFrame + 1), ‖trajX P τ j (radBase P.G • c)‖ < P.D := by
    intro c hc hfc
    have hc_norm : ‖c‖ ≤ 1 := mem_unitBall_iff.mp hc
    have hc'_norm : ‖radBase P.G • c‖ ≤ radBase P.G := by
      rw [norm_smul, Real.norm_of_nonneg (radBase_pos P.hG1).le]
      exact mul_le_of_le_one_right (radBase_pos P.hG1).le hc_norm
    have hc'_le1 : ‖radBase P.G • c‖ ≤ 1 := le_trans hc'_norm (radBase_lt_one P.hG0).le
    have hval : radExt f P.G (radBase P.G • c) ≤ radMin f P.G + 2 * P.G := by
      rw [radExt_eq_of_le P.hG1 hc'_norm]
      have hcon : f ((1 - radDelta P.G) • c) ≤ f c + radDelta P.G * 1 :=
        convex_contraction_le hf.2.1 (fun y hy => hf.2.2 y hy) hc (radDelta_pos P.hG0).le
          (by linarith [radDelta_le_half P.hG1])
      have hδG : radDelta P.G ≤ P.G := by unfold radDelta; linarith only [P.hG0]
      change f ((1 - radDelta P.G) • c) ≤ radMin f P.G + 2 * P.G
      linarith only [hcon, hfc, hδG]
    have hbud : ((d : ℝ) / 2) * ‖radBase P.G • c‖ ^ 2 + P.α * (P.nFrame : ℝ) * (2 * P.G) +
        4000 * (d : ℝ) ^ 2 * P.L ^ 9 < P.D ^ 2 / 2 := by
      have hsq : ‖radBase P.G • c‖ ^ 2 ≤ 1 := by
        calc ‖radBase P.G • c‖ ^ 2 ≤ 1 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hc'_le1 2
          _ = 1 := one_pow 2
      have h1 : ((d : ℝ) / 2) * ‖radBase P.G • c‖ ^ 2 ≤ (d : ℝ) / 2 := mul_le_of_le_one_right (by positivity) hsq
      have h2 : P.α * (P.nFrame : ℝ) * (2 * P.G) ≤ 400 * (d : ℝ) ^ 2 * P.L ^ 11 := by
        have hG100 := P.G_le_100_h
        have hαnh := P.α_mul_n_mul_h_le
        calc P.α * (P.nFrame : ℝ) * (2 * P.G)
            ≤ P.α * (P.nFrame : ℝ) * (200 * P.h) :=
              mul_le_mul_of_nonneg_left (by linarith only [hG100]) (by have := P.α_pos; positivity)
          _ = 200 * (P.α * (P.nFrame : ℝ) * P.h) := by ring
          _ ≤ 200 * (2 * (d : ℝ) ^ 2 * P.L ^ 11) := mul_le_mul_of_nonneg_left hαnh (by norm_num)
          _ = 400 * (d : ℝ) ^ 2 * P.L ^ 11 := by ring
      have hL12 : 400 * (d : ℝ) ^ 2 * P.L ^ 11 + 4000 * (d : ℝ) ^ 2 * P.L ^ 9 + (d : ℝ) / 2 <
          (1 / 2 : ℝ) * (d : ℝ) ^ 2 * P.L ^ 12 := by
        have h9_11 : P.L ^ 9 ≤ P.L ^ 11 := pow_le_pow_right₀ hL1 (by omega)
        have h12 : P.L ^ 12 = P.L ^ 11 * P.L := by rw [← pow_succ]
        have h4401 : (4401 : ℝ) < (1 / 2 : ℝ) * P.L := by linarith only [hL_ge]
        have hmul := mul_lt_mul_of_pos_left h4401 (show 0 < (d : ℝ) ^ 2 * P.L ^ 11 by positivity)
        have h9_mul := mul_le_mul_of_nonneg_left h9_11 (show 0 ≤ 4000 * (d : ℝ) ^ 2 by positivity)
        have hd_le : (d : ℝ) / 2 ≤ (d : ℝ) ^ 2 * P.L ^ 11 := by
          have hd2 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
          have hL11_1 : (1 : ℝ) ≤ P.L ^ 11 := one_le_pow₀ hL1
          have h1 := le_trans hd2 (le_mul_of_one_le_right (sq_nonneg _) hL11_1)
          linarith only [h1, hd0]
        rw [h12]; linarith only [hmul, h9_mul, hd_le]
      rw [hD_sq]; linarith only [h1, h2, hL12]
    exact trajX_lt_D_of_bill_budget hbill P hC₀ hf hgood (by linarith only [hc'_le1])
      (by have := P.hG0; positivity) hval hbud
  -- (4) Total excess bill `∑ B_t ≤ 5000 n h / L²`:
  have hbill_sum : ∑ t : Fin P.nFrame, frameStepExcess P f τ t ≤ 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 := by
    have hval0 : radExt f P.G x₀ ≤ radMin f P.G + 0 := by rw [radExt_eq_of_le P.hG1 hx₀_norm, add_zero, hfx₀]
    have hb := hbill P hC₀ hf hgood ⟨P.nFrame, Nat.lt_succ_self _⟩ x₀ 0 (by linarith only [hx₀_le1]) le_rfl hval0
      (fun t _ => by have hlt := hx0_depth x₀ hx₀_mem hfx₀ ⟨t.1, Nat.lt_succ_of_lt t.2⟩; linarith only [hlt, P.D_pos])
    have hphi_nn : 0 ≤ trajPhi P τ ⟨P.nFrame, Nat.lt_succ_self _⟩ x₀ := by unfold trajPhi; positivity
    have hQ_nn : 0 ≤ (3 / 2 : ℝ) * P.β * (∑ t : Fin P.nFrame, if t.1 < P.nFrame then
        inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ x₀)
          (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ x₀)) else 0) := by
      refine mul_nonneg (by have := P.β_pos; positivity) (Finset.sum_nonneg fun t _ => ?_)
      split_ifs
      · exact ((posSemidef_iff_isHermitian_and_quad _).mp (trueM_posSemidef P hf τ t)).2 _
      · exact le_rfl
    have hsum_eq : (∑ t : Fin P.nFrame, if t.1 < P.nFrame then frameStepExcess P f τ t else 0) =
        ∑ t : Fin P.nFrame, frameStepExcess P f τ t :=
      Finset.sum_congr rfl fun t _ => by simp only [t.2, ↓reduceIte]
    rw [hsum_eq, trajPhi_zero_eq, mul_zero, add_zero] at hb
    have hsq : ‖x₀‖ ^ 2 ≤ 1 := by
      calc ‖x₀‖ ^ 2 ≤ 1 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hx₀_le1 2
        _ = 1 := one_pow 2
    have h0_le : ((d : ℝ) / 2) * ‖x₀‖ ^ 2 ≤ (d : ℝ) ^ 2 * P.L ^ 9 := by
      have hd2 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
      have h1 := mul_le_of_le_one_right (by positivity : (0 : ℝ) ≤ (d : ℝ) / 2) hsq
      have h2 : (d : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 9 :=
        le_trans hd2 (le_mul_of_one_le_right (sq_nonneg _) (one_le_pow₀ hL1))
      linarith only [h1, h2, hd0]
    have hαS : P.α * ∑ t : Fin P.nFrame, frameStepExcess P f τ t ≤ 5000 * (d : ℝ) ^ 2 * P.L ^ 9 := by
      have hnn : 0 ≤ (d : ℝ) ^ 2 * P.L ^ 9 := by positivity
      linarith only [hb, hphi_nn, hQ_nn, h0_le, hnn]
    -- Lower bound `P.α * P.nFrame * P.h ≥ d² L¹¹`:
    have hαnh_lb : (d : ℝ) ^ 2 * P.L ^ 11 ≤ P.α * (P.nFrame : ℝ) * P.h := by
      have hn_ge := P.nFrame_ge
      have hn_pos : (0 : ℝ) < P.nFrame := Nat.cast_pos.mpr P.nFrame_pos
      have hsqrt_nd : (d : ℝ) ^ 2 * P.L ^ 17 / P.h ≤ Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) := by
        have hsq_le : ((d : ℝ) ^ 2 * P.L ^ 17 / P.h) ^ 2 ≤ (P.nFrame : ℝ) * (d : ℝ) := by
          have h1 : ((d : ℝ) ^ 2 * P.L ^ 17 / P.h) ^ 2 = ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2) * (d : ℝ) := by
            field_simp [P.h_pos.ne']
          rw [h1]; exact mul_le_mul_of_nonneg_right hn_ge hd0.le
        calc (d : ℝ) ^ 2 * P.L ^ 17 / P.h = Real.sqrt (((d : ℝ) ^ 2 * P.L ^ 17 / P.h) ^ 2) :=
              (Real.sqrt_sq (by have := P.h_pos; positivity)).symm
          _ ≤ Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) := Real.sqrt_le_sqrt hsq_le
      have hα_eq : P.α * (P.nFrame : ℝ) = Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) / P.L ^ 6 := by
        unfold StageParams.α
        rw [zpow_neg, show P.L ^ (6 : ℤ) = P.L ^ 6 by norm_cast]
        have hsq : Real.sqrt ((d : ℝ) / (P.nFrame : ℝ)) * (P.nFrame : ℝ) = Real.sqrt ((P.nFrame : ℝ) * (d : ℝ)) := by
          rw [Real.sqrt_div hd0.le, div_mul_eq_mul_div,
            show Real.sqrt (d : ℝ) * (P.nFrame : ℝ) = Real.sqrt (d : ℝ) * (Real.sqrt (P.nFrame : ℝ) * Real.sqrt (P.nFrame : ℝ)) by
              rw [Real.mul_self_sqrt hn_pos.le],
            mul_div_assoc, mul_div_cancel_right₀ _ (Real.sqrt_pos.mpr hn_pos).ne',
            ← Real.sqrt_mul hd0.le, mul_comm]
        rw [mul_assoc, mul_comm (P.L ^ 6)⁻¹, ← mul_assoc, hsq, ← div_eq_mul_inv]
      rw [hα_eq, div_mul_eq_mul_div, le_div_iff₀ (pow_pos hL0 6)]
      have hmul := mul_le_mul_of_nonneg_right hsqrt_nd P.h_pos.le
      rw [div_mul_cancel₀ _ P.h_pos.ne'] at hmul
      have h17 : (d : ℝ) ^ 2 * P.L ^ 11 * P.L ^ 6 = (d : ℝ) ^ 2 * P.L ^ 17 := by rw [mul_assoc, ← pow_add]
      linarith only [hmul, h17]
    -- Multiply `hαS` by `P.nFrame * P.h` and divide by `P.α * P.nFrame * P.h ≥ d² L¹¹`!
    have hmul := mul_le_mul_of_nonneg_right hαS (show 0 ≤ (P.nFrame : ℝ) * P.h by have := P.h_pos; positivity)
    have h1 : (d : ℝ) ^ 2 * P.L ^ 11 * (∑ t : Fin P.nFrame, frameStepExcess P f τ t) ≤
        5000 * (d : ℝ) ^ 2 * P.L ^ 9 * ((P.nFrame : ℝ) * P.h) := by
      have hS_nn : 0 ≤ ∑ t : Fin P.nFrame, frameStepExcess P f τ t :=
        Finset.sum_nonneg fun t _ => frameStepExcess_nonneg P hf τ t
      have h2 := mul_le_mul_of_nonneg_right hαnh_lb hS_nn
      linarith only [hmul, h2]
    rw [le_div_iff₀ (pow_pos hL0 2)]
    have hpos : (0 : ℝ) < (d : ℝ) ^ 2 * P.L ^ 9 := by positivity
    refine le_of_mul_le_mul_left ?_ hpos
    have hL11 : (d : ℝ) ^ 2 * P.L ^ 9 * ((∑ t : Fin P.nFrame, frameStepExcess P f τ t) * P.L ^ 2) =
        (d : ℝ) ^ 2 * P.L ^ 11 * (∑ t : Fin P.nFrame, frameStepExcess P f τ t) := by
      have : P.L ^ 9 * P.L ^ 2 = P.L ^ 11 := by rw [← pow_add]
      calc _ = (d : ℝ) ^ 2 * (P.L ^ 9 * P.L ^ 2) * (∑ t : Fin P.nFrame, frameStepExcess P f τ t) := by ring
        _ = _ := by rw [this]
    have hR : (d : ℝ) ^ 2 * P.L ^ 9 * (5000 * (P.nFrame : ℝ) * P.h) =
        5000 * (d : ℝ) ^ 2 * P.L ^ 9 * ((P.nFrame : ℝ) * P.h) := by ring
    linarith only [h1, hL11, hR]
  -- (5) At least `(3/4) n` indices are real active with `frameStepExcess ≤ h / 2`:
  have hgreat_card : (3 / 4 : ℝ) * (P.nFrame : ℝ) ≤
      ((Finset.univ.filter fun t : Fin P.nFrame =>
        trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧
        trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∧
        frameStepExcess P f τ t ≤ P.h / 2).card : ℝ) := by
    let Good := Finset.univ.filter fun t : Fin P.nFrame =>
      trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧
      trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∧
      frameStepExcess P f τ t ≤ P.h / 2
    let Bad := Finset.univ.filter fun t : Fin P.nFrame =>
      ¬(trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧
        trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∧
        frameStepExcess P f τ t ≤ P.h / 2)
    have hpart : (Good.card : ℝ) + (Bad.card : ℝ) = (P.nFrame : ℝ) := by
      have hnat := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin P.nFrame)))
        (p := fun t : Fin P.nFrame =>
          trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true ∧
          trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∧
          frameStepExcess P f τ t ≤ P.h / 2)
      simp only [Finset.card_univ, Fintype.card_fin] at hnat
      exact_mod_cast hnat
    -- Every `t ∈ Bad` has `frameStepExcess P f τ t ≥ P.h / 2`!
    have hbad_ge : ∀ t ∈ Bad, P.h / 2 ≤ frameStepExcess P f τ t := by
      intro t ht
      have hnot := (Finset.mem_filter.mp ht).2
      have hact : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true :=
        (trajActive_iff_lt_stopIdx P τ t).mpr (by rw [hno_stop.1]; exact t.2)
      by_cases hv : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false
      · have hgt : ¬frameStepExcess P f τ t ≤ P.h / 2 := fun hle => hnot ⟨hact, hv, hle⟩
        exact le_of_lt (lt_of_not_ge hgt)
      · have hvt : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true := by
          cases hb : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩; exact absurd hb hv; rfl
        have hex1 : frameStepExcess P f τ t = 1 := by
          unfold frameStepExcess; simp [hact, hvt]
        rw [hex1]; linarith only [P.h_le_cent]
    have hmarkov : (Bad.card : ℝ) * (P.h / 2) ≤ ∑ t : Fin P.nFrame, frameStepExcess P f τ t := by
      calc (Bad.card : ℝ) * (P.h / 2)
          = ∑ _t ∈ Bad, (P.h / 2) := by simp [Finset.sum_const, nsmul_eq_mul]
        _ ≤ ∑ t ∈ Bad, frameStepExcess P f τ t := Finset.sum_le_sum hbad_ge
        _ ≤ ∑ t : Fin P.nFrame, frameStepExcess P f τ t :=
            Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
              (fun t _ _ => frameStepExcess_nonneg P hf τ t)
    have hbad_le : (Bad.card : ℝ) ≤ (1 / 4 : ℝ) * (P.nFrame : ℝ) := by
      have h1 : (Bad.card : ℝ) * (P.h / 2) ≤ 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 :=
        le_trans hmarkov hbill_sum
      have h2 : 5000 / P.L ^ 2 ≤ 1 / 8 := by
        rw [div_le_div_iff₀ (pow_pos hL0 2) (by norm_num)]
        have hsq : (100000 : ℝ) ≤ P.L ^ 2 := by
          calc (100000 : ℝ) ≤ (500000 : ℝ) ^ 2 := by norm_num
            _ ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2
        linarith only [hsq]
      have h3 : 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 ≤ ((1 / 4 : ℝ) * (P.nFrame : ℝ)) * (P.h / 2) := by
        have heq : 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 = (5000 / P.L ^ 2) * ((P.nFrame : ℝ) * P.h) := by ring
        have hR : ((1 / 4 : ℝ) * (P.nFrame : ℝ)) * (P.h / 2) = (1 / 8 : ℝ) * ((P.nFrame : ℝ) * P.h) := by ring
        rw [heq, hR]
        exact mul_le_mul_of_nonneg_right h2 (by have := P.h_pos; positivity)
      exact le_of_mul_le_mul_right (le_trans h1 h3) (half_pos P.h_pos)
    linarith only [hpart, hbad_le]
  exact ⟨hno_stop, hx0_depth, hc'_depth, hbill_sum, hgreat_card⟩

end FocusAndBill

/-! ### Part 2: Section 6.3 Gaussian Width Bound (`eq:width`, `eq:widthderiv`) -/
section WidthDeduction

variable {d : ℕ}

/-- Matrix trace monotonicity: if `A ⪯ B` and `U` is symmetric PSD, then `tr(A * U) ≤ tr(B * U)`. -/
lemma trace_mul_le_of_matLe_psd {A B U : Matrix (Fin d) (Fin d) ℝ}
    (hAB : MatLe A B) (hU : U.PosSemidef) :
    (A * U).trace ≤ (B * U).trace := by
  -- Expand in an orthonormal eigenbasis `E` of `U` (with nonnegative eigenvalues `ev ≥ 0`):
  have hUH := hU.1
  let eB := hUH.eigenvectorBasis
  let stdB := EuclideanSpace.basisFun (Fin d) ℝ
  let E : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d) := stdB.repr.trans eB.repr.symm
  have hE_single : ∀ i : Fin d, E (EuclideanSpace.single i 1) = eB i := fun i => by
    have h1 : stdB i = EuclideanSpace.single i (1 : ℝ) := by
      ext k; simp [stdB, EuclideanSpace.basisFun_apply, PiLp.single_apply]
    rw [← h1]; dsimp [E]; simp [OrthonormalBasis.repr_self, OrthonormalBasis.repr_symm_single]
  have hU_ev : ∀ i : Fin d, matApply U (eB i) = (hUH.eigenvalues i) • eB i := fun i => by
    have hmul := hUH.mulVec_eigenvectorBasis i
    ext k
    have hk := congrFun hmul k
    simpa [matApply_apply, Matrix.mulVec, dotProduct, eB] using hk
  have hev_nn : ∀ i : Fin d, 0 ≤ hUH.eigenvalues i := hU.eigenvalues_nonneg
  rw [trace_eq_sum_inner_isometry (A * U) E, trace_eq_sum_inner_isometry (B * U) E]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [hE_single i, matApply_mul, matApply_mul, hU_ev i, matApply_smul, matApply_smul,
    inner_smul_right, inner_smul_right]
  exact mul_le_mul_of_nonneg_left (matLe_quad_le hAB (eB i)) (hev_nn i)

/-- For any finite nonempty `S ⊆ H`, the mean `s = ∫ finsetArgmax S hS ∂stdGauss d`
satisfies `ψ s ≤ B` for any convex `ψ` bounded by `B` on `S` (finite convex combination!). -/
private lemma integral_finsetArgmax_mem_sublevel
    (S : Finset (EuclideanSpace ℝ (Fin d))) (hS : S.Nonempty)
    {ψ : EuclideanSpace ℝ (Fin d) → ℝ} (hψ_conv : ConvexOn ℝ Set.univ ψ)
    {B : ℝ} (hψ_bd : ∀ y ∈ S, ψ y ≤ B) :
    ψ (∫ w, finsetArgmax S hS w ∂stdGauss d) ≤ B := by
  let Y := finsetArgmax S hS
  have hY_meas : Measurable Y := measurable_finsetArgmax S hS
  let p : EuclideanSpace ℝ (Fin d) → ℝ := fun y => (stdGauss d {w | Y w = y}).toReal
  have hp_nn : ∀ y ∈ S, 0 ≤ p y := fun y _ => ENNReal.toReal_nonneg
  have hmeas_fib : ∀ y : EuclideanSpace ℝ (Fin d), MeasurableSet {w | Y w = y} := fun y =>
    hY_meas (measurableSet_singleton y)
  have hdisj : Set.PairwiseDisjoint (S : Set (EuclideanSpace ℝ (Fin d))) (fun y => {w | Y w = y}) := by
    intro y₁ _ y₂ _ hne
    refine Set.disjoint_left.mpr fun w hw₁ hw₂ => hne (hw₁.symm.trans hw₂)
  have hunion : (⋃ y ∈ S, {w : EuclideanSpace ℝ (Fin d) | Y w = y}) = Set.univ := by
    ext w; simp only [Set.mem_iUnion, Set.mem_ofPred_eq, Set.mem_univ, iff_true]
    exact ⟨Y w, finsetArgmax_mem S hS w, rfl⟩
  have hp_sum : ∑ y ∈ S, p y = 1 := by
    have h1 : (∑ y ∈ S, stdGauss d {w | Y w = y}) = stdGauss d (⋃ y ∈ S, {w | Y w = y}) :=
      (measure_biUnion_finset hdisj (fun y _ => hmeas_fib y)).symm
    rw [hunion, measure_univ] at h1
    have h2 := congrArg ENNReal.toReal h1
    rw [ENNReal.toReal_sum (fun y _ => measure_ne_top _ _), ENNReal.toReal_one] at h2
    exact h2
  have hint_eq : (∫ w, Y w ∂stdGauss d) = ∑ y ∈ S, p y • y := by
    have hpt : ∀ w, Y w = ∑ y ∈ S, ({w' | Y w' = y} : Set _).indicator (fun _ => y) w := fun w => by
      rw [Finset.sum_eq_single (Y w)]
      · simp [Set.indicator]
      · intro y _ hy; simp [Set.indicator, Ne.symm hy]
      · intro h; exact absurd (finsetArgmax_mem S hS w) h
    have hint_ind : ∀ y ∈ S, Integrable (({w' | Y w' = y} : Set _).indicator (fun _ => y)) (stdGauss d) :=
      fun y _ => (integrable_const y).indicator (hmeas_fib y)
    calc ∫ w, Y w ∂stdGauss d
        = ∫ w, (∑ y ∈ S, ({w' | Y w' = y} : Set _).indicator (fun _ => y) w) ∂stdGauss d :=
          integral_congr_ae (Filter.Eventually.of_forall hpt)
      _ = ∑ y ∈ S, ∫ w, ({w' | Y w' = y} : Set _).indicator (fun _ => y) w ∂stdGauss d :=
          integral_finsetSum S hint_ind
      _ = ∑ y ∈ S, p y • y := Finset.sum_congr rfl fun y _ => by
          rw [integral_indicator_const _ (hmeas_fib y)]; rfl
  rw [hint_eq]
  calc ψ (∑ y ∈ S, p y • y) ≤ ∑ y ∈ S, p y * ψ y :=
        hψ_conv.map_sum_le hp_nn hp_sum (fun y _ => Set.mem_univ y)
    _ ≤ ∑ y ∈ S, p y * B := Finset.sum_le_sum fun y hy => mul_le_mul_of_nonneg_left (hψ_bd y hy) (hp_nn y hy)
    _ = (∑ y ∈ S, p y) * B := (Finset.sum_mul _ _ _).symm
    _ = B := by rw [hp_sum, one_mul]

/-- **Section 6.3 Gaussian Width Bound (`eq:width`, `eq:widthderiv`)**:
On `FrameGoodEvent P f τ`, for EVERY state `j : Fin (P.nFrame + 1)`, the local sublevel set
`H_j = {u | ‖u‖ ≤ 2 D ∧ e(μ_j + A_j u) ≤ f₀ + 6 h}` has `gaussWidth H_j ≤ d L⁶`! -/
theorem frame_width_le :
    ∃ C₀_w : ℝ, 500000 ≤ C₀_w ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_w ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {τ : Transcript d P.nFrame}, FrameGoodEvent P f τ →
            ∀ j : Fin (P.nFrame + 1),
              gaussWidth {u : EuclideanSpace ℝ (Fin d) |
                  ‖u‖ ≤ 2 * P.D ∧ radExt f P.G (trajMu P τ j + matApply (trajS P τ j)⁻¹ u) ≤ radMin f P.G + 6 * P.h} ≤
                (d : ℝ) * P.L ^ 6 := by
  obtain ⟨C₀_b, hC_b, hbill⟩ := frame_bill_and_curv
  obtain ⟨C₀_ns, hC_ns, hns⟩ := frame_no_stop_and_bill_bounds
  obtain ⟨C_tail, _, htail⟩ := poly_mul_exp_neg_L_le (c := 1 / 2) (ε := 1 / 10 ^ 12) (by norm_num) (by norm_num) 20 5
  let C₀_w : ℝ := max C₀_b (max C₀_ns C_tail)
  refine ⟨C₀_w, le_trans hC_b (le_max_left _ _), fun {d} P hC₀ {f} hf {τ} hgood j => ?_⟩
  have hC_b' : C₀_b ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_ns' : C₀_ns ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_t' : C_tail ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hC₀
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_b hC_b') P.L_ge_C0
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hG0 := P.hG0; have hG1 := P.hG1; have hh0 := P.h_pos; have hh1 := P.h_le_cent
  have ⟨hno_stop, hx0_depth, _, _, _⟩ := hns P hC_ns' hf hgood
  obtain ⟨x₀, hx₀_mem, hfx₀⟩ := radMin_attained hf hG0 hG1
  have hx₀_norm : ‖x₀‖ ≤ radBase P.G := by simpa [Metric.mem_closedBall, dist_zero_right] using hx₀_mem
  have hx₀_le1 : ‖x₀‖ ≤ 1 := le_trans hx₀_norm (radBase_lt_one hG0).le
  set Qj := trajQ P τ j
  set μj := trajMu P τ j
  set Sj := trajS P τ j
  set Aj := Sj⁻¹
  have hgj := hgood j
  have hQj_pd : Qj.PosDef := posDef_of_matLe_smul_one (by positivity : (0 : ℝ) < (3 / 4 : ℝ) * (d : ℝ)) hgj.2.2.2.1
  have hSj_eq : Sj = matSqrt Qj := matSqrtSafe_eq_of_posSemidef hQj_pd.posSemidef
  have hSj_pd : Sj.PosDef := hSj_eq ▸ matSqrt_posDef hQj_pd
  have hSj_sym : Sjᵀ = Sj := by
    ext r c; have := congrFun (congrFun hSj_pd.isHermitian r) c
    simpa [Matrix.conjTranspose_apply, star_trivial] using this
  have hAj_sym : Ajᵀ = Aj := by dsimp [Aj]; rw [Matrix.transpose_nonsing_inv, hSj_sym]
  have hAj_mul_Sj : Aj * Sj = 1 := Matrix.nonsing_inv_mul Sj (isUnit_iff_ne_zero.mpr hSj_pd.det_pos.ne')
  have hSj_mul_Aj : Sj * Aj = 1 := Matrix.mul_nonsing_inv Sj (isUnit_iff_ne_zero.mpr hSj_pd.det_pos.ne')
  have hAj_op : matOpNorm Aj ≤ 2 / Real.sqrt d := by
    dsimp [Aj]; rw [hSj_eq]
    have hlo : MatLe (((d : ℝ) / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)) Qj :=
      matLe_trans (matLe_smul_one_of_le (by linarith only [hd0])) hgj.2.2.2.1
    calc matOpNorm (matSqrt Qj)⁻¹ ≤ 1 / Real.sqrt ((d : ℝ) / 2) :=
          matOpNorm_matSqrt_inv_le (by positivity) hQj_pd.isHermitian hlo
      _ = Real.sqrt 2 / Real.sqrt d := by
          rw [Real.sqrt_div hd0.le, one_div, inv_div]
      _ ≤ 2 / Real.sqrt d := div_le_div_of_nonneg_right
          (by calc Real.sqrt 2 ≤ Real.sqrt (2 ^ 2) := Real.sqrt_le_sqrt (by norm_num)
                _ = 2 := Real.sqrt_sq (by norm_num)) (Real.sqrt_nonneg _)
  let H : Set (EuclideanSpace ℝ (Fin d)) :=
    {u | ‖u‖ ≤ 2 * P.D ∧ radExt f P.G (μj + matApply Aj u) ≤ radMin f P.G + 6 * P.h}
  -- `H` is nonempty: `y₀ = -trajX P τ j x₀ = Sj (x₀ - μj) ∈ H`!
  let y₀ : EuclideanSpace ℝ (Fin d) := -trajX P τ j x₀
  have hy₀_mem : y₀ ∈ H := by
    refine ⟨?_, ?_⟩
    · dsimp [y₀]; rw [norm_neg]
      have hlt := hx0_depth x₀ hx₀_mem hfx₀ j
      linarith only [hlt, P.D_pos]
    · have heq : μj + matApply Aj y₀ = x₀ := by
        dsimp [y₀, trajX, Sj, μj, Aj]
        rw [matApply_neg_vec, ← matApply_mul, hAj_mul_Sj, matApply_one]; abel
      rw [heq, radExt_eq_of_le hG1 hx₀_norm, hfx₀]
      linarith only [hh0]
  -- Reduce to finite nonempty subsets `S ⊆ H` via `gaussWidth_le_of_finset_le`:
  refine gaussWidth_le_of_finset_le ⟨y₀, hy₀_mem⟩ (by have := P.D_pos; positivity) (fun u hu => hu.1) ?_
  intro S hS hS_sub
  let U := supportCovMat S hS
  have ⟨hU_sym, hU_psd, hU_tr, _⟩ := supportCovMat_properties S hS
  rw [← hU_tr]
  -- Step 1: Conjugate `(1/2) Q_j ⪯ midMat_j` by `Aj` and take trace against PSD `U` (`eq:width`):
  have hQ_conj : Ajᵀ * Qj * Aj = 1 := by
    have hQj_eq : Qj = Sj * Sj := by rw [hSj_eq]; exact (matSqrt_mul_self hQj_pd.posSemidef).symm
    rw [hAj_sym, hQj_eq, ← Matrix.mul_assoc, hAj_mul_Sj, Matrix.one_mul, hSj_mul_Aj]
  have hhalf_le : MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (Ajᵀ * midMat P f τ j * Aj) := by
    have hc := matLe_conj hgj.2.1 Aj
    have hL : Ajᵀ * ((1 / 2 : ℝ) • Qj) * Aj = (1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ) := by
      rw [Matrix.mul_smul, Matrix.smul_mul, hQ_conj]
    rwa [hL] at hc
  have htr_width : (1 / 2 : ℝ) * U.trace ≤ (d : ℝ) * (Ajᵀ * Aj * U).trace +
      P.β * ∑ t : Fin P.nFrame, if t.1 < j.1 then
        let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
        (Ctᵀ * trueM P f τ t * Ct * U).trace else 0 := by
    have ht := trace_mul_le_of_matLe_psd hhalf_le hU_psd
    rw [Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, smul_eq_mul] at ht
    have hexp : (Ajᵀ * midMat P f τ j * Aj * U).trace =
        (d : ℝ) * (Ajᵀ * Aj * U).trace + P.β * ∑ t : Fin P.nFrame, if t.1 < j.1 then
          let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
          (Ctᵀ * trueM P f τ t * Ct * U).trace else 0 := by
      unfold midMat
      rw [Matrix.mul_add, Matrix.add_mul, Matrix.add_mul, Matrix.trace_add,
        Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul,
        Matrix.mul_smul, Matrix.smul_mul, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul]
      congr 2
      rw [Matrix.mul_sum, Matrix.sum_mul, Matrix.sum_mul, Matrix.trace_sum]
      refine Finset.sum_congr rfl fun t _ => ?_
      split_ifs
      · dsimp only
        have hSt_sym : (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)ᵀ = trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := by
          ext r c; have := congrFun (congrFun (matSqrtSafe_isHermitian (trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩)) r) c
          simpa [trajS, Matrix.conjTranspose_apply, star_trivial] using this
        have hCt : (trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj)ᵀ = Ajᵀ * trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ := by
          rw [Matrix.transpose_mul, hSt_sym]
        rw [hCt]; simp only [Matrix.mul_assoc]
      · simp
    rwa [hexp] at ht
  -- Step 2: Bound the initial term `d * tr(Ajᵀ Aj U) ≤ 6 d`:
  have hinit_le : (d : ℝ) * (Ajᵀ * Aj * U).trace ≤ 6 * (d : ℝ) := by
    -- Compute `tr(Ajᵀ Aj U) = ∫ w, ⟪Aj (Y w - y₀), Aj w⟫ ∂stdGauss d`!
    let Y := finsetArgmax S hS
    have hY_meas : Measurable Y := measurable_finsetArgmax S hS
    have hY_bd : ∀ w, ‖Y w‖ ≤ 2 * P.D := fun w => (hS_sub (finsetArgmax_mem S hS w)).1
    have htr_int : (Ajᵀ * Aj * U).trace = ∫ w, inner ℝ (matApply Aj (Y w - y₀)) (matApply Aj w) ∂stdGauss d := by
      have hM : (Ajᵀ * Aj * U).trace = ∑ i : Fin d, ∑ k : Fin d, (Ajᵀ * Aj) i k * U k i := by
        simp [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply]
      rw [hM]
      have hentry : ∀ i k : Fin d, (Ajᵀ * Aj) i k * U k i =
          ∫ w, (Ajᵀ * Aj) i k * (Y w k * w i) ∂stdGauss d := fun i k => by
        dsimp [U, supportCovMat, Matrix.of_apply]; rw [integral_const_mul]
      simp_rw [hentry]
      have hint_ik : ∀ i k : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          (Ajᵀ * Aj) i k * (Y w k * w i)) (stdGauss d) := fun i k =>
        Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (|(Ajᵀ * Aj) i k| * (2 * P.D)))
          (measurable_const.mul (((EuclideanSpace.proj k).continuous.measurable.comp hY_meas).mul
            (EuclideanSpace.proj i).continuous.measurable)).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_mul, abs_mul, pow_one]
            have h1 : |Y w k| ≤ 2 * P.D := le_trans (PiLp.norm_apply_le (Y w) k) (hY_bd w)
            have h2 : |w i| ≤ 1 + ‖w‖ := by have := PiLp.norm_apply_le w i; rw [Real.norm_eq_abs] at this; linarith [norm_nonneg w]
            have h12 := mul_le_mul h1 h2 (abs_nonneg _) (by have := P.D_pos; positivity)
            have := mul_le_mul_of_nonneg_left h12 (abs_nonneg ((Ajᵀ * Aj) i k))
            linarith only [this])
      have hsum1 : ∀ i : Fin d, (∑ k : Fin d, ∫ w, (Ajᵀ * Aj) i k * (Y w k * w i) ∂stdGauss d) =
          ∫ w, ∑ k : Fin d, (Ajᵀ * Aj) i k * (Y w k * w i) ∂stdGauss d :=
        fun i => (integral_finsetSum Finset.univ fun k _ => hint_ik i k).symm
      simp_rw [hsum1]
      rw [← integral_finsetSum Finset.univ fun i _ => integrable_finsetSum Finset.univ fun k _ => hint_ik i k]
      have hint_y0 : ∫ w, inner ℝ (matApply Aj y₀) (matApply Aj w) ∂stdGauss d = 0 := by
        have hrew : (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ (matApply Aj y₀) (matApply Aj w)) =
            fun w => inner ℝ (matApply (Ajᵀ * Aj) y₀) w := funext fun w => by
          rw [inner_matApply_transpose Aj, ← matApply_mul]
        rw [hrew, stdGauss_integral_inner]
      have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
          (∑ i : Fin d, ∑ k : Fin d, (Ajᵀ * Aj) i k * (Y w k * w i)) =
          inner ℝ (matApply Aj (Y w)) (matApply Aj w) := fun w => by
        rw [inner_matApply_transpose Aj, ← matApply_mul, EuclideanSpace.inner_eq_star_dotProduct]
        simp only [dotProduct, star_trivial, matApply_apply, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring
      simp_rw [hpt]
      have hint_Y : Integrable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ (matApply Aj (Y w)) (matApply Aj w)) (stdGauss d) :=
        Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (matOpNorm Aj ^ 2 * (2 * P.D)))
          (continuous_inner.measurable.comp
            (((continuous_matApply Aj).measurable.comp hY_meas).prodMk (continuous_matApply Aj).measurable)).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, pow_one]
            calc |inner ℝ (matApply Aj (Y w)) (matApply Aj w)|
                ≤ ‖matApply Aj (Y w)‖ * ‖matApply Aj w‖ := abs_real_inner_le_norm _ _
              _ ≤ (matOpNorm Aj * (2 * P.D)) * (matOpNorm Aj * ‖w‖) := mul_le_mul
                    (le_trans (norm_matApply_le Aj _) (mul_le_mul_of_nonneg_left (hY_bd w) (matOpNorm_nonneg Aj)))
                    (norm_matApply_le Aj w) (norm_nonneg _) (by have := P.D_pos; have := matOpNorm_nonneg Aj; positivity)
              _ ≤ matOpNorm Aj ^ 2 * (2 * P.D) * (1 + ‖w‖) := by
                  have hnn : 0 ≤ matOpNorm Aj ^ 2 * (2 * P.D) := by have := P.D_pos; positivity
                  have h1 : ‖w‖ ≤ 1 + ‖w‖ := by linarith
                  have := mul_le_mul_of_nonneg_left h1 hnn; linarith only [this])
      have hint_0 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ (matApply Aj y₀) (matApply Aj w)) (stdGauss d) :=
        Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (‖matApply Aj y₀‖ * matOpNorm Aj))
          ((continuous_const.inner (continuous_matApply Aj)).measurable).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, pow_one]
            calc |inner ℝ (matApply Aj y₀) (matApply Aj w)|
                ≤ ‖matApply Aj y₀‖ * ‖matApply Aj w‖ := abs_real_inner_le_norm _ _
              _ ≤ ‖matApply Aj y₀‖ * (matOpNorm Aj * ‖w‖) := mul_le_mul_of_nonneg_left (norm_matApply_le Aj w) (norm_nonneg _)
              _ ≤ ‖matApply Aj y₀‖ * matOpNorm Aj * (1 + ‖w‖) := by
                  have hnn : 0 ≤ ‖matApply Aj y₀‖ * matOpNorm Aj := mul_nonneg (norm_nonneg _) (matOpNorm_nonneg Aj)
                  have := mul_le_mul_of_nonneg_left (show ‖w‖ ≤ 1 + ‖w‖ by linarith) hnn; linarith only [this])
      have hsub_eq : (fun w => inner ℝ (matApply Aj (Y w - y₀)) (matApply Aj w)) =
          fun w => inner ℝ (matApply Aj (Y w)) (matApply Aj w) - inner ℝ (matApply Aj y₀) (matApply Aj w) := by
        funext w; rw [matApply_sub, inner_sub_left]
      rw [hsub_eq, integral_sub hint_Y hint_0, hint_y0, sub_zero]
    -- Bound the integrand by `3 * (2 / √d) * ‖w‖`, and `∫ ‖w‖ ≤ √d`!
    have hdiff_le3 : ∀ w : EuclideanSpace ℝ (Fin d), ‖matApply Aj (Y w - y₀)‖ ≤ 3 := fun w => by
      have hy_mem := hS_sub (finsetArgmax_mem S hS w)
      have hpen : radPenalty P.G (μj + matApply Aj (Y w)) ≤ 10 := by
        have h1 := radMin_add_penalty_le_radExt hf hG0 hG1 (μj + matApply Aj (Y w))
        linarith only [h1, hy_mem.2, hh1]
      have hnorm2 : ‖μj + matApply Aj (Y w)‖ ≤ 2 := norm_le_two_of_radPenalty_le hG0 hG1 hpen
      have heq : matApply Aj (Y w - y₀) = (μj + matApply Aj (Y w)) - x₀ := by
        have hy0_eq : μj + matApply Aj y₀ = x₀ := by
          dsimp [y₀, trajX, Sj, μj, Aj]; rw [matApply_neg_vec, ← matApply_mul, hAj_mul_Sj, matApply_one]; abel
        rw [matApply_sub, ← hy0_eq]; abel
      rw [heq]; exact le_trans (norm_sub_le _ _) (by linarith only [hnorm2, hx₀_le1])
    have hint_norm : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      Integrable.mono' (integrable_pow_one_add_norm d 1) continuous_norm.aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs, abs_of_nonneg (norm_nonneg _), pow_one]; linarith)
    have hint_norm_le : ∫ w, ‖w‖ ∂stdGauss d ≤ Real.sqrt d := by
      have hsq_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖ ^ 2) (stdGauss d) :=
        Integrable.mono' (integrable_pow_one_add_norm d 2) (continuous_norm.pow 2).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
            exact pow_le_pow_left₀ (norm_nonneg _) (by linarith) 2)
      set m := ∫ w, ‖w‖ ∂stdGauss d
      have hvar_nn : 0 ≤ ∫ w, (‖w‖ - m) ^ 2 ∂stdGauss d := integral_nonneg fun w => sq_nonneg _
      have hvar_eq : ∫ w, (‖w‖ - m) ^ 2 ∂stdGauss d =
          ((∫ w, ‖w‖ ^ 2 ∂stdGauss d) - (∫ w, (2 * m) * ‖w‖ ∂stdGauss d)) + ∫ w, m ^ 2 ∂stdGauss d := by
        calc ∫ w, (‖w‖ - m) ^ 2 ∂stdGauss d
            = ∫ w, ((‖w‖ ^ 2 - (2 * m) * ‖w‖) + m ^ 2) ∂stdGauss d :=
                integral_congr_ae (Filter.Eventually.of_forall fun w => by ring)
          _ = (∫ w, (‖w‖ ^ 2 - (2 * m) * ‖w‖) ∂stdGauss d) + ∫ w, m ^ 2 ∂stdGauss d :=
                integral_add (hsq_int.sub (hint_norm.const_mul (2 * m))) (integrable_const (m ^ 2))
          _ = ((∫ w, ‖w‖ ^ 2 ∂stdGauss d) - (∫ w, (2 * m) * ‖w‖ ∂stdGauss d)) + ∫ w, m ^ 2 ∂stdGauss d := by
                rw [integral_sub hsq_int (hint_norm.const_mul (2 * m))]
      rw [hvar_eq, integral_const_mul, integral_const,
        probReal_univ, one_smul, stdGauss_integral_norm_sq d] at hvar_nn
      have hsq_le : m ^ 2 ≤ (d : ℝ) := by linarith only [hvar_nn]
      have hnn : 0 ≤ m := integral_nonneg fun w => norm_nonneg w
      calc m = Real.sqrt (m ^ 2) := (Real.sqrt_sq hnn).symm
        _ ≤ Real.sqrt d := Real.sqrt_le_sqrt hsq_le
    have htr_le6 : (Ajᵀ * Aj * U).trace ≤ 6 := by
      rw [htr_int]
      have hL_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) => inner ℝ (matApply Aj (Y w - y₀)) (matApply Aj w)) (stdGauss d) :=
        Integrable.mono' (hint_norm.const_mul (3 * (2 / Real.sqrt d)))
          (continuous_inner.measurable.comp
            (((continuous_matApply Aj).measurable.comp (hY_meas.sub measurable_const)).prodMk
              (continuous_matApply Aj).measurable)).aestronglyMeasurable
          (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs]
            calc |inner ℝ (matApply Aj (Y w - y₀)) (matApply Aj w)|
                ≤ ‖matApply Aj (Y w - y₀)‖ * ‖matApply Aj w‖ := abs_real_inner_le_norm _ _
              _ ≤ 3 * ((2 / Real.sqrt d) * ‖w‖) := mul_le_mul (hdiff_le3 w)
                    (le_trans (norm_matApply_le Aj w) (mul_le_mul_of_nonneg_right hAj_op (norm_nonneg w)))
                    (norm_nonneg _) (by norm_num)
              _ = 3 * (2 / Real.sqrt d) * ‖w‖ := by ring)
      calc ∫ w, inner ℝ (matApply Aj (Y w - y₀)) (matApply Aj w) ∂stdGauss d
          ≤ ∫ w, (3 * (2 / Real.sqrt d)) * ‖w‖ ∂stdGauss d :=
            integral_mono hL_int (hint_norm.const_mul _) fun w => by
              calc inner ℝ (matApply Aj (Y w - y₀)) (matApply Aj w)
                  ≤ ‖matApply Aj (Y w - y₀)‖ * ‖matApply Aj w‖ := real_inner_le_norm _ _
                _ ≤ 3 * ((2 / Real.sqrt d) * ‖w‖) := mul_le_mul (hdiff_le3 w)
                      (le_trans (norm_matApply_le Aj w) (mul_le_mul_of_nonneg_right hAj_op (norm_nonneg w)))
                      (norm_nonneg _) (by norm_num)
                _ = 3 * (2 / Real.sqrt d) * ‖w‖ := by ring
        _ = (3 * (2 / Real.sqrt d)) * ∫ w, ‖w‖ ∂stdGauss d := integral_const_mul _ _
        _ ≤ (3 * (2 / Real.sqrt d)) * Real.sqrt d := mul_le_mul_of_nonneg_left hint_norm_le (by positivity)
        _ = 6 := by field_simp [(Real.sqrt_pos.mpr hd0).ne']; ring
    have := mul_le_mul_of_nonneg_left htr_le6 hd0.le
    linarith only [this]
  -- Step 3: Analyze the centroid `s = ∫ Y ∂stdGauss d` and `v = μj + Aj s`:
  let s : EuclideanSpace ℝ (Fin d) := ∫ w, finsetArgmax S hS w ∂stdGauss d
  let v : EuclideanSpace ℝ (Fin d) := μj + matApply Aj s
  have hs_norm : ‖s‖ ≤ 2 * P.D :=
    integral_finsetArgmax_mem_sublevel S hS convexOn_univ_norm (fun y hy => (hS_sub hy).1)
  have hv_val : radExt f P.G v ≤ radMin f P.G + 6 * P.h :=
    integral_finsetArgmax_mem_sublevel S hS
      (convexOn_comp_affine (radExt_convexOn hf hG0 hG1) μj Aj) (fun y hy => (hS_sub hy).2)
  have hv_norm2 : ‖v‖ ≤ 2 := by
    have hpen : radPenalty P.G v ≤ 10 := by
      have h1 := radMin_add_penalty_le_radExt hf hG0 hG1 v; linarith only [h1, hv_val, hh1]
    exact norm_le_two_of_radPenalty_le hG0 hG1 hpen
  have hv_norm3 : ‖v‖ ≤ 3 := by linarith only [hv_norm2]
  -- Every earlier depth of `v` is `< 10 D` by comparing to `x₀` and using `Q_t ⪯ 2 Q_j`:
  have hv_depths : ∀ t : Fin P.nFrame, t.1 < j.1 → ‖trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v‖ ≤ 10 * P.D := by
    intro t ht
    set t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    have hQ_le : MatLe (trajQ P τ t0) ((2 : ℝ) • Qj) := hgj.1 t0 ht.le
    have hQt_pd : (trajQ P τ t0).PosDef := posDef_of_matLe_smul_one (by positivity : (0 : ℝ) < (3 / 4 : ℝ) * (d : ℝ))
      (hgood t0).2.2.2.1
    have hSt_eq : trajS P τ t0 = matSqrt (trajQ P τ t0) := matSqrtSafe_eq_of_posSemidef hQt_pd.posSemidef
    have hdiff_norm : ‖matApply (trajS P τ t0) (v - x₀)‖ ≤ 2 * ‖matApply Sj (v - x₀)‖ := by
      have hsq : ‖matApply (trajS P τ t0) (v - x₀)‖ ^ 2 ≤ 2 * ‖matApply Sj (v - x₀)‖ ^ 2 := by
        have hL : ‖matApply (trajS P τ t0) (v - x₀)‖ ^ 2 = inner ℝ (v - x₀) (matApply (trajQ P τ t0) (v - x₀)) := by
          rw [← real_inner_self_eq_norm_sq, hSt_eq, ← inner_matApply_symm (matSqrt_isHermitian _),
            ← matApply_mul, matSqrt_mul_self hQt_pd.posSemidef]
        have hR : ‖matApply Sj (v - x₀)‖ ^ 2 = inner ℝ (v - x₀) (matApply Qj (v - x₀)) := by
          rw [← real_inner_self_eq_norm_sq, hSj_eq, ← inner_matApply_symm (matSqrt_isHermitian _),
            ← matApply_mul, matSqrt_mul_self hQj_pd.posSemidef]
        rw [hL, hR]
        have hq := matLe_quad_le hQ_le (v - x₀)
        simpa [matApply_mat_smul, inner_smul_right] using hq
      have hsq4 : ‖matApply (trajS P τ t0) (v - x₀)‖ ^ 2 ≤ (2 * ‖matApply Sj (v - x₀)‖) ^ 2 := by
        have hnn : 0 ≤ ‖matApply Sj (v - x₀)‖ ^ 2 := sq_nonneg _
        have hr : (2 * ‖matApply Sj (v - x₀)‖) ^ 2 = 4 * ‖matApply Sj (v - x₀)‖ ^ 2 := by ring
        linarith only [hsq, hnn, hr]
      calc ‖matApply (trajS P τ t0) (v - x₀)‖ = Real.sqrt (‖matApply (trajS P τ t0) (v - x₀)‖ ^ 2) :=
            (Real.sqrt_sq (norm_nonneg _)).symm
        _ ≤ Real.sqrt ((2 * ‖matApply Sj (v - x₀)‖) ^ 2) := Real.sqrt_le_sqrt hsq4
        _ = 2 * ‖matApply Sj (v - x₀)‖ := Real.sqrt_sq (by positivity)
    have hSj_vx0 : ‖matApply Sj (v - x₀)‖ ≤ 3 * P.D := by
      have heq : matApply Sj (v - x₀) = s + trajX P τ j x₀ := by
        dsimp [v, trajX, Sj, μj, Aj]
        rw [show μj + matApply Aj s - x₀ = matApply Aj s + (μj - x₀) by abel,
          matApply_add, ← matApply_mul, hSj_mul_Aj, matApply_one]
      rw [heq]
      have hxlt := hx0_depth x₀ hx₀_mem hfx₀ j
      exact le_trans (norm_add_le _ _) (by linarith only [hs_norm, hxlt])
    have heq_t : trajX P τ t0 v = trajX P τ t0 x₀ - matApply (trajS P τ t0) (v - x₀) := by
      unfold trajX; rw [← matApply_sub]; congr 1; abel
    rw [heq_t]
    have hxlt_t := hx0_depth x₀ hx₀_mem hfx₀ t0
    exact le_trans (norm_sub_le _ _) (by linarith only [hxlt_t, hdiff_norm, hSj_vx0, P.D_pos])
  -- Step 4: Bound `X = α ∑_{t<j} ⟪g_t, x_t(v)⟫ ≤ 8 d² L¹¹` using `eq:depth` + `frame_bill_and_curv`!
  set X_sum := P.α * ∑ t : Fin P.nFrame, if t.1 < j.1 then
    inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0
  set Y_sum := P.β * ∑ t : Fin P.nFrame, if t.1 < j.1 then
    inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
      (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0
  have hX_le : X_sum ≤ 10 * (d : ℝ) ^ 2 * P.L ^ 11 := by
    have hdepth_hi := (abs_le.mp (hgj.2.2.2.2.2.2 v hv_norm3 hv_depths)).2
    have hdepth_split : ∑ t : Fin P.nFrame, (if t.1 < j.1 then
          (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
            (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
              (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) =
        -X_sum + Y_sum / 2 := by
      have h1 : ∀ t : Fin P.nFrame, (if t.1 < j.1 then
            (-P.α * inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) +
              (P.β / 2) * inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
                (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v))) else 0) =
          (-P.α) * (if t.1 < j.1 then inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) +
          (P.β / 2) * (if t.1 < j.1 then inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
            (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) :=
        fun t => by split_ifs <;> ring
      simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]; dsimp [X_sum, Y_sum]; ring
    rw [hdepth_split] at hdepth_hi
    have hphi_nn : 0 ≤ trajPhi P τ j v := by unfold trajPhi; positivity
    have hphi0_le : trajPhi P τ ⟨0, Nat.succ_pos _⟩ v ≤ 2 * (d : ℝ) := by
      rw [trajPhi_zero_eq]
      have hsq : ‖v‖ ^ 2 ≤ 4 := by
        calc ‖v‖ ^ 2 ≤ 2 ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hv_norm2 2
          _ = 4 := by norm_num
      have := mul_le_mul_of_nonneg_left hsq (show 0 ≤ (d : ℝ) / 2 by positivity)
      linarith only [this]
    -- Upper bound `Y_sum` from `frame_bill_and_curv` with `u = 6 * P.h`:
    have hbill_v := hbill P hC_b' hf hgood j v (6 * P.h) hv_norm3 (by positivity) hv_val hv_depths
    have hB_nn : 0 ≤ P.α * (∑ t : Fin P.nFrame, if t.1 < j.1 then frameStepExcess P f τ t else 0) :=
      mul_nonneg P.α_pos.le (Finset.sum_nonneg fun t _ => by split_ifs; exact frameStepExcess_nonneg P hf τ t; exact le_rfl)
    have hαj6h : P.α * (j.1 : ℝ) * (6 * P.h) ≤ 12 * (d : ℝ) ^ 2 * P.L ^ 11 := by
      have hj_le : (j.1 : ℝ) ≤ (P.nFrame : ℝ) := Nat.cast_le.mpr (Nat.le_of_lt_succ j.2)
      calc P.α * (j.1 : ℝ) * (6 * P.h)
          ≤ P.α * (P.nFrame : ℝ) * (6 * P.h) := mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hj_le P.α_pos.le) (by positivity)
        _ = 6 * (P.α * (P.nFrame : ℝ) * P.h) := by ring
        _ ≤ 6 * (2 * (d : ℝ) ^ 2 * P.L ^ 11) := mul_le_mul_of_nonneg_left P.α_mul_n_mul_h_le (by norm_num)
        _ = 12 * (d : ℝ) ^ 2 * P.L ^ 11 := by ring
    have hY_le : (3 / 2 : ℝ) * Y_sum ≤ 14 * (d : ℝ) ^ 2 * P.L ^ 11 := by
      have h4000 : 4000 * (d : ℝ) ^ 2 * P.L ^ 9 ≤ (d : ℝ) ^ 2 * P.L ^ 11 := by
        have h11 : P.L ^ 11 = P.L ^ 9 * P.L ^ 2 := by rw [← pow_add]
        have hL2 : (4000 : ℝ) ≤ P.L ^ 2 := by
          calc (4000 : ℝ) ≤ (500000 : ℝ) ^ 2 := by norm_num
            _ ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2
        rw [h11]; have := mul_le_mul_of_nonneg_left hL2 (show 0 ≤ (d : ℝ) ^ 2 * P.L ^ 9 by positivity)
        linarith only [this]
      have h2d : 2 * (d : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 11 := by
        have hd2 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
        have hL11 : (2 : ℝ) ≤ P.L ^ 11 := by
          calc (2 : ℝ) ≤ P.L := by linarith only [hL_ge]
            _ = P.L ^ 1 := (pow_one P.L).symm
            _ ≤ P.L ^ 11 := pow_le_pow_right₀ hL1 (by omega)
        have := mul_le_mul hd2 hL11 (by norm_num) (sq_nonneg _)
        linarith only [this]
      have hY_eq : (3 / 2 : ℝ) * P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
          inner ℝ (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)
            (matApply (trueM P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v)) else 0) = (3 / 2 : ℝ) * Y_sum := by
        dsimp [Y_sum]; ring
      rw [hY_eq] at hbill_v
      linarith only [hbill_v, hphi_nn, hB_nn, hphi0_le, hαj6h, h4000, h2d]
    have herr_le : 10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4 + 2 * (d : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 11 := by
      have h11 : P.L ^ 11 = P.L ^ 4 * P.L ^ 7 := by rw [← pow_add]
      have hL7 : (2 * 10 ^ 6 : ℝ) ≤ P.L ^ 7 := by
        calc (2 * 10 ^ 6 : ℝ) ≤ (10 : ℝ) ^ 7 := by norm_num
          _ ≤ P.L ^ 7 := pow_le_pow_left₀ (by norm_num) (by linarith only [hL_ge]) 7
      have h1 : 10 ^ 6 * (d : ℝ) ^ 2 * P.L ^ 4 ≤ (1 / 2 : ℝ) * (d : ℝ) ^ 2 * P.L ^ 11 := by
        rw [h11]; have := mul_le_mul_of_nonneg_left hL7 (show 0 ≤ (d : ℝ) ^ 2 * P.L ^ 4 by positivity)
        linarith only [this]
      have h2 : 2 * (d : ℝ) ≤ (1 / 2 : ℝ) * (d : ℝ) ^ 2 * P.L ^ 11 := by
        have hd2 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by rw [sq]; exact le_mul_of_one_le_right hd0.le hd1
        have hL11 : (4 : ℝ) ≤ P.L ^ 11 := by
          calc (4 : ℝ) ≤ P.L := by linarith only [hL_ge]
            _ = P.L ^ 1 := (pow_one P.L).symm
            _ ≤ P.L ^ 11 := pow_le_pow_right₀ hL1 (by omega)
        have := mul_le_mul hd2 hL11 (by norm_num) (sq_nonneg _)
        linarith only [this]
      linarith only [h1, h2]
    have hnn : 0 ≤ (d : ℝ) ^ 2 * P.L ^ 11 := by positivity
    linarith only [hdepth_hi, hphi_nn, hphi0_le, hY_le, herr_le, hnn]
  -- Step 5: Apply `width_deriv_ineq` to each step `t < j` with `N = Nat.ceil P.L`:
  let N : ℕ := Nat.ceil P.L
  have hN_ge1 : 1 ≤ N := Nat.one_le_iff_ne_zero.mpr (Nat.ceil_pos.mpr hL0).ne'
  have hN_geL : P.L ≤ (N : ℝ) := Nat.le_ceil P.L
  have hN_le : (N : ℝ) ≤ 2 * P.L := by
    have hlt := Nat.ceil_lt_add_one hL0.le; linarith only [hlt, hL1]
  let eN : ℝ := (1 / 2 : ℝ) ^ N * 2 * (2 * 10 ^ 6 / P.G) * (2 * P.D)
  have heN_nn : 0 ≤ eN := by dsimp [eN]; have := P.D_pos; positivity
  have hstep_w : ∀ t : Fin P.nFrame, t.1 < j.1 →
      let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
      (Ctᵀ * trueM P f τ t * Ct * U).trace ≤
        16 * (N : ℝ) ^ 2 * (6 * P.h + (trueM P f τ t).trace +
          inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) + eN) := by
    intro t ht
    dsimp only
    let t0 : Fin (P.nFrame + 1) := ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    set Qt := trajQ P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    set μt := trajMu P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    set St := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩
    set Ct := St * Aj
    have hact_t : trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true :=
      (trajActive_iff_lt_stopIdx P τ t).mpr (by rw [hno_stop.1]; exact t.2)
    have hpre := (frameRunKernel_trajectory_spec P τ).1.2.2.2.2.1 t (by change t.1 < (frameFinalState P τ).1; rw [hno_stop.1]; exact t.2)
    have hact_prop : frameActiveProp P Qt μt := hpre.2.1
    have ⟨hQt_pd, hSt_eq, _, hSt_pd, _, _⟩ := frameActive_matrix_bounds P hact_prop
    have hAt_mul_St : St⁻¹ * St = 1 := by
      dsimp [St, trajS]; rw [hSt_eq]
      exact Matrix.nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr hSt_pd.det_pos.ne')
    -- Operator norm `‖Ct‖ ≤ 2` (in fact `≤ √2`):
    have hCt_op : matOpNorm Ct ≤ 2 := by
      refine (matOpNorm_le_iff (by norm_num)).mpr fun w => ?_
      have hsq : ‖matApply Ct w‖ ^ 2 ≤ 2 * ‖w‖ ^ 2 := by
        dsimp [Ct]
        rw [matApply_mul, ← real_inner_self_eq_norm_sq, show St = matSqrt Qt from hSt_eq,
          ← inner_matApply_symm (matSqrt_isHermitian _), ← matApply_mul, matSqrt_mul_self hQt_pd.posSemidef]
        have hq := matLe_quad_le (hgj.1 t0 ht.le) (matApply Aj w)
        have hR : inner ℝ (matApply Aj w) (matApply ((2 : ℝ) • Qj) (matApply Aj w)) = 2 * ‖w‖ ^ 2 := by
          rw [matApply_mat_smul, inner_smul_right, real_inner_comm, inner_matApply_transpose Aj,
            ← matApply_mul, ← matApply_mul, hQ_conj, matApply_one, real_inner_self_eq_norm_sq]
        linarith only [hq, hR]
      have hsq4 : ‖matApply Ct w‖ ^ 2 ≤ (2 * ‖w‖) ^ 2 := by
        have hnn : 0 ≤ ‖w‖ ^ 2 := sq_nonneg _
        have hr : (2 * ‖w‖) ^ 2 = 4 * ‖w‖ ^ 2 := by ring
        linarith only [hsq, hnn, hr]
      calc ‖matApply Ct w‖ = Real.sqrt (‖matApply Ct w‖ ^ 2) := (Real.sqrt_sq (norm_nonneg _)).symm
        _ ≤ Real.sqrt ((2 * ‖w‖) ^ 2) := Real.sqrt_le_sqrt hsq4
        _ = 2 * ‖w‖ := Real.sqrt_sq (by positivity)
    let a_t : EuclideanSpace ℝ (Fin d) := matApply St (μj - μt)
    have hphys_eq : ∀ y : EuclideanSpace ℝ (Fin d), μt + matApply St⁻¹ (a_t + matApply Ct y) = μj + matApply Aj y :=
      fun y => by
        dsimp [a_t, Ct]
        rw [matApply_add, ← matApply_mul, hAt_mul_St, matApply_one,
          matApply_mul, ← matApply_mul, hAt_mul_St, matApply_one]; abel
    have haCs_eq : a_t + matApply Ct (∫ w, finsetArgmax S hS w ∂stdGauss d) = -trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v := by
      dsimp [a_t, Ct, trajX, v, s, St]
      rw [matApply_mul, ← matApply_add, ← matApply_neg_vec]
      congr 1; abel
    have ⟨hK0, _, hrad_lip, hrad_conv, hvirt_props⟩ := step_obj_props P hf hact_prop
    by_cases hvirt : trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true
    · -- Active virtual step (`p > 1`, `l(w) = p⁻¹ * radPenalty(μt + St⁻¹ w)`, `B_val = 6 h`):
      have hgt : 1 < penMean P.G Qt μt := (hpre.2.2.1 hvirt).1
      have hp0 : 0 < penMean P.G Qt μt := lt_trans zero_lt_one hgt
      obtain ⟨hl_lip, hl_conv⟩ := hvirt_props hgt
      let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => (penMean P.G Qt μt)⁻¹ * radPenalty P.G (μt + matApply St⁻¹ w)
      have hB : ∀ y ∈ S, l (a_t + matApply Ct y) ≤ 6 * P.h := fun y hy => by
        dsimp [l]; rw [hphys_eq y]
        have hpen : radPenalty P.G (μj + matApply Aj y) ≤ 6 * P.h := by
          have h1 := radMin_add_penalty_le_radExt hf hG0 hG1 (μj + matApply Aj y)
          linarith only [h1, (hS_sub hy).2]
        calc (penMean P.G Qt μt)⁻¹ * radPenalty P.G (μj + matApply Aj y)
            ≤ 1 * (6 * P.h) := mul_le_mul (inv_le_one_of_one_le₀ hgt.le) hpen (radPenalty_nonneg hG0 _) zero_le_one
          _ = 6 * P.h := one_mul _
      have hw := width_deriv_ineq hN_ge1 hK0 P.D_pos.le hl_lip hl_conv S hS (fun y hy => (hS_sub hy).1) Ct a_t hB
      have hl_sm : gaussSmooth l 0 = 1 := by
        dsimp [gaussSmooth, l]; simp only [zero_add]
        rw [integral_const_mul, show (∫ w, radPenalty P.G (μt + matApply St⁻¹ w) ∂stdGauss d) = penMean P.G Qt μt from rfl]
        exact inv_mul_cancel₀ hp0.ne'
      have hl_grad : gaussGrad l 0 = trueG P f τ t := by
        unfold trueG; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]
        dsimp [gaussGrad, l]; simp only [zero_add]
        have hrew : (fun w : EuclideanSpace ℝ (Fin d) => ((penMean P.G Qt μt)⁻¹ * radPenalty P.G (μt + matApply St⁻¹ w)) • w) =
            fun w => (penMean P.G Qt μt)⁻¹ • (radPenalty P.G (μt + matApply St⁻¹ w) • w) := by
          funext w; rw [mul_smul]
        rw [hrew, integral_smul]; rfl
      have hl_hess : gaussHessMat l 0 = trueM P f τ t := by
        unfold trueM; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]
        ext a b
        simp only [gaussHessMat, Matrix.of_apply, gaussHessBilin, l, zero_add]
        have hrew : (fun w : EuclideanSpace ℝ (Fin d) => (penMean P.G Qt μt)⁻¹ * radPenalty P.G (μt + matApply St⁻¹ w) *
            (inner ℝ (EuclideanSpace.single a (1 : ℝ)) w * inner ℝ (EuclideanSpace.single b (1 : ℝ)) w -
              inner ℝ (EuclideanSpace.single a (1 : ℝ)) (EuclideanSpace.single b (1 : ℝ)))) =
            fun w => (penMean P.G Qt μt)⁻¹ * (radPenalty P.G (μt + matApply St⁻¹ w) *
              (inner ℝ (EuclideanSpace.single a (1 : ℝ)) w * inner ℝ (EuclideanSpace.single b (1 : ℝ)) w -
                inner ℝ (EuclideanSpace.single a (1 : ℝ)) (EuclideanSpace.single b (1 : ℝ)))) := by
          funext w; ring
        rw [hrew, integral_const_mul]; congr 1
        have hpen := congrFun (congrFun (penHess_eq_gaussHessMat P.G Qt μt) a) b
        simpa [gaussHessMat, Matrix.of_apply, gaussHessBilin, St, trajS] using hpen.symm
      dsimp only [l, St, trajS] at hl_hess hl_sm hl_grad
      rw [hl_hess, hl_sm, hl_grad, haCs_eq, inner_neg_right, sub_neg_eq_add] at hw
      have heN_le : (1 / 2 : ℝ) ^ N * matOpNorm Ct * (2 * 10 ^ 6 / P.G) * (2 * P.D) ≤ eN := by
        dsimp [eN]
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hCt_op (by positivity)) hK0) (by have := P.D_pos; positivity)
      have hinner_le : (6 * P.h - 1 + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v)) +
          (1 / 2 : ℝ) ^ N * matOpNorm Ct * (2 * 10 ^ 6 / P.G) * (2 * P.D) ≤
          6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN := by
        linarith only [heN_le]
      -- Note LHS ≥ 0 because `Ctᵀ M Ct` and `U` are PSD!
      have hlhs_nn : 0 ≤ (Ctᵀ * trueM P f τ t * Ct * U).trace := by
        have hM_psd := trueM_posSemidef P hf τ t
        have h0 : MatLe 0 (Ctᵀ * trueM P f τ t * Ct) := by
          have h0M : MatLe 0 (trueM P f τ t) := by simpa [MatLe, sub_zero] using hM_psd
          simpa using matLe_conj h0M Ct
        simpa using trace_mul_le_of_matLe_psd h0 hU_psd
      have hbr_nn : 0 ≤ 6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN := by
        by_cases hC0 : matOpNorm Ct = 0
        · exfalso
          have h1 : matApply Ct (EuclideanSpace.single ⟨0, P.hd⟩ (1 : ℝ)) = 0 := by
            have := norm_matApply_le Ct (EuclideanSpace.single ⟨0, P.hd⟩ (1 : ℝ))
            rw [hC0, zero_mul] at this
            exact norm_eq_zero.mp (le_antisymm this (norm_nonneg _))
          have h2 : matApply (Sj * St⁻¹) (matApply Ct (EuclideanSpace.single ⟨0, P.hd⟩ (1 : ℝ))) = 0 := by
            rw [h1, matApply_zero_vec]
          have h3 : (Sj * St⁻¹) * Ct = 1 := by
            dsimp [Ct]; rw [Matrix.mul_assoc, ← Matrix.mul_assoc St⁻¹, hAt_mul_St, Matrix.one_mul, hSj_mul_Aj]
          rw [← matApply_mul, h3, matApply_one] at h2
          have h4 := congrArg norm h2
          simp at h4
        · have hCpos : 0 < 8 * (N : ℝ) ^ 2 * matOpNorm Ct :=
            mul_pos (by positivity) (lt_of_le_of_ne (matOpNorm_nonneg Ct) (Ne.symm hC0))
          have hnn := nonneg_of_mul_nonneg_right (le_trans hlhs_nn hw) hCpos
          linarith only [hnn, hinner_le]
      calc (Ctᵀ * trueM P f τ t * Ct * U).trace
          ≤ 8 * (N : ℝ) ^ 2 * matOpNorm Ct *
              (6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN) :=
            le_trans hw (mul_le_mul_of_nonneg_left hinner_le (by have := matOpNorm_nonneg Ct; positivity))
        _ ≤ 16 * (N : ℝ) ^ 2 *
              (6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN) := by
            have hmul := mul_le_mul_of_nonneg_left hCt_op (show 0 ≤ 8 * (N : ℝ) ^ 2 by positivity)
            exact mul_le_mul_of_nonneg_right (by linarith only [hmul]) hbr_nn
    · -- Active real step (`l(w) = radExt f P.G (μt + St⁻¹ w)`, `B_val = f₀ + 6 h`):
      let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μt + matApply St⁻¹ w)
      have hB : ∀ y ∈ S, l (a_t + matApply Ct y) ≤ radMin f P.G + 6 * P.h := fun y hy => by
        dsimp [l]; rw [hphys_eq y]; exact (hS_sub hy).2
      have hw := width_deriv_ineq hN_ge1 hK0 P.D_pos.le hrad_lip hrad_conv S hS (fun y hy => (hS_sub hy).1) Ct a_t hB
      have hl_grad : gaussGrad l 0 = trueG P f τ t := by
        unfold trueG; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]; rfl
      have hl_hess : gaussHessMat l 0 = trueM P f τ t := by
        unfold trueM; dsimp only; simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte]; rfl
      have hBt_nn : 0 ≤ gaussSmooth l 0 - radMin f P.G := by
        have h := frameStepExcess_nonneg P hf τ t
        unfold frameStepExcess at h; dsimp only at h
        simp only [hact_t, Bool.true_eq_false, hvirt, ↓reduceIte] at h; exact h
      dsimp only [l, St, trajS] at hl_hess hl_grad hBt_nn
      rw [hl_hess, hl_grad, haCs_eq, inner_neg_right, sub_neg_eq_add] at hw
      have heN_le : (1 / 2 : ℝ) ^ N * matOpNorm Ct * (2 * 10 ^ 6 / P.G) * (2 * P.D) ≤ eN := by
        dsimp [eN]
        exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right
          (mul_le_mul_of_nonneg_left hCt_op (by positivity)) hK0) (by have := P.D_pos; positivity)
      have hinner_le : (radMin f P.G + 6 * P.h -
            gaussSmooth (fun x => radExt f P.G (μt + matApply (matSqrtSafe Qt)⁻¹ x)) 0 +
            (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v)) +
          (1 / 2 : ℝ) ^ N * matOpNorm Ct * (2 * 10 ^ 6 / P.G) * (2 * P.D) ≤
          6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN := by
        linarith only [heN_le, hBt_nn]
      have hlhs_nn : 0 ≤ (Ctᵀ * trueM P f τ t * Ct * U).trace := by
        have hM_psd := trueM_posSemidef P hf τ t
        have h0 : MatLe 0 (Ctᵀ * trueM P f τ t * Ct) := by
          have h0M : MatLe 0 (trueM P f τ t) := by simpa [MatLe, sub_zero] using hM_psd
          simpa using matLe_conj h0M Ct
        simpa using trace_mul_le_of_matLe_psd h0 hU_psd
      have hbr_nn : 0 ≤ 6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN := by
        by_cases hC0 : matOpNorm Ct = 0
        · exfalso
          have h1 : matApply Ct (EuclideanSpace.single ⟨0, P.hd⟩ (1 : ℝ)) = 0 := by
            have := norm_matApply_le Ct (EuclideanSpace.single ⟨0, P.hd⟩ (1 : ℝ))
            rw [hC0, zero_mul] at this
            exact norm_eq_zero.mp (le_antisymm this (norm_nonneg _))
          have h2 : matApply (Sj * St⁻¹) (matApply Ct (EuclideanSpace.single ⟨0, P.hd⟩ (1 : ℝ))) = 0 := by
            rw [h1, matApply_zero_vec]
          have h3 : (Sj * St⁻¹) * Ct = 1 := by
            dsimp [Ct]; rw [Matrix.mul_assoc, ← Matrix.mul_assoc St⁻¹, hAt_mul_St, Matrix.one_mul, hSj_mul_Aj]
          rw [← matApply_mul, h3, matApply_one] at h2
          have h4 := congrArg norm h2; simp at h4
        · have hCpos : 0 < 8 * (N : ℝ) ^ 2 * matOpNorm Ct :=
            mul_pos (by positivity) (lt_of_le_of_ne (matOpNorm_nonneg Ct) (Ne.symm hC0))
          have hnn := nonneg_of_mul_nonneg_right (le_trans hlhs_nn hw) hCpos
          linarith only [hnn, hinner_le]
      calc (Ctᵀ * trueM P f τ t * Ct * U).trace
          ≤ 8 * (N : ℝ) ^ 2 * matOpNorm Ct *
              (6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN) :=
            le_trans hw (mul_le_mul_of_nonneg_left hinner_le (by have := matOpNorm_nonneg Ct; positivity))
        _ ≤ 16 * (N : ℝ) ^ 2 *
              (6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ t0 v) + eN) := by
            have hmul := mul_le_mul_of_nonneg_left hCt_op (show 0 ≤ 8 * (N : ℝ) ^ 2 by positivity)
            exact mul_le_mul_of_nonneg_right (by linarith only [hmul]) hbr_nn
  -- Step 6: Sum `hstep_w` over `t < j` and finish `U.trace ≤ d L⁶`!
  have hsum_step : P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
        let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
        (Ctᵀ * trueM P f τ t * Ct * U).trace else 0) ≤
      16 * (N : ℝ) ^ 2 * (6 * P.β * (P.nFrame : ℝ) * P.h +
        P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
        (P.β / P.α) * X_sum + P.β * (P.nFrame : ℝ) * eN) := by
    have hcard_le : (∑ t : Fin P.nFrame, if t.1 < j.1 then (1 : ℝ) else 0) ≤ (P.nFrame : ℝ) := by
      calc (∑ t : Fin P.nFrame, if t.1 < j.1 then (1 : ℝ) else 0)
          ≤ ∑ _t : Fin P.nFrame, (1 : ℝ) := Finset.sum_le_sum fun t _ => by split_ifs <;> norm_num
        _ = (P.nFrame : ℝ) := by simp
    have hpt := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin P.nFrame))) fun t _ => show
        (if t.1 < j.1 then
          let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
          (Ctᵀ * trueM P f τ t * Ct * U).trace else 0) ≤
        16 * (N : ℝ) ^ 2 * (if t.1 < j.1 then 6 * P.h + (trueM P f τ t).trace +
          inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) + eN else 0) by
      split_ifs with ht
      · exact hstep_w t ht
      · simp
    rw [← Finset.mul_sum] at hpt
    have hsplit : (∑ t : Fin P.nFrame, if t.1 < j.1 then
          6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) + eN else 0) =
        (6 * P.h + eN) * (∑ t : Fin P.nFrame, if t.1 < j.1 then (1 : ℝ) else 0) +
        (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
        (∑ t : Fin P.nFrame, if t.1 < j.1 then
          inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) := by
      have h1 : ∀ t : Fin P.nFrame, (if t.1 < j.1 then
            6 * P.h + (trueM P f τ t).trace + inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) + eN else 0) =
          (6 * P.h + eN) * (if t.1 < j.1 then (1 : ℝ) else 0) +
          (if t.1 < j.1 then (trueM P f τ t).trace else 0) +
          (if t.1 < j.1 then inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) :=
        fun t => by split_ifs <;> ring
      simp_rw [h1, Finset.sum_add_distrib, ← Finset.mul_sum]
    rw [hsplit] at hpt
    have hmul := mul_le_mul_of_nonneg_left hpt P.β_pos.le
    have hcard_mul := mul_le_mul_of_nonneg_left hcard_le (by positivity : 0 ≤ 6 * P.h + eN)
    have hX_id : P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
        inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0) = (P.β / P.α) * X_sum := by
      dsimp [X_sum]; field_simp [P.α_pos.ne']
    have hcomb : P.β * ((6 * P.h + eN) * (∑ t : Fin P.nFrame, if t.1 < j.1 then (1 : ℝ) else 0) +
          (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
          (∑ t : Fin P.nFrame, if t.1 < j.1 then
            inner ℝ (trueG P f τ t) (trajX P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ v) else 0)) ≤
        6 * P.β * (P.nFrame : ℝ) * P.h +
          P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
          (P.β / P.α) * X_sum + P.β * (P.nFrame : ℝ) * eN := by
      have h1 := mul_le_mul_of_nonneg_left hcard_mul P.β_pos.le
      have hrew : P.β * ((6 * P.h + eN) * (P.nFrame : ℝ)) = 6 * P.β * (P.nFrame : ℝ) * P.h + P.β * (P.nFrame : ℝ) * eN := by ring
      linarith only [h1, hrew, hX_id]
    calc P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
            let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
            (Ctᵀ * trueM P f τ t * Ct * U).trace else 0)
        ≤ P.β * (16 * (N : ℝ) ^ 2 * _) := hmul
      _ = 16 * (N : ℝ) ^ 2 * (P.β * _) := by ring
      _ ≤ 16 * (N : ℝ) ^ 2 * _ := mul_le_mul_of_nonneg_left hcomb (by positivity)
  -- Bound the 4 terms inside `hsum_step`:
  have hT1 : 6 * P.β * (P.nFrame : ℝ) * P.h ≤ 6 * (d : ℝ) * P.L ^ 3 := by
    have h1 := P.β_mul_n_le
    have h2 := (le_div_iff₀ hh0).mp h1
    have := mul_le_mul_of_nonneg_left h2 (by norm_num : (0 : ℝ) ≤ 6)
    linarith only [this]
  have hT2 : P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) ≤ 200 * (d : ℝ) * P.L :=
    hgj.2.2.2.2.2.1
  have hT3 : (P.β / P.α) * X_sum ≤ 2 * (d : ℝ) * P.L ^ 3 := by
    have hβα : P.β / P.α = 1 / (8 * (d : ℝ) * P.L ^ 8) := by
      unfold StageParams.β StageParams.lam; field_simp [P.α_pos.ne', hd0.ne', hL0.ne']
    rw [hβα]
    have hmul := mul_le_mul_of_nonneg_left hX_le (show 0 ≤ 1 / (8 * (d : ℝ) * P.L ^ 8) by positivity)
    have heq : 1 / (8 * (d : ℝ) * P.L ^ 8) * (10 * (d : ℝ) ^ 2 * P.L ^ 11) = (5 / 4 : ℝ) * (d : ℝ) * P.L ^ 3 := by
      have h11 : P.L ^ 11 = P.L ^ 8 * P.L ^ 3 := by rw [← pow_add]
      rw [h11]; field_simp [hd0.ne', hL0.ne']; ring
    have hnn : 0 ≤ (d : ℝ) * P.L ^ 3 := by positivity
    linarith only [hmul, heq, hnn]
  have hT4 : P.β * (P.nFrame : ℝ) * eN ≤ 1 := by
    have hhalf : (1 / 2 : ℝ) ^ N ≤ Real.exp (-(1 / 2 : ℝ) * P.L) := by
      have hlog2 : (1 / 2 : ℝ) ≤ Real.log 2 := by have := Real.log_two_gt_d9; linarith
      have hpow : (1 / 2 : ℝ) ^ N = Real.exp (-(N : ℝ) * Real.log 2) := by
        calc (1 / 2 : ℝ) ^ N = ((2 : ℝ) ^ N)⁻¹ := by rw [one_div, inv_pow]
          _ = (Real.exp ((N : ℝ) * Real.log 2))⁻¹ := by rw [Real.exp_nat_mul, Real.exp_log (by norm_num)]
          _ = Real.exp (-(N : ℝ) * Real.log 2) := by rw [← Real.exp_neg, neg_mul]
      rw [hpow]
      refine Real.exp_le_exp.mpr ?_
      have hmul := mul_le_mul hN_geL hlog2 (by norm_num) (Nat.cast_nonneg N)
      linarith only [hmul]
    have hd_le_dG : (d : ℝ) ≤ (d : ℝ) / P.G := by rw [le_div_iff₀ hG0]; exact mul_le_of_le_one_right hd0.le hG1
    have hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G := le_trans hd1 hd_le_dG
    have hβn : P.β * (P.nFrame : ℝ) ≤ 100 * P.L ^ 3 * ((d : ℝ) / P.G) := by
      have h1 := P.β_mul_n_le
      have h2 : (d : ℝ) * P.L ^ 3 / P.h ≤ (d : ℝ) * P.L ^ 3 / (P.G / 100) :=
        div_le_div_of_nonneg_left (by positivity) (by positivity) P.h_ge_G_div_100
      have h3 : (d : ℝ) * P.L ^ 3 / (P.G / 100) = 100 * P.L ^ 3 * ((d : ℝ) / P.G) := by ring
      linarith only [h1, h2, h3]
    have hD_le : P.D ≤ P.L ^ 6 * ((d : ℝ) / P.G) := by
      unfold StageParams.D; rw [mul_comm]; exact mul_le_mul_of_nonneg_left hd_le_dG (pow_nonneg hL0.le 6)
    have h2G : 2 * 10 ^ 6 / P.G ≤ 2 * 10 ^ 6 * ((d : ℝ) / P.G) := by
      rw [show 2 * (10 : ℝ) ^ 6 / P.G = 2 * 10 ^ 6 * (1 / P.G) by ring]
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hd1 hG0.le) (by norm_num)
    have hpref : P.β * (P.nFrame : ℝ) * (2 * (2 * 10 ^ 6 / P.G) * (2 * P.D)) ≤
        10 ^ 10 * (P.L ^ 20 * ((d : ℝ) / P.G) ^ 5) := by
      have hL9 : P.L ^ 9 ≤ P.L ^ 20 := pow_le_pow_right₀ hL1 (by omega)
      have hdG3 : ((d : ℝ) / P.G) ^ 3 ≤ ((d : ℝ) / P.G) ^ 5 := pow_le_pow_right₀ hdG1 (by omega)
      calc _ ≤ (100 * P.L ^ 3 * ((d : ℝ) / P.G)) * (2 * (2 * 10 ^ 6 * ((d : ℝ) / P.G)) * (2 * (P.L ^ 6 * ((d : ℝ) / P.G)))) :=
            mul_le_mul hβn (mul_le_mul (mul_le_mul_of_nonneg_left h2G (by norm_num))
              (mul_le_mul_of_nonneg_left hD_le (by norm_num)) (by have := P.D_pos; positivity) (by positivity))
              (by have := P.D_pos; positivity) (by positivity)
        _ = 8 * 10 ^ 8 * (P.L ^ 9 * ((d : ℝ) / P.G) ^ 3) := by ring
        _ ≤ 10 ^ 10 * (P.L ^ 20 * ((d : ℝ) / P.G) ^ 5) :=
            mul_le_mul (by norm_num) (mul_le_mul hL9 hdG3 (by positivity) (by positivity)) (by positivity) (by norm_num)
    have htail_bd := htail P.C₀ hC_t' d P.hd P.G hG0 hG1
    calc P.β * (P.nFrame : ℝ) * eN
        = (P.β * (P.nFrame : ℝ) * (2 * (2 * 10 ^ 6 / P.G) * (2 * P.D))) * (1 / 2 : ℝ) ^ N := by dsimp [eN]; ring
      _ ≤ (10 ^ 10 * (P.L ^ 20 * ((d : ℝ) / P.G) ^ 5)) * Real.exp (-(1 / 2 : ℝ) * P.L) :=
          mul_le_mul hpref hhalf (by positivity) (by positivity)
      _ = 10 ^ 10 * (P.L ^ 20 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-(1 / 2 : ℝ) * P.L)) := by ring
      _ ≤ 10 ^ 10 * (1 / 10 ^ 12) := mul_le_mul_of_nonneg_left htail_bd (by norm_num)
      _ ≤ 1 := by norm_num
  have h4sum : 6 * P.β * (P.nFrame : ℝ) * P.h +
      P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then (trueM P f τ t).trace else 0) +
      (P.β / P.α) * X_sum + P.β * (P.nFrame : ℝ) * eN ≤ 10 * (d : ℝ) * P.L ^ 3 := by
    have hL13 : 200 * (d : ℝ) * P.L ≤ (d : ℝ) * P.L ^ 3 := by
      have h3 : P.L ^ 3 = P.L * P.L ^ 2 := by rw [← pow_succ']
      have hL2 : (200 : ℝ) ≤ P.L ^ 2 := by
        calc (200 : ℝ) ≤ (500000 : ℝ) ^ 2 := by norm_num
          _ ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2
      rw [h3]; have := mul_le_mul_of_nonneg_left hL2 (show 0 ≤ (d : ℝ) * P.L by positivity)
      linarith only [this]
    have h1_le : (1 : ℝ) ≤ (d : ℝ) * P.L ^ 3 := one_le_mul_of_one_le_of_one_le hd1 (one_le_pow₀ hL1)
    linarith only [hT1, hT2, hT3, hT4, hL13, h1_le]
  have hN2 : 16 * (N : ℝ) ^ 2 ≤ 64 * P.L ^ 2 := by
    have hsq := pow_le_pow_left₀ (Nat.cast_nonneg N) hN_le 2
    have hr : (2 * P.L) ^ 2 = 4 * P.L ^ 2 := by ring
    linarith only [hsq, hr]
  have hmain_sum : P.β * (∑ t : Fin P.nFrame, if t.1 < j.1 then
        let Ct := trajS P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ * Aj
        (Ctᵀ * trueM P f τ t * Ct * U).trace else 0) ≤ 640 * (d : ℝ) * P.L ^ 5 := by
    calc _ ≤ 16 * (N : ℝ) ^ 2 * (10 * (d : ℝ) * P.L ^ 3) :=
          le_trans hsum_step (mul_le_mul_of_nonneg_left h4sum (by positivity))
      _ ≤ (64 * P.L ^ 2) * (10 * (d : ℝ) * P.L ^ 3) := mul_le_mul_of_nonneg_right hN2 (by positivity)
      _ = 640 * (d : ℝ) * P.L ^ 5 := by ring
  have hfinal : 12 * (d : ℝ) + 1280 * (d : ℝ) * P.L ^ 5 ≤ (d : ℝ) * P.L ^ 6 := by
    have hL6 : P.L ^ 6 = P.L ^ 5 * P.L := by rw [← pow_succ]
    have hd_L5 : (d : ℝ) ≤ (d : ℝ) * P.L ^ 5 := le_mul_of_one_le_right hd0.le (one_le_pow₀ hL1)
    have hL5_mul := mul_le_mul_of_nonneg_left hL_ge (show 0 ≤ (d : ℝ) * P.L ^ 5 by positivity)
    rw [hL6]; linarith only [hd_L5, hL5_mul]
  linarith only [htr_width, hinit_le, hmain_sum, hfinal]

/-- **GoodFrame Assembly**: on `FrameGoodEvent P f τ`, ANY index `j : Fin (P.nFrame + 1)` whose
Gaussian smoothed loss satisfies `E[e(μ_j + A_j W)] ≤ f₀ + h` yields a full `GoodFrame P f c μ_j A_j`
for any warm point `c ∈ UnitBall d` with `f c ≤ f₀ + G`! -/
theorem frame_good_at_index_of_mean_le :
    ∃ C₀_gf : ℝ, 500000 ≤ C₀_gf ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_gf ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∀ {c : EuclideanSpace ℝ (Fin d)}, c ∈ UnitBall d → f c ≤ radMin f P.G + P.G →
            ∀ {τ : Transcript d P.nFrame}, FrameGoodEvent P f τ →
              ∀ (j : Fin (P.nFrame + 1)),
                gaussSmooth (fun w => radExt f P.G (trajMu P τ j + matApply (trajS P τ j)⁻¹ w)) 0 ≤ radMin f P.G + P.h →
                GoodFrame P f c (trajMu P τ j) (trajS P τ j)⁻¹ := by
  obtain ⟨C₀_ns, hC_ns, hns⟩ := frame_no_stop_and_bill_bounds
  obtain ⟨C₀_w, hC_w, hw⟩ := frame_width_le
  refine ⟨max C₀_ns C₀_w, le_trans hC_ns (le_max_left _ _), fun {d} P hC₀ {f} hf {c} hc hfc {τ} hgood j hmean => ?_⟩
  have ⟨_, hx0_d, hc'_d, _, _⟩ := hns P (le_trans (le_max_left _ _) hC₀) hf hgood
  have hwid := hw P (le_trans (le_max_right _ _) hC₀) hf hgood j
  have hgj := hgood j
  have hd0 := P.d_pos
  have hQj_pd : (trajQ P τ j).PosDef := posDef_of_matLe_smul_one (by positivity : (0 : ℝ) < (3 / 4 : ℝ) * (d : ℝ)) hgj.2.2.2.1
  have hSj_eq : trajS P τ j = matSqrt (trajQ P τ j) := matSqrtSafe_eq_of_posSemidef hQj_pd.posSemidef
  have hSj_pd : (trajS P τ j).PosDef := hSj_eq ▸ matSqrt_posDef hQj_pd
  have hAj_pd : (trajS P τ j)⁻¹.PosDef := hSj_pd.inv
  have hAj_inv : ((trajS P τ j)⁻¹)⁻¹ = trajS P τ j := Matrix.nonsing_inv_nonsing_inv _ (isUnit_iff_ne_zero.mpr hSj_pd.det_pos.ne')
  have hAj_op : matOpNorm (trajS P τ j)⁻¹ ≤ 2 / Real.sqrt d := by
    rw [hSj_eq]
    have hlo : MatLe (((d : ℝ) / 2) • (1 : Matrix (Fin d) (Fin d) ℝ)) (trajQ P τ j) :=
      matLe_trans (matLe_smul_one_of_le (by linarith only [hd0])) hgj.2.2.2.1
    calc matOpNorm (matSqrt (trajQ P τ j))⁻¹ ≤ 1 / Real.sqrt ((d : ℝ) / 2) :=
          matOpNorm_matSqrt_inv_le (by positivity) hQj_pd.isHermitian hlo
      _ = Real.sqrt 2 / Real.sqrt d := by rw [Real.sqrt_div hd0.le, one_div, inv_div]
      _ ≤ 2 / Real.sqrt d := div_le_div_of_nonneg_right
          (by calc Real.sqrt 2 ≤ Real.sqrt (2 ^ 2) := Real.sqrt_le_sqrt (by norm_num)
                _ = 2 := Real.sqrt_sq (by norm_num)) (Real.sqrt_nonneg _)
  refine ⟨hAj_pd, hAj_op, ?_, ?_, ?_, hwid⟩
  · simpa [gaussSmooth] using hmean
  · intro x₀ hx₀ hfx₀
    rw [hAj_inv, ← neg_sub (trajMu P τ j) x₀, matApply_neg_vec, norm_neg]
    exact (hx0_d x₀ hx₀ hfx₀ j).le
  · rw [hAj_inv, ← neg_sub (trajMu P τ j) (radBase P.G • c), matApply_neg_vec, norm_neg]
    exact (hc'_d c hc hfc j).le

end WidthDeduction

/-! ### Part 3: Expected Active Cost of `frameRunKernel` (Predictable Event Split) -/
section RunExpectedCost

variable {d : ℕ}

/-- **Expected Active Cost of `frameRunKernel P`** (Section 6.3, lines 1273–1275):
Splits the *predictable conditional costs* (NOT the random reads) on the measurable good event `E`
from `frameGoodEvent_exists` vs `Eᶜ`, giving expected active cost `≤ 10 * d³ * L³⁴ / h`. -/
theorem frameRunKernel_expected_activeCost_le :
    ∃ C₀_rc : ℝ, 500000 ≤ C₀_rc ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_rc ≤ P.C₀ →
        ∀ {f : EuclideanSpace ℝ (Fin d) → ℝ}, IsConvexBoundedLoss f →
          ∫ τ, (frameRunKernel P).activeCost () f τ ∂canMeasure ((frameRunKernel P).toBM ()) f ≤
            10 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by
  obtain ⟨C₀_ge, hC_ge, hge⟩ := frameGoodEvent_exists
  obtain ⟨C₀_ns, hC_ns, hns⟩ := frame_no_stop_and_bill_bounds
  obtain ⟨C_tail, _, htail⟩ := poly_mul_exp_neg_L_le (c := 2) (ε := 1 / 10 ^ 6) (by norm_num) (by norm_num) 40 5
  let C₀_rc : ℝ := max C₀_ge (max C₀_ns C_tail)
  refine ⟨C₀_rc, le_trans hC_ge (le_max_left _ _), fun {d} P hC₀ {f} hf => ?_⟩
  have hC_ge' : C₀_ge ≤ P.C₀ := le_trans (le_max_left _ _) hC₀
  have hC_ns' : C₀_ns ≤ P.C₀ := le_trans (le_trans (le_max_left _ _) (le_max_right _ _)) hC₀
  have hC_t' : C_tail ≤ P.C₀ := le_trans (le_trans (le_max_right _ _) (le_max_right _ _)) hC₀
  have hL_ge : 500000 ≤ P.L := le_trans (le_trans hC_ge hC_ge') P.L_ge_C0
  have hd0 := P.d_pos; have hd1 := P.d_ge_one; have hL0 := P.L_pos; have hL1 := P.L_ge_one
  have hG0 := P.hG0; have hG1 := P.hG1; have hh0 := P.h_pos
  set M := (frameRunKernel P).toBM ()
  set μ := canMeasure M f
  have : IsProbabilityMeasure μ := isProbabilityMeasure_canMeasure M hf
  obtain ⟨E, hE_meas, hE_good, hE_prob⟩ := hge P hC_ge' hf
  -- Step 1: Rewrite `∫ activeCost` as `∑ m, ∫ condCost m τ` via `integral_canMeasure_step_coin`:
  let fStar : ℝ := ⨅ x : UnitBall d, f x.1
  have hf_bdd : BddBelow (Set.range fun x : UnitBall d => f x.1) :=
    ⟨0, by rintro _ ⟨x, rfl⟩; exact (hf.2.2 x.1 x.2).1⟩
  have hfStar_nn : 0 ≤ fStar := by
    have : Nonempty (UnitBall d) := ⟨⟨0, zero_mem_unitBall⟩⟩
    exact le_ciInf fun x => (hf.2.2 x.1 x.2).1
  let stepCost : Fin P.nFrame → Transcript d P.nFrame → ℝ := fun m τ =>
    if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) then 0
    else f (machineAction M τ m) - fStar
  let condCost : Fin P.nFrame → Transcript d P.nFrame → ℝ := fun m τ =>
    let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
    if frameIsDone P sm then 0
    else ∫ c, (f ((frameRunKernel P).sm.act sm c) - fStar) ∂stepCoinLaw d
  have hstep_meas : ∀ m : Fin P.nFrame, Measurable (stepCost m) := fun m => by
    have hdone : Measurable (fun τ : Transcript d P.nFrame => frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ)) :=
      (frameRunKernel P).isDone_meas.comp (((frameRunKernel P).measurable_stateAt m.1 m.2.le).comp
        (measurable_const.prodMk measurable_id))
    exact Measurable.ite (hdone (measurableSet_singleton true)) measurable_const
      ((hf.1.comp (machineAction_measurable M m)).sub measurable_const)
  have hstep_bd : ∀ m τ, 0 ≤ stepCost m τ ∧ stepCost m τ ≤ 1 := fun m τ => by
    dsimp [stepCost]; split_ifs
    · exact ⟨le_rfl, zero_le_one⟩
    · have hbd := hf.2.2 _ (machineAction_mem M τ m)
      have hge := ciInf_le hf_bdd ⟨machineAction M τ m, machineAction_mem M τ m⟩
      exact ⟨sub_nonneg.mpr hge, by linarith only [hbd.2, hfStar_nn]⟩
  have hstep_int : ∀ m, Integrable (stepCost m) μ := fun m =>
    Integrable.of_bound (hstep_meas m).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun τ => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hstep_bd m τ).1]; exact (hstep_bd m τ).2)
  have hcond_meas : ∀ m : Fin P.nFrame, Measurable (condCost m) := fun m => by
    have hsm : Measurable (fun τ : Transcript d P.nFrame => (frameRunKernel P).stateAt () m.1 m.2.le τ) :=
      ((frameRunKernel P).measurable_stateAt m.1 m.2.le).comp (measurable_const.prodMk measurable_id)
    have hjoint : Measurable (fun p : FrameState d P.nFrame × StepCoin d => f ((frameRunKernel P).sm.act p.1 p.2) - fStar) :=
      (hf.1.comp (frameRunKernel P).sm.act_meas).sub measurable_const
    have hint_m : Measurable (fun s : FrameState d P.nFrame => ∫ c, (f ((frameRunKernel P).sm.act s c) - fStar) ∂stepCoinLaw d) :=
      hjoint.stronglyMeasurable.integral_prod_right.measurable
    exact Measurable.ite (((frameRunKernel P).isDone_meas.comp hsm) (measurableSet_singleton true))
      measurable_const (hint_m.comp hsm)
  have hcond_bd : ∀ m τ, 0 ≤ condCost m τ ∧ condCost m τ ≤ 1 := fun m τ => by
    dsimp [condCost]; split_ifs
    · exact ⟨le_rfl, zero_le_one⟩
    · set sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      have hpt : ∀ c, 0 ≤ f ((frameRunKernel P).sm.act sm c) - fStar ∧ f ((frameRunKernel P).sm.act sm c) - fStar ≤ 1 := fun c => by
        have hmem := (frameRunKernel P).sm.act_mem sm c
        have hbd := hf.2.2 _ hmem
        have hge := ciInf_le hf_bdd ⟨_, hmem⟩
        exact ⟨sub_nonneg.mpr hge, by linarith only [hbd.2, hfStar_nn]⟩
      have hint : Integrable (fun c => f ((frameRunKernel P).sm.act sm c) - fStar) (stepCoinLaw d) :=
        Integrable.of_bound ((hf.1.comp ((frameRunKernel P).sm.act_meas.comp (measurable_const.prodMk measurable_id))).sub measurable_const).aestronglyMeasurable
          1 (Filter.Eventually.of_forall fun c => by rw [Real.norm_eq_abs, abs_of_nonneg (hpt c).1]; exact (hpt c).2)
      refine ⟨integral_nonneg fun c => (hpt c).1, ?_⟩
      calc ∫ c, (f ((frameRunKernel P).sm.act sm c) - fStar) ∂stepCoinLaw d
          ≤ ∫ _c, (1 : ℝ) ∂stepCoinLaw d := integral_mono hint (integrable_const 1) fun c => (hpt c).2
        _ = 1 := by rw [integral_const, probReal_univ, one_smul]
  have hcond_int : ∀ m, Integrable (condCost m) μ := fun m =>
    Integrable.of_bound (hcond_meas m).aestronglyMeasurable 1 (Filter.Eventually.of_forall fun τ => by
      rw [Real.norm_eq_abs, abs_of_nonneg (hcond_bd m τ).1]; exact (hcond_bd m τ).2)
  have hstep_eq_cond : ∀ m : Fin P.nFrame, ∫ τ, stepCost m τ ∂μ = ∫ τ, condCost m τ ∂μ := fun m => by
    let g : Transcript d m.1 → StepCoin d → ℝ := fun τ₁ c =>
      let sm := (frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ₁
      if frameIsDone P sm then 0 else f ((frameRunKernel P).sm.act sm c) - fStar
    have hg_meas : Measurable (Function.uncurry g) := by
      have hsm : Measurable (fun p : Transcript d m.1 × StepCoin d =>
          (frameRunKernel P).sm.runState ((frameRunKernel P).init ()) p.1) :=
        ((frameRunKernel P).sm.measurable_runState m.1).comp (measurable_const.prodMk measurable_fst)
      exact Measurable.ite (((frameRunKernel P).isDone_meas.comp hsm) (measurableSet_singleton true))
        measurable_const ((hf.1.comp ((frameRunKernel P).sm.act_meas.comp (hsm.prodMk measurable_snd))).sub measurable_const)
    have hg_bd : ∀ τ₁ c, |g τ₁ c| ≤ 1 := fun τ₁ c => by
      dsimp [g]; split_ifs
      · norm_num
      · have hmem := (frameRunKernel P).sm.act_mem ((frameRunKernel P).sm.runState ((frameRunKernel P).init ()) τ₁) c
        have hbd := hf.2.2 _ hmem
        have hge := ciInf_le hf_bdd ⟨_, hmem⟩
        rw [abs_of_nonneg (sub_nonneg.mpr hge)]; linarith only [hbd.2, hfStar_nn]
    have hL : stepCost m = fun τ => g (takeTranscript m.1 m.2.le τ) (τ m).1 := rfl
    have hR : condCost m = fun τ => ∫ c, g (takeTranscript m.1 m.2.le τ) c ∂stepCoinLaw d := by
      funext τ; dsimp [condCost, g, HaltingKernel.stateAt]; split_ifs
      · simp
      · rfl
    rw [hL, hR]
    exact integral_canMeasure_step_coin M hf m hg_meas hg_bd
  have hcost_eq : ∫ τ, (frameRunKernel P).activeCost () f τ ∂μ =
      ∫ τ, (∑ m : Fin P.nFrame, condCost m τ) ∂μ := by
    have hact_eq : (frameRunKernel P).activeCost () f = fun τ => ∑ m : Fin P.nFrame, stepCost m τ := rfl
    rw [hact_eq, integral_finsetSum Finset.univ fun m _ => hstep_int m,
      integral_finsetSum Finset.univ fun m _ => hcond_int m]
    exact Finset.sum_congr rfl fun m _ => hstep_eq_cond m
  -- Step 2: Pointwise upper bound on `∑ m, condCost m τ` for `τ ∈ E` (at most `2 n h`):
  have hsum_on_E : ∀ τ ∈ E, (∑ m : Fin P.nFrame, condCost m τ) ≤ 2 * (P.nFrame : ℝ) * P.h := by
    intro τ hτ
    have hgood := hE_good τ hτ
    have hspec := frameRunKernel_trajectory_spec P τ
    have ⟨_, _, _, hbill_sum, _⟩ := hns P hC_ns' hf hgood
    -- Match each active play `m` to its unique real active step `t = sm.1` via `frameSum_eq_playSum`!
    let stepUpper : Fin P.nFrame → ℝ := fun t =>
      if trajActive P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = false ∨ trajVirt P τ ⟨t.1, Nat.lt_succ_of_lt t.2⟩ = true then 0
      else frameStepExcess P f τ t + radDelta P.G
    let playUpper : Fin P.nFrame → ℝ := fun m =>
      let sm := (frameRunKernel P).stateAt () m.1 m.2.le τ
      if hnd : frameIsDone P sm = false then stepUpper ⟨sm.1, ((frameIsDone_eq_false_iff P sm).mp hnd).2⟩ else 0
    have hbij := frameSum_eq_playSum P τ ⟨P.nFrame, Nat.lt_succ_self _⟩ stepUpper playUpper
      (fun t _ hor => by dsimp only [stepUpper]; simp only [hor, ↓reduceIte])
      (fun m hnd _ => by dsimp only [playUpper]; simp only [hnd, ↓reduceDIte])
    have hcond_le_play : ∀ m : Fin P.nFrame, condCost m τ ≤
        if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
          ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < P.nFrame then playUpper m else 0 := by
      intro m
      set sm : FrameState d P.nFrame := (frameRunKernel P).stateAt () m.1 m.2.le τ
      dsimp [condCost]
      cases hnd : frameIsDone P sm
      · have hsm_lt := ((frameIsDone_eq_false_iff P sm).mp hnd).2
        simp only [Bool.false_eq_true, ↓reduceIte, hsm_lt, and_self]
        have hpu : playUpper m = if hnd' : frameIsDone P sm = false then
            stepUpper ⟨sm.1, ((frameIsDone_eq_false_iff P sm).mp hnd').2⟩ else 0 := rfl
        rw [hpu, dite_eq_left hnd]
        have hm_spec := (hspec.2.2.1 m).2 hnd
        have hQ_eq : trajQ P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrQ sm := hm_spec.2.2.1
        have hμ_eq : trajMu P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = frameCurrMu sm := hm_spec.2.2.2.1
        have hact_eq : trajActive P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = true := congrArg Prod.fst hm_spec.2.2.2.2.1
        have hvirt_eq : trajVirt P τ ⟨sm.1, Nat.lt_succ_of_lt hsm_lt⟩ = false := congrArg Prod.snd hm_spec.2.2.2.2.1
        dsimp only [stepUpper]
        simp only [hact_eq, hvirt_eq, Bool.true_eq_false, Bool.false_eq_true, or_self, ↓reduceIte]
        -- Integrate over `stepCoinLaw d` = `stdGauss d` on coordinate `c.1 0`:
        have hact_def : ∀ c : StepCoin d, (frameRunKernel P).sm.act sm c =
            radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ (c.1 0)) :=
          fun c => by simp [frameRunKernel, frameRunSM, hnd]
        have hInt_eq : ∫ c, (f ((frameRunKernel P).sm.act sm c) - fStar) ∂stepCoinLaw d =
            ∫ c, (fun w => f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) - fStar) (c.1 0) ∂stepCoinLaw d :=
          integral_congr_ae (Filter.Eventually.of_forall fun c => by dsimp only; rw [hact_def c])
        change ∫ c, (f ((frameRunKernel P).sm.act sm c) - fStar) ∂stepCoinLaw d ≤ _
        rw [hInt_eq]
        have hW_mp : MeasurePreserving (fun c : StepCoin d => c.1 0) (stepCoinLaw d) (stdGauss d) :=
          (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => stdGauss d) 0).comp
            (MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
              (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)))
        have hlaw : (stepCoinLaw d).map (fun c : StepCoin d => c.1 0) = stdGauss d := hW_mp.map_eq
        have hψ_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) =>
            f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) - fStar) :=
          (hf.1.comp (continuous_radProj.measurable.comp
            (continuous_const.add (continuous_matApply _)).measurable)).sub measurable_const
        have hmap_int := MeasureTheory.integral_map (μ := stepCoinLaw d)
          hW_mp.measurable.aemeasurable (by rw [hlaw]; exact hψ_meas.aestronglyMeasurable)
        rw [hlaw] at hmap_int
        rw [← hmap_int]
        have hrad_bd := radMin_bounds hf hG0 hG1
        have hK0 : 0 ≤ (10 / radDelta P.G) * matOpNorm (matSqrtSafe (frameCurrQ sm))⁻¹ :=
          mul_nonneg (div_nonneg (by norm_num) (radDelta_pos hG0).le) (matOpNorm_nonneg _)
        have hlip : ∀ x y, |radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ x) -
            radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ y)| ≤
            ((10 / radDelta P.G) * matOpNorm (matSqrtSafe (frameCurrQ sm))⁻¹) * ‖x - y‖ := fun x y => by
          calc _ ≤ (10 / radDelta P.G) * ‖(frameCurrMu sm + matApply _ x) - (frameCurrMu sm + matApply _ y)‖ :=
                radExt_lipschitz hf hG0 hG1 _ _
            _ ≤ (10 / radDelta P.G) * (matOpNorm (matSqrtSafe (frameCurrQ sm))⁻¹ * ‖x - y‖) := by
                rw [add_sub_add_left_eq_sub, ← matApply_sub]
                exact mul_le_mul_of_nonneg_left (norm_matApply_le _ _) (div_nonneg (by norm_num) (radDelta_pos hG0).le)
            _ = _ := by ring
        have hint_rad : Integrable (fun w => radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) (stdGauss d) := by
          simpa using integrable_hasPolyGrowth_shift (hasPolyGrowth_of_lipschitz hK0 hlip) 0
        have hint_f : Integrable (fun w => f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) - fStar) (stdGauss d) :=
          Integrable.of_bound hψ_meas.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun w => by
            have hmem := radProj_mem_unitBall hG0 hG1 (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)
            have hbd := hf.2.2 _ hmem
            have hge := ciInf_le hf_bdd ⟨_, hmem⟩
            rw [Real.norm_eq_abs, abs_of_nonneg (sub_nonneg.mpr hge)]; linarith only [hbd.2, hfStar_nn])
        have hmono : ∫ w, (f (radProj P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)) - fStar) ∂stdGauss d ≤
            ∫ w, (radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w) - radMin f P.G + radDelta P.G) ∂stdGauss d :=
          integral_mono hint_f ((hint_rad.sub (integrable_const _)).add (integrable_const _)) fun w => by
            have h1 := f_radProj_le_radExt hf hG0 hG1 (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w)
            linarith only [h1, hrad_bd.2.2]
        have hadd_eq : ∫ w, (radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w) - radMin f P.G + radDelta P.G) ∂stdGauss d =
            (∫ w, radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w) ∂stdGauss d) - radMin f P.G + radDelta P.G := by
          have h1 : ∫ w, ((radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w) - radMin f P.G) + radDelta P.G) ∂stdGauss d =
              (∫ w, (radExt f P.G (frameCurrMu sm + matApply (matSqrtSafe (frameCurrQ sm))⁻¹ w) - radMin f P.G) ∂stdGauss d) +
                ∫ _w, radDelta P.G ∂stdGauss d :=
            integral_add (hint_rad.sub (integrable_const (radMin f P.G))) (integrable_const (radDelta P.G))
          rw [h1, integral_sub hint_rad (integrable_const (radMin f P.G)), integral_const, integral_const, probReal_univ, one_smul, one_smul]
        rw [hadd_eq] at hmono
        unfold frameStepExcess; simp only [hact_eq, hvirt_eq, Bool.true_eq_false, Bool.false_eq_true, ↓reduceIte, hQ_eq, hμ_eq]
        simpa [gaussSmooth] using hmono
      · simp only [↓reduceIte, Bool.true_eq_false, false_and, le_rfl]
    calc (∑ m : Fin P.nFrame, condCost m τ)
        ≤ ∑ m : Fin P.nFrame, (if frameIsDone P ((frameRunKernel P).stateAt () m.1 m.2.le τ) = false ∧
            ((frameRunKernel P).stateAt () m.1 m.2.le τ).1 < P.nFrame then playUpper m else 0) :=
          Finset.sum_le_sum fun m _ => hcond_le_play m
      _ = ∑ t : Fin P.nFrame, (if t.1 < P.nFrame then stepUpper t else 0) := hbij.symm
      _ ≤ ∑ t : Fin P.nFrame, (frameStepExcess P f τ t + radDelta P.G) :=
          Finset.sum_le_sum fun t _ => by
            simp only [t.2, ↓reduceIte, stepUpper]
            split_ifs
            · exact add_nonneg (frameStepExcess_nonneg P hf τ t) (radDelta_pos hG0).le
            · exact le_rfl
      _ = (∑ t : Fin P.nFrame, frameStepExcess P f τ t) + (P.nFrame : ℝ) * radDelta P.G := by
          rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ ≤ 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 + (P.nFrame : ℝ) * P.h := by
          have hδh : radDelta P.G ≤ P.h := by
            have h1 := P.G_le_100_h; unfold radDelta; linarith only [h1, hG0]
          exact add_le_add hbill_sum (mul_le_mul_of_nonneg_left hδh (Nat.cast_nonneg _))
      _ ≤ 2 * (P.nFrame : ℝ) * P.h := by
          have h5000 : 5000 / P.L ^ 2 ≤ 1 := by
            rw [div_le_one (pow_pos hL0 2)]
            calc (5000 : ℝ) ≤ (500000 : ℝ) ^ 2 := by norm_num
              _ ≤ P.L ^ 2 := pow_le_pow_left₀ (by norm_num) hL_ge 2
          have heq : 5000 * (P.nFrame : ℝ) * P.h / P.L ^ 2 = (5000 / P.L ^ 2) * ((P.nFrame : ℝ) * P.h) := by ring
          have hmul := mul_le_mul_of_nonneg_right h5000 (show 0 ≤ (P.nFrame : ℝ) * P.h by positivity)
          linarith only [heq, hmul]
  -- Step 3: Integrate `∑ condCost` by splitting on `E` and `Eᶜ`!
  have hsum_int : Integrable (fun τ => ∑ m : Fin P.nFrame, condCost m τ) μ :=
    integrable_finsetSum Finset.univ fun m _ => hcond_int m
  have hsum_le_n : ∀ τ, (∑ m : Fin P.nFrame, condCost m τ) ≤ (P.nFrame : ℝ) := fun τ => by
    calc ∑ m : Fin P.nFrame, condCost m τ ≤ ∑ _m : Fin P.nFrame, (1 : ℝ) := Finset.sum_le_sum fun m _ => (hcond_bd m τ).2
      _ = (P.nFrame : ℝ) := by simp
  rw [hcost_eq, ← integral_add_compl hE_meas hsum_int]
  have hpartE : ∫ τ in E, (∑ m : Fin P.nFrame, condCost m τ) ∂μ ≤ 2 * (P.nFrame : ℝ) * P.h := by
    have hμE_le1 : (μ E).toReal ≤ 1 := by
      have h1 : μ E ≤ μ Set.univ := measure_mono (Set.subset_univ E)
      rw [measure_univ] at h1
      exact ((ENNReal.toReal_le_toReal (measure_ne_top μ E) ENNReal.one_ne_top).mpr h1).trans_eq ENNReal.toReal_one
    calc ∫ τ in E, (∑ m : Fin P.nFrame, condCost m τ) ∂μ
        ≤ ∫ _τ in E, (2 * (P.nFrame : ℝ) * P.h) ∂μ :=
          setIntegral_mono_on hsum_int.integrableOn (integrableOn_const (measure_ne_top μ E)) hE_meas hsum_on_E
      _ = (μ E).toReal * (2 * (P.nFrame : ℝ) * P.h) := by rw [setIntegral_const, smul_eq_mul]; rfl
      _ ≤ 1 * (2 * (P.nFrame : ℝ) * P.h) := mul_le_mul_of_nonneg_right hμE_le1 (by positivity)
      _ = 2 * (P.nFrame : ℝ) * P.h := one_mul _
  have hpartEc : ∫ τ in Eᶜ, (∑ m : Fin P.nFrame, condCost m τ) ∂μ ≤ 1 := by
    have hn_dG : (P.nFrame : ℝ) ≤ 20000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 := by
      have h1 := P.nFrame_le
      have hh_sq : (P.G / 100) ^ 2 ≤ P.h ^ 2 := pow_le_pow_left₀ (by positivity) P.h_ge_G_div_100 2
      have h2 : (d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2 ≤ (d : ℝ) ^ 3 * P.L ^ 34 / (P.G / 100) ^ 2 :=
        div_le_div_of_nonneg_left (by positivity) (by positivity) hh_sq
      have h3 : 2 * ((d : ℝ) ^ 3 * P.L ^ 34 / (P.G / 100) ^ 2) = 20000 * P.L ^ 34 * ((d : ℝ) ^ 3 / P.G ^ 2) := by ring
      have h4 : (d : ℝ) ^ 3 / P.G ^ 2 ≤ ((d : ℝ) / P.G) ^ 3 := by
        rw [div_pow, div_le_div_iff₀ (sq_pos_of_pos hG0) (pow_pos hG0 3)]
        exact mul_le_mul_of_nonneg_left (by rw [pow_succ]; exact mul_le_of_le_one_right (sq_nonneg _) hG1) (pow_nonneg hd0.le 3)
      calc (P.nFrame : ℝ) ≤ 20000 * P.L ^ 34 * ((d : ℝ) ^ 3 / P.G ^ 2) := by linarith only [h1, h2, h3]
        _ ≤ 20000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 := mul_le_mul_of_nonneg_left h4 (by positivity)
    have hdG1 : (1 : ℝ) ≤ (d : ℝ) / P.G := by rw [one_le_div hG0]; linarith only [hd1, hG1]
    have hkill := htail P.C₀ hC_t' d P.hd P.G hG0 hG1
    calc ∫ τ in Eᶜ, (∑ m : Fin P.nFrame, condCost m τ) ∂μ
        ≤ ∫ _τ in Eᶜ, (P.nFrame : ℝ) ∂μ :=
          setIntegral_mono_on hsum_int.integrableOn (integrableOn_const (measure_ne_top μ Eᶜ)) hE_meas.compl (fun τ _ => hsum_le_n τ)
      _ = (μ Eᶜ).toReal * (P.nFrame : ℝ) := by rw [setIntegral_const, smul_eq_mul]; rfl
      _ ≤ Real.exp (-2 * P.L) * (20000 * P.L ^ 34 * ((d : ℝ) / P.G) ^ 3) :=
          mul_le_mul hE_prob hn_dG (Nat.cast_nonneg _) (Real.exp_pos _).le
      _ ≤ 20000 * (P.L ^ 40 * ((d : ℝ) / P.G) ^ 5 * Real.exp (-2 * P.L)) := by
          have hpow : P.L ^ 34 * ((d : ℝ) / P.G) ^ 3 ≤ P.L ^ 40 * ((d : ℝ) / P.G) ^ 5 :=
            mul_le_mul (pow_le_pow_right₀ hL1 (by omega)) (pow_le_pow_right₀ hdG1 (by omega)) (by positivity) (by positivity)
          have hmul := mul_le_mul_of_nonneg_right hpow (Real.exp_pos (-2 * P.L)).le
          have := mul_le_mul_of_nonneg_left hmul (by norm_num : (0 : ℝ) ≤ 20000)
          linarith only [this]
      _ ≤ 20000 * (1 / 10 ^ 6) := mul_le_mul_of_nonneg_left hkill (by norm_num)
      _ ≤ 1 := by norm_num
  have h2nh : 2 * (P.nFrame : ℝ) * P.h ≤ 4 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by
    have h1 := mul_le_mul_of_nonneg_right P.nFrame_le hh0.le
    have h2 : 2 * (2 * ((d : ℝ) ^ 3 * P.L ^ 34 / P.h ^ 2)) * P.h = 4 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by
      field_simp [hh0.ne']; ring
    linarith only [h1, h2]
  have h1_le : (1 : ℝ) ≤ (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by
    rw [one_le_div hh0]
    have h1 : (1 : ℝ) ≤ (d : ℝ) ^ 3 * P.L ^ 34 :=
      one_le_mul_of_one_le_of_one_le (one_le_pow₀ hd1) (one_le_pow₀ hL1)
    linarith only [h1, P.h_le_cent]
  have hdiv : 4 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h + (d : ℝ) ^ 3 * P.L ^ 34 / P.h ≤ 10 * (d : ℝ) ^ 3 * P.L ^ 34 / P.h := by
    rw [← add_div]
    refine div_le_div_of_nonneg_right ?_ hh0.le
    have hnn : 0 ≤ (d : ℝ) ^ 3 * P.L ^ 34 := by positivity
    linarith only [hnn]
  linarith only [hpartE, hpartEc, h2nh, h1_le, hdiv]

end RunExpectedCost

end ML2BCO
