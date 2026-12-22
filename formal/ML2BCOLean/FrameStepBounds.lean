module

public import ML2BCOLean.FrameRun

/-!
# Section 6.1 (Part 2): Stepwise Deterministic Bounds, Clipping Bias, and Sub-Exponential Moments

Proves the deterministic bounds (`‖ĝ‖ ≤ 22 √d L^2`, `‖M̂‖_op ≤ 52 d L^3`, `‖M̂‖_F^2 ≤ 6000 d^2 L^6`,
`β ‖M̂‖_op ≤ 1/4`, `(1/2) Q ⪯ Q_+ ⪯ (3/2) Q`, `Q_+.PosDef`), tiny clipping bias
(`O((d+1)^3 exp(-L^2 / 4))`), and conditional `k! b^k` sub-exponential moment bounds for linear,
quadratic, and trace increments of `frameRunKernel`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal MatrixOrder Matrix

namespace ML2BCO

/-! ### Part 3: Deterministic Stepwise Bounds, Clipping Bias, and Sub-Exponential Moments -/
section StepwiseBounds

variable {d : ℕ}

lemma frameActive_matrix_bounds (P : StageParams d) {Q : Matrix (Fin d) (Fin d) ℝ}
    {μ : EuclideanSpace ℝ (Fin d)} (hact : frameActiveProp P Q μ) :
    Q.PosDef ∧
    matSqrtSafe Q = matSqrt Q ∧
    matSqrt Q * matSqrt Q = Q ∧
    (matSqrt Q).PosDef ∧
    matOpNorm (matSqrt Q)⁻¹ ≤ Real.sqrt (2 / (d : ℝ)) ∧
    matOpNorm (matSqrt Q) ≤ Real.sqrt P.H0 := by
  rcases hact with ⟨hH, hlo, hhi, _⟩
  have hd_pos := P.d_pos
  have hQpd : Q.PosDef := posDef_of_matLe_smul_one (by positivity : (0 : ℝ) < (d : ℝ) / 2) hlo
  have hS_eq : matSqrtSafe Q = matSqrt Q := matSqrtSafe_eq_of_posSemidef hQpd.posSemidef
  have hA_op : matOpNorm (matSqrt Q)⁻¹ ≤ Real.sqrt (2 / (d : ℝ)) := by
    have h1 := matOpNorm_matSqrt_inv_le (by positivity : (0 : ℝ) < (d : ℝ) / 2) hH hlo
    have h2 : 1 / Real.sqrt ((d : ℝ) / 2) = Real.sqrt (2 / (d : ℝ)) := by
      rw [Real.sqrt_div (by positivity), Real.sqrt_div (by positivity), one_div, inv_div]
    rwa [h2] at h1
  have hS_op : matOpNorm (matSqrt Q) ≤ Real.sqrt P.H0 :=
    le_trans (matOpNorm_matSqrt_le hQpd.posSemidef)
      (Real.sqrt_le_sqrt (matOpNorm_le_of_posSemidef_matLe hQpd.posSemidef P.H0_pos.le hhi))
  exact ⟨hQpd, hS_eq, matSqrt_mul_self hQpd.posSemidef, matSqrt_posDef hQpd, hA_op, hS_op⟩

/-- Norm of `μ` is at most `2` whenever `penMean P.G Q μ ≤ 1` (by Jensen on convex `radPenalty`). -/
lemma norm_mu_le_two_of_penMean_le_one (P : StageParams d) {Q : Matrix (Fin d) (Fin d) ℝ}
    {μ : EuclideanSpace ℝ (Fin d)} (hact : frameActiveProp P Q μ)
    (hp : penMean P.G Q μ ≤ 1) : ‖μ‖ ≤ 2 := by
  have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact
  let A := (matSqrtSafe Q)⁻¹
  have hA_le : matOpNorm A ≤ Real.sqrt (2 / (d : ℝ)) := by dsimp [A]; rw [hS_eq]; exact hA_op
  have hrad_lip := radPenalty_lipschitz (d := d) P.hG0 P.hG1
  let K_P : ℝ := 2 / (radBase P.G * radDelta P.G) * matOpNorm A
  have hlip : ∀ x y, |radPenalty P.G (μ + matApply A x) - radPenalty P.G (μ + matApply A y)| ≤ K_P * ‖x - y‖ := by
    intro x y
    calc _ ≤ (2 / (radBase P.G * radDelta P.G)) * ‖(μ + matApply A x) - (μ + matApply A y)‖ := hrad_lip _ _
      _ = (2 / (radBase P.G * radDelta P.G)) * ‖matApply A (x - y)‖ := by rw [add_sub_add_left_eq_sub, matApply_sub]
      _ ≤ (2 / (radBase P.G * radDelta P.G)) * (matOpNorm A * ‖x - y‖) :=
          mul_le_mul_of_nonneg_left (norm_matApply_le A (x - y))
            (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le))
      _ = K_P * ‖x - y‖ := by dsimp [K_P]; ring
  have hconv : ConvexOn ℝ Set.univ (fun w => radPenalty P.G (μ + matApply A w)) := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    dsimp only
    have hcomb : μ + matApply A (a • x + b • y) = a • (μ + matApply A x) + b • (μ + matApply A y) := by
      have hμ : a • μ + b • μ = μ := by rw [← add_smul, hab, one_smul]
      calc μ + matApply A (a • x + b • y)
          = (a • μ + b • μ) + (a • matApply A x + b • matApply A y) := by
              rw [hμ, matApply_add, matApply_smul, matApply_smul]
        _ = a • (μ + matApply A x) + b • (μ + matApply A y) := by
              rw [smul_add, smul_add]; abel
    rw [hcomb]
    exact (radPenalty_convexOn P.hG0 P.hG1).2 (Set.mem_univ _) (Set.mem_univ _) ha hb hab
  have hpoly := hasPolyGrowth_of_lipschitz
    (mul_nonneg (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le)) (matOpNorm_nonneg A)) hlip
  have hφ_int : Integrable (fun w => radPenalty P.G (μ + matApply A w)) (stdGauss d) := by
    simpa using integrable_hasPolyGrowth_shift hpoly 0
  have hneg_mp : MeasurePreserving (LinearIsometryEquiv.neg ℝ : EuclideanSpace ℝ (Fin d) ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin d))
      (stdGauss d) (stdGauss d) :=
    ⟨(LinearIsometryEquiv.neg ℝ).continuous.measurable, stdGauss_map_linearIsometryEquiv (LinearIsometryEquiv.neg ℝ)⟩
  have hneg_int : Integrable (fun w => radPenalty P.G (μ + matApply A (-w))) (stdGauss d) :=
    hneg_mp.integrable_comp_of_integrable hφ_int
  have hneg_eq : ∫ w, radPenalty P.G (μ + matApply A (-w)) ∂stdGauss d =
      ∫ w, radPenalty P.G (μ + matApply A w) ∂stdGauss d := by
    have h1 := MeasureTheory.integral_map hneg_mp.measurable.aemeasurable
      (by rw [hneg_mp.map_eq]; exact hφ_int.aestronglyMeasurable)
    rw [hneg_mp.map_eq] at h1
    exact h1.symm
  have hjensen : radPenalty P.G μ ≤ ∫ w, radPenalty P.G (μ + matApply A w) ∂stdGauss d := by
    have hpt : ∀ w : EuclideanSpace ℝ (Fin d),
        radPenalty P.G μ ≤ (1 / 2 : ℝ) * radPenalty P.G (μ + matApply A w) +
          (1 / 2 : ℝ) * radPenalty P.G (μ + matApply A (-w)) := fun w => by
      have h0 : (0 : EuclideanSpace ℝ (Fin d)) = (1 / 2 : ℝ) • w + (1 / 2 : ℝ) • (-w) := by
        rw [smul_neg, add_neg_cancel]
      have hcv := hconv.2 (Set.mem_univ w) (Set.mem_univ (-w)) (by norm_num : (0 : ℝ) ≤ 1 / 2)
        (by norm_num : (0 : ℝ) ≤ 1 / 2) (by norm_num)
      simpa [← h0, matApply_zero_vec, add_zero, smul_eq_mul] using hcv
    have hint := integral_mono (integrable_const (radPenalty P.G μ))
      ((hφ_int.const_mul (1 / 2 : ℝ)).add (hneg_int.const_mul (1 / 2 : ℝ))) hpt
    simp only [Pi.add_apply] at hint
    rw [integral_const, probReal_univ, one_smul, integral_add (hφ_int.const_mul _) (hneg_int.const_mul _),
      integral_const_mul, integral_const_mul, hneg_eq] at hint
    linarith
  have hPμ : radPenalty P.G μ ≤ 10 := by
    have : penMean P.G Q μ = ∫ w, radPenalty P.G (μ + matApply A w) ∂stdGauss d := rfl
    linarith
  exact norm_le_two_of_radPenalty_le P.hG0 P.hG1 hPμ

/-- On a real step (`penMean ≤ 1`), inside the clip ball `‖W‖ ≤ 2 √d L`, `radScale P.G (μ + A W) ≤ 10 L`. -/
lemma radScale_le_ten_L_of_clip (P : StageParams d) {Q : Matrix (Fin d) (Fin d) ℝ}
    {μ W : EuclideanSpace ℝ (Fin d)} (hact : frameActiveProp P Q μ)
    (hp : penMean P.G Q μ ≤ 1) (hW : ‖W‖ ≤ 2 * Real.sqrt d * P.L) :
    radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ W) ≤ 10 * P.L := by
  have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact
  have hμ2 := norm_mu_le_two_of_penMean_le_one P hact hp
  have hd_pos := P.d_pos
  have hL1 := P.L_ge_one
  have hAW : ‖matApply (matSqrtSafe Q)⁻¹ W‖ ≤ 3 * P.L := by
    rw [hS_eq]
    calc ‖matApply (matSqrt Q)⁻¹ W‖
        ≤ matOpNorm (matSqrt Q)⁻¹ * ‖W‖ := norm_matApply_le _ _
      _ ≤ Real.sqrt (2 / (d : ℝ)) * (2 * Real.sqrt d * P.L) :=
          mul_le_mul hA_op hW (norm_nonneg _) (Real.sqrt_nonneg _)
      _ = 2 * Real.sqrt 2 * P.L := by
          rw [Real.sqrt_div (by norm_num)]
          have hsd : Real.sqrt (d : ℝ) ≠ 0 := (Real.sqrt_pos.mpr hd_pos).ne'
          field_simp [hsd]
      _ ≤ 3 * P.L := by
          have hsq2 : Real.sqrt 2 ≤ 3 / 2 := by
            rw [Real.sqrt_le_left (by norm_num)]; norm_num
          nlinarith [P.L_pos]
  have hX : ‖μ + matApply (matSqrtSafe Q)⁻¹ W‖ ≤ 5 * P.L :=
    le_trans (norm_add_le _ _) (by linarith)
  unfold radScale
  refine max_le (by linarith) ?_
  have hb := radBase_ge_half P.hG1
  rw [div_le_iff₀ (radBase_pos P.hG1)]
  nlinarith

/-- Known-penalty gradient & Hessian deterministic bounds (Section 6.1, valid on BOTH virtual and
real branches after normalizing by `p_norm = max 1 (penMean P.G Q μ)`). -/
theorem frameStep_penalty_bounds :
    ∃ C₀_pen : ℝ, 1000 ≤ C₀_pen ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_pen ≤ P.C₀ →
        ∀ {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)},
          frameActiveProp P Q μ →
          let p_norm := max 1 (penMean P.G Q μ)
          (∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 →
            |inner ℝ (p_norm⁻¹ • penGrad P.G Q μ) u| ≤ 2 * P.L ∧
            |inner ℝ u (matApply (p_norm⁻¹ • penHess P.G Q μ) u)| ≤ 2 * P.L ^ 2) ∧
          ‖p_norm⁻¹ • penGrad P.G Q μ‖ ≤ 2 * Real.sqrt d * P.L ∧
          matOpNorm (p_norm⁻¹ • penHess P.G Q μ) ≤ 2 * P.L ^ 2 ∧
          matFrobSq (p_norm⁻¹ • penHess P.G Q μ) ≤ 4 * (d : ℝ) * P.L ^ 4 := by
  -- Use `poly_mul_exp_neg_L_sq_le` to absorb `2048 * B * (d + 1)^2 * exp(-L^2 / 4) ≤ 1`!
  -- Here `B = 10^8 * L^6 * (d / G) ≤ 10^8 * L^6 * (d / G)`, and `(d + 1)^2 ≤ 4 * (d / G)^2`!
  obtain ⟨C1, hC1_ge1, hC1⟩ := poly_mul_exp_neg_L_sq_le (c := 1 / 4) (ε := (10 ^ 13 : ℝ)⁻¹)
    (by norm_num) (by positivity) 6 3
  refine ⟨max 1000 C1, le_max_left _ _, fun {d} P hC₀ {Q} {μ} hact => ?_⟩
  have hC1_le : C1 ≤ P.C₀ := le_trans (le_max_right _ _) hC₀
  have hL_ge : 1000 ≤ P.L := le_trans (le_trans (le_max_left _ _) hC₀) P.L_ge_C0
  have hL1 := P.L_ge_one
  have hd1 := P.d_ge_one
  have hd_pos := P.d_pos
  have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact
  let A := (matSqrtSafe Q)⁻¹
  have hA_le : matOpNorm A ≤ Real.sqrt 2 := by
    dsimp [A]; rw [hS_eq]
    calc matOpNorm (matSqrt Q)⁻¹ ≤ Real.sqrt (2 / (d : ℝ)) := hA_op
      _ ≤ Real.sqrt 2 := Real.sqrt_le_sqrt (div_le_self (by norm_num) hd1)
  let p_norm := max 1 (penMean P.G Q μ)
  have hp_ge1 : 1 ≤ p_norm := le_max_left _ _
  have hp_pos : 0 < p_norm := by linarith
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun w => p_norm⁻¹ * radPenalty P.G (μ + matApply A w)
  have hφ_meas : Measurable φ :=
    measurable_const.mul (continuous_radPenalty.measurable.comp
      (continuous_const.add (continuous_matApply A)).measurable)
  have hφ_nn : ∀ w, 0 ≤ φ w := fun w => mul_nonneg (inv_nonneg.mpr hp_pos.le) (radPenalty_nonneg P.hG0 _)
  have hφ_mean : ∫ w, φ w ∂stdGauss d ≤ 1 := by
    dsimp [φ]; rw [integral_const_mul]
    have hpm : penMean P.G Q μ ≤ p_norm := le_max_right _ _
    have : p_norm⁻¹ * penMean P.G Q μ ≤ p_norm⁻¹ * p_norm :=
      mul_le_mul_of_nonneg_left hpm (inv_nonneg.mpr hp_pos.le)
    rwa [inv_mul_cancel₀ hp_pos.ne'] at this
  -- Linear growth bound `φ w ≤ B * (1 + ‖w‖)` with `B = 10^7 * P.L ^ 6 * ((d : ℝ) / P.G)`:
  have hG0 := P.hG0
  have hL0 := P.L_pos
  let B : ℝ := 10 ^ 7 * P.L ^ 6 * ((d : ℝ) / P.G)
  have hB_nn : 0 ≤ B := by positivity
  have hφ_bd : ∀ w, φ w ≤ B * (1 + ‖w‖) := fun w => by
    have hP_le : radPenalty P.G (μ + matApply A w) ≤ (4 / radDelta P.G) * (‖μ‖ + ‖matApply A w‖) := by
      unfold radPenalty radScale
      have hb := radBase_ge_half P.hG1
      have hδ := radDelta_pos P.hG0
      have h1 : max (1 : ℝ) (‖μ + matApply A w‖ / radBase P.G) - 1 ≤ 2 * ‖μ + matApply A w‖ := by
        rcases max_cases (1 : ℝ) (‖μ + matApply A w‖ / radBase P.G) with ⟨he, _⟩ | ⟨he, _⟩
        · rw [he, sub_self]; positivity
        · rw [he]
          have hdiv : ‖μ + matApply A w‖ / radBase P.G ≤ 2 * ‖μ + matApply A w‖ := by
            rw [div_le_iff₀ (radBase_pos P.hG1)]; nlinarith [norm_nonneg (μ + matApply A w)]
          linarith
      calc 2 * (max 1 (‖μ + matApply A w‖ / radBase P.G) - 1) / radDelta P.G
          ≤ 2 * (2 * ‖μ + matApply A w‖) / radDelta P.G :=
            div_le_div_of_nonneg_right (by linarith) hδ.le
        _ = (4 / radDelta P.G) * ‖μ + matApply A w‖ := by ring
        _ ≤ (4 / radDelta P.G) * (‖μ‖ + ‖matApply A w‖) :=
            mul_le_mul_of_nonneg_left (norm_add_le _ _) (by positivity)
    have hμ4D : ‖μ‖ ≤ 4 * P.D := hact.2.2.2
    have hAw : ‖matApply A w‖ ≤ 2 * ‖w‖ := by
      have hsq2 : Real.sqrt 2 ≤ 2 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
      calc ‖matApply A w‖ ≤ matOpNorm A * ‖w‖ := norm_matApply_le _ _
        _ ≤ 2 * ‖w‖ := mul_le_mul_of_nonneg_right (le_trans hA_le hsq2) (norm_nonneg w)
    have hinv1 : p_norm⁻¹ ≤ 1 := inv_le_one_of_one_le₀ hp_ge1
    have h4D_ge : (2 : ℝ) ≤ 4 * P.D := by
      unfold StageParams.D; have : 1 ≤ P.L ^ 6 := one_le_pow₀ hL1; nlinarith
    have hδ_eq : 4 / radDelta P.G = 400000 / P.G := by unfold radDelta; field_simp [P.hG0.ne']; ring
    have hδ_pos := radDelta_pos P.hG0
    calc φ w = p_norm⁻¹ * radPenalty P.G (μ + matApply A w) := rfl
      _ ≤ 1 * radPenalty P.G (μ + matApply A w) :=
          mul_le_mul_of_nonneg_right hinv1 (radPenalty_nonneg P.hG0 _)
      _ = radPenalty P.G (μ + matApply A w) := one_mul _
      _ ≤ (400000 / P.G) * (4 * P.D + 2 * ‖w‖) := by
          rw [← hδ_eq]; exact le_trans hP_le (mul_le_mul_of_nonneg_left (by linarith) (by positivity))
      _ ≤ (400000 / P.G) * ((4 * P.D) * (1 + ‖w‖)) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          nlinarith [norm_nonneg w]
      _ = (1600000 * P.L ^ 6 * ((d : ℝ) / P.G)) * (1 + ‖w‖) := by
          unfold StageParams.D; ring
      _ ≤ B * (1 + ‖w‖) := by
          refine mul_le_mul_of_nonneg_right ?_ (by positivity)
          dsimp [B]; have hnn : 0 ≤ P.L ^ 6 * ((d : ℝ) / P.G) := by positivity
          rw [mul_assoc, mul_assoc]; linarith
  -- Tail absorption: `2048 * B * (d + 1)^2 * exp(-L^2 / 4) ≤ 1`!
  have htail : 2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) ≤ 1 := by
    have h1 := hC1 P.C₀ hC1_le d P.hd P.G P.hG0 P.hG1
    change P.L ^ 6 * ((d : ℝ) / P.G) ^ 3 * Real.exp (-(1 / 4 : ℝ) * P.L ^ 2) ≤ (10 ^ 13 : ℝ)⁻¹ at h1
    have hd_G : (d : ℝ) + 1 ≤ 2 * ((d : ℝ) / P.G) := by
      have : (d : ℝ) ≤ (d : ℝ) / P.G := le_div_self hd_pos.le P.hG0 P.hG1
      linarith
    have hsq : ((d : ℝ) + 1) ^ 2 ≤ 4 * ((d : ℝ) / P.G) ^ 2 := by
      calc ((d : ℝ) + 1) ^ 2 ≤ (2 * ((d : ℝ) / P.G)) ^ 2 := pow_le_pow_left₀ (by positivity) hd_G 2
        _ = 4 * ((d : ℝ) / P.G) ^ 2 := by ring
    have hexp_eq : -P.L ^ 2 / 4 = -(1 / 4 : ℝ) * P.L ^ 2 := by ring
    rw [hexp_eq]
    calc 2048 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-(1 / 4 : ℝ) * P.L ^ 2)
        ≤ 2048 * (10 ^ 7 * P.L ^ 6 * ((d : ℝ) / P.G)) * (4 * ((d : ℝ) / P.G) ^ 2) *
            Real.exp (-(1 / 4 : ℝ) * P.L ^ 2) := by
          gcongr
      _ = (8192 * 10 ^ 7 : ℝ) * (P.L ^ 6 * ((d : ℝ) / P.G) ^ 3 * Real.exp (-(1 / 4 : ℝ) * P.L ^ 2)) := by ring
      _ ≤ (8192 * 10 ^ 7 : ℝ) * (10 ^ 13 : ℝ)⁻¹ := mul_le_mul_of_nonneg_left h1 (by positivity)
      _ ≤ 1 := by norm_num
  have hφ_poly : HasPolyGrowth φ :=
    ⟨hφ_meas, B, 1, hB_nn, fun w => by rw [abs_of_nonneg (hφ_nn w), pow_one]; exact hφ_bd w⟩
  have hgrad_eq : p_norm⁻¹ • penGrad P.G Q μ = gaussGrad φ 0 := by
    rw [penGrad_eq_gaussGrad]
    dsimp [gaussGrad, φ]; simp only [zero_add]
    rw [← integral_smul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [smul_smul]
  have hhess_eq : p_norm⁻¹ • penHess P.G Q μ = gaussHessMat φ 0 := by
    rw [penHess_eq_gaussHessMat]
    ext i j
    simp only [Matrix.smul_apply, smul_eq_mul, gaussHessMat, Matrix.of_apply, gaussHessBilin, zero_add]
    rw [← integral_const_mul]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => by dsimp [φ]; ring)
  have hdir : ∀ u : EuclideanSpace ℝ (Fin d), ‖u‖ ≤ 1 →
      |inner ℝ (p_norm⁻¹ • penGrad P.G Q μ) u| ≤ 2 * P.L ∧
      |inner ℝ u (matApply (p_norm⁻¹ • penHess P.G Q μ) u)| ≤ 2 * P.L ^ 2 := fun u hu => by
    rw [hgrad_eq, hhess_eq, inner_matApply_gaussHessMat hφ_poly 0 u u]
    have hg := abs_gaussGrad_inner_le_of_nonneg_mean hφ_meas hφ_nn hB_nn hL1 hφ_mean hφ_bd hu
    have hH := abs_gaussHessBilin_le_of_nonneg_mean hφ_meas hφ_nn hB_nn hL1 hφ_mean hφ_bd hu
    have htail1 : 128 * B * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) ≤ 1 := by
      have : 0 ≤ B * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) := by positivity
      linarith
    exact ⟨by linarith, by nlinarith⟩
  refine ⟨hdir, ?_, ?_, ?_⟩
  · -- `‖g‖ ≤ 2 √d L` from coordinate bounds `|g_i| ≤ 2 L`:
    have hsq : ‖p_norm⁻¹ • penGrad P.G Q μ‖ ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      calc ∑ i : Fin d, ‖(p_norm⁻¹ • penGrad P.G Q μ) i‖ ^ 2
          ≤ ∑ _i : Fin d, (2 * P.L) ^ 2 := Finset.sum_le_sum fun i _ => by
            have hi := (hdir (EuclideanSpace.single i 1) (by simp)).1
            rw [EuclideanSpace.inner_single_right, starRingEnd_apply, star_trivial, one_mul] at hi
            rw [Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hi 2
        _ = (d : ℝ) * (2 * P.L) ^ 2 := by simp
        _ = (2 * Real.sqrt d * P.L) ^ 2 := by
            rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt hd_pos.le]; ring
    nlinarith [norm_nonneg (p_norm⁻¹ • penGrad P.G Q μ), show 0 ≤ 2 * Real.sqrt d * P.L by positivity]
  · -- `matOpNorm M ≤ 2 L^2` via `matOpNorm_le_of_quad_le`:
    have hM_H : (p_norm⁻¹ • penHess P.G Q μ).IsHermitian := by
      rw [hhess_eq]; exact gaussHessMat_isHermitian φ 0
    refine matOpNorm_le_of_quad_le hM_H (by positivity) fun v => ?_
    by_cases hv : v = 0
    · subst hv; simp [matApply_zero_vec]
    · have hvn : 0 < ‖v‖ := norm_pos_iff.mpr hv
      let u : EuclideanSpace ℝ (Fin d) := ‖v‖⁻¹ • v
      have hu : ‖u‖ ≤ 1 := by
        dsimp [u]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hvn), inv_mul_cancel₀ hvn.ne']
      have h1 := (hdir u hu).2
      have hscale : inner ℝ v (matApply (p_norm⁻¹ • penHess P.G Q μ) v) =
          ‖v‖ ^ 2 * inner ℝ u (matApply (p_norm⁻¹ • penHess P.G Q μ) u) := by
        have hv_eq : v = ‖v‖ • u := by dsimp [u]; rw [smul_smul, mul_inv_cancel₀ hvn.ne', one_smul]
        conv_lhs => rw [hv_eq]
        rw [matApply_smul, inner_smul_left, inner_smul_right, RCLike.conj_to_real]; ring
      rw [hscale, abs_mul, abs_of_nonneg (sq_nonneg _)]
      nlinarith [sq_nonneg ‖v‖]
  · -- `matFrobSq M ≤ d * (matOpNorm M)^2 ≤ 4 d L^4`:
    have hM_op : matOpNorm (p_norm⁻¹ • penHess P.G Q μ) ≤ 2 * P.L ^ 2 := by
      have hM_H : (p_norm⁻¹ • penHess P.G Q μ).IsHermitian := by
        rw [hhess_eq]; exact gaussHessMat_isHermitian φ 0
      refine matOpNorm_le_of_quad_le hM_H (by positivity) fun v => ?_
      by_cases hv : v = 0
      · subst hv; simp [matApply_zero_vec]
      · have hvn : 0 < ‖v‖ := norm_pos_iff.mpr hv
        let u : EuclideanSpace ℝ (Fin d) := ‖v‖⁻¹ • v
        have hu : ‖u‖ ≤ 1 := by
          dsimp [u]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hvn), inv_mul_cancel₀ hvn.ne']
        have h1 := (hdir u hu).2
        have hv_eq : v = ‖v‖ • u := by dsimp [u]; rw [smul_smul, mul_inv_cancel₀ hvn.ne', one_smul]
        have hscale : inner ℝ v (matApply (p_norm⁻¹ • penHess P.G Q μ) v) =
            ‖v‖ ^ 2 * inner ℝ u (matApply (p_norm⁻¹ • penHess P.G Q μ) u) := by
          conv_lhs => rw [hv_eq]
          rw [matApply_smul, inner_smul_left, inner_smul_right, RCLike.conj_to_real]; ring
        rw [hscale, abs_mul, abs_of_nonneg (sq_nonneg _)]
        nlinarith [sq_nonneg ‖v‖]
    unfold matFrobSq
    calc ∑ i : Fin d, ∑ j : Fin d, ((p_norm⁻¹ • penHess P.G Q μ) i j) ^ 2
        = ∑ j : Fin d, ‖matApply (p_norm⁻¹ • penHess P.G Q μ) (EuclideanSpace.single j 1)‖ ^ 2 := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun j _ => ?_
          rw [EuclideanSpace.norm_sq_eq]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [Real.norm_eq_abs, sq_abs, matApply_apply]
          have : ∑ k : Fin d, (p_norm⁻¹ • penHess P.G Q μ) i k * (EuclideanSpace.single j (1 : ℝ)) k =
              (p_norm⁻¹ • penHess P.G Q μ) i j := by
            rw [Finset.sum_eq_single j]
            · simp
            · intro k _ hkj; simp [hkj]
            · intro h; exact absurd (Finset.mem_univ j) h
          rw [this]
      _ ≤ ∑ _j : Fin d, (2 * P.L ^ 2) ^ 2 := Finset.sum_le_sum fun j _ => by
          have h1 := norm_matApply_le (p_norm⁻¹ • penHess P.G Q μ) (EuclideanSpace.single j 1)
          have h2 : ‖(EuclideanSpace.single j (1 : ℝ) : EuclideanSpace ℝ (Fin d))‖ = 1 := by simp
          rw [h2, mul_one] at h1
          exact pow_le_pow_left₀ (norm_nonneg _) (le_trans h1 hM_op) 2
      _ = 4 * (d : ℝ) * P.L ^ 4 := by simp; ring

/-- Helper: `‖rankOneMat W W - 1‖_op ≤ ‖W‖^2 + 1` and `matFrobSq (rankOneMat W W - 1) ≤ 2 (‖W‖^4 + d)`. -/
lemma matOpNorm_rankOne_sub_one_le (W : EuclideanSpace ℝ (Fin d)) :
    matOpNorm (rankOneMat W W - 1) ≤ ‖W‖ ^ 2 + 1 := by
  have hH : (rankOneMat W W - 1).IsHermitian := by
    ext i j; simp only [Matrix.conjTranspose_apply, star_trivial, Matrix.sub_apply, rankOneMat,
      Matrix.of_apply, Matrix.one_apply, eq_comm]; ring
  refine matOpNorm_le_of_quad_le hH (by positivity) fun v => ?_
  have hq : inner ℝ v (matApply (rankOneMat W W - 1) v) = (inner ℝ W v) ^ 2 - ‖v‖ ^ 2 := by
    rw [matApply_mat_sub, matApply_one, inner_sub_right, real_inner_self_eq_norm_sq]
    congr 1
    rw [EuclideanSpace.inner_eq_star_dotProduct, EuclideanSpace.inner_eq_star_dotProduct]
    simp only [dotProduct, star_trivial, matApply_apply, rankOneMat, Matrix.of_apply,
      Finset.sum_mul, Finset.mul_sum, sq]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  rw [hq]
  have h1 : (inner ℝ W v) ^ 2 ≤ ‖W‖ ^ 2 * ‖v‖ ^ 2 := by
    rw [← sq_abs, ← mul_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (abs_real_inner_le_norm W v) 2
  rw [abs_le]
  constructor <;> nlinarith [sq_nonneg (inner ℝ W v), sq_nonneg ‖W‖, sq_nonneg ‖v‖]

lemma matFrobSq_rankOne_sub_one_le (W : EuclideanSpace ℝ (Fin d)) :
    matFrobSq (rankOneMat W W - 1) ≤ 2 * (‖W‖ ^ 4 + (d : ℝ)) := by
  unfold matFrobSq
  have hpt : ∀ i j : Fin d, ((rankOneMat W W - 1) i j) ^ 2 ≤
      2 * ((W i * W j) ^ 2 + (if i = j then (1 : ℝ) else 0)) := fun i j => by
    simp only [Matrix.sub_apply, rankOneMat, Matrix.of_apply, Matrix.one_apply]
    split_ifs <;> nlinarith [sq_nonneg (W i * W j + 1), sq_nonneg (W i * W j)]
  calc ∑ i : Fin d, ∑ j : Fin d, ((rankOneMat W W - 1) i j) ^ 2
      ≤ ∑ i : Fin d, ∑ j : Fin d, 2 * ((W i * W j) ^ 2 + (if i = j then (1 : ℝ) else 0)) :=
        Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hpt i j
    _ = 2 * ((∑ i : Fin d, ∑ j : Fin d, W i ^ 2 * W j ^ 2) +
          ∑ i : Fin d, ∑ j : Fin d, if i = j then (1 : ℝ) else 0) := by
        simp_rw [← Finset.mul_sum, Finset.sum_add_distrib, mul_pow]
        congr 1; congr 1
        exact Finset.sum_congr rfl fun i _ => (Finset.mul_sum Finset.univ (fun j => W j ^ 2) (W i ^ 2)).symm
    _ = 2 * (‖W‖ ^ 4 + (d : ℝ)) := by
        have h1 : ∑ i : Fin d, ∑ j : Fin d, W i ^ 2 * W j ^ 2 = ‖W‖ ^ 4 := by
          have hn2 : ‖W‖ ^ 2 = ∑ i : Fin d, W i ^ 2 := by
            rw [EuclideanSpace.norm_sq_eq]
            exact Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
          rw [show (4 : ℕ) = 2 * 2 by rfl, pow_mul, hn2, sq, Finset.sum_mul_sum]
        have h2 : ∑ i : Fin d, ∑ j : Fin d, (if i = j then (1 : ℝ) else 0) = (d : ℝ) := by
          simp
        rw [h1, h2]

private lemma isHermitian_smul_real {M : Matrix (Fin d) (Fin d) ℝ} (c : ℝ) (hM : M.IsHermitian) :
    (c • M).IsHermitian := by
  ext i j
  have h := congrFun (congrFun hM i) j
  simp only [Matrix.conjTranspose_apply, star_trivial, Matrix.smul_apply, smul_eq_mul] at h ⊢
  rw [h]

private lemma matOpNorm_zero_mat : matOpNorm (0 : Matrix (Fin d) (Fin d) ℝ) = 0 := by
  have h := matOpNorm_smul (0 : ℝ) (0 : Matrix (Fin d) (Fin d) ℝ)
  simpa using h

private lemma matFrobSq_add_le_sq_of_sq {A B : Matrix (Fin d) (Fin d) ℝ} {a b : ℝ}
    (ha : 0 ≤ a) (hb : 0 ≤ b) (hA : matFrobSq A ≤ a ^ 2) (hB : matFrobSq B ≤ b ^ 2) :
    matFrobSq (A + B) ≤ (a + b) ^ 2 := by
  unfold matFrobSq at hA hB ⊢
  have hcs_sq : (∑ p : Fin d × Fin d, A p.1 p.2 * B p.1 p.2) ^ 2 ≤
      (∑ p : Fin d × Fin d, (A p.1 p.2) ^ 2) * (∑ p : Fin d × Fin d, (B p.1 p.2) ^ 2) :=
    Finset.sum_mul_sq_le_sq_mul_sq Finset.univ (fun p : Fin d × Fin d => A p.1 p.2) (fun p : Fin d × Fin d => B p.1 p.2)
  have hsumA : ∑ p : Fin d × Fin d, (A p.1 p.2) ^ 2 = ∑ i : Fin d, ∑ j : Fin d, (A i j) ^ 2 :=
    Fintype.sum_prod_type _
  have hsumB : ∑ p : Fin d × Fin d, (B p.1 p.2) ^ 2 = ∑ i : Fin d, ∑ j : Fin d, (B i j) ^ 2 :=
    Fintype.sum_prod_type _
  have hcross_sq : (∑ p : Fin d × Fin d, A p.1 p.2 * B p.1 p.2) ^ 2 ≤ (a * b) ^ 2 := by
    rw [mul_pow]
    exact le_trans hcs_sq (by
      rw [hsumA, hsumB]
      exact mul_le_mul hA hB (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg a))
  have hcross : ∑ i : Fin d, ∑ j : Fin d, A i j * B i j ≤ a * b := by
    rw [← Fintype.sum_prod_type (fun p : Fin d × Fin d => A p.1 p.2 * B p.1 p.2)]
    nlinarith [mul_nonneg ha hb]
  have hexp : ∑ i : Fin d, ∑ j : Fin d, ((A + B) i j) ^ 2 =
      (∑ i : Fin d, ∑ j : Fin d, (A i j) ^ 2) +
      2 * (∑ i : Fin d, ∑ j : Fin d, A i j * B i j) +
      (∑ i : Fin d, ∑ j : Fin d, (B i j) ^ 2) := by
    have hsq : ∀ i j : Fin d, ((A + B) i j) ^ 2 = (A i j) ^ 2 + 2 * (A i j * B i j) + (B i j) ^ 2 := fun i j => by
      simp only [Matrix.add_apply]; ring
    simp_rw [hsq, Finset.sum_add_distrib, ← Finset.mul_sum]
  rw [hexp]; nlinarith

/-- **Deterministic Stepwise Bounds (Section 6.1)**:
for both real steps (`ĝ, M̂`) and virtual steps (`p⁻¹ g_P, p⁻¹ M_P`) at any active state `(Q, μ)`:
* `‖ĝ‖ ≤ 22 √d L^2`, `‖M̂‖_op ≤ 52 d L^3`, `‖M̂‖_F^2 ≤ 6000 d^2 L^6`
* `β ‖M̂‖_op ≤ 1/4`, `(1/2) I ⪯ I + β M̂ ⪯ (3/2) I`, and `(1/2) Q ⪯ Q_+ ⪯ (3/2) Q` with `Q_+` PD! -/
theorem frameStep_deterministic_bounds :
    ∃ C₀_step : ℝ, 1000 ≤ C₀_step ∧
      ∀ {d : ℕ} (P : StageParams d), C₀_step ≤ P.C₀ →
        ∀ {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)},
          frameActiveProp P Q μ →
          -- (1) Virtual branch (`1 < penMean`):
          (1 < penMean P.G Q μ →
            let p := penMean P.G Q μ
            let g := p⁻¹ • penGrad P.G Q μ
            let M := p⁻¹ • penHess P.G Q μ
            let qm := frameUpdateQM P Q μ g M
            ‖g‖ ≤ 22 * Real.sqrt d * P.L ^ 2 ∧
            matOpNorm M ≤ 52 * (d : ℝ) * P.L ^ 3 ∧
            matFrobSq M ≤ 6000 * (d : ℝ) ^ 2 * P.L ^ 6 ∧
            P.β * matOpNorm M ≤ 1 / 4 ∧
            MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (1 + P.β • M) ∧
            MatLe (1 + P.β • M) ((3 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
            qm.1.PosDef ∧ MatLe ((1 / 2 : ℝ) • Q) qm.1 ∧ MatLe qm.1 ((3 / 2 : ℝ) • Q)) ∧
          -- (2) Real branch (`penMean ≤ 1`):
          (penMean P.G Q μ ≤ 1 → ∀ (W : EuclideanSpace ℝ (Fin d)) (bit : Bool),
            let g := frameRealGHat P Q μ W bit
            let M := frameRealMHat P Q μ W bit
            let qm := frameUpdateQM P Q μ g M
            ‖g‖ ≤ 22 * Real.sqrt d * P.L ^ 2 ∧
            matOpNorm M ≤ 52 * (d : ℝ) * P.L ^ 3 ∧
            matFrobSq M ≤ 6000 * (d : ℝ) ^ 2 * P.L ^ 6 ∧
            P.β * matOpNorm M ≤ 1 / 4 ∧
            MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (1 + P.β • M) ∧
            MatLe (1 + P.β • M) ((3 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
            qm.1.PosDef ∧ MatLe ((1 / 2 : ℝ) • Q) qm.1 ∧ MatLe qm.1 ((3 / 2 : ℝ) • Q)) := by
  obtain ⟨C₀_pen, hC_ge, hpen⟩ := frameStep_penalty_bounds
  refine ⟨C₀_pen, hC_ge, fun {d} P hC₀ {Q} {μ} hact => ?_⟩
  have hL_ge : 1000 ≤ P.L := le_trans (le_trans hC_ge hC₀) P.L_ge_C0
  have hL1 := P.L_ge_one
  have hd1 := P.d_ge_one
  have hd_pos := P.d_pos
  have hh1 := P.h_le_cent
  have ⟨hQpd, hS_eq, hS_sq, _, _, _⟩ := frameActive_matrix_bounds P hact
  have hconclude : ∀ (M : Matrix (Fin d) (Fin d) ℝ) (g : EuclideanSpace ℝ (Fin d)),
      M.IsHermitian → matOpNorm M ≤ 52 * (d : ℝ) * P.L ^ 3 →
      P.β * matOpNorm M ≤ 1 / 4 ∧
      MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (1 + P.β • M) ∧
      MatLe (1 + P.β • M) ((3 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) ∧
      (frameUpdateQM P Q μ g M).1.PosDef ∧
      MatLe ((1 / 2 : ℝ) • Q) (frameUpdateQM P Q μ g M).1 ∧
      MatLe (frameUpdateQM P Q μ g M).1 ((3 / 2 : ℝ) • Q) := fun M g hMH hMop => by
    have hβM : P.β * matOpNorm M ≤ 1 / 4 := by
      have hh0 := P.h_pos
      have hL0 := P.L_pos
      calc P.β * matOpNorm M
          ≤ (P.h / (8 * (d : ℝ) ^ 2 * P.L ^ 31)) * (52 * (d : ℝ) * P.L ^ 3) :=
            mul_le_mul P.β_le hMop (matOpNorm_nonneg M) (by positivity)
        _ = (52 / 8 : ℝ) * P.h / ((d : ℝ) * P.L ^ 28) := by field_simp [hd_pos.ne', hL0.ne']
        _ ≤ (52 / 8 : ℝ) * (1 / 100) / 1 := by
            refine div_le_div₀ (by norm_num) (by linarith) zero_lt_one ?_
            have : 1 ≤ P.L ^ 28 := one_le_pow₀ hL1
            nlinarith
        _ ≤ 1 / 4 := by norm_num
    have h1M_H : (1 + P.β • M).IsHermitian := Matrix.isHermitian_one.add (isHermitian_smul_real P.β hMH)
    have hlo : MatLe ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) (1 + P.β • M) := by
      rw [matLe_iff_quad (isHermitian_smul_real _ Matrix.isHermitian_one) h1M_H]
      intro v
      rw [matApply_mat_smul, matApply_mat_add, matApply_mat_smul, matApply_one,
        inner_smul_right, inner_add_right, inner_smul_right, real_inner_self_eq_norm_sq]
      have h1 : |inner ℝ v (matApply M v)| ≤ matOpNorm M * ‖v‖ ^ 2 := by
        calc |inner ℝ v (matApply M v)| ≤ ‖v‖ * ‖matApply M v‖ := abs_real_inner_le_norm _ _
          _ ≤ ‖v‖ * (matOpNorm M * ‖v‖) := mul_le_mul_of_nonneg_left (norm_matApply_le M v) (norm_nonneg v)
          _ = matOpNorm M * ‖v‖ ^ 2 := by ring
      have h2 := (abs_le.mp h1).1
      have h3 : -(1 / 4 : ℝ) * ‖v‖ ^ 2 ≤ P.β * inner ℝ v (matApply M v) := by
        have := mul_le_mul_of_nonneg_left h2 P.β_pos.le
        nlinarith [sq_nonneg ‖v‖]
      nlinarith [sq_nonneg ‖v‖]
    have hhi : MatLe (1 + P.β • M) ((3 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) := by
      rw [matLe_iff_quad h1M_H (isHermitian_smul_real _ Matrix.isHermitian_one)]
      intro v
      rw [matApply_mat_smul, matApply_mat_add, matApply_mat_smul, matApply_one,
        inner_smul_right, inner_add_right, inner_smul_right, real_inner_self_eq_norm_sq]
      have h1 : |inner ℝ v (matApply M v)| ≤ matOpNorm M * ‖v‖ ^ 2 := by
        calc |inner ℝ v (matApply M v)| ≤ ‖v‖ * ‖matApply M v‖ := abs_real_inner_le_norm _ _
          _ ≤ ‖v‖ * (matOpNorm M * ‖v‖) := mul_le_mul_of_nonneg_left (norm_matApply_le M v) (norm_nonneg v)
          _ = matOpNorm M * ‖v‖ ^ 2 := by ring
      have h2 := (abs_le.mp h1).2
      have h3 : P.β * inner ℝ v (matApply M v) ≤ (1 / 4 : ℝ) * ‖v‖ ^ 2 := by
        have := mul_le_mul_of_nonneg_left h2 P.β_pos.le
        nlinarith [sq_nonneg ‖v‖]
      nlinarith [sq_nonneg ‖v‖]
    have hST : (matSqrt Q)ᵀ = matSqrt Q := by
      ext i j; have := congrFun (congrFun (matSqrt_isHermitian Q) i) j
      simpa [Matrix.conjTranspose_apply, star_trivial] using this
    have hQlo : MatLe ((1 / 2 : ℝ) • Q) (frameUpdateQM P Q μ g M).1 := by
      have hc := matLe_conj hlo (matSqrt Q)
      have hL_eq : (matSqrt Q)ᵀ * ((1 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) * matSqrt Q = (1 / 2 : ℝ) • Q := by
        rw [hST, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hS_sq]
      have hR_eq : (matSqrt Q)ᵀ * (1 + P.β • M) * matSqrt Q = (frameUpdateQM P Q μ g M).1 := by
        dsimp [frameUpdateQM]; rw [hS_eq, hST]
      rwa [hL_eq, hR_eq] at hc
    have hQhi : MatLe (frameUpdateQM P Q μ g M).1 ((3 / 2 : ℝ) • Q) := by
      have hc := matLe_conj hhi (matSqrt Q)
      have hR_eq : (matSqrt Q)ᵀ * ((3 / 2 : ℝ) • (1 : Matrix (Fin d) (Fin d) ℝ)) * matSqrt Q = (3 / 2 : ℝ) • Q := by
        rw [hST, Matrix.mul_smul, Matrix.mul_one, Matrix.smul_mul, hS_sq]
      have hL_eq : (matSqrt Q)ᵀ * (1 + P.β • M) * matSqrt Q = (frameUpdateQM P Q μ g M).1 := by
        dsimp [frameUpdateQM]; rw [hS_eq, hST]
      rwa [hL_eq, hR_eq] at hc
    have hQnext_pd : (frameUpdateQM P Q μ g M).1.PosDef := by
      have hbase : MatLe (((d : ℝ) / 4) • (1 : Matrix (Fin d) (Fin d) ℝ)) ((1 / 2 : ℝ) • Q) := by
        have := matLe_smul (by norm_num : (0 : ℝ) ≤ 1 / 2) hact.2.1
        rwa [smul_smul, show (1 / 2 : ℝ) * ((d : ℝ) / 2) = (d : ℝ) / 4 by ring] at this
      exact posDef_of_matLe_smul_one (by positivity : (0 : ℝ) < (d : ℝ) / 4) (matLe_trans hbase hQlo)
    exact ⟨hβM, hlo, hhi, hQnext_pd, hQlo, hQhi⟩
  obtain ⟨_, hg_pen, hM_pen, hF_pen⟩ := hpen P hC₀ hact
  constructor
  · -- Virtual branch (`1 < penMean`): `max 1 (penMean) = penMean`!
    intro hgt
    have hmax : max 1 (penMean P.G Q μ) = penMean P.G Q μ := max_eq_right hgt.le
    rw [hmax] at hg_pen hM_pen hF_pen
    have hg_le : ‖(penMean P.G Q μ)⁻¹ • penGrad P.G Q μ‖ ≤ 22 * Real.sqrt d * P.L ^ 2 := by
      calc _ ≤ 2 * Real.sqrt d * P.L := hg_pen
        _ ≤ 22 * Real.sqrt d * P.L ^ 2 := by
            have hLsq : P.L ≤ P.L ^ 2 := by nlinarith
            nlinarith [Real.sqrt_nonneg (d : ℝ), P.L_pos]
    have hM_le : matOpNorm ((penMean P.G Q μ)⁻¹ • penHess P.G Q μ) ≤ 52 * (d : ℝ) * P.L ^ 3 := by
      calc _ ≤ 2 * P.L ^ 2 := hM_pen
        _ ≤ 52 * (d : ℝ) * P.L ^ 3 := by
            have hL3 : P.L ^ 2 ≤ P.L ^ 3 := by nlinarith [sq_nonneg P.L]
            nlinarith [sq_nonneg P.L]
    have hF_le : matFrobSq ((penMean P.G Q μ)⁻¹ • penHess P.G Q μ) ≤ 6000 * (d : ℝ) ^ 2 * P.L ^ 6 := by
      have h1 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by nlinarith
      have h2 : P.L ^ 4 ≤ P.L ^ 6 := pow_le_pow_right₀ hL1 (by norm_num)
      have h3 : (d : ℝ) * P.L ^ 4 ≤ (d : ℝ) ^ 2 * P.L ^ 6 :=
        mul_le_mul h1 h2 (pow_nonneg P.L_pos.le 4) (sq_nonneg (d : ℝ))
      have hnn6 : (0 : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 6 := by positivity
      linarith
    have hMH : ((penMean P.G Q μ)⁻¹ • penHess P.G Q μ).IsHermitian :=
      isHermitian_smul_real _ (penHess_isHermitian P.G Q μ)
    exact ⟨hg_le, hM_le, hF_le, hconclude _ _ hMH hM_le⟩
  · -- Real branch (`penMean ≤ 1`): `max 1 (penMean) = 1`!
    intro hle W bit
    have hmax : max 1 (penMean P.G Q μ) = 1 := max_eq_left hle
    rw [hmax, inv_one, one_smul] at hg_pen hM_pen hF_pen
    let clip : ℝ := if ‖W‖ ≤ 2 * Real.sqrt d * P.L then 1 else 0
    let Z : ℝ := if bit then 1 else 0
    let rX : ℝ := radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ W)
    have hsc_nn : 0 ≤ clip * rX * Z := by
      have hc : 0 ≤ clip := by dsimp [clip]; split_ifs <;> norm_num
      have hZ : 0 ≤ Z := by dsimp [Z]; split_ifs <;> norm_num
      exact mul_nonneg (mul_nonneg hc (radScale_pos _ _).le) hZ
    have hsc_le : clip * rX * Z ≤ 10 * P.L := by
      dsimp [clip, Z, rX]
      split_ifs with hW hbit
      · simpa using radScale_le_ten_L_of_clip P hact hle hW
      · simp; positivity
      · simp; positivity
      · simp; positivity
    have hg_le : ‖frameRealGHat P Q μ W bit‖ ≤ 22 * Real.sqrt d * P.L ^ 2 := by
      have hrand : ‖(clip * rX * Z) • W‖ ≤ 20 * Real.sqrt d * P.L ^ 2 := by
        by_cases hW : ‖W‖ ≤ 2 * Real.sqrt d * P.L
        · rw [norm_smul, Real.norm_of_nonneg hsc_nn]
          calc (clip * rX * Z) * ‖W‖ ≤ (10 * P.L) * (2 * Real.sqrt d * P.L) :=
                mul_le_mul hsc_le hW (norm_nonneg W) (by positivity)
            _ = 20 * Real.sqrt d * P.L ^ 2 := by ring
        · have hc0 : clip = 0 := by dsimp [clip]; simp [hW]
          rw [hc0, zero_mul, zero_mul, zero_smul, norm_zero]; positivity
      have hpen2 : 2 * Real.sqrt d * P.L ≤ 2 * Real.sqrt d * P.L ^ 2 := by
        have : P.L ≤ P.L ^ 2 := by nlinarith
        nlinarith [Real.sqrt_nonneg (d : ℝ)]
      calc ‖frameRealGHat P Q μ W bit‖
          ≤ ‖penGrad P.G Q μ‖ + ‖(clip * rX * Z) • W‖ := norm_add_le _ _
        _ ≤ 2 * Real.sqrt d * P.L ^ 2 + 20 * Real.sqrt d * P.L ^ 2 := add_le_add (le_trans hg_pen hpen2) hrand
        _ = 22 * Real.sqrt d * P.L ^ 2 := by ring
    have hM_le : matOpNorm (frameRealMHat P Q μ W bit) ≤ 52 * (d : ℝ) * P.L ^ 3 := by
      have hrand : matOpNorm ((clip * rX * Z) • (rankOneMat W W - 1)) ≤ 50 * (d : ℝ) * P.L ^ 3 := by
        by_cases hW : ‖W‖ ≤ 2 * Real.sqrt d * P.L
        · rw [matOpNorm_smul, abs_of_nonneg hsc_nn]
          have hWsq : ‖W‖ ^ 2 + 1 ≤ 5 * (d : ℝ) * P.L ^ 2 := by
            have h1 : ‖W‖ ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
              calc ‖W‖ ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 := pow_le_pow_left₀ (norm_nonneg W) hW 2
                _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt hd_pos.le]; ring
            have h2 : (1 : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by nlinarith
            linarith
          calc (clip * rX * Z) * matOpNorm (rankOneMat W W - 1)
              ≤ (10 * P.L) * (5 * (d : ℝ) * P.L ^ 2) :=
                mul_le_mul hsc_le (le_trans (matOpNorm_rankOne_sub_one_le W) hWsq) (matOpNorm_nonneg _) (by positivity)
            _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
        · have hc0 : clip = 0 := by dsimp [clip]; simp [hW]
          rw [hc0, zero_mul, zero_mul, zero_smul, matOpNorm_zero_mat]; positivity
      have hpen2 : 2 * P.L ^ 2 ≤ 2 * (d : ℝ) * P.L ^ 3 := by
        have : P.L ^ 2 ≤ P.L ^ 3 := by nlinarith [sq_nonneg P.L]
        nlinarith [sq_nonneg P.L]
      calc matOpNorm (frameRealMHat P Q μ W bit)
          ≤ matOpNorm (penHess P.G Q μ) + matOpNorm ((clip * rX * Z) • (rankOneMat W W - 1)) :=
            matOpNorm_add_le _ _
        _ ≤ 2 * (d : ℝ) * P.L ^ 3 + 50 * (d : ℝ) * P.L ^ 3 := add_le_add (le_trans hM_pen hpen2) hrand
        _ = 52 * (d : ℝ) * P.L ^ 3 := by ring
    have hF_le : matFrobSq (frameRealMHat P Q μ W bit) ≤ 6000 * (d : ℝ) ^ 2 * P.L ^ 6 := by
      have hrand_f : matFrobSq ((clip * rX * Z) • (rankOneMat W W - 1)) ≤ 3600 * (d : ℝ) ^ 2 * P.L ^ 6 := by
        have hsm : matFrobSq ((clip * rX * Z) • (rankOneMat W W - 1)) =
            (clip * rX * Z) ^ 2 * matFrobSq (rankOneMat W W - 1) := by
          unfold matFrobSq; simp_rw [Matrix.smul_apply, smul_eq_mul, mul_pow, ← Finset.mul_sum]
        rw [hsm]
        by_cases hW : ‖W‖ ≤ 2 * Real.sqrt d * P.L
        · have hW4 : ‖W‖ ^ 4 + (d : ℝ) ≤ 17 * (d : ℝ) ^ 2 * P.L ^ 4 := by
            have h1 : ‖W‖ ^ 4 ≤ 16 * (d : ℝ) ^ 2 * P.L ^ 4 := by
              calc ‖W‖ ^ 4 ≤ (2 * Real.sqrt d * P.L) ^ 4 := pow_le_pow_left₀ (norm_nonneg W) hW 4
                _ = 16 * ((Real.sqrt d) ^ 2) ^ 2 * P.L ^ 4 := by ring
                _ = 16 * (d : ℝ) ^ 2 * P.L ^ 4 := by rw [Real.sq_sqrt hd_pos.le]
            have h2 : (d : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 4 := by
              have : 1 ≤ P.L ^ 4 := one_le_pow₀ hL1; nlinarith
            linarith
          have hnn6 : (0 : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 6 := by positivity
          calc (clip * rX * Z) ^ 2 * matFrobSq (rankOneMat W W - 1)
              ≤ (10 * P.L) ^ 2 * (2 * (17 * (d : ℝ) ^ 2 * P.L ^ 4)) :=
                mul_le_mul (pow_le_pow_left₀ hsc_nn hsc_le 2)
                  (le_trans (matFrobSq_rankOne_sub_one_le W) (by linarith))
                  (Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => sq_nonneg _) (by positivity)
            _ = 3400 * ((d : ℝ) ^ 2 * P.L ^ 6) := by ring
            _ ≤ 3600 * (d : ℝ) ^ 2 * P.L ^ 6 := by linarith
        · have hc0 : clip = 0 := by dsimp [clip]; simp [hW]
          rw [hc0, zero_mul, zero_mul, zero_pow (by norm_num), zero_mul]; positivity
      have hpen_f : matFrobSq (penHess P.G Q μ) ≤ 4 * (d : ℝ) ^ 2 * P.L ^ 6 := by
        have h1 : (d : ℝ) ≤ (d : ℝ) ^ 2 := by nlinarith
        have h2 : P.L ^ 4 ≤ P.L ^ 6 := pow_le_pow_right₀ hL1 (by norm_num)
        have h3 : (d : ℝ) * P.L ^ 4 ≤ (d : ℝ) ^ 2 * P.L ^ 6 :=
          mul_le_mul h1 h2 (pow_nonneg P.L_pos.le 4) (sq_nonneg (d : ℝ))
        linarith
      have hL0 := P.L_pos
      have hb1 := matFrobSq_add_le_sq_of_sq (A := penHess P.G Q μ)
        (B := (clip * rX * Z) • (rankOneMat W W - 1))
        (a := 2 * (d : ℝ) * P.L ^ 3) (b := 60 * (d : ℝ) * P.L ^ 3)
        (by positivity) (by positivity)
        (by linarith [show (2 * (d : ℝ) * P.L ^ 3) ^ 2 = 4 * (d : ℝ) ^ 2 * P.L ^ 6 by ring])
        (by linarith [show (60 * (d : ℝ) * P.L ^ 3) ^ 2 = 3600 * (d : ℝ) ^ 2 * P.L ^ 6 by ring])
      change matFrobSq (penHess P.G Q μ + (clip * rX * Z) • (rankOneMat W W - 1)) ≤ 6000 * (d : ℝ) ^ 2 * P.L ^ 6
      have hnn6 : (0 : ℝ) ≤ (d : ℝ) ^ 2 * P.L ^ 6 := by positivity
      linarith [show (2 * (d : ℝ) * P.L ^ 3 + 60 * (d : ℝ) * P.L ^ 3) ^ 2 = 3844 * (d : ℝ) ^ 2 * P.L ^ 6 by ring]
    exact ⟨hg_le, hM_le, hF_le, hconclude _ _ (frameRealMHat_isHermitian P Q μ W bit) hM_le⟩

/-! #### Clipping Bias and Sub-Exponential Conditional Moment Bounds -/

/-- Exact real-step conditional expectation (over `stepCoinLaw d` and `Bernoulli(f(π X))`)
of the linear & quadratic clipped estimators, compared to the true `gaussGrad` and `gaussHessMat`
of `radExt f P.G (μ + A ·)`. -/
theorem frameStep_clip_bias (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)}
    (hact : frameActiveProp P Q μ) (hp : penMean P.G Q μ ≤ 1)
    {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) (hL2 : 2 ≤ P.L) :
    let A := (matSqrtSafe Q)⁻¹
    let l : EuclideanSpace ℝ (Fin d) → ℝ := fun w => radExt f P.G (μ + matApply A w)
    let clip : EuclideanSpace ℝ (Fin d) → ℝ := fun w => if ‖w‖ ≤ 2 * Real.sqrt d * P.L then 1 else 0
    let e_g : ℝ := ∫ w, (inner ℝ (penGrad P.G Q μ) u + clip w * radScale P.G (μ + matApply A w) *
        f (radProj P.G (μ + matApply A w)) * inner ℝ u w) ∂stdGauss d
    let e_M : ℝ := ∫ w, (inner ℝ u (matApply (penHess P.G Q μ) u) + clip w * radScale P.G (μ + matApply A w) *
        f (radProj P.G (μ + matApply A w)) * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) ∂stdGauss d
    |e_g - inner ℝ (gaussGrad l 0) u| ≤ 1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) ∧
    |e_M - gaussHessBilin l 0 u u| ≤ 16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4) := by
  have ⟨_, hS_eq, _, _, hA_op, _⟩ := frameActive_matrix_bounds P hact
  have hμ2 := norm_mu_le_two_of_penMean_le_one P hact hp
  have hd1 := P.d_ge_one
  let A := (matSqrtSafe Q)⁻¹
  have hA_le : matOpNorm A ≤ 2 := by
    dsimp [A]; rw [hS_eq]
    have hsq2 : Real.sqrt 2 ≤ 2 := by rw [Real.sqrt_le_left (by norm_num)]; norm_num
    exact le_trans hA_op (le_trans (Real.sqrt_le_sqrt (div_le_self (by norm_num) hd1)) hsq2)
  let rXf : EuclideanSpace ℝ (Fin d) → ℝ := fun w =>
    radScale P.G (μ + matApply A w) * f (radProj P.G (μ + matApply A w))
  have hrXf_nn : ∀ w, 0 ≤ rXf w := fun w =>
    mul_nonneg (radScale_pos _ _).le (hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 _)).1
  have hrXf_bd : ∀ w, rXf w ≤ 4 * (1 + ‖w‖) := fun w => by
    have hf1 : f (radProj P.G (μ + matApply A w)) ≤ 1 := (hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 _)).2
    have hX : ‖μ + matApply A w‖ ≤ 2 + 2 * ‖w‖ := by
      calc ‖μ + matApply A w‖ ≤ ‖μ‖ + ‖matApply A w‖ := norm_add_le _ _
        _ ≤ 2 + matOpNorm A * ‖w‖ := add_le_add hμ2 (norm_matApply_le A w)
        _ ≤ 2 + 2 * ‖w‖ := by nlinarith [norm_nonneg w]
    have hr : radScale P.G (μ + matApply A w) ≤ 4 * (1 + ‖w‖) := by
      unfold radScale; refine max_le (by linarith [norm_nonneg w]) ?_
      rw [div_le_iff₀ (radBase_pos P.hG1)]
      have hb := radBase_ge_half P.hG1
      nlinarith [norm_nonneg w]
    calc rXf w ≤ radScale P.G (μ + matApply A w) * 1 :=
          mul_le_mul_of_nonneg_left hf1 (radScale_pos _ _).le
      _ ≤ 4 * (1 + ‖w‖) := by linarith
  have hrXf_meas : Measurable rXf :=
    (continuous_radScale.measurable.comp (continuous_const.add (continuous_matApply A)).measurable).mul
      (hf.1.comp (continuous_radProj.measurable.comp (continuous_const.add (continuous_matApply A)).measurable))
  have hpen_poly : HasPolyGrowth (fun w => radPenalty P.G (μ + matApply A w)) :=
    hasPolyGrowth_of_lipschitz (K := (2 / (radBase P.G * radDelta P.G)) * matOpNorm A)
      (by have hB := radBase_pos P.hG1; have hD := radDelta_pos P.hG0; have hA0 := matOpNorm_nonneg A; positivity)
      (fun x y => by
        calc _ ≤ (2 / (radBase P.G * radDelta P.G)) * ‖(μ + matApply A x) - (μ + matApply A y)‖ :=
              radPenalty_lipschitz P.hG0 P.hG1 _ _
          _ ≤ (2 / (radBase P.G * radDelta P.G)) * (matOpNorm A * ‖x - y‖) := by
              rw [add_sub_add_left_eq_sub, ← matApply_sub]
              exact mul_le_mul_of_nonneg_left (norm_matApply_le A _)
                (div_nonneg (by norm_num) (mul_nonneg (radBase_pos P.hG1).le (radDelta_pos P.hG0).le))
          _ = ((2 / (radBase P.G * radDelta P.G)) * matOpNorm A) * ‖x - y‖ := by ring)
  have hl_poly : HasPolyGrowth (fun w => radExt f P.G (μ + matApply A w)) :=
    hasPolyGrowth_of_lipschitz (K := (10 / radDelta P.G) * matOpNorm A)
      (by have hD := radDelta_pos P.hG0; have hA0 := matOpNorm_nonneg A; positivity)
      (fun x y => by
        calc _ ≤ (10 / radDelta P.G) * ‖(μ + matApply A x) - (μ + matApply A y)‖ :=
              radExt_lipschitz hf P.hG0 P.hG1 _ _
          _ ≤ (10 / radDelta P.G) * (matOpNorm A * ‖x - y‖) := by
              rw [add_sub_add_left_eq_sub, ← matApply_sub]
              exact mul_le_mul_of_nonneg_left (norm_matApply_le A _) (by have hD := radDelta_pos P.hG0; positivity)
          _ = ((10 / radDelta P.G) * matOpNorm A) * ‖x - y‖ := by ring)
  let S : Set (EuclideanSpace ℝ (Fin d)) := {w | 2 * Real.sqrt d * P.L < ‖w‖}
  have hS_meas : MeasurableSet S := measurableSet_lt measurable_const continuous_norm.measurable
  have hS_prob : (stdGauss d S).toReal ≤ Real.exp (-P.L ^ 2 / 2) := by
    have hsub : S ⊆ {w | 2 * Real.sqrt d * P.L ≤ ‖w‖} := fun w hw => le_of_lt (show 2 * Real.sqrt d * P.L < ‖w‖ from hw)
    calc (stdGauss d S).toReal
        ≤ (stdGauss d {w | 2 * Real.sqrt d * P.L ≤ ‖w‖}).toReal :=
          ENNReal.toReal_mono (measure_ne_top _ _) (measure_mono hsub)
      _ ≤ Real.exp (-(d : ℝ) * (P.L ^ 2 - 1)) := stdGauss_prob_norm_ge_two_sqrt_d P.L_pos.le
      _ ≤ Real.exp (-P.L ^ 2 / 2) := Real.exp_le_exp.mpr (by
          have hL4 : (4 : ℝ) ≤ P.L ^ 2 := by nlinarith
          nlinarith)
  have hclip_diff : ∀ w, (1 : ℝ) - (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then 1 else 0) = S.indicator (fun _ => (1 : ℝ)) w := fun w => by
    dsimp [S, Set.indicator]; by_cases h : ‖w‖ ≤ 2 * Real.sqrt d * P.L <;> simp [h, not_lt.mpr, lt_of_not_ge]
  -- (1) Linear bias:
  have hlin : |∫ w, (inner ℝ (penGrad P.G Q μ) u + (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * rXf w * inner ℝ u w) ∂stdGauss d -
      inner ℝ (gaussGrad (fun w => radExt f P.G (μ + matApply A w)) 0) u| ≤
      1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) := by
    have hint_rXf_u : Integrable (fun w => rXf w * inner ℝ u w) (stdGauss d) :=
      Integrable.mono' ((integrable_pow_one_add_norm d 2).const_mul 4)
        (hrXf_meas.mul (innerSL ℝ u).continuous.measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hrXf_nn w)]
          have h1 : |inner ℝ u w| ≤ 1 + ‖w‖ := by have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
          have := mul_le_mul (hrXf_bd w) h1 (abs_nonneg _) (by positivity)
          linarith [show 4 * (1 + ‖w‖) * (1 + ‖w‖) = 4 * (1 + ‖w‖) ^ 2 by ring])
    have hint_clip_u : Integrable (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * rXf w * inner ℝ u w) (stdGauss d) :=
      Integrable.mono' hint_rXf_u.norm
        (((Measurable.ite (measurableSet_le continuous_norm.measurable measurable_const) measurable_const measurable_const).mul hrXf_meas).mul
          (innerSL ℝ u).continuous.measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, Real.norm_eq_abs]
          split_ifs
          · simp
          · simp; exact mul_nonneg (abs_nonneg _) (abs_nonneg _))
    have hgrad_decomp : inner ℝ (gaussGrad (fun w => radExt f P.G (μ + matApply A w)) 0) u =
        inner ℝ (penGrad P.G Q μ) u + ∫ w, rXf w * inner ℝ u w ∂stdGauss d := by
      have h1 : ∀ (φ : EuclideanSpace ℝ (Fin d) → ℝ), HasPolyGrowth φ →
          inner ℝ (gaussGrad φ 0) u = ∫ w, φ w * inner ℝ u w ∂stdGauss d := fun φ hφ => by
        dsimp [gaussGrad]; simp only [zero_add]
        rw [real_inner_comm u, show inner ℝ u _ = innerSL ℝ u _ from rfl,
          ← (innerSL ℝ u).integral_comp_comm (by simpa using integrable_hasPolyGrowth_smul_id hφ 0)]
        exact integral_congr_ae (Filter.Eventually.of_forall fun w => by simp [innerSL_apply_apply])
      rw [h1 _ hl_poly, penGrad_eq_gaussGrad, h1 _ hpen_poly]
      have hint_pen : Integrable (fun w => radPenalty P.G (μ + matApply A w) * inner ℝ u w) (stdGauss d) := by
        have h := (innerSL ℝ u).integrable_comp (by simpa using integrable_hasPolyGrowth_smul_id hpen_poly 0)
        exact h.congr (Filter.Eventually.of_forall fun w => by simp [innerSL_apply_apply])
      rw [← integral_add hint_pen hint_rXf_u]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      dsimp [radExt, rXf]; ring
    rw [integral_add (integrable_const _) hint_clip_u, integral_const, probReal_univ, one_smul,
      hgrad_decomp, add_sub_add_left_eq_sub, ← integral_sub hint_clip_u hint_rXf_u]
    have hrew : (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * rXf w * inner ℝ u w - rXf w * inner ℝ u w) =
        fun w => -(S.indicator (fun w => rXf w * inner ℝ u w) w) := by
      funext w
      have h1 := hclip_diff w
      dsimp [S, Set.indicator] at h1 ⊢
      by_cases h : ‖w‖ ≤ 2 * Real.sqrt d * P.L <;> simp [h, not_lt.mpr, lt_of_not_ge]
    rw [hrew, integral_neg, abs_neg]
    calc |∫ w, S.indicator (fun w => rXf w * inner ℝ u w) w ∂stdGauss d|
        ≤ ∫ w, |S.indicator (fun w => rXf w * inner ℝ u w) w| ∂stdGauss d := abs_integral_le_integral_abs
      _ ≤ ∫ w, S.indicator (fun w => 4 * (1 + ‖w‖) ^ 2) w ∂stdGauss d :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (((integrable_pow_one_add_norm d 2).const_mul 4).indicator hS_meas)
            (Filter.Eventually.of_forall fun w => by
              by_cases hw : w ∈ S
              · simp only [Set.indicator, hw, ↓reduceIte, abs_mul, abs_of_nonneg (hrXf_nn w)]
                have h1 : |inner ℝ u w| ≤ 1 + ‖w‖ := by have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]
                have := mul_le_mul (hrXf_bd w) h1 (abs_nonneg _) (by positivity)
                linarith [show 4 * (1 + ‖w‖) * (1 + ‖w‖) = 4 * (1 + ‖w‖) ^ 2 by ring]
              · simp [Set.indicator, hw])
      _ ≤ Real.sqrt ((∫ w, (4 * (1 + ‖w‖) ^ 2) ^ 2 ∂stdGauss d) * (stdGauss d S).toReal) :=
          integral_indicator_le_sqrt_mul (measurable_const.mul ((continuous_const.add continuous_norm).pow 2).measurable)
            (fun _ => by positivity)
            (by
              have : (fun w : EuclideanSpace ℝ (Fin d) => (4 * (1 + ‖w‖) ^ 2) ^ 2) = fun w => 16 * (1 + ‖w‖) ^ 4 := by funext w; ring
              rw [this]; exact (integrable_pow_one_add_norm d 4).const_mul 16) hS_meas
      _ ≤ Real.sqrt ((16 * (8192 * ((d : ℝ) + 1) ^ 4)) * Real.exp (-P.L ^ 2 / 2)) := by
          refine Real.sqrt_le_sqrt (mul_le_mul ?_ hS_prob ENNReal.toReal_nonneg (by positivity))
          have hsq : (fun w : EuclideanSpace ℝ (Fin d) => (4 * (1 + ‖w‖) ^ 2) ^ 2) =
              fun w => 16 * (1 + ‖w‖) ^ (2 * 2) := by funext w; ring
          rw [hsq, integral_const_mul]
          refine mul_le_mul_of_nonneg_left (le_trans (stdGauss_integral_one_add_norm_pow_even_le d 2) ?_) (by norm_num)
          have hd1' : (1 : ℝ) ≤ (d : ℝ) + 1 := by linarith
          have hp3 : (1 : ℝ) ≤ ((d : ℝ) + 1) ^ 3 := one_le_pow₀ hd1'
          have hp4 : ((d : ℝ) + 1) ^ 3 ≤ ((d : ℝ) + 1) ^ 4 := by rw [pow_succ]; nlinarith
          norm_num [Nat.factorial]; rw [mul_pow]; norm_num; nlinarith
      _ ≤ 1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) := by
          have hexp : Real.exp (-P.L ^ 2 / 2) = Real.exp (-P.L ^ 2 / 4) ^ 2 := by
            rw [pow_two (Real.exp _), ← Real.exp_add]; congr 1; ring
          rw [hexp]
          calc Real.sqrt (16 * (8192 * ((d : ℝ) + 1) ^ 4) * Real.exp (-P.L ^ 2 / 4) ^ 2)
              ≤ Real.sqrt ((1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4)) ^ 2) := by
                refine Real.sqrt_le_sqrt ?_
                have : 0 ≤ ((d : ℝ) + 1) ^ 4 * Real.exp (-P.L ^ 2 / 4) ^ 2 := by positivity
                nlinarith
            _ = 1024 * ((d : ℝ) + 1) ^ 2 * Real.exp (-P.L ^ 2 / 4) := Real.sqrt_sq (by positivity)
  -- (2) Quadratic bias (exact same Cauchy–Schwarz with 6th moment!):
  have hquad : |∫ w, (inner ℝ u (matApply (penHess P.G Q μ) u) +
        (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) ∂stdGauss d -
      gaussHessBilin (fun w => radExt f P.G (μ + matApply A w)) 0 u u| ≤
      16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4) := by
    have hq_bd : ∀ w, |rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)| ≤ 4 * (1 + ‖w‖) ^ 3 := fun w => by
      rw [abs_mul, abs_of_nonneg (hrXf_nn w)]
      have h1 : |(inner ℝ u w) ^ 2 - ‖u‖ ^ 2| ≤ (1 + ‖w‖) ^ 2 := by
        have h2 : (inner ℝ u w) ^ 2 ≤ ‖w‖ ^ 2 := by
          rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (by have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]) 2
        have hu2 : ‖u‖ ^ 2 ≤ 1 := by nlinarith [norm_nonneg u]
        rw [abs_le]; constructor <;> nlinarith [sq_nonneg (inner ℝ u w), sq_nonneg ‖u‖, norm_nonneg w]
      have := mul_le_mul (hrXf_bd w) h1 (abs_nonneg _) (by positivity)
      linarith [show 4 * (1 + ‖w‖) * (1 + ‖w‖) ^ 2 = 4 * (1 + ‖w‖) ^ 3 by ring]
    have hint_rXf_q : Integrable (fun w => rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) (stdGauss d) :=
      Integrable.mono' ((integrable_pow_one_add_norm d 3).const_mul 4)
        (hrXf_meas.mul (((innerSL ℝ u).continuous.pow 2).sub continuous_const).measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by rw [Real.norm_eq_abs]; exact hq_bd w)
    have hint_clip_q : Integrable (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * rXf w *
        ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) (stdGauss d) :=
      Integrable.mono' hint_rXf_q.norm
        (((Measurable.ite (measurableSet_le continuous_norm.measurable measurable_const) measurable_const measurable_const).mul hrXf_meas).mul
          (((innerSL ℝ u).continuous.pow 2).sub continuous_const).measurable).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, Real.norm_eq_abs]
          split_ifs
          · simp
          · simp; exact mul_nonneg (abs_nonneg _) (abs_nonneg _))
    have hhess_decomp : gaussHessBilin (fun w => radExt f P.G (μ + matApply A w)) 0 u u =
        inner ℝ u (matApply (penHess P.G Q μ) u) + ∫ w, rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2) ∂stdGauss d := by
      rw [penHess_eq_gaussHessMat, inner_matApply_gaussHessMat hpen_poly 0 u u]
      dsimp [gaussHessBilin]; simp only [zero_add, real_inner_self_eq_norm_sq]
      have hint_pen : Integrable (fun w => radPenalty P.G (μ + matApply A w) * (inner ℝ u w * inner ℝ u w - ‖u‖ ^ 2)) (stdGauss d) := by
        simpa [real_inner_self_eq_norm_sq] using integrable_gaussHessBilin_integrand hpen_poly 0 u u
      rw [← integral_add hint_pen hint_rXf_q]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      dsimp [radExt, rXf]; ring
    rw [integral_add (integrable_const _) hint_clip_q, integral_const, probReal_univ, one_smul,
      hhess_decomp, add_sub_add_left_eq_sub, ← integral_sub hint_clip_q hint_rXf_q]
    have hrew : (fun w => (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2) -
        rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) =
        fun w => -(S.indicator (fun w => rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) w) := by
      funext w
      dsimp [S, Set.indicator]
      by_cases h : ‖w‖ ≤ 2 * Real.sqrt d * P.L <;> simp [h, not_lt.mpr, lt_of_not_ge]
    rw [hrew, integral_neg, abs_neg]
    calc |∫ w, S.indicator (fun w => rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) w ∂stdGauss d|
        ≤ ∫ w, |S.indicator (fun w => rXf w * ((inner ℝ u w) ^ 2 - ‖u‖ ^ 2)) w| ∂stdGauss d := abs_integral_le_integral_abs
      _ ≤ ∫ w, S.indicator (fun w => 4 * (1 + ‖w‖) ^ 3) w ∂stdGauss d :=
          integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _)
            (((integrable_pow_one_add_norm d 3).const_mul 4).indicator hS_meas)
            (Filter.Eventually.of_forall fun w => by
              by_cases hw : w ∈ S
              · simp only [Set.indicator, hw, ↓reduceIte]; exact hq_bd w
              · simp [Set.indicator, hw])
      _ ≤ Real.sqrt ((∫ w, (4 * (1 + ‖w‖) ^ 3) ^ 2 ∂stdGauss d) * (stdGauss d S).toReal) :=
          integral_indicator_le_sqrt_mul (measurable_const.mul ((continuous_const.add continuous_norm).pow 3).measurable)
            (fun _ => by positivity)
            (by
              have : (fun w : EuclideanSpace ℝ (Fin d) => (4 * (1 + ‖w‖) ^ 3) ^ 2) = fun w => 16 * (1 + ‖w‖) ^ 6 := by funext w; ring
              rw [this]; exact (integrable_pow_one_add_norm d 6).const_mul 16) hS_meas
      _ ≤ Real.sqrt ((16 * (200000 * ((d : ℝ) + 1) ^ 6)) * Real.exp (-P.L ^ 2 / 2)) := by
          refine Real.sqrt_le_sqrt (mul_le_mul ?_ hS_prob ENNReal.toReal_nonneg (by positivity))
          have hsq : (fun w : EuclideanSpace ℝ (Fin d) => (4 * (1 + ‖w‖) ^ 3) ^ 2) =
              fun w => 16 * (1 + ‖w‖) ^ (2 * 3) := by funext w; ring
          rw [hsq, integral_const_mul]
          refine mul_le_mul_of_nonneg_left (le_trans (stdGauss_integral_one_add_norm_pow_even_le d 3) ?_) (by norm_num)
          have hd1' : (1 : ℝ) ≤ (d : ℝ) + 1 := by linarith
          have hp4 : (1 : ℝ) ≤ ((d : ℝ) + 1) ^ 4 := one_le_pow₀ hd1'
          have hp6 : ((d : ℝ) + 1) ^ 4 ≤ ((d : ℝ) + 1) ^ 6 := by
            rw [show ((d : ℝ) + 1) ^ 6 = ((d : ℝ) + 1) ^ 4 * ((d : ℝ) + 1) ^ 2 by ring]
            nlinarith
          norm_num [Nat.factorial]; rw [mul_pow]; norm_num; nlinarith
      _ ≤ 16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4) := by
          have hexp : Real.exp (-P.L ^ 2 / 2) = Real.exp (-P.L ^ 2 / 4) ^ 2 := by
            rw [pow_two (Real.exp _), ← Real.exp_add]; congr 1; ring
          rw [hexp]
          calc Real.sqrt (16 * (200000 * ((d : ℝ) + 1) ^ 6) * Real.exp (-P.L ^ 2 / 4) ^ 2)
              ≤ Real.sqrt ((16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4)) ^ 2) := by
                refine Real.sqrt_le_sqrt ?_
                have : 0 ≤ ((d : ℝ) + 1) ^ 6 * Real.exp (-P.L ^ 2 / 4) ^ 2 := by positivity
                nlinarith
            _ = 16384 * ((d : ℝ) + 1) ^ 3 * Real.exp (-P.L ^ 2 / 4) := Real.sqrt_sq (by positivity)
  refine ⟨?_, ?_⟩
  · simpa only [rXf, A, mul_assoc] using hlin
  · simpa only [rXf, A, mul_assoc] using hquad

/-- Generic centering inequality for sub-exponential moments:
if `0 ≤ X(c, bit)` has conditional `k`-th moment `≤ k! b^k` under `(stepCoinLaw d, Bernoulli(p(c)))`,
then `X(c, bit) - E[X]` has conditional `k`-th moment `≤ k! (4 b)^k`! -/
lemma centered_step_moment_le {p : StepCoin d → ℝ} {X : StepCoin d → Bool → ℝ}
    (hp_meas : Measurable p) (hp_bd : ∀ c, 0 ≤ p c ∧ p c ≤ 1)
    (hX_meas : Measurable (fun q : StepCoin d × Bool => X q.1 q.2))
    {C b : ℝ} (hb : 0 ≤ b) (hX_bd : ∀ c bit, |X c bit| ≤ C)
    {k : ℕ} (hk : 2 ≤ k)
    (hmom : ∫ c, (p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) ∂stepCoinLaw d ≤
      (Nat.factorial k : ℝ) * b ^ k) :
    let μ := ∫ c, (p c * X c true + (1 - p c) * X c false) ∂stepCoinLaw d
    ∫ c, (p c * |X c true - μ| ^ k + (1 - p c) * |X c false - μ| ^ k) ∂stepCoinLaw d ≤
      (Nat.factorial k : ℝ) * (4 * b) ^ k := by
  intro μ
  have hC0 : 0 ≤ max C 0 := le_max_right _ _
  have hpt : ∀ x : ℝ, |x - μ| ^ k ≤ 2 ^ k * (|x| ^ k + |μ| ^ k) := fun x => by
    have h1 : |x - μ| ≤ 2 * max |x| |μ| := by
      have := abs_sub x μ; linarith [le_max_left |x| |μ|, le_max_right |x| |μ|]
    calc |x - μ| ^ k ≤ (2 * max |x| |μ|) ^ k := pow_le_pow_left₀ (abs_nonneg _) h1 k
      _ = 2 ^ k * (max |x| |μ|) ^ k := mul_pow _ _ _
      _ ≤ 2 ^ k * (|x| ^ k + |μ| ^ k) := by
          refine mul_le_mul_of_nonneg_left ?_ (by positivity)
          rcases le_total |x| |μ| with h | h
          · rw [max_eq_right h]; linarith [pow_nonneg (abs_nonneg x) k]
          · rw [max_eq_left h]; linarith [pow_nonneg (abs_nonneg μ) k]
  -- Jensen: `|μ|^k ≤ E[|X|^k]`:
  have hμ_pow : |μ| ^ k ≤ ∫ c, (p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) ∂stepCoinLaw d := by
    have hμ_abs : |μ| ≤ ∫ c, (p c * |X c true| + (1 - p c) * |X c false|) ∂stepCoinLaw d := by
      calc |μ| ≤ ∫ c, |p c * X c true + (1 - p c) * X c false| ∂stepCoinLaw d := abs_integral_le_integral_abs
        _ ≤ ∫ c, (p c * |X c true| + (1 - p c) * |X c false|) ∂stepCoinLaw d := by
            refine integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => abs_nonneg _) ?_
              (Filter.Eventually.of_forall fun c => by
                have := hp_bd c
                calc |p c * X c true + (1 - p c) * X c false|
                    ≤ |p c * X c true| + |(1 - p c) * X c false| := abs_add_le _ _
                  _ = p c * |X c true| + (1 - p c) * |X c false| := by
                      rw [abs_mul, abs_mul, abs_of_nonneg this.1, abs_of_nonneg (show 0 ≤ 1 - p c by linarith)])
            exact Integrable.of_bound
              (((hp_meas.mul (continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const)))).add
                ((measurable_const.sub hp_meas).mul (continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const)))))).aestronglyMeasurable
              (max C 0) (Filter.Eventually.of_forall fun c => by
                have hc := hp_bd c
                rw [Real.norm_eq_abs, abs_of_nonneg (add_nonneg (mul_nonneg hc.1 (abs_nonneg _)) (mul_nonneg (by linarith) (abs_nonneg _)))]
                have h1 := le_trans (hX_bd c true) (le_max_left C 0)
                have h2 := le_trans (hX_bd c false) (le_max_left C 0)
                nlinarith)
    have hpow_int : Integrable (fun c => p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) (stepCoinLaw d) :=
      Integrable.of_bound
        (((hp_meas.mul ((continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const))).pow_const k)).add
          ((measurable_const.sub hp_meas).mul ((continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const))).pow_const k)))).aestronglyMeasurable
        ((max C 0) ^ k) (Filter.Eventually.of_forall fun c => by
          have hc := hp_bd c
          rw [Real.norm_eq_abs, abs_of_nonneg (add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k))
            (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) k)))]
          have h1 := pow_le_pow_left₀ (abs_nonneg _) (le_trans (hX_bd c true) (le_max_left C 0)) k
          have h2 := pow_le_pow_left₀ (abs_nonneg _) (le_trans (hX_bd c false) (le_max_left C 0)) k
          nlinarith)
    have h1_int : Integrable (fun c => p c * |X c true| + (1 - p c) * |X c false|) (stepCoinLaw d) :=
      Integrable.of_bound
        (((hp_meas.mul (continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const)))).add
          ((measurable_const.sub hp_meas).mul (continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const)))))).aestronglyMeasurable
        (max C 0) (Filter.Eventually.of_forall fun c => by
          have hc := hp_bd c
          rw [Real.norm_eq_abs, abs_of_nonneg (add_nonneg (mul_nonneg hc.1 (abs_nonneg _)) (mul_nonneg (by linarith) (abs_nonneg _)))]
          have h1 := le_trans (hX_bd c true) (le_max_left C 0)
          have h2 := le_trans (hX_bd c false) (le_max_left C 0)
          nlinarith)
    -- Elementary Young's inequality: for all `k ≥ 1` and `a ≥ 0`, `k * a ≤ a^k + (k - 1)`:
    have hyoung : ∀ (m : ℕ) (a : ℝ), 0 ≤ a → ((m + 1 : ℕ) : ℝ) * a ≤ a ^ (m + 1) + (m : ℝ) := by
      intro m; induction m with
      | zero => intro a _; simp
      | succ m ih =>
          intro a ha
          have hih := ih a ha
          have hprod : 0 ≤ (a - 1) * (a ^ (m + 1) - 1) := by
            rcases le_total 1 a with h | h
            · exact mul_nonneg (by linarith) (sub_nonneg.mpr (one_le_pow₀ h))
            · exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (sub_nonpos.mpr (pow_le_one₀ ha h))
          push_cast at hih ⊢
          rw [pow_succ']
          nlinarith
    have hμ_le_pow : |μ| ^ k ≤ ∫ c, (p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) ∂stepCoinLaw d := by
      by_cases hμ0 : |μ| = 0
      · rw [hμ0, zero_pow (by omega : k ≠ 0)]
        exact integral_nonneg fun c => by
          have hc := hp_bd c
          exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k))
            (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) k))
      · have ht : 0 < |μ| := lt_of_le_of_ne (abs_nonneg μ) (Ne.symm hμ0)
        obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ k by omega)
        rw [add_comm 1 m] at *
        have hpt_y : ∀ c : StepCoin d,
            ((m + 1 : ℕ) : ℝ) * |μ| ^ m * (p c * |X c true| + (1 - p c) * |X c false|) ≤
            (p c * |X c true| ^ (m + 1) + (1 - p c) * |X c false| ^ (m + 1)) + (m : ℝ) * |μ| ^ (m + 1) := fun c => by
          have hc := hp_bd c
          have h1 : ∀ y : ℝ, ((m + 1 : ℕ) : ℝ) * |μ| ^ m * |y| ≤ |y| ^ (m + 1) + (m : ℝ) * |μ| ^ (m + 1) := fun y => by
            have hy := hyoung m (|y| / |μ|) (div_nonneg (abs_nonneg y) ht.le)
            have hmul := mul_le_mul_of_nonneg_right hy (pow_nonneg ht.le (m + 1))
            have hL : ((m + 1 : ℕ) : ℝ) * (|y| / |μ|) * |μ| ^ (m + 1) = ((m + 1 : ℕ) : ℝ) * |μ| ^ m * |y| := by
              rw [pow_succ]; field_simp [ht.ne']
            have hR : ((|y| / |μ|) ^ (m + 1) + (m : ℝ)) * |μ| ^ (m + 1) = |y| ^ (m + 1) + (m : ℝ) * |μ| ^ (m + 1) := by
              rw [add_mul, div_pow, div_mul_cancel₀ _ (pow_ne_zero _ ht.ne')]
            linarith
          have ht1 := mul_le_mul_of_nonneg_left (h1 (X c true)) hc.1
          have ht2 := mul_le_mul_of_nonneg_left (h1 (X c false)) (show 0 ≤ 1 - p c by linarith)
          linarith
        have hint_y := integral_mono (h1_int.const_mul (((m + 1 : ℕ) : ℝ) * |μ| ^ m))
          (hpow_int.add (integrable_const ((m : ℝ) * |μ| ^ (m + 1)))) hpt_y
        simp only [Pi.add_apply] at hint_y
        rw [integral_const_mul, integral_add hpow_int (integrable_const _), integral_const,
          probReal_univ, one_smul] at hint_y
        have hmul_abs := mul_le_mul_of_nonneg_left hμ_abs (show 0 ≤ ((m + 1 : ℕ) : ℝ) * |μ| ^ m by positivity)
        have hpow_id : ((m + 1 : ℕ) : ℝ) * |μ| ^ m * |μ| = ((m + 1 : ℕ) : ℝ) * |μ| ^ (m + 1) := by
          rw [pow_succ]; ring
        push_cast at hmul_abs hint_y hpow_id ⊢
        linarith
    exact hμ_le_pow
  have hpow_int : Integrable (fun c => p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) (stepCoinLaw d) :=
    Integrable.of_bound
      (((hp_meas.mul ((continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const))).pow_const k)).add
        ((measurable_const.sub hp_meas).mul ((continuous_abs.measurable.comp (hX_meas.comp (measurable_id.prodMk measurable_const))).pow_const k)))).aestronglyMeasurable
      ((max C 0) ^ k) (Filter.Eventually.of_forall fun c => by
        have hc := hp_bd c
        rw [Real.norm_eq_abs, abs_of_nonneg (add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k))
          (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) k)))]
        have h1 := pow_le_pow_left₀ (abs_nonneg _) (le_trans (hX_bd c true) (le_max_left C 0)) k
        have h2 := pow_le_pow_left₀ (abs_nonneg _) (le_trans (hX_bd c false) (le_max_left C 0)) k
        nlinarith)
  calc ∫ c, (p c * |X c true - μ| ^ k + (1 - p c) * |X c false - μ| ^ k) ∂stepCoinLaw d
      ≤ ∫ c, 2 ^ k * ((p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) + |μ| ^ k) ∂stepCoinLaw d :=
        integral_mono_of_nonneg (Filter.Eventually.of_forall fun c => by
          have hc := hp_bd c
          exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k)) (mul_nonneg (by linarith) (pow_nonneg (abs_nonneg _) k)))
          ((hpow_int.add (integrable_const _)).const_mul _)
          (Filter.Eventually.of_forall fun c => by
            have hc := hp_bd c
            have h1 := mul_le_mul_of_nonneg_left (hpt (X c true)) hc.1
            have h2 := mul_le_mul_of_nonneg_left (hpt (X c false)) (by linarith : 0 ≤ 1 - p c)
            linarith)
    _ = 2 ^ k * ((∫ c, (p c * |X c true| ^ k + (1 - p c) * |X c false| ^ k) ∂stepCoinLaw d) + |μ| ^ k) := by
        rw [integral_const_mul, integral_add hpow_int (integrable_const _), integral_const, probReal_univ, one_smul]
    _ ≤ 2 ^ k * (2 * ((Nat.factorial k : ℝ) * b ^ k)) := by
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        linarith [le_trans hμ_pow hmom]
    _ ≤ (Nat.factorial k : ℝ) * (4 * b) ^ k := by
        have h2le : (2 : ℝ) ≤ 2 ^ k := by
          have : 2 ^ 1 ≤ 2 ^ k := Nat.pow_le_pow_right (by norm_num) (by omega)
          exact_mod_cast this
        rw [show (4 * b) ^ k = 2 ^ k * 2 ^ k * b ^ k by rw [show (4 * b) = 2 * 2 * b by ring, mul_pow, mul_pow]]
        have hnn : 0 ≤ 2 ^ k * ((Nat.factorial k : ℝ) * b ^ k) := by positivity
        nlinarith

/-- Conditional sub-exponential moments of the real-step centered linear, quadratic, and trace
increments (ready for direct use in `canMeasure_bernstein_subexp`!). -/
theorem frameStep_subexp_moments (P : StageParams d) {f : EuclideanSpace ℝ (Fin d) → ℝ}
    (hf : IsConvexBoundedLoss f) {Q : Matrix (Fin d) (Fin d) ℝ} {μ : EuclideanSpace ℝ (Fin d)}
    (hact : frameActiveProp P Q μ) (hp : penMean P.G Q μ ≤ 1)
    {u : EuclideanSpace ℝ (Fin d)} (hu : ‖u‖ ≤ 1) {k : ℕ} (hk : 2 ≤ k) :
    let p : StepCoin d → ℝ := fun c => f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))
    let X_lin : StepCoin d → Bool → ℝ := fun c bit =>
      (if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if bit then 1 else 0) * inner ℝ u (c.1 0)
    let X_quad : StepCoin d → Bool → ℝ := fun c bit =>
      (if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if bit then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)
    let X_tr : StepCoin d → Bool → ℝ := fun c bit =>
      (if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if bit then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))
    (let m := ∫ c, (p c * X_lin c true + (1 - p c) * X_lin c false) ∂stepCoinLaw d
      ∫ c, (p c * |X_lin c true - m| ^ k + (1 - p c) * |X_lin c false - m| ^ k) ∂stepCoinLaw d ≤
        (Nat.factorial k : ℝ) * (640 * P.L) ^ k) ∧
    (let m := ∫ c, (p c * X_quad c true + (1 - p c) * X_quad c false) ∂stepCoinLaw d
      ∫ c, (p c * |X_quad c true - m| ^ k + (1 - p c) * |X_quad c false - m| ^ k) ∂stepCoinLaw d ≤
        (Nat.factorial k : ℝ) * (640 * P.L) ^ k) ∧
    (let m := ∫ c, (p c * X_tr c true + (1 - p c) * X_tr c false) ∂stepCoinLaw d
      ∫ c, (p c * |X_tr c true - m| ^ k + (1 - p c) * |X_tr c false - m| ^ k) ∂stepCoinLaw d ≤
        (Nat.factorial k : ℝ) * (640 * (d : ℝ) * P.L) ^ k) := by
  have hd_pos := P.d_pos
  have hL_pos := P.L_pos
  have hW_mp : MeasurePreserving (fun c : StepCoin d => c.1 0) (stepCoinLaw d) (stdGauss d) :=
    (_root_.measurePreserving_eval_infinitePi (fun _ : ℕ => stdGauss d) 0).comp
      (MeasureTheory.measurePreserving_fst (μ := Measure.infinitePi fun _ : ℕ => stdGauss d)
        (ν := (Measure.infinitePi fun _ : ℕ => unif01).prod (ballCoinLaw d)))
  have hW_meas : Measurable (fun c : StepCoin d => c.1 0) := hW_mp.measurable
  let p : StepCoin d → ℝ := fun c => f (radProj P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)))
  have hp_meas : Measurable p :=
    hf.1.comp (continuous_radProj.measurable.comp
      ((continuous_const.add (continuous_matApply _)).measurable.comp hW_meas))
  have hp_bd : ∀ c, 0 ≤ p c ∧ p c ≤ 1 := fun c => hf.2.2 _ (radProj_mem_unitBall P.hG0 P.hG1 _)
  have hclip_rX : ∀ w : EuclideanSpace ℝ (Fin d),
      (if ‖w‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ w) ≤ 10 * P.L := fun w => by
    split_ifs with hw
    · rw [one_mul]; exact radScale_le_ten_L_of_clip P hact hp hw
    · rw [zero_mul]; positivity
  have hclip_meas : Measurable (fun c : StepCoin d =>
      (if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) * radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0))) :=
    (Measurable.ite (measurableSet_le (continuous_norm.measurable.comp hW_meas) measurable_const) measurable_const measurable_const).mul
      (continuous_radScale.measurable.comp ((continuous_const.add (continuous_matApply _)).measurable.comp hW_meas))
  have hbit_meas : Measurable (fun q : StepCoin d × Bool => if q.2 then (1 : ℝ) else 0) :=
    Measurable.ite (measurable_snd (measurableSet_singleton true)) measurable_const measurable_const
  -- Helper: push `stepCoinLaw` expectation of `F (c.1 0)` to `stdGauss d`!
  have hpush : ∀ (F : EuclideanSpace ℝ (Fin d) → ℝ), Measurable F →
      ∫ c, F (c.1 0) ∂stepCoinLaw d = ∫ w, F w ∂stdGauss d := fun F hF => by
    have hmap := hW_mp.map_eq
    have := MeasureTheory.integral_map hW_mp.measurable.aemeasurable (by rw [hmap]; exact hF.aestronglyMeasurable)
    simpa [hmap] using this.symm
  refine ⟨?_, ?_, ?_⟩
  · -- (1) Linear:
    have hX_meas : Measurable (fun q : StepCoin d × Bool =>
        (if ‖q.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (q.1.1 0)) * (if q.2 then 1 else 0) * inner ℝ u (q.1.1 0)) :=
      ((hclip_meas.comp measurable_fst).mul hbit_meas).mul ((innerSL ℝ u).continuous.measurable.comp (hW_meas.comp measurable_fst))
    have hX_bd : ∀ (c : StepCoin d) (bit : Bool), |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if bit then 1 else 0) * inner ℝ u (c.1 0)| ≤
        20 * Real.sqrt d * P.L ^ 2 := fun c bit => by
      by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
      · have h1 := radScale_le_ten_L_of_clip P hact hp hw
        have h2 : |inner ℝ u (c.1 0)| ≤ 2 * Real.sqrt d * P.L := by
          have := abs_real_inner_le_norm u (c.1 0); nlinarith [norm_nonneg (c.1 0)]
        cases bit
        · simp [hw]; positivity
        · simp only [hw, ↓reduceIte, one_mul, mul_one]
          rw [abs_mul, abs_of_pos (radScale_pos _ _)]
          calc radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * |inner ℝ u (c.1 0)|
              ≤ (10 * P.L) * (2 * Real.sqrt d * P.L) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
            _ = 20 * Real.sqrt d * P.L ^ 2 := by ring
      · simp [hw]; positivity
    have hmom : ∫ c, (p c * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * inner ℝ u (c.1 0)| ^ k +
        (1 - p c) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * inner ℝ u (c.1 0)| ^ k) ∂stepCoinLaw d ≤
        (Nat.factorial k : ℝ) * (160 * P.L) ^ k := by
      have hdom : Integrable (fun c : StepCoin d => (10 * P.L) ^ k * |inner ℝ u (c.1 0)| ^ k) (stepCoinLaw d) := by
        have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (10 * P.L) ^ k * |inner ℝ u w| ^ k) (stdGauss d) :=
          (Integrable.mono' (integrable_pow_one_add_norm d k)
            ((continuous_abs.comp (innerSL ℝ u).continuous).measurable.pow_const k).aestronglyMeasurable
            (Filter.Eventually.of_forall fun w => by
              dsimp only [Function.comp_apply, innerSL_apply_apply]
              rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) k)]
              exact pow_le_pow_left₀ (abs_nonneg _) (by have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]) k)).const_mul _
        exact hW_mp.integrable_comp_of_integrable h1
      calc _ ≤ ∫ c, (10 * P.L) ^ k * |inner ℝ u (c.1 0)| ^ k ∂stepCoinLaw d :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun c => by
              have hc := hp_bd c; have h1p : 0 ≤ 1 - p c := (by linarith); exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k)) (mul_nonneg h1p (pow_nonneg (abs_nonneg _) k))) hdom (Filter.Eventually.of_forall fun c => by
              have hc := hp_bd c
              simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, abs_zero, zero_pow (by omega : k ≠ 0), add_zero]
              calc p c * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * inner ℝ u (c.1 0)| ^ k
                  ≤ 1 * ((10 * P.L) * |inner ℝ u (c.1 0)|) ^ k := by
                    refine mul_le_mul hc.2 (pow_le_pow_left₀ (abs_nonneg _) ?_ k) (pow_nonneg (abs_nonneg _) k) zero_le_one
                    rw [abs_mul, abs_of_nonneg (by split_ifs <;> [exact mul_nonneg zero_le_one (radScale_pos _ _).le; simp])]
                    exact mul_le_mul_of_nonneg_right (hclip_rX (c.1 0)) (abs_nonneg _)
                _ = (10 * P.L) ^ k * |inner ℝ u (c.1 0)| ^ k := by rw [one_mul, mul_pow])
        _ = (10 * P.L) ^ k * ∫ w, |inner ℝ u w| ^ k ∂stdGauss d := by
            rw [hpush (fun w => (10 * P.L) ^ k * |inner ℝ u w| ^ k)
              (measurable_const.mul ((continuous_abs.comp (innerSL ℝ u).continuous).measurable.pow_const k)),
              integral_const_mul]
        _ ≤ (10 * P.L) ^ k * ((Nat.factorial k : ℝ) * 16 ^ k) :=
            mul_le_mul_of_nonneg_left (stdGauss_moment_inner_le hu hk) (by positivity)
        _ = (Nat.factorial k : ℝ) * (160 * P.L) ^ k := by
            have h160 : (160 * P.L) ^ k = (10 * P.L) ^ k * 16 ^ k := by rw [← mul_pow]; congr 1; ring
            rw [h160]; ring
    simpa [show 4 * (160 * P.L) = 640 * P.L by ring] using
      centered_step_moment_le hp_meas hp_bd hX_meas (by positivity : 0 ≤ 160 * P.L) hX_bd hk hmom
  · -- (2) Quadratic:
    have hX_meas : Measurable (fun q : StepCoin d × Bool =>
        (if ‖q.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (q.1.1 0)) * (if q.2 then 1 else 0) * ((inner ℝ u (q.1.1 0)) ^ 2 - 1)) :=
      ((hclip_meas.comp measurable_fst).mul hbit_meas).mul
        ((((innerSL ℝ u).continuous.pow 2).sub continuous_const).measurable.comp (hW_meas.comp measurable_fst))
    have hX_bd : ∀ (c : StepCoin d) (bit : Bool), |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if bit then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)| ≤
        50 * (d : ℝ) * P.L ^ 3 := fun c bit => by
      by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
      · have h1 := radScale_le_ten_L_of_clip P hact hp hw
        have h2 : |(inner ℝ u (c.1 0)) ^ 2 - 1| ≤ 5 * (d : ℝ) * P.L ^ 2 := by
          have h3 : (inner ℝ u (c.1 0)) ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
            rw [← sq_abs]
            calc |inner ℝ u (c.1 0)| ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 :=
                  pow_le_pow_left₀ (abs_nonneg _) (by have := abs_real_inner_le_norm u (c.1 0); nlinarith [norm_nonneg (c.1 0)]) 2
              _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt hd_pos.le]; ring
          have hdL : (1 : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by nlinarith [P.d_ge_one, P.L_ge_one]
          rw [abs_le]; constructor <;> nlinarith [sq_nonneg (inner ℝ u (c.1 0))]
        cases bit
        · simp [hw]; positivity
        · simp only [hw, ↓reduceIte, one_mul, mul_one]
          rw [abs_mul, abs_of_pos (radScale_pos _ _)]
          calc radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * |(inner ℝ u (c.1 0)) ^ 2 - 1|
              ≤ (10 * P.L) * (5 * (d : ℝ) * P.L ^ 2) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
            _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
      · simp [hw]; positivity
    have hmom : ∫ c, (p c * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)| ^ k +
        (1 - p c) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * ((inner ℝ u (c.1 0)) ^ 2 - 1)| ^ k) ∂stepCoinLaw d ≤
        (Nat.factorial k : ℝ) * (160 * P.L) ^ k := by
      have hF_meas : Measurable (fun w : EuclideanSpace ℝ (Fin d) => |(inner ℝ u w) ^ 2 - 1| ^ k) := by
        have hc : Continuous (fun w : EuclideanSpace ℝ (Fin d) => |(inner ℝ u w) ^ 2 - 1| ^ k) :=
          (continuous_abs.comp (((innerSL ℝ u).continuous.pow 2).sub continuous_const)).pow k
        exact hc.measurable
      have hdom : Integrable (fun c : StepCoin d => (10 * P.L) ^ k * |(inner ℝ u (c.1 0)) ^ 2 - 1| ^ k) (stepCoinLaw d) := by
        have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (10 * P.L) ^ k * |(inner ℝ u w) ^ 2 - 1| ^ k) (stdGauss d) :=
          (Integrable.mono' (integrable_pow_one_add_norm d (2 * k))
            hF_meas.aestronglyMeasurable
            (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) k), pow_mul]
              refine pow_le_pow_left₀ (abs_nonneg _) ?_ k
              have hsq : (inner ℝ u w) ^ 2 ≤ ‖w‖ ^ 2 := by
                rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (by have := abs_real_inner_le_norm u w; nlinarith [norm_nonneg w]) 2
              rw [abs_le]; constructor <;> nlinarith [sq_nonneg (inner ℝ u w), norm_nonneg w])).const_mul _
        exact hW_mp.integrable_comp_of_integrable h1
      calc _ ≤ ∫ c, (10 * P.L) ^ k * |(inner ℝ u (c.1 0)) ^ 2 - 1| ^ k ∂stepCoinLaw d :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun c => by
              have hc := hp_bd c; have h1p : 0 ≤ 1 - p c := (by linarith); exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k)) (mul_nonneg h1p (pow_nonneg (abs_nonneg _) k))) hdom (Filter.Eventually.of_forall fun c => by
              have hc := hp_bd c
              simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, abs_zero, zero_pow (by omega : k ≠ 0), add_zero]
              calc p c * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * ((inner ℝ u (c.1 0)) ^ 2 - 1)| ^ k
                  ≤ 1 * ((10 * P.L) * |(inner ℝ u (c.1 0)) ^ 2 - 1|) ^ k := by
                    refine mul_le_mul hc.2 (pow_le_pow_left₀ (abs_nonneg _) ?_ k) (pow_nonneg (abs_nonneg _) k) zero_le_one
                    rw [abs_mul, abs_of_nonneg (by split_ifs <;> [exact mul_nonneg zero_le_one (radScale_pos _ _).le; simp])]
                    exact mul_le_mul_of_nonneg_right (hclip_rX (c.1 0)) (abs_nonneg _)
                _ = (10 * P.L) ^ k * |(inner ℝ u (c.1 0)) ^ 2 - 1| ^ k := by rw [one_mul, mul_pow])
        _ = (10 * P.L) ^ k * ∫ w, |(inner ℝ u w) ^ 2 - 1| ^ k ∂stdGauss d := by
            rw [hpush (fun w => (10 * P.L) ^ k * |(inner ℝ u w) ^ 2 - 1| ^ k)
              (measurable_const.mul hF_meas), integral_const_mul]
        _ ≤ (10 * P.L) ^ k * ((Nat.factorial k : ℝ) * 16 ^ k) :=
            mul_le_mul_of_nonneg_left (stdGauss_moment_inner_sq_sub_one_le hu hk) (by positivity)
        _ = (Nat.factorial k : ℝ) * (160 * P.L) ^ k := by
            have h160 : (160 * P.L) ^ k = (10 * P.L) ^ k * 16 ^ k := by rw [← mul_pow]; congr 1; ring
            rw [h160]; ring
    simpa [show 4 * (160 * P.L) = 640 * P.L by ring] using
      centered_step_moment_le hp_meas hp_bd hX_meas (by positivity : 0 ≤ 160 * P.L) hX_bd hk hmom
  · -- (3) Trace (`‖W‖^2 - d = ∑ i, (W_i^2 - 1)` via convexity `|∑_{i<d} Z_i|^k ≤ d^{k-1} ∑_{i<d} |Z_i|^k`!):
    have hX_meas : Measurable (fun q : StepCoin d × Bool =>
        (if ‖q.1.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (q.1.1 0)) * (if q.2 then 1 else 0) * (‖q.1.1 0‖ ^ 2 - (d : ℝ))) :=
      ((hclip_meas.comp measurable_fst).mul hbit_meas).mul
        (((continuous_norm.pow 2).sub continuous_const).measurable.comp (hW_meas.comp measurable_fst))
    have hX_bd : ∀ (c : StepCoin d) (bit : Bool), |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
        radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if bit then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))| ≤
        50 * (d : ℝ) * P.L ^ 3 := fun c bit => by
      by_cases hw : ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L
      · have h1 := radScale_le_ten_L_of_clip P hact hp hw
        have h2 : |‖c.1 0‖ ^ 2 - (d : ℝ)| ≤ 5 * (d : ℝ) * P.L ^ 2 := by
          have h3 : ‖c.1 0‖ ^ 2 ≤ 4 * (d : ℝ) * P.L ^ 2 := by
            calc ‖c.1 0‖ ^ 2 ≤ (2 * Real.sqrt d * P.L) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hw 2
              _ = 4 * (d : ℝ) * P.L ^ 2 := by rw [mul_pow, mul_pow, Real.sq_sqrt hd_pos.le]; ring
          have hL2 : (1 : ℝ) ≤ P.L ^ 2 := one_le_pow₀ P.L_ge_one
          have hdL : (d : ℝ) ≤ (d : ℝ) * P.L ^ 2 := by nlinarith
          rw [abs_le]; constructor <;> nlinarith [sq_nonneg ‖c.1 0‖]
        cases bit
        · simp [hw]; positivity
        · simp only [hw, ↓reduceIte, one_mul, mul_one]
          rw [abs_mul, abs_of_pos (radScale_pos _ _)]
          calc radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * |‖c.1 0‖ ^ 2 - (d : ℝ)|
              ≤ (10 * P.L) * (5 * (d : ℝ) * P.L ^ 2) := mul_le_mul h1 h2 (abs_nonneg _) (by positivity)
            _ = 50 * (d : ℝ) * P.L ^ 3 := by ring
      · simp [hw]; positivity
    have htr_pt : ∀ w : EuclideanSpace ℝ (Fin d),
        |‖w‖ ^ 2 - (d : ℝ)| ^ k ≤ (d : ℝ) ^ (k - 1) * ∑ i : Fin d, |w i ^ 2 - 1| ^ k := fun w => by
      have hdecomp : ‖w‖ ^ 2 - (d : ℝ) = ∑ i : Fin d, (w i ^ 2 - 1) := by
        rw [EuclideanSpace.norm_sq_eq, Finset.sum_sub_distrib]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
        congr 1; exact Finset.sum_congr rfl fun i _ => by rw [Real.norm_eq_abs, sq_abs]
      rw [hdecomp]
      have habs : |∑ i : Fin d, (w i ^ 2 - 1)| ≤ ∑ i : Fin d, |w i ^ 2 - 1| := Finset.abs_sum_le_sum_abs _ _
      have hjens := (convexOn_pow k).map_sum_le (t := Finset.univ)
        (w := fun _ : Fin d => (d : ℝ)⁻¹) (p := fun i : Fin d => |w i ^ 2 - 1|)
        (fun _ _ => inv_nonneg.mpr hd_pos.le)
        (by simp [mul_inv_cancel₀ hd_pos.ne'])
        (fun _ _ => Set.mem_Ici.mpr (abs_nonneg _))
      simp only [smul_eq_mul, ← Finset.mul_sum] at hjens
      have h1 : ((d : ℝ)⁻¹ * ∑ i : Fin d, |w i ^ 2 - 1|) ^ k =
          (d : ℝ)⁻¹ ^ k * (∑ i : Fin d, |w i ^ 2 - 1|) ^ k := mul_pow _ _ _
      rw [h1] at hjens
      have hmul := mul_le_mul_of_nonneg_left hjens (pow_nonneg hd_pos.le k)
      have hL : (d : ℝ) ^ k * ((d : ℝ)⁻¹ ^ k * (∑ i : Fin d, |w i ^ 2 - 1|) ^ k) =
          (∑ i : Fin d, |w i ^ 2 - 1|) ^ k := by
        rw [← mul_assoc, ← mul_pow, mul_inv_cancel₀ hd_pos.ne', one_pow, one_mul]
      have hR : (d : ℝ) ^ k * ((d : ℝ)⁻¹ * ∑ i : Fin d, |w i ^ 2 - 1| ^ k) =
          (d : ℝ) ^ (k - 1) * ∑ i : Fin d, |w i ^ 2 - 1| ^ k := by
        rw [← mul_assoc]
        congr 1
        obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ k by omega)
        rw [add_comm 1 m, Nat.add_sub_cancel, pow_succ]
        field_simp [hd_pos.ne']
      rw [hL, hR] at hmul
      exact le_trans (pow_le_pow_left₀ (abs_nonneg _) habs k) hmul
    have hint_wi : ∀ i : Fin d, Integrable (fun w : EuclideanSpace ℝ (Fin d) => |w i ^ 2 - 1| ^ k) (stdGauss d) := fun i =>
      Integrable.mono' (integrable_pow_one_add_norm d (2 * k))
        ((continuous_abs.comp (((EuclideanSpace.proj i).continuous.pow 2).sub continuous_const)).measurable.pow_const k).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) k), pow_mul]
          refine pow_le_pow_left₀ (abs_nonneg _) ?_ k
          have h1 : w i ^ 2 ≤ ‖w‖ ^ 2 := by
            rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (PiLp.norm_apply_le w i) 2
          rw [abs_le]; constructor <;> nlinarith [sq_nonneg (w i), norm_nonneg w])
    have htr_int : ∫ w, |‖w‖ ^ 2 - (d : ℝ)| ^ k ∂stdGauss d ≤ (Nat.factorial k : ℝ) * (16 * (d : ℝ)) ^ k := by
      calc ∫ w, |‖w‖ ^ 2 - (d : ℝ)| ^ k ∂stdGauss d
          ≤ ∫ w, (d : ℝ) ^ (k - 1) * ∑ i : Fin d, |w i ^ 2 - 1| ^ k ∂stdGauss d :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun _ => pow_nonneg (abs_nonneg _) k)
              ((integrable_finsetSum Finset.univ fun i _ => hint_wi i).const_mul _)
              (Filter.Eventually.of_forall htr_pt)
        _ = (d : ℝ) ^ (k - 1) * ∑ i : Fin d, ∫ w, |w i ^ 2 - 1| ^ k ∂stdGauss d := by
            rw [integral_const_mul, integral_finsetSum Finset.univ fun i _ => hint_wi i]
        _ ≤ (d : ℝ) ^ (k - 1) * ∑ _i : Fin d, ((Nat.factorial k : ℝ) * 16 ^ k) :=
            mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun i _ => by
              have h1 := stdGauss_moment_inner_sq_sub_one_le (u := EuclideanSpace.single i (1 : ℝ)) (by simp) hk
              simpa [EuclideanSpace.inner_single_left] using h1) (by positivity)
        _ = (Nat.factorial k : ℝ) * (16 * (d : ℝ)) ^ k := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
            rw [mul_pow]
            obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le (show 1 ≤ k by omega)
            rw [add_comm 1 m, Nat.add_sub_cancel, pow_succ]; ring
    have hmom : ∫ c, (p c * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if true then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))| ^ k +
        (1 - p c) * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
          radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (if false then 1 else 0) * (‖c.1 0‖ ^ 2 - (d : ℝ))| ^ k) ∂stepCoinLaw d ≤
        (Nat.factorial k : ℝ) * (160 * (d : ℝ) * P.L) ^ k := by
      have hdom : Integrable (fun c : StepCoin d => (10 * P.L) ^ k * |‖c.1 0‖ ^ 2 - (d : ℝ)| ^ k) (stepCoinLaw d) := by
        have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => (10 * P.L) ^ k * |‖w‖ ^ 2 - (d : ℝ)| ^ k) (stdGauss d) :=
          (Integrable.mono' ((integrable_finsetSum Finset.univ fun i _ => hint_wi i).const_mul ((d : ℝ) ^ (k - 1)))
            ((continuous_abs.comp ((continuous_norm.pow 2).sub continuous_const)).measurable.pow_const k).aestronglyMeasurable
            (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs, abs_of_nonneg (pow_nonneg (abs_nonneg _) k)]
              exact htr_pt w)).const_mul _
        exact hW_mp.integrable_comp_of_integrable h1
      calc _ ≤ ∫ c, (10 * P.L) ^ k * |‖c.1 0‖ ^ 2 - (d : ℝ)| ^ k ∂stepCoinLaw d :=
            integral_mono_of_nonneg (Filter.Eventually.of_forall fun c => by
              have hc := hp_bd c; have h1p : 0 ≤ 1 - p c := (by linarith); exact add_nonneg (mul_nonneg hc.1 (pow_nonneg (abs_nonneg _) k)) (mul_nonneg h1p (pow_nonneg (abs_nonneg _) k))) hdom (Filter.Eventually.of_forall fun c => by
              have hc := hp_bd c
              simp only [↓reduceIte, Bool.false_eq_true, mul_one, mul_zero, zero_mul, abs_zero, zero_pow (by omega : k ≠ 0), add_zero]
              calc p c * |(if ‖c.1 0‖ ≤ 2 * Real.sqrt d * P.L then (1 : ℝ) else 0) *
                      radScale P.G (μ + matApply (matSqrtSafe Q)⁻¹ (c.1 0)) * (‖c.1 0‖ ^ 2 - (d : ℝ))| ^ k
                  ≤ 1 * ((10 * P.L) * |‖c.1 0‖ ^ 2 - (d : ℝ)|) ^ k := by
                    refine mul_le_mul hc.2 (pow_le_pow_left₀ (abs_nonneg _) ?_ k) (pow_nonneg (abs_nonneg _) k) zero_le_one
                    rw [abs_mul, abs_of_nonneg (by split_ifs <;> [exact mul_nonneg zero_le_one (radScale_pos _ _).le; simp])]
                    exact mul_le_mul_of_nonneg_right (hclip_rX (c.1 0)) (abs_nonneg _)
                _ = (10 * P.L) ^ k * |‖c.1 0‖ ^ 2 - (d : ℝ)| ^ k := by rw [one_mul, mul_pow])
        _ = (10 * P.L) ^ k * ∫ w, |‖w‖ ^ 2 - (d : ℝ)| ^ k ∂stdGauss d := by
            rw [hpush (fun w => (10 * P.L) ^ k * |‖w‖ ^ 2 - (d : ℝ)| ^ k)
              (measurable_const.mul ((continuous_abs.comp ((continuous_norm.pow 2).sub continuous_const)).measurable.pow_const k)),
              integral_const_mul]
        _ ≤ (10 * P.L) ^ k * ((Nat.factorial k : ℝ) * (16 * (d : ℝ)) ^ k) :=
            mul_le_mul_of_nonneg_left htr_int (by positivity)
        _ = (Nat.factorial k : ℝ) * (160 * (d : ℝ) * P.L) ^ k := by
            have h160 : (160 * (d : ℝ) * P.L) ^ k = (10 * P.L) ^ k * (16 * (d : ℝ)) ^ k := by
              rw [← mul_pow]; congr 1; ring
            rw [h160]; ring
    simpa [show 4 * (160 * (d : ℝ) * P.L) = 640 * (d : ℝ) * P.L by ring] using
      centered_step_moment_le hp_meas hp_bd hX_meas (by positivity : 0 ≤ 160 * (d : ℝ) * P.L) hX_bd hk hmom

end StepwiseBounds

end ML2BCO
