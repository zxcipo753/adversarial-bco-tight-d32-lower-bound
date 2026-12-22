module

public import ML2BCOLean.GaussianTools
public import ML2BCOLean.MatrixTools
public import ML2BCOLean.OUTransport

/-!
# Section 7.2 & 7.3a: Smooth Potential `J`, Gibbs Measure `Π_y`, Pure Langevin Bias, and Convexity of `J`

Formalizes `main.tex` lines 1496–1618 (`eq:free`, `eq:entropy`, `eq:bias`, and convexity of `J`):
1. For any nonnegative convex `C^{1,1}` objective `H₁` (`SmoothConvexObj H₁ gH₁ L₁ L₂`):
   - `potZ`, `potJ`, `gibbsMean`, `potV`, `potVGrad`,
   - Exact gradient `∇ J(y) = y - x̄_y` (`hasFDerivAt_potJ`),
   - Upper quadratic smoothness `J(y + u) ≤ J(y) + ⟨∇ J(y), u⟩ + ‖u‖² / 2` (`potJ_quad_upper`),
   - Entropy lower bound `V_y(x̄_y) ≤ J(y)` (`potJ_entropy_lower`, `eq:entropy`), hence `‖∇ J(y)‖² ≤ 2 J(y)`,
   - Small-noise upper bound `J(y) ≤ H₁(y) + θ d L + L₁ exp(-L) √(d θ)` (`potJ_le_obj_add`).
2. Baillon–Haddad co-coercivity of `H₁` and `V_y`, `(1 - t)`-contraction of `T_t(x) = x - t ∇ V_y(x)`
   for `0 < t ≤ 1 / (4 M)` (`M = 1 + L₂`), and existence/uniqueness of `x† = argmin V_y`.
3. Pure Gaussian Langevin chain `langChain`, stationary mean `langStatMean`, finite-horizon synchronous
   dyadic halving coupling with summation-by-parts bound `‖langStatMean t - langStatMean (t/2)‖ ≤ 3 √(t M θ d)`,
   Metropolis–Hastings 1-step reversibility defect `O_{d,M,θ,y}(t^{3/2})` identifying `lim_{t ↓ 0} langStatMean t = x̄_y`,
   proving `eq:bias` (`‖langStatMean t - x̄_y‖ ≤ 12 √(t M θ d)`) AND `ConvexOn ℝ Set.univ (potJ H₁ θ)`.
-/

@[expose] public section

open MeasureTheory ProbabilityTheory Filter Topology Set
open scoped BigOperators RealInnerProductSpace ENNReal NNReal

namespace ML2BCO

/-! ### Part 1: Smooth Convex Objective Bundle and Free Energy `J` (`eq:free`, `eq:entropy`) -/

section SmoothPotential

variable {d : ℕ}

/-- Internal Section 7.2–7.3 regularity bundle for a nonnegative convex `C^{1,1}` function `H₁`
(instantiated with `cutoffH1 P f m A` from `CutoffFunction.lean`). -/
structure SmoothConvexObj {d : ℕ} (H₁ : EuclideanSpace ℝ (Fin d) → ℝ)
    (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)) (L₁ L₂ : ℝ) : Prop where
  hL₁ : 0 ≤ L₁
  hL₂ : 0 ≤ L₂
  nonneg : ∀ x, 0 ≤ H₁ x
  hasFDeriv : ∀ x, HasFDerivAt H₁ (innerSL ℝ (gH₁ x)) x
  convex : ConvexOn ℝ Set.univ H₁
  grad_bound : ∀ x, ‖gH₁ x‖ ≤ L₁
  grad_lip : ∀ x₁ x₂, ‖gH₁ x₁ - gH₁ x₂‖ ≤ L₂ * ‖x₁ - x₂‖

lemma SmoothConvexObj.continuous {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) : Continuous H₁ :=
  continuous_iff_continuousAt.mpr fun x => (hObj.hasFDeriv x).continuousAt

lemma SmoothConvexObj.continuous_grad {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) : Continuous gH₁ := by
  rw [Metric.continuous_iff]; intro x ε hε
  have hL₂ := hObj.hL₂
  refine ⟨ε / (L₂ + 1), by positivity, fun y hy => ?_⟩
  rw [dist_eq_norm] at hy ⊢
  calc ‖gH₁ y - gH₁ x‖ ≤ L₂ * ‖y - x‖ := hObj.grad_lip y x
    _ ≤ (L₂ + 1) * ‖y - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
    _ < (L₂ + 1) * (ε / (L₂ + 1)) := mul_lt_mul_of_pos_left hy (by positivity)
    _ = ε := mul_div_cancel₀ ε (by positivity)

lemma SmoothConvexObj.lipschitz {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (x y : EuclideanSpace ℝ (Fin d)) :
    |H₁ y - H₁ x| ≤ L₁ * ‖y - x‖ := by
  let φ : ℝ → ℝ := fun t => H₁ (x + t • (y - x))
  have hφ_d : ∀ t, HasDerivAt φ (inner ℝ (gH₁ (x + t • (y - x))) (y - x)) t := fun t => by
    have hl : HasDerivAt (fun r : ℝ => x + r • (y - x)) (y - x) t := by
      simpa [one_smul] using ((hasDerivAt_id t).smul_const (y - x)).const_add x
    exact ((hObj.hasFDeriv _).comp_hasDerivAt t hl).congr_deriv (by rw [innerSL_apply_apply])
  obtain ⟨c, _, hs⟩ := exists_hasDerivAt_eq_slope φ _ zero_lt_one
    (fun t _ => (hφ_d t).continuousAt.continuousWithinAt) (fun t _ => hφ_d t)
  rw [sub_zero, div_one] at hs
  have hd : H₁ y - H₁ x = inner ℝ (gH₁ (x + c • (y - x))) (y - x) := by
    have h0 : φ 0 = H₁ x := by simp [φ]
    have h1 : φ 1 = H₁ y := by simp [φ]
    linarith
  rw [hd]
  exact le_trans (abs_real_inner_le_norm _ _) (mul_le_mul_of_nonneg_right (hObj.grad_bound _) (norm_nonneg _))

lemma SmoothConvexObj.subgrad {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (x y : EuclideanSpace ℝ (Fin d)) :
    H₁ x + inner ℝ (gH₁ x) (y - x) ≤ H₁ y := by
  let φ : ℝ → ℝ := fun t => H₁ (x + t • (y - x))
  have hφ0 : HasDerivAt φ (inner ℝ (gH₁ x) (y - x)) 0 := by
    have hl : HasDerivAt (fun r : ℝ => x + r • (y - x)) (y - x) 0 := by
      simpa [one_smul] using ((hasDerivAt_id (0 : ℝ)).smul_const (y - x)).const_add x
    have hf' : HasFDerivAt H₁ (innerSL ℝ (gH₁ x)) ((fun r : ℝ => x + r • (y - x)) 0) := by
      simpa using hObj.hasFDeriv x
    exact (hf'.comp_hasDerivAt 0 hl).congr_deriv (by rw [innerSL_apply_apply])
  have htend : Tendsto (fun t : ℝ => (φ t - φ 0) / t) (nhdsWithin 0 (Set.Ioi 0))
      (nhds (inner ℝ (gH₁ x) (y - x))) :=
    hφ0.tendsto_slope_zero_right.congr' (Filter.Eventually.of_forall fun t => by
      simp [smul_eq_mul, div_eq_inv_mul])
  have hle : inner ℝ (gH₁ x) (y - x) ≤ H₁ y - H₁ x := by
    refine le_of_tendsto htend ?_
    filter_upwards [Ioo_mem_nhdsGT zero_lt_one] with t ht
    have hcv := hObj.convex.2 (Set.mem_univ x) (Set.mem_univ y) (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
    simp only [smul_eq_mul] at hcv
    have hpt : (1 - t) • x + t • y = x + t • (y - x) := by module
    rw [hpt] at hcv
    have h0 : φ 0 = H₁ x := by simp [φ]
    rw [div_le_iff₀ ht.1, h0]; nlinarith
  linarith

lemma SmoothConvexObj.upper_quad {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (x y : EuclideanSpace ℝ (Fin d)) :
    H₁ y ≤ H₁ x + inner ℝ (gH₁ x) (y - x) + (L₂ / 2) * ‖y - x‖ ^ 2 := by
  let φ : ℝ → ℝ := fun t => H₁ (x + t • (y - x)) - H₁ x - t * inner ℝ (gH₁ x) (y - x)
  have hφ_d : ∀ t, HasDerivAt φ (inner ℝ (gH₁ (x + t • (y - x)) - gH₁ x) (y - x)) t := fun t => by
    have hl : HasDerivAt (fun r : ℝ => x + r • (y - x)) (y - x) t := by
      simpa [one_smul] using ((hasDerivAt_id t).smul_const (y - x)).const_add x
    have h1 := ((hObj.hasFDeriv _).comp_hasDerivAt t hl).sub (hasDerivAt_const t (H₁ x))
    have h2 := h1.sub ((hasDerivAt_id t).mul_const (inner ℝ (gH₁ x) (y - x)))
    exact h2.congr_deriv (by simp only [innerSL_apply_apply, sub_zero, one_mul, inner_sub_left])
  have hcont : Continuous (fun t : ℝ => inner ℝ (gH₁ (x + t • (y - x)) - gH₁ x) (y - x)) :=
    ((hObj.continuous_grad.comp (continuous_const.add (continuous_id.smul continuous_const))).sub
      continuous_const).inner continuous_const
  have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hφ_d t) (hcont.intervalIntegrable 0 1)
  have h0 : φ 0 = 0 := by simp [φ]
  have h1 : φ 1 = H₁ y - H₁ x - inner ℝ (gH₁ x) (y - x) := by simp [φ]
  rw [h0, h1, sub_zero] at hftc
  have hbound : ∫ t in (0 : ℝ)..1, inner ℝ (gH₁ (x + t • (y - x)) - gH₁ x) (y - x) ≤
      ∫ t in (0 : ℝ)..1, (L₂ * ‖y - x‖ ^ 2) * t := by
    refine intervalIntegral.integral_mono_on zero_le_one (hcont.intervalIntegrable 0 1)
      ((continuous_const.mul continuous_id).intervalIntegrable 0 1) fun t ht => ?_
    calc inner ℝ (gH₁ (x + t • (y - x)) - gH₁ x) (y - x)
        ≤ |inner ℝ (gH₁ (x + t • (y - x)) - gH₁ x) (y - x)| := le_abs_self _
      _ ≤ ‖gH₁ (x + t • (y - x)) - gH₁ x‖ * ‖y - x‖ := abs_real_inner_le_norm _ _
      _ ≤ (L₂ * ‖(x + t • (y - x)) - x‖) * ‖y - x‖ :=
            mul_le_mul_of_nonneg_right (hObj.grad_lip _ _) (norm_nonneg _)
      _ = (L₂ * ‖y - x‖ ^ 2) * t := by
            rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg ht.1]; ring
  have hrhs : ∫ t in (0 : ℝ)..1, (L₂ * ‖y - x‖ ^ 2) * t = (L₂ / 2) * ‖y - x‖ ^ 2 := by
    rw [intervalIntegral.integral_const_mul, integral_id]; norm_num; ring
  linarith only [hftc, hbound, hrhs]

/-- Quadratic-regularized potential `V_y(x) = H₁(x) + (1/2) ‖x - y‖²`. -/
noncomputable def potV (H₁ : EuclideanSpace ℝ (Fin d) → ℝ)
    (y x : EuclideanSpace ℝ (Fin d)) : ℝ :=
  H₁ x + (1 / 2 : ℝ) * ‖x - y‖ ^ 2

/-- Gradient `∇ V_y(x) = ∇ H₁(x) + (x - y)`. -/
noncomputable def potVGrad (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (y x : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  gH₁ x + (x - y)

/-- Partition function `Z_θ(y) = E_{W ~ N(0, I)}[exp(-H₁(y + √θ W) / θ)]`. -/
noncomputable def potZ (H₁ : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ)
    (y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) ∂stdGauss d

/-- Smooth free-energy potential `J(y) = -θ log Z_θ(y)` (`main.tex` line 1500). -/
noncomputable def potJ (H₁ : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ)
    (y : EuclideanSpace ℝ (Fin d)) : ℝ :=
  -θ * Real.log (potZ H₁ θ y)

/-- Gibbs mean `x̄_y = E_{Π_y}[X]` (`main.tex` line 1504). -/
noncomputable def gibbsMean (H₁ : EuclideanSpace ℝ (Fin d) → ℝ) (θ : ℝ)
    (y : EuclideanSpace ℝ (Fin d)) : EuclideanSpace ℝ (Fin d) :=
  (potZ H₁ θ y)⁻¹ •
    ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • (y + Real.sqrt θ • w) ∂stdGauss d

lemma potZ_pos_and_le_one {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    0 < potZ H₁ θ y ∧ potZ H₁ θ y ≤ 1 := by
  have hcont : Continuous (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ)) :=
    Real.continuous_exp.comp (((hObj.continuous.comp
      (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)
  have hbd1 : ∀ w, 0 < Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) ∧
      Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) ≤ 1 := fun w =>
    ⟨Real.exp_pos _, Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)⟩
  have hint : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ)) (stdGauss d) :=
    Integrable.of_bound hcont.aestronglyMeasurable 1 (Filter.Eventually.of_forall fun w => by
      rw [Real.norm_eq_abs, abs_of_pos (hbd1 w).1]; exact (hbd1 w).2)
  -- Lower bound by Jensen: `exp(-H₁(y)/θ - (L₁ √θ / θ) ‖w‖) ≤ exp(-H₁(y + √θ w)/θ)`!
  have hlow : ∀ w, Real.exp (-(H₁ y / θ + L₁ * Real.sqrt θ / θ * ‖w‖)) ≤
      Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) := fun w => by
    refine Real.exp_le_exp.mpr ?_
    have hlip := (abs_le.mp (hObj.lipschitz y (y + Real.sqrt θ • w))).2
    rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg θ)] at hlip
    have h1 : H₁ (y + Real.sqrt θ • w) ≤ H₁ y + L₁ * (Real.sqrt θ * ‖w‖) := by linarith
    have h2 := div_le_div_of_nonneg_right h1 hθ.le
    have heq : (H₁ y + L₁ * (Real.sqrt θ * ‖w‖)) / θ = H₁ y / θ + L₁ * Real.sqrt θ / θ * ‖w‖ := by ring
    rw [neg_div, neg_le_neg_iff]
    linarith
  -- Even simpler lower bound using `‖w‖ ≤ 1`: `P(‖w‖ ≤ 1) > 0`? Or `exp(E[log])` via `Real.add_one_le_exp`!
  -- Actually `∫ f dγ > 0` by `integral_pos_iff_support_of_nonneg` or direct Jensen with `Real.add_one_le_exp`!
  have hpos : 0 < potZ H₁ θ y := by
    let ψ : EuclideanSpace ℝ (Fin d) → ℝ := fun w => -(H₁ y / θ + L₁ * Real.sqrt θ / θ * ‖w‖)
    have hψ_int : Integrable ψ (stdGauss d) :=
      ((integrable_const _).add (((stdGauss_integrable_norm_pow d 1).congr
        (Filter.Eventually.of_forall fun w => by simp)).const_mul _)).neg
    set m0 := ∫ w, ψ w ∂stdGauss d
    have hjens : Real.exp m0 ≤ potZ H₁ θ y := by
      have hpt : ∀ w, Real.exp m0 * (1 + (ψ w - m0)) ≤ Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) := fun w => by
        calc Real.exp m0 * (1 + (ψ w - m0)) ≤ Real.exp m0 * Real.exp (ψ w - m0) :=
              mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (ψ w - m0)]) (Real.exp_pos _).le
          _ = Real.exp (ψ w) := by rw [← Real.exp_add]; congr 1; ring
          _ ≤ Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) := hlow w
      have hsub_int : Integrable (fun w => ψ w - m0) (stdGauss d) := hψ_int.sub (integrable_const m0)
      have hadd_int : Integrable (fun w => 1 + (ψ w - m0)) (stdGauss d) := (integrable_const (1 : ℝ)).add hsub_int
      have hmono := integral_mono (hadd_int.const_mul (Real.exp m0)) hint hpt
      rw [integral_const_mul, integral_add (integrable_const (1 : ℝ)) hsub_int,
        integral_sub hψ_int (integrable_const m0), integral_const, integral_const, probReal_univ, one_smul, one_smul] at hmono
      have : m0 - m0 = 0 := sub_self m0
      change Real.exp m0 * (1 + (m0 - m0)) ≤ potZ H₁ θ y at hmono
      linarith only [hmono, this]
    exact lt_of_lt_of_le (Real.exp_pos m0) hjens
  have hle1 : potZ H₁ θ y ≤ 1 := by
    calc potZ H₁ θ y ≤ ∫ _w, (1 : ℝ) ∂stdGauss d := integral_mono hint (integrable_const 1) fun w => (hbd1 w).2
      _ = 1 := by simp
  exact ⟨hpos, hle1⟩

lemma potJ_nonneg {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    0 ≤ potJ H₁ θ y := by
  have ⟨hp, h1⟩ := potZ_pos_and_le_one hObj hθ y
  unfold potJ
  have hlog : Real.log (potZ H₁ θ y) ≤ 0 := Real.log_nonpos hp.le h1
  nlinarith

/-- Exact gradient `∇ J(y) = y - x̄_y` (`eq:free` 1, via `hasFDerivAt_gaussSmooth`). -/
theorem hasFDerivAt_potJ {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (potJ H₁ θ) (innerSL ℝ (y - gibbsMean H₁ θ y)) y := by
  have hsq_pos : 0 < Real.sqrt θ := Real.sqrt_pos.mpr hθ
  let φ : EuclideanSpace ℝ (Fin d) → ℝ := fun u => Real.exp (-H₁ (Real.sqrt θ • u) / θ)
  have hφ_pg : HasPolyGrowth φ :=
    hasPolyGrowth_of_bounded (φ := φ)
      (Real.continuous_exp.comp (((hObj.continuous.comp (continuous_const_smul (Real.sqrt θ))).neg).div_const θ)).measurable
      (C := 1) zero_le_one fun u => by
        dsimp [φ]; rw [abs_of_pos (Real.exp_pos _)]
        exact Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (Real.sqrt θ • u)]) hθ.le)
  have hZ_eq : potZ H₁ θ = fun z => gaussSmooth φ ((Real.sqrt θ)⁻¹ • z) := funext fun z => by
    unfold potZ gaussSmooth; dsimp [φ]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [smul_add, smul_smul, mul_inv_cancel₀ hsq_pos.ne', one_smul]
  have hZ_fd : HasFDerivAt (potZ H₁ θ) ((Real.sqrt θ)⁻¹ • innerSL ℝ (gaussGrad φ ((Real.sqrt θ)⁻¹ • y))) y := by
    rw [hZ_eq]
    have hlin : HasFDerivAt (fun z : EuclideanSpace ℝ (Fin d) => (Real.sqrt θ)⁻¹ • z)
        ((Real.sqrt θ)⁻¹ • ContinuousLinearMap.id ℝ _) y :=
      ((Real.sqrt θ)⁻¹ • ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin d))).hasFDerivAt
    have hc := (hasFDerivAt_gaussSmooth hφ_pg ((Real.sqrt θ)⁻¹ • y)).comp y hlin
    refine hc.congr_fderiv ?_
    ext v; simp only [ContinuousLinearMap.comp_apply, smul_apply, ContinuousLinearMap.id_apply,
      innerSL_apply_apply, real_inner_smul_right, smul_eq_mul]
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  have hlog_fd := (Real.hasDerivAt_log hZp.ne').comp_hasFDerivAt y hZ_fd
  have hJ_fd := hlog_fd.const_mul (-θ)
  -- Identify `gaussGrad φ ((√θ)⁻¹ • y) = (Z / √θ) • (gibbsMean - y)`!
  have hgrad_id : (Real.sqrt θ)⁻¹ • gaussGrad φ ((Real.sqrt θ)⁻¹ • y) =
      (potZ H₁ θ y / θ) • (gibbsMean H₁ θ y - y) := by
    have he_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ)) (stdGauss d) :=
      Integrable.of_bound (Real.continuous_exp.comp (((hObj.continuous.comp
        (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).aestronglyMeasurable
        1 (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          exact Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
    have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
      (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
    have hew_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w) (stdGauss d) :=
      Integrable.mono' hn1
        ((Real.continuous_exp.comp (((hObj.continuous.comp
          (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).smul continuous_id).aestronglyMeasurable
        (Filter.Eventually.of_forall fun w => by
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          exact mul_le_of_le_one_left (norm_nonneg w)
            (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)))
    have hg_eq : gaussGrad φ ((Real.sqrt θ)⁻¹ • y) =
        ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w ∂stdGauss d := by
      unfold gaussGrad; dsimp [φ]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      dsimp only; rw [smul_add, smul_smul, mul_inv_cancel₀ hsq_pos.ne', one_smul]
    have hgibbs_sub : gibbsMean H₁ θ y - y =
        (potZ H₁ θ y)⁻¹ • (Real.sqrt θ • ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w ∂stdGauss d) := by
      unfold gibbsMean
      have hsp : (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • (y + Real.sqrt θ • w)) =
          fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • y +
            Real.sqrt θ • (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w) := funext fun w => by
        rw [smul_add, smul_comm]
      have hsm_ew : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          Real.sqrt θ • (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w)) (stdGauss d) :=
        hew_int.smul (Real.sqrt θ)
      rw [hsp, integral_add (he_int.smul_const y) hsm_ew,
        integral_smul_const, integral_smul, smul_add, smul_smul]
      change ((potZ H₁ θ y)⁻¹ * potZ H₁ θ y) • y + _ - y = _
      rw [inv_mul_cancel₀ hZp.ne', one_smul, add_sub_cancel_left]
    rw [hg_eq, hgibbs_sub, smul_smul, smul_smul]
    congr 1
    have hsq : Real.sqrt θ * Real.sqrt θ = θ := Real.mul_self_sqrt hθ.le
    field_simp [hZp.ne', hθ.ne', hsq_pos.ne']
    linarith [hsq]
  unfold potJ
  refine hJ_fd.congr_fderiv ?_
  ext v
  simp only [smul_apply, innerSL_apply_apply, smul_eq_mul]
  have hinner : (Real.sqrt θ)⁻¹ * inner ℝ (gaussGrad φ ((Real.sqrt θ)⁻¹ • y)) v =
      (potZ H₁ θ y / θ) * inner ℝ (gibbsMean H₁ θ y - y) v := by
    rw [← real_inner_smul_left, hgrad_id, real_inner_smul_left]
  have hneg : inner ℝ (y - gibbsMean H₁ θ y) v = -inner ℝ (gibbsMean H₁ θ y - y) v := by
    rw [← inner_neg_left, neg_sub]
  rw [hneg]
  have hrew : -θ * ((potZ H₁ θ y)⁻¹ * ((Real.sqrt θ)⁻¹ * inner ℝ (gaussGrad φ ((Real.sqrt θ)⁻¹ • y)) v)) =
      -θ * ((potZ H₁ θ y)⁻¹ * ((potZ H₁ θ y / θ) * inner ℝ (gibbsMean H₁ θ y - y) v)) := by rw [hinner]
  rw [hrew]
  field_simp [hZp.ne', hθ.ne']

/-- Upper quadratic inequality `J(y + u) ≤ J(y) + ⟨y - x̄_y, u⟩ + ‖u‖² / 2` (`eq:free` 2). -/
theorem potJ_quad_upper {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y u : EuclideanSpace ℝ (Fin d)) :
    potJ H₁ θ (y + u) ≤ potJ H₁ θ y + inner ℝ (y - gibbsMean H₁ θ y) u + (1 / 2 : ℝ) * ‖u‖ ^ 2 := by
  have hsq_pos : 0 < Real.sqrt θ := Real.sqrt_pos.mpr hθ
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  have hZpu := (potZ_pos_and_le_one hObj hθ (y + u)).1
  -- Change of variables `x = w + (√θ)⁻¹ u` in Lebesgue density of `stdGauss d`!
  set a : EuclideanSpace ℝ (Fin d) := (Real.sqrt θ)⁻¹ • u
  have hZ_shift : potZ H₁ θ (y + u) =
      Real.exp (-(1 / 2 : ℝ) * ‖u‖ ^ 2 / θ) *
        ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * Real.exp (inner ℝ u (Real.sqrt θ • w) / θ) ∂stdGauss d := by
    unfold potZ
    rw [integral_stdGauss_eq_volume, integral_stdGauss_eq_volume, ← integral_const_mul]
    simp only [smul_eq_mul]
    -- Translate `w ↦ w - a` in `volume`:
    have htr := MeasureTheory.integral_sub_right_eq_self (μ := volume)
      (fun w : EuclideanSpace ℝ (Fin d) =>
        stdGaussDensity d w * Real.exp (-H₁ (y + u + Real.sqrt θ • w) / θ)) a
    rw [← htr]
    refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only
    have hpt : y + u + Real.sqrt θ • (w - a) = y + Real.sqrt θ • w := by
      dsimp [a]; rw [smul_sub, smul_smul, mul_inv_cancel₀ hsq_pos.ne', one_smul]; abel
    rw [hpt]
    unfold stdGaussDensity
    have hnorm : ‖w - a‖ ^ 2 = ‖w‖ ^ 2 - 2 * inner ℝ a w + ‖a‖ ^ 2 := by
      rw [norm_sub_sq_real, real_inner_comm]
    have ha_norm : ‖a‖ ^ 2 = ‖u‖ ^ 2 / θ := by
      dsimp [a]; rw [norm_smul, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hsq_pos), mul_pow,
        inv_pow, Real.sq_sqrt hθ.le, div_eq_inv_mul]
    have ha_in : inner ℝ a w = inner ℝ u (Real.sqrt θ • w) / θ := by
      dsimp [a]; rw [real_inner_smul_left, real_inner_smul_right]
      field_simp [hsq_pos.ne', hθ.ne']
      rw [Real.sq_sqrt hθ.le]; ring
    rw [hnorm, ha_norm, ha_in]
    have hexp : Real.exp (-(‖w‖ ^ 2 - 2 * (inner ℝ u (Real.sqrt θ • w) / θ) + ‖u‖ ^ 2 / θ) / 2) =
        Real.exp (-(1 / 2 : ℝ) * ‖u‖ ^ 2 / θ) * (Real.exp (-‖w‖ ^ 2 / 2) * Real.exp (inner ℝ u (Real.sqrt θ • w) / θ)) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; ring
    rw [hexp]; ring
  -- Apply Jensen (`1 + (s - m) ≤ exp(s - m)`) to `E_{Π_y}[exp(⟨u, √θ w⟩ / θ)]`!
  set m : ℝ := inner ℝ u (gibbsMean H₁ θ y - y) / θ
  have he_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ)) (stdGauss d) :=
    Integrable.of_bound (Real.continuous_exp.comp (((hObj.continuous.comp
      (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).aestronglyMeasurable
      1 (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
        exact Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
  have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  have hew_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
      Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w) (stdGauss d) :=
    Integrable.mono' hn1
      ((Real.continuous_exp.comp (((hObj.continuous.comp
        (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).smul continuous_id).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
        exact mul_le_of_le_one_left (norm_nonneg w)
          (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)))
  have hmean_in : ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * (inner ℝ u (Real.sqrt θ • w) / θ) ∂stdGauss d =
      potZ H₁ θ y * m := by
    have hgibbs_sub : gibbsMean H₁ θ y - y =
        (potZ H₁ θ y)⁻¹ • (Real.sqrt θ • ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w ∂stdGauss d) := by
      unfold gibbsMean
      have hsp : (fun w : EuclideanSpace ℝ (Fin d) => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • (y + Real.sqrt θ • w)) =
          fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • y +
            Real.sqrt θ • (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w) := funext fun w => by
        rw [smul_add, smul_comm]
      have hsm_ew : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          Real.sqrt θ • (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w)) (stdGauss d) :=
        hew_int.smul (Real.sqrt θ)
      rw [hsp, integral_add (he_int.smul_const y) hsm_ew,
        integral_smul_const, integral_smul, smul_add, smul_smul]
      change ((potZ H₁ θ y)⁻¹ * potZ H₁ θ y) • y + _ - y = _
      rw [inv_mul_cancel₀ hZp.ne', one_smul, add_sub_cancel_left]
    have hcomm := ((innerSL ℝ u).integral_comp_comm hew_int).symm
    change inner ℝ u (∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w ∂stdGauss d) =
      ∫ w, inner ℝ u (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w) ∂stdGauss d at hcomm
    dsimp [m]; rw [hgibbs_sub, real_inner_smul_right, real_inner_smul_right, hcomm]
    have hrew : (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * (inner ℝ u (Real.sqrt θ • w) / θ)) =
        fun w => (Real.sqrt θ / θ) * inner ℝ u (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • w) := funext fun w => by
      rw [real_inner_smul_right, real_inner_smul_right]; ring
    rw [hrew, integral_const_mul]
    field_simp [hZp.ne', hθ.ne']
  have hprod_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) *
      Real.exp (inner ℝ u (Real.sqrt θ • w) / θ)) (stdGauss d) := by
    have hdom := stdGauss_integrable_exp_inner ((Real.sqrt θ / θ) • u)
    refine Integrable.mono' hdom
      ((Real.continuous_exp.comp (((hObj.continuous.comp
        (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).mul
        (Real.continuous_exp.comp ((((innerSL ℝ u).continuous.comp (continuous_const_smul (Real.sqrt θ))).div_const θ)))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_pos (mul_pos (Real.exp_pos _) (Real.exp_pos _))]
        have he1 : Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) ≤ 1 :=
          Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)
        have hin : inner ℝ ((Real.sqrt θ / θ) • u) w = inner ℝ u (Real.sqrt θ • w) / θ := by
          rw [real_inner_smul_left, real_inner_smul_right]; ring
        rw [hin]
        exact mul_le_of_le_one_left (Real.exp_pos _).le he1)
  have hjens_int : potZ H₁ θ y * Real.exp m ≤
      ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * Real.exp (inner ℝ u (Real.sqrt θ • w) / θ) ∂stdGauss d := by
    have hpt : ∀ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * (Real.exp m * (1 + (inner ℝ u (Real.sqrt θ • w) / θ - m))) ≤
        Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * Real.exp (inner ℝ u (Real.sqrt θ • w) / θ) := fun w => by
      refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos _).le
      calc Real.exp m * (1 + (inner ℝ u (Real.sqrt θ • w) / θ - m))
          ≤ Real.exp m * Real.exp (inner ℝ u (Real.sqrt θ • w) / θ - m) :=
            mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (inner ℝ u (Real.sqrt θ • w) / θ - m)]) (Real.exp_pos _).le
        _ = Real.exp (inner ℝ u (Real.sqrt θ • w) / θ) := by rw [← Real.exp_add]; congr 1; ring
    have hin_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * (inner ℝ u (Real.sqrt θ • w) / θ)) (stdGauss d) := by
      have h1 := ((innerSL ℝ u).integrable_comp hew_int).const_mul (Real.sqrt θ / θ)
      refine h1.congr (Filter.Eventually.of_forall fun w => ?_)
      simp only [innerSL_apply_apply, real_inner_smul_right]; ring
    have hl_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) *
        (Real.exp m * (1 + (inner ℝ u (Real.sqrt θ • w) / θ - m)))) (stdGauss d) := by
      have hrew : (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) *
          (Real.exp m * (1 + (inner ℝ u (Real.sqrt θ • w) / θ - m)))) =
          fun w => (Real.exp m * (1 - m)) * Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) +
            Real.exp m * (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * (inner ℝ u (Real.sqrt θ • w) / θ)) :=
        funext fun w => by ring
      rw [hrew]; exact (he_int.const_mul _).add (hin_int.const_mul _)
    have hmono := integral_mono hl_int hprod_int hpt
    have hL_eval : ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) *
        (Real.exp m * (1 + (inner ℝ u (Real.sqrt θ • w) / θ - m))) ∂stdGauss d = potZ H₁ θ y * Real.exp m := by
      have hrew : (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) *
          (Real.exp m * (1 + (inner ℝ u (Real.sqrt θ • w) / θ - m)))) =
          fun w => (Real.exp m * (1 - m)) * Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) +
            Real.exp m * (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) * (inner ℝ u (Real.sqrt θ • w) / θ)) :=
        funext fun w => by ring
      rw [hrew, integral_add (he_int.const_mul _) (hin_int.const_mul _), integral_const_mul, integral_const_mul,
        hmean_in]
      change Real.exp m * (1 - m) * potZ H₁ θ y + Real.exp m * (potZ H₁ θ y * m) = potZ H₁ θ y * Real.exp m
      ring
    rwa [hL_eval] at hmono
  have hZ_ge : Real.exp (-(1 / 2 : ℝ) * ‖u‖ ^ 2 / θ) * (potZ H₁ θ y * Real.exp m) ≤ potZ H₁ θ (y + u) := by
    rw [hZ_shift]; exact mul_le_mul_of_nonneg_left hjens_int (Real.exp_pos _).le
  have hlog := Real.log_le_log (by positivity) hZ_ge
  rw [Real.log_mul (Real.exp_pos _).ne' (by positivity), Real.log_mul hZp.ne' (Real.exp_pos _).ne',
    Real.log_exp, Real.log_exp] at hlog
  unfold potJ
  have hneg_in : inner ℝ (y - gibbsMean H₁ θ y) u = -inner ℝ u (gibbsMean H₁ θ y - y) := by
    rw [real_inner_comm, ← inner_neg_right, neg_sub]
  have hmul := mul_le_mul_of_nonneg_left hlog hθ.le
  have hcancel : θ * (-(1 / 2 : ℝ) * ‖u‖ ^ 2 / θ + (Real.log (potZ H₁ θ y) + m)) =
      -(1 / 2 : ℝ) * ‖u‖ ^ 2 + θ * Real.log (potZ H₁ θ y) + inner ℝ u (gibbsMean H₁ θ y - y) := by
    dsimp [m]; field_simp [hθ.ne']; ring
  linarith only [hmul, hcancel, hneg_in]

/-- Entropy lower bound `V_y(x̄_y) ≤ J(y)` (`eq:entropy`, `main.tex` line 1519). -/
theorem potJ_entropy_lower {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    potV H₁ y (gibbsMean H₁ θ y) ≤ potJ H₁ θ y := by
  have hsq_pos : 0 < Real.sqrt θ := Real.sqrt_pos.mpr hθ
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  set v := gibbsMean H₁ θ y
  set g : EuclideanSpace ℝ (Fin d) → ℝ := fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y
  set h : EuclideanSpace ℝ (Fin d) → ℝ := fun w =>
    Real.exp ((inner ℝ (v - y) (Real.sqrt θ • w) - (1 / 2 : ℝ) * ‖v - y‖ ^ 2) / θ)
  have hg_pos : ∀ w, 0 < g w := fun w => div_pos (Real.exp_pos _) hZp
  have hh_pos : ∀ w, 0 < h w := fun w => Real.exp_pos _
  -- Integrals of `g` and `h` are both `1`:
  have hg_int : Integrable g (stdGauss d) :=
    Integrable.of_bound ((Real.continuous_exp.comp (((hObj.continuous.comp
      (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).div_const _).aestronglyMeasurable
      (potZ H₁ θ y)⁻¹ (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_of_pos (hg_pos w)]
        exact div_le_div_of_nonneg_right
          (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)) hZp.le
          |>.trans (by rw [one_div]))
  have hg_one : ∫ w, g w ∂stdGauss d = 1 := by
    dsimp [g]; rw [integral_div]; exact div_self hZp.ne'
  have hh_eq : ∀ w, h w = Real.exp (-(1 / 2 : ℝ) * ‖v - y‖ ^ 2 / θ) *
      Real.exp (inner ℝ ((Real.sqrt θ / θ) • (v - y)) w) := fun w => by
    dsimp [h]; rw [← Real.exp_add, real_inner_smul_left, real_inner_smul_right]; congr 1; ring
  have hh_int : Integrable h (stdGauss d) :=
    ((stdGauss_integrable_exp_inner ((Real.sqrt θ / θ) • (v - y))).const_mul _).congr
      (Filter.Eventually.of_forall fun w => (hh_eq w).symm)
  have hh_one : ∫ w, h w ∂stdGauss d = 1 := by
    simp_rw [hh_eq]
    rw [integral_const_mul, stdGauss_integral_exp_inner, ← Real.exp_add]
    have hnorm : ‖(Real.sqrt θ / θ) • (v - y)‖ ^ 2 = ‖v - y‖ ^ 2 / θ := by
      rw [norm_smul, Real.norm_eq_abs, abs_of_pos (div_pos hsq_pos hθ), mul_pow, div_pow, Real.sq_sqrt hθ.le]
      field_simp [hθ.ne']
    rw [hnorm]
    have hz : -(1 / 2 : ℝ) * ‖v - y‖ ^ 2 / θ + ‖v - y‖ ^ 2 / θ / 2 = 0 := by ring
    rw [hz, Real.exp_zero]
  -- Pointwise KL inequality: `g - h ≤ g * (log g - log h)` (since `1 - s⁻¹ ≤ log s` at `s = g / h`)!
  have hkl_pt : ∀ w, g w - h w ≤ g w * (Real.log (g w) - Real.log (h w)) := fun w => by
    have h1 : 1 - h w / g w ≤ Real.log (g w / h w) := by
      have hlog := Real.add_one_le_exp (Real.log (h w / g w))
      rw [Real.exp_log (div_pos (hh_pos w) (hg_pos w)), Real.log_div (hh_pos w).ne' (hg_pos w).ne'] at hlog
      rw [Real.log_div (hg_pos w).ne' (hh_pos w).ne']; linarith
    have hmul := mul_le_mul_of_nonneg_left h1 (hg_pos w).le
    rw [Real.log_div (hg_pos w).ne' (hh_pos w).ne'] at hmul
    have hcancel : g w * (1 - h w / g w) = g w - h w := by field_simp [(hg_pos w).ne']
    linarith only [hmul, hcancel]
  -- Evaluate `log g - log h`:
  have hlog_diff : ∀ w, g w * (Real.log (g w) - Real.log (h w)) =
      θ⁻¹ * (g w * (-H₁ (y + Real.sqrt θ • w)) + potJ H₁ θ y * g w -
        g w * inner ℝ (v - y) (Real.sqrt θ • w) + ((1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w) := fun w => by
    dsimp [g, h]; unfold potJ
    rw [Real.log_div (Real.exp_pos _).ne' hZp.ne', Real.log_exp, Real.log_exp]
    field_simp [hθ.ne']; ring
  -- Convexity lower bound on `H₁`: `H₁(v) + ⟨gH₁(v), y + √θ w - v⟩ ≤ H₁(y + √θ w)`!
  have hH_sub : ∀ w, -H₁ (y + Real.sqrt θ • w) ≤ -(H₁ v + inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v)) := fun w =>
    neg_le_neg (hObj.subgrad v (y + Real.sqrt θ • w))
  have hcomb_pt : ∀ w, g w - h w ≤
      θ⁻¹ * (g w * (-(H₁ v + inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v))) + potJ H₁ θ y * g w -
        g w * inner ℝ (v - y) (Real.sqrt θ • w) + ((1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w) := fun w => by
    refine le_trans (hkl_pt w) ?_
    rw [hlog_diff w]
    refine mul_le_mul_of_nonneg_left ?_ (inv_pos.mpr hθ).le
    have := mul_le_mul_of_nonneg_left (hH_sub w) (hg_pos w).le
    linarith
  -- Integrability and exact expectation of `g w • (y + √θ w)` = `v`:
  have hgw_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) => g w • (y + Real.sqrt θ • w)) (stdGauss d) := by
    refine Integrable.mono' (((integrable_pow_one_add_norm d 1).const_mul ((‖y‖ + Real.sqrt θ) / potZ H₁ θ y)))
      (((Real.continuous_exp.comp (((hObj.continuous.comp
        (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).div_const _).smul
        (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos (hg_pos w), pow_one]
        have hg_le : g w ≤ (potZ H₁ θ y)⁻¹ := by
          dsimp [g]; rw [div_eq_mul_inv]
          exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
            (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
        have hyn : ‖y + Real.sqrt θ • w‖ ≤ (‖y‖ + Real.sqrt θ) * (1 + ‖w‖) := by
          have h1 := norm_add_le y (Real.sqrt θ • w)
          rw [norm_smul, Real.norm_eq_abs, abs_of_pos hsq_pos] at h1
          nlinarith [norm_nonneg y, norm_nonneg w, hsq_pos]
        calc g w * ‖y + Real.sqrt θ • w‖ ≤ (potZ H₁ θ y)⁻¹ * ((‖y‖ + Real.sqrt θ) * (1 + ‖w‖)) :=
              mul_le_mul hg_le hyn (norm_nonneg _) (inv_pos.mpr hZp).le
          _ = (‖y‖ + Real.sqrt θ) / potZ H₁ θ y * (1 + ‖w‖) := by ring)
  have hgw_mean : ∫ w, g w • (y + Real.sqrt θ • w) ∂stdGauss d = v := by
    have hrew : (fun w => g w • (y + Real.sqrt θ • w)) =
        fun w => (potZ H₁ θ y)⁻¹ • (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • (y + Real.sqrt θ • w)) :=
      funext fun w => by dsimp [g]; rw [div_eq_inv_mul, mul_smul]
    rw [hrew, integral_smul]; rfl
  have hsub_zero : ∫ w, g w * inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v) ∂stdGauss d = 0 := by
    have h1 := ((innerSL ℝ (gH₁ v)).integral_comp_comm (hgw_int.sub (hg_int.smul_const v))).symm
    change inner ℝ (gH₁ v) (∫ w, (g w • (y + Real.sqrt θ • w) - g w • v) ∂stdGauss d) =
      ∫ w, inner ℝ (gH₁ v) (g w • (y + Real.sqrt θ • w) - g w • v) ∂stdGauss d at h1
    rw [integral_sub hgw_int (hg_int.smul_const v), hgw_mean, integral_smul_const, hg_one, one_smul,
      sub_self, inner_zero_right] at h1
    rw [h1]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [← smul_sub, real_inner_smul_right]
  have hvy_mean : ∫ w, g w * inner ℝ (v - y) (Real.sqrt θ • w) ∂stdGauss d = ‖v - y‖ ^ 2 := by
    have h1 := ((innerSL ℝ (v - y)).integral_comp_comm (hgw_int.sub (hg_int.smul_const y))).symm
    change inner ℝ (v - y) (∫ w, (g w • (y + Real.sqrt θ • w) - g w • y) ∂stdGauss d) =
      ∫ w, inner ℝ (v - y) (g w • (y + Real.sqrt θ • w) - g w • y) ∂stdGauss d at h1
    rw [integral_sub hgw_int (hg_int.smul_const y), hgw_mean, integral_smul_const, hg_one, one_smul,
      real_inner_self_eq_norm_sq] at h1
    rw [h1]; refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
    dsimp only; rw [← smul_sub, add_sub_cancel_left]; symm; exact real_inner_smul_right _ _ _
  have hint_s1 : Integrable (fun w => g w * inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v)) (stdGauss d) :=
    ((innerSL ℝ (gH₁ v)).integrable_comp (hgw_int.sub (hg_int.smul_const v))).congr
      (Filter.Eventually.of_forall fun w => by
        dsimp only [Function.comp_apply, Pi.sub_apply]
        rw [innerSL_apply_apply, ← smul_sub, real_inner_smul_right])
  have hint_s2 : Integrable (fun w => g w * inner ℝ (v - y) (Real.sqrt θ • w)) (stdGauss d) :=
    ((innerSL ℝ (v - y)).integrable_comp (hgw_int.sub (hg_int.smul_const y))).congr
      (Filter.Eventually.of_forall fun w => by
        dsimp only [Function.comp_apply, Pi.sub_apply]
        rw [innerSL_apply_apply, ← smul_sub, add_sub_cancel_left, real_inner_smul_right])
  have hint_rhs : Integrable (fun w => θ⁻¹ * (g w * (-(H₁ v + inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v))) +
      potJ H₁ θ y * g w - g w * inner ℝ (v - y) (Real.sqrt θ • w) + ((1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w)) (stdGauss d) := by
    have hrew : (fun w => θ⁻¹ * (g w * (-(H₁ v + inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v))) +
        potJ H₁ θ y * g w - g w * inner ℝ (v - y) (Real.sqrt θ • w) + ((1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w)) =
        fun w => θ⁻¹ * ((potJ H₁ θ y - H₁ v + (1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w -
          g w * inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v) - g w * inner ℝ (v - y) (Real.sqrt θ • w)) :=
      funext fun w => by ring
    rw [hrew]; exact (((hg_int.const_mul _).sub hint_s1).sub hint_s2).const_mul _
  have hgh_int : Integrable (fun w => g w - h w) (stdGauss d) := hg_int.sub hh_int
  have hmono := integral_mono hgh_int hint_rhs hcomb_pt
  rw [integral_sub hg_int hh_int, hg_one, hh_one, sub_self, integral_const_mul] at hmono
  have hR_eval : ∫ w, (g w * (-(H₁ v + inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v))) +
      potJ H₁ θ y * g w - g w * inner ℝ (v - y) (Real.sqrt θ • w) + ((1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w) ∂stdGauss d =
      potJ H₁ θ y - (H₁ v + (1 / 2 : ℝ) * ‖v - y‖ ^ 2) := by
    have hrew : (fun w => g w * (-(H₁ v + inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v))) +
        potJ H₁ θ y * g w - g w * inner ℝ (v - y) (Real.sqrt θ • w) + ((1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w) =
        fun w => (potJ H₁ θ y - H₁ v + (1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w -
          g w * inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v) - g w * inner ℝ (v - y) (Real.sqrt θ • w) :=
      funext fun w => by ring
    have hsub1 : Integrable (fun w => (potJ H₁ θ y - H₁ v + (1 / 2 : ℝ) * ‖v - y‖ ^ 2) * g w -
        g w * inner ℝ (gH₁ v) (y + Real.sqrt θ • w - v)) (stdGauss d) :=
      (hg_int.const_mul _).sub hint_s1
    rw [hrew, integral_sub hsub1 hint_s2,
      integral_sub (hg_int.const_mul _) hint_s1, integral_const_mul, hg_one, hsub_zero, hvy_mean]
    ring
  rw [hR_eval] at hmono
  have hpos_m := (mul_nonneg_iff_of_pos_left (inv_pos.mpr hθ)).mp hmono
  unfold potV; linarith

lemma norm_grad_potJ_sq_le {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    ‖y - gibbsMean H₁ θ y‖ ^ 2 ≤ 2 * potJ H₁ θ y := by
  have h := potJ_entropy_lower hObj hθ y
  unfold potV at h
  rw [norm_sub_rev] at h
  linarith [hObj.nonneg (gibbsMean H₁ θ y)]

/-- Small-noise upper bound `J(y) ≤ H₁(y) + θ d L + L₁ exp(-L) √(d θ)` (`eq:free` 3, `main.tex` line 1531). -/
theorem potJ_le_obj_add {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ L : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (hL : 0 ≤ L) (y : EuclideanSpace ℝ (Fin d)) :
    potJ H₁ θ y ≤ H₁ y + θ * (d : ℝ) * L + L₁ * Real.exp (-L) * Real.sqrt ((d : ℝ) * θ) := by
  set α : ℝ := Real.exp (-L)
  have hα_pos : 0 < α := Real.exp_pos _
  have hα_le1 : α ≤ 1 := Real.exp_le_one_iff.mpr (by linarith)
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  -- Change variables `x = α • w` in Lebesgue density (`dx = α^d dw`), using `stdGaussDensity (α w) ≥ stdGaussDensity w`!
  have hZ_ge : α ^ d * ∫ w, Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ) ∂stdGauss d ≤ potZ H₁ θ y := by
    unfold potZ
    rw [integral_stdGauss_eq_volume, integral_stdGauss_eq_volume, ← integral_const_mul]
    have hsm : ∫ x : EuclideanSpace ℝ (Fin d), stdGaussDensity d x * Real.exp (-H₁ (y + Real.sqrt θ • x) / θ) =
        α ^ d * ∫ w : EuclideanSpace ℝ (Fin d), stdGaussDensity d (α • w) *
          Real.exp (-H₁ (y + Real.sqrt θ • (α • w)) / θ) := by
      -- Linear scaling `w ↦ α • w` has Jacobian `|α|^d = α^d`!
      have hvol := Measure.integral_comp_smul_of_nonneg (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (fun x => stdGaussDensity d x * Real.exp (-H₁ (y + Real.sqrt θ • x) / θ)) α (hR := hα_pos.le)
      have hfd : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := finrank_euclideanSpace_fin
      rw [hfd, smul_eq_mul] at hvol
      have hαd : α ^ d ≠ 0 := (pow_pos hα_pos d).ne'
      have hmul := congrArg (fun r => α ^ d * r) hvol
      rw [← mul_assoc, mul_inv_cancel₀ hαd, one_mul] at hmul
      exact hmul.symm
    simp only [smul_eq_mul]
    rw [hsm, ← integral_const_mul]
    have hint_l : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        α ^ d * (stdGaussDensity d w * Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ))) volume := by
      have h1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ)) (stdGauss d) :=
        Integrable.of_bound (Real.continuous_exp.comp (((hObj.continuous.comp
          (continuous_const.add (continuous_const_smul (α * Real.sqrt θ)))).neg).div_const θ)).aestronglyMeasurable
          1 (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
            exact Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + (α * Real.sqrt θ) • w)]) hθ.le))
      rw [stdGauss_eq_withDensity d, integrable_withDensity_iff
        ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at h1
      exact (h1.congr (Filter.Eventually.of_forall fun w => by
        dsimp only; rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d w), mul_comm])).const_mul (α ^ d)
    have hint_r : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        α ^ d * (stdGaussDensity d (α • w) * Real.exp (-H₁ (y + Real.sqrt θ • (α • w)) / θ))) volume := by
      have h1 : Integrable (fun x : EuclideanSpace ℝ (Fin d) =>
          Real.exp (-H₁ (y + Real.sqrt θ • x) / θ)) (stdGauss d) :=
        Integrable.of_bound (Real.continuous_exp.comp (((hObj.continuous.comp
          (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).aestronglyMeasurable
          1 (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
            exact Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
      rw [stdGauss_eq_withDensity d, integrable_withDensity_iff
        ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at h1
      have h3 : Integrable (fun x : EuclideanSpace ℝ (Fin d) =>
          stdGaussDensity d x * Real.exp (-H₁ (y + Real.sqrt θ • x) / θ)) volume :=
        h1.congr (Filter.Eventually.of_forall fun x => by
          dsimp only; rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d x), mul_comm])
      exact (h3.comp_smul hα_pos.ne').const_mul (α ^ d)
    refine integral_mono hint_l hint_r fun w => ?_
    refine mul_le_mul_of_nonneg_left ?_ (pow_nonneg hα_pos.le d)
    rw [smul_comm (Real.sqrt θ) α w, ← mul_smul]
    refine mul_le_mul_of_nonneg_right ?_ (Real.exp_pos _).le
    unfold stdGaussDensity
    refine mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr ?_) (by positivity)
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hα_pos, mul_pow]
    have hα2 : α ^ 2 ≤ 1 := by nlinarith
    nlinarith [sq_nonneg ‖w‖]
  -- Jensen on `∫ exp(-H₁(y + α √θ w)/θ) dγ ≥ exp(- (H₁ y + L₁ α √(d θ)) / θ)`:
  let ψ : EuclideanSpace ℝ (Fin d) → ℝ := fun w => -(H₁ y + L₁ * (α * Real.sqrt θ) * ‖w‖) / θ
  have hψ_int : Integrable ψ (stdGauss d) :=
    (((integrable_const (H₁ y)).add (((stdGauss_integrable_norm_pow d 1).congr
      (Filter.Eventually.of_forall fun w => by simp)).const_mul _)).neg).div_const θ
  set m0 := ∫ w, ψ w ∂stdGauss d
  have hm0_ge : -(H₁ y + L₁ * α * Real.sqrt ((d : ℝ) * θ)) / θ ≤ m0 := by
    dsimp [m0, ψ]
    rw [integral_div, integral_neg, integral_add (integrable_const _)
      (((stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)).const_mul _),
      integral_const, probReal_univ, one_smul, integral_const_mul]
    have hnw := stdGauss_integral_norm_le d
    have hsq : Real.sqrt ((d : ℝ) * θ) = Real.sqrt (d : ℝ) * Real.sqrt θ := Real.sqrt_mul (Nat.cast_nonneg d) θ
    rw [hsq]
    have hmul : L₁ * (α * Real.sqrt θ) * (∫ w, ‖w‖ ∂stdGauss d) ≤ L₁ * α * (Real.sqrt (d : ℝ) * Real.sqrt θ) := by
      have : L₁ * α * (Real.sqrt (d : ℝ) * Real.sqrt θ) = L₁ * (α * Real.sqrt θ) * Real.sqrt (d : ℝ) := by ring
      rw [this]; exact mul_le_mul_of_nonneg_left hnw (by have := hObj.hL₁; positivity)
    exact div_le_div_of_nonneg_right (by linarith) hθ.le
  have hjens : Real.exp m0 ≤ ∫ w, Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ) ∂stdGauss d := by
    have hint_e : Integrable (fun w => Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ)) (stdGauss d) :=
      Integrable.of_bound (Real.continuous_exp.comp (((hObj.continuous.comp
        (continuous_const.add (continuous_const_smul (α * Real.sqrt θ)))).neg).div_const θ)).aestronglyMeasurable
        1 (Filter.Eventually.of_forall fun w => by
          rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
          exact Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + (α * Real.sqrt θ) • w)]) hθ.le))
    have hpt : ∀ w, Real.exp m0 * (1 + (ψ w - m0)) ≤ Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ) := fun w => by
      have hlip := (abs_le.mp (hObj.lipschitz y (y + (α * Real.sqrt θ) • w))).2
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg (by positivity)] at hlip
      have hψ_le : ψ w ≤ -H₁ (y + (α * Real.sqrt θ) • w) / θ :=
        div_le_div_of_nonneg_right (by linarith) hθ.le
      calc Real.exp m0 * (1 + (ψ w - m0)) ≤ Real.exp m0 * Real.exp (ψ w - m0) :=
            mul_le_mul_of_nonneg_left (by linarith [Real.add_one_le_exp (ψ w - m0)]) (Real.exp_pos _).le
        _ = Real.exp (ψ w) := by rw [← Real.exp_add]; congr 1; ring
        _ ≤ Real.exp (-H₁ (y + (α * Real.sqrt θ) • w) / θ) := Real.exp_le_exp.mpr hψ_le
    have hsub_int : Integrable (fun w => ψ w - m0) (stdGauss d) := hψ_int.sub (integrable_const m0)
    have hadd_int : Integrable (fun w => 1 + (ψ w - m0)) (stdGauss d) := (integrable_const (1 : ℝ)).add hsub_int
    have hmono := integral_mono (hadd_int.const_mul (Real.exp m0)) hint_e hpt
    rw [integral_const_mul, integral_add (integrable_const (1 : ℝ)) hsub_int,
      integral_sub hψ_int (integrable_const m0), integral_const, integral_const, probReal_univ, one_smul, one_smul] at hmono
    have : m0 - m0 = 0 := sub_self m0
    change Real.exp m0 * (1 + (m0 - m0)) ≤ _ at hmono
    linarith only [hmono, this]
  have hZ_low : α ^ d * Real.exp (-(H₁ y + L₁ * α * Real.sqrt ((d : ℝ) * θ)) / θ) ≤ potZ H₁ θ y :=
    le_trans (mul_le_mul_of_nonneg_left (le_trans (Real.exp_le_exp.mpr hm0_ge) hjens) (pow_nonneg hα_pos.le d)) hZ_ge
  have hlog := Real.log_le_log (by positivity) hZ_low
  rw [Real.log_mul (pow_pos hα_pos d).ne' (Real.exp_pos _).ne', Real.log_pow, Real.log_exp, Real.log_exp] at hlog
  unfold potJ
  have hmul := mul_le_mul_of_nonneg_left hlog hθ.le
  have heq : θ * ((d : ℝ) * -L + -(H₁ y + L₁ * α * Real.sqrt ((d : ℝ) * θ)) / θ) =
      -(H₁ y + θ * (d : ℝ) * L + L₁ * α * Real.sqrt ((d : ℝ) * θ)) := by
    field_simp [hθ.ne']; ring
  linarith only [hmul, heq]

end SmoothPotential

/-! ### Part 2: Baillon–Haddad Co-coercivity, Contraction of `T_t`, and Minimizer `x†` -/

section LangevinContraction

variable {d : ℕ}

/-- Baillon–Haddad co-coercivity for any convex `L₂`-smooth function `H₁`:
`‖∇ H₁(x) - ∇ H₁(z)‖² ≤ L₂ ⟨∇ H₁(x) - ∇ H₁(z), x - z⟩`. -/
lemma baillon_haddad {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (x z : EuclideanSpace ℝ (Fin d)) :
    ‖gH₁ x - gH₁ z‖ ^ 2 ≤ L₂ * inner ℝ (gH₁ x - gH₁ z) (x - z) := by
  rcases eq_or_lt_of_le hObj.hL₂ with hL0 | hLpos
  · have heq : gH₁ x = gH₁ z := by
      have h := hObj.grad_lip x z; rw [← hL0, zero_mul] at h
      exact sub_eq_zero.mp (norm_le_zero_iff.mp h)
    simp [heq]
  · -- For `h_z(w) = H₁(w) - H₁(z) - ⟨gH₁ z, w - z⟩` (nonneg, `L₂`-smooth, `∇ h_z(w) = gH₁ w - gH₁ z`):
    have hstep : ∀ a b, (1 / (2 * L₂)) * ‖gH₁ a - gH₁ b‖ ^ 2 ≤
        H₁ a - H₁ b - inner ℝ (gH₁ b) (a - b) := fun a b => by
      let w := a - L₂⁻¹ • (gH₁ a - gH₁ b)
      have hsub := hObj.subgrad b w
      have hup := hObj.upper_quad a w
      have hwa : w - a = -(L₂⁻¹) • (gH₁ a - gH₁ b) := by dsimp [w]; module
      have hwb : w - b = (a - b) - L₂⁻¹ • (gH₁ a - gH₁ b) := by dsimp [w]; module
      have h1 : inner ℝ (gH₁ a) (w - a) + (L₂ / 2) * ‖w - a‖ ^ 2 - inner ℝ (gH₁ b) (w - b) =
          -inner ℝ (gH₁ b) (a - b) - (1 / (2 * L₂)) * ‖gH₁ a - gH₁ b‖ ^ 2 := by
        rw [hwa, hwb, inner_sub_right, real_inner_smul_right, real_inner_smul_right,
          norm_smul, Real.norm_eq_abs, abs_neg, abs_of_pos (inv_pos.mpr hLpos), mul_pow,
          ← real_inner_self_eq_norm_sq, inner_sub_left]
        field_simp [hLpos.ne']; ring
      linarith only [hsub, hup, h1]
    have h1 := hstep x z
    have h2 := hstep z x
    have hsum : (1 / L₂) * ‖gH₁ x - gH₁ z‖ ^ 2 ≤ inner ℝ (gH₁ x - gH₁ z) (x - z) := by
      rw [norm_sub_rev (gH₁ z) (gH₁ x)] at h2
      have hin : -inner ℝ (gH₁ z) (x - z) - inner ℝ (gH₁ x) (z - x) = inner ℝ (gH₁ x - gH₁ z) (x - z) := by
        rw [show z - x = -(x - z) by abel, inner_neg_right, inner_sub_left]; ring
      have hsum2 : (1 / (2 * L₂) + 1 / (2 * L₂)) * ‖gH₁ x - gH₁ z‖ ^ 2 = (1 / L₂) * ‖gH₁ x - gH₁ z‖ ^ 2 := by
        field_simp [hLpos.ne']; ring
      linarith only [h1, h2, hin, hsum2]
    have hmul := mul_le_mul_of_nonneg_left hsum hLpos.le
    rw [← mul_assoc, mul_one_div_cancel hLpos.ne', one_mul] at hmul
    exact hmul

/-- Co-coercivity of `V_y(x) = H₁(x) + (1/2) ‖x - y‖²` with `M = 1 + L₂`:
`(1/2) ‖x - z‖² + (1 / (2 M)) ‖∇ V(x) - ∇ V(z)‖² ≤ ⟨∇ V(x) - ∇ V(z), x - z⟩`
and `‖∇ V(x) - ∇ V(z)‖² ≤ M ⟨∇ V(x) - ∇ V(z), x - z⟩`. -/
lemma potV_cocoercive {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (y x z : EuclideanSpace ℝ (Fin d)) :
    let M := 1 + L₂
    (1 / 2 : ℝ) * ‖x - z‖ ^ 2 + (1 / (2 * M)) * ‖potVGrad gH₁ y x - potVGrad gH₁ y z‖ ^ 2 ≤
      inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y z) (x - z) ∧
    ‖potVGrad gH₁ y x - potVGrad gH₁ y z‖ ^ 2 ≤
      M * inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y z) (x - z) := by
  intro M
  have hL₂ := hObj.hL₂
  have hM1 : 1 ≤ M := by dsimp [M]; linarith
  have hM0 : 0 < M := by linarith
  have hbh := baillon_haddad hObj x z
  have hmon : 0 ≤ inner ℝ (gH₁ x - gH₁ z) (x - z) := by
    have h1 := hObj.subgrad x z; have h2 := hObj.subgrad z x
    rw [show z - x = -(x - z) by abel, inner_neg_right] at h1
    rw [inner_sub_left]; linarith
  have hdiff : potVGrad gH₁ y x - potVGrad gH₁ y z = (gH₁ x - gH₁ z) + (x - z) := by
    unfold potVGrad; abel
  have hin : inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y z) (x - z) =
      inner ℝ (gH₁ x - gH₁ z) (x - z) + ‖x - z‖ ^ 2 := by
    rw [hdiff, inner_add_left, real_inner_self_eq_norm_sq]
  have hsq : ‖potVGrad gH₁ y x - potVGrad gH₁ y z‖ ^ 2 =
      ‖gH₁ x - gH₁ z‖ ^ 2 + 2 * inner ℝ (gH₁ x - gH₁ z) (x - z) + ‖x - z‖ ^ 2 := by
    rw [hdiff, norm_add_sq_real]
  have hcs : inner ℝ (gH₁ x - gH₁ z) (x - z) ≤ L₂ * ‖x - z‖ ^ 2 := by
    calc inner ℝ (gH₁ x - gH₁ z) (x - z) ≤ ‖gH₁ x - gH₁ z‖ * ‖x - z‖ := real_inner_le_norm _ _
      _ ≤ (L₂ * ‖x - z‖) * ‖x - z‖ := mul_le_mul_of_nonneg_right (hObj.grad_lip x z) (norm_nonneg _)
      _ = L₂ * ‖x - z‖ ^ 2 := by ring
  refine ⟨?_, ?_⟩
  · have h2M : 2 * M * ((1 / 2 : ℝ) * ‖x - z‖ ^ 2 + (1 / (2 * M)) * ‖potVGrad gH₁ y x - potVGrad gH₁ y z‖ ^ 2) ≤
        2 * M * inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y z) (x - z) := by
      have heq : 2 * M * ((1 / 2 : ℝ) * ‖x - z‖ ^ 2 + (1 / (2 * M)) * ‖potVGrad gH₁ y x - potVGrad gH₁ y z‖ ^ 2) =
          M * ‖x - z‖ ^ 2 + ‖potVGrad gH₁ y x - potVGrad gH₁ y z‖ ^ 2 := by field_simp [hM0.ne']
      rw [heq, hin, hsq]
      dsimp [M] at *
      nlinarith only [hbh, hmon, hL₂, sq_nonneg ‖x - z‖]
    nlinarith only [h2M, hM0]
  · rw [hin, hsq]; dsimp [M] at *
    nlinarith only [hbh, hcs]

/-- Pure Langevin gradient step `T_t(x) = x - t • ∇ V_y(x)`. -/
noncomputable def langMap (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d)) (t : ℝ) (x : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  x - t • potVGrad gH₁ y x

/-- Contraction of `T_t`: for `0 ≤ t` with `t * (1 + L₂) ≤ 1 / 4`, `T_t` is `(1 - t)`-Lipschitz! -/
lemma langMap_lip {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (ht0 : 0 ≤ t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x z : EuclideanSpace ℝ (Fin d)) :
    ‖langMap gH₁ y t x - langMap gH₁ y t z‖ ≤ (1 - t) * ‖x - z‖ := by
  have hL₂ := hObj.hL₂
  have ht1 : t ≤ 1 / 4 := by nlinarith
  have h1t : 0 ≤ 1 - t := by linarith
  have hsq_le : ‖langMap gH₁ y t x - langMap gH₁ y t z‖ ^ 2 ≤ ((1 - t) * ‖x - z‖) ^ 2 := by
    have hbh := baillon_haddad hObj x z
    have hmon : 0 ≤ inner ℝ (gH₁ x - gH₁ z) (x - z) := by
      have h1 := hObj.subgrad x z; have h2 := hObj.subgrad z x
      rw [show z - x = -(x - z) by abel, inner_neg_right] at h1
      rw [inner_sub_left]; linarith
    have hd : langMap gH₁ y t x - langMap gH₁ y t z = (1 - t) • (x - z) - t • (gH₁ x - gH₁ z) := by
      unfold langMap potVGrad; module
    rw [hd, norm_sub_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
      abs_of_nonneg h1t, abs_of_nonneg ht0, real_inner_smul_left, real_inner_smul_right,
      real_inner_comm (gH₁ x - gH₁ z) (x - z)]
    have hcoeff : t * (t * L₂ - 2 * (1 - t)) ≤ 0 := by nlinarith
    have hterm : t ^ 2 * ‖gH₁ x - gH₁ z‖ ^ 2 - 2 * ((1 - t) * (t * inner ℝ (gH₁ x - gH₁ z) (x - z))) ≤ 0 := by
      have h1 : t ^ 2 * ‖gH₁ x - gH₁ z‖ ^ 2 ≤ t ^ 2 * (L₂ * inner ℝ (gH₁ x - gH₁ z) (x - z)) :=
        mul_le_mul_of_nonneg_left hbh (sq_nonneg t)
      have h2 : t ^ 2 * (L₂ * inner ℝ (gH₁ x - gH₁ z) (x - z)) -
          2 * ((1 - t) * (t * inner ℝ (gH₁ x - gH₁ z) (x - z))) =
          t * (t * L₂ - 2 * (1 - t)) * inner ℝ (gH₁ x - gH₁ z) (x - z) := by ring
      nlinarith only [h1, h2, hcoeff, hmon]
    nlinarith only [hterm]
  have h := Real.sqrt_le_sqrt hsq_le
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (mul_nonneg h1t (norm_nonneg _))] at h

private lemma hasFDerivAt_half_norm_sq_sub (y x : EuclideanSpace ℝ (Fin d)) :
    HasFDerivAt (fun z : EuclideanSpace ℝ (Fin d) => (1 / 2 : ℝ) * ‖z - y‖ ^ 2) (innerSL ℝ (x - y)) x := by
  rw [hasFDerivAt_iff_isLittleO_nhds_zero]
  refine Asymptotics.isLittleO_iff.mpr fun c hc =>
    Filter.eventually_of_mem (Metric.ball_mem_nhds 0 (show 0 < 2 * c by positivity)) fun h hh => ?_
  have hh_lt : ‖h‖ < 2 * c := by simpa [Metric.mem_ball, dist_zero_right] using hh
  have hexp : (1 / 2 : ℝ) * ‖(x + h) - y‖ ^ 2 - (1 / 2 : ℝ) * ‖x - y‖ ^ 2 - inner ℝ (x - y) h =
      (1 / 2 : ℝ) * ‖h‖ ^ 2 := by
    rw [show x + h - y = (x - y) + h by abel, norm_add_sq_real]; ring
  rw [innerSL_apply_apply, hexp, Real.norm_eq_abs, abs_of_nonneg (by positivity)]
  nlinarith [norm_nonneg h]

/-- Existence of the unique minimizer `x†` of `V_y(x) = H₁(x) + (1/2) ‖x - y‖²`, with `‖y - x†‖ ≤ L₁`. -/
lemma exists_potV_minimizer {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (y : EuclideanSpace ℝ (Fin d)) :
    ∃ x_min : EuclideanSpace ℝ (Fin d),
      potVGrad gH₁ y x_min = 0 ∧
      (∀ x, potV H₁ y x_min ≤ potV H₁ y x) ∧
      ‖y - x_min‖ ≤ L₁ := by
  let R0 : ℝ := 2 * L₁ + 1
  have hR0 : 0 < R0 := by dsimp [R0]; linarith [hObj.hL₁]
  have hV_cont : Continuous (potV H₁ y) :=
    hObj.continuous.add (continuous_const.mul ((continuous_id.sub continuous_const).norm.pow 2))
  obtain ⟨x_min, _, hmin_ball⟩ := (isCompact_closedBall y R0).exists_isMinOn
    ⟨y, Metric.mem_closedBall_self hR0.le⟩ hV_cont.continuousOn
  have hmin_all : ∀ x, potV H₁ y x_min ≤ potV H₁ y x := fun x => by
    by_cases hx : x ∈ Metric.closedBall y R0
    · exact hmin_ball hx
    · have hgt : R0 < ‖x - y‖ := by simpa [Metric.mem_closedBall, dist_eq_norm, not_le] using hx
      have hlip := (abs_le.mp (hObj.lipschitz y x)).1
      have hVy : potV H₁ y y = H₁ y := by unfold potV; simp
      have hgtV : potV H₁ y y < potV H₁ y x := by
        unfold potV
        rw [sub_self, norm_zero, zero_pow (by norm_num), mul_zero, add_zero]
        have hsq : L₁ * ‖x - y‖ < (1 / 2 : ℝ) * ‖x - y‖ ^ 2 := by
          dsimp [R0] at hgt; nlinarith [hObj.hL₁, hR0]
        linarith
      exact le_trans (hmin_ball (Metric.mem_closedBall_self hR0.le)) hgtV.le
  have hgrad0 : potVGrad gH₁ y x_min = 0 := by
    have hV_fd : HasFDerivAt (potV H₁ y) (innerSL ℝ (potVGrad gH₁ y x_min)) x_min := by
      unfold potV
      exact ((hObj.hasFDeriv x_min).add (hasFDerivAt_half_norm_sq_sub y x_min)).congr_fderiv (by
        ext v; unfold potVGrad; simp only [add_apply, innerSL_apply_apply, inner_add_left])
    have hmin_at : IsLocalMin (potV H₁ y) x_min := Filter.Eventually.of_forall hmin_all
    have hf0 := hmin_at.hasFDerivAt_eq_zero hV_fd
    ext i
    have hi := congrArg (fun L => L (EuclideanSpace.single i (1 : ℝ))) hf0
    simpa only [innerSL_apply_apply, zero_apply, EuclideanSpace.inner_single_right,
      conj_trivial, one_mul, PiLp.zero_apply] using hi
  have hdist : ‖y - x_min‖ ≤ L₁ := by
    have heq : y - x_min = gH₁ x_min := by
      have : gH₁ x_min + (x_min - y) = 0 := hgrad0
      rw [show y - x_min = -(x_min - y) by abel]
      exact (eq_neg_of_add_eq_zero_left this).symm
    rw [heq]; exact hObj.grad_bound x_min
  exact ⟨x_min, hgrad0, hmin_all, hdist⟩

end LangevinContraction

/-! ### Part 3: Pure Gaussian Langevin Chain, Dyadic Halving (`eq:bias`), Limit Identification & Convexity of `J` -/

section PureLangevinAndConvexity

variable {d : ℕ}

/-- `n`-step pure Gaussian Langevin chain `X_{k+1} = T_t(X_k) + √(2 t θ) W_k` from `x₀`. -/
noncomputable def langChain (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d)) (θ t : ℝ) :
    ∀ (n : ℕ), EuclideanSpace ℝ (Fin d) → (Fin n → EuclideanSpace ℝ (Fin d)) → EuclideanSpace ℝ (Fin d)
  | 0, x₀, _ => x₀
  | n + 1, x₀, W =>
      let prev := langChain gH₁ y θ t n x₀ (fun i : Fin n => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
      langMap gH₁ y t prev + Real.sqrt (2 * t * θ) • W ⟨n, Nat.lt_succ_self n⟩

/-- Product Gaussian measure `stdGauss^n` on `Fin n → ℝ^d`. -/
noncomputable def gaussPi (d n : ℕ) : Measure (Fin n → EuclideanSpace ℝ (Fin d)) :=
  Measure.pi fun _ : Fin n => stdGauss d

instance isProbabilityMeasure_gaussPi (d n : ℕ) : IsProbabilityMeasure (gaussPi d n) := by
  unfold gaussPi; infer_instance

/-- Finite-step expected position `E[langChain gH₁ y θ t n x₀ W]`. -/
noncomputable def langMean (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d)) (θ t : ℝ) (n : ℕ) (x₀ : EuclideanSpace ℝ (Fin d)) :
    EuclideanSpace ℝ (Fin d) :=
  ∫ W, langChain gH₁ y θ t n x₀ W ∂gaussPi d n

/-- Stationary mean `μ_t(y) = lim_{n → ∞} E[langChain gH₁ y θ t n y W]`. -/
noncomputable def langStatMean (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d)) (θ t : ℝ) : EuclideanSpace ℝ (Fin d) :=
  limUnder atTop fun n : ℕ => langMean gH₁ y θ t n y

/-- Splitting `gaussPi d (n + 1)` into `(Fin n → E) × E`. -/
private def splitFinSucc (d n : ℕ) :
    (Fin (n + 1) → EuclideanSpace ℝ (Fin d)) ≃ᵐ
      (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) where
  toFun W := (fun i : Fin n => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩, W ⟨n, Nat.lt_succ_self n⟩)
  invFun p := fun j => if hj : j.1 < n then p.1 ⟨j.1, hj⟩ else p.2
  left_inv W := by
    funext j; dsimp only; split_ifs with hj
    · rfl
    · have : j = ⟨n, Nat.lt_succ_self n⟩ := by ext; have := j.2; dsimp only; omega
      rw [this]
  right_inv p := by
    refine Prod.ext (funext fun i => ?_) ?_
    · simp [i.2]
    · simp
  measurable_toFun := (measurable_pi_iff.mpr fun i => measurable_pi_apply _).prodMk (measurable_pi_apply _)
  measurable_invFun := measurable_pi_iff.mpr fun j => by
    change Measurable (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
      if h : j.1 < n then p.1 ⟨j.1, h⟩ else p.2)
    by_cases hj : j.1 < n
    · have heq : (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          if h : j.1 < n then p.1 ⟨j.1, h⟩ else p.2) = fun p => p.1 ⟨j.1, hj⟩ :=
        funext fun p => dite_eq_left hj
      rw [heq]; exact (measurable_pi_apply (⟨j.1, hj⟩ : Fin n)).comp measurable_fst
    · have heq : (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          if h : j.1 < n then p.1 ⟨j.1, h⟩ else p.2) = fun p => p.2 :=
        funext fun p => dite_eq_right hj
      rw [heq]; exact measurable_snd

private lemma measurePreserving_splitFinSucc (d n : ℕ) :
    MeasurePreserving (splitFinSucc d n) (gaussPi d (n + 1)) ((gaussPi d n).prod (stdGauss d)) := by
  have h1 := MeasureTheory.measurePreserving_piFinSuccAbove (fun _ : Fin (n + 1) => stdGauss d) (Fin.last n)
  have hcomp : ⇑(splitFinSucc d n) =
      Prod.swap ∘
      ⇑(MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => EuclideanSpace ℝ (Fin d)) (Fin.last n)) := by
    funext W
    refine Prod.ext (funext fun i => ?_) ?_
    · dsimp [splitFinSucc, MeasurableEquiv.piFinSuccAbove, Fin.succAbove]
      congr 1; ext; simp [Fin.castSucc]
    · rfl
  rw [hcomp]
  exact (Measure.measurePreserving_swap (μ := stdGauss d) (ν := gaussPi d n)).comp h1

/-- Splitting `gaussPi d (n + 1)` at the FIRST coordinate `(E × (Fin n → E))`. -/
private def splitFinZero (d n : ℕ) :
    (Fin (n + 1) → EuclideanSpace ℝ (Fin d)) ≃ᵐ
      EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) :=
  MeasurableEquiv.piFinSuccAbove (fun _ : Fin (n + 1) => EuclideanSpace ℝ (Fin d)) 0

private lemma measurePreserving_splitFinZero (d n : ℕ) :
    MeasurePreserving (splitFinZero d n) (gaussPi d (n + 1)) ((stdGauss d).prod (gaussPi d n)) :=
  MeasureTheory.measurePreserving_piFinSuccAbove (fun _ : Fin (n + 1) => stdGauss d) 0

lemma continuous_langMap {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (y : EuclideanSpace ℝ (Fin d)) (t : ℝ) :
    Continuous (langMap gH₁ y t) := by
  unfold langMap potVGrad
  exact continuous_id.sub ((continuous_const_smul t).comp
    (hObj.continuous_grad.add (continuous_id.sub continuous_const)))

lemma langChain_continuous {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (y : EuclideanSpace ℝ (Fin d)) (θ t : ℝ) :
    ∀ n : ℕ, Continuous (fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
      langChain gH₁ y θ t n p.1 p.2)
  | 0 => continuous_fst
  | n + 1 => by
      have ih := langChain_continuous hObj y θ t n
      have hprev : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (Fin (n + 1) → EuclideanSpace ℝ (Fin d)) =>
          langChain gH₁ y θ t n p.1 (fun i : Fin n => p.2 ⟨i.1, Nat.lt_succ_of_lt i.2⟩)) :=
        ih.comp (continuous_fst.prodMk (continuous_pi fun i =>
          (continuous_apply (⟨i.1, Nat.lt_succ_of_lt i.2⟩ : Fin (n + 1))).comp continuous_snd))
      exact ((continuous_langMap hObj y t).comp hprev).add
        ((continuous_const_smul (Real.sqrt (2 * t * θ))).comp
          ((continuous_apply (⟨n, Nat.lt_succ_self n⟩ : Fin (n + 1))).comp continuous_snd))

/-- Pointwise synchronous contraction of `langChain` in initial point `x₀`. -/
lemma langChain_contraction {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (ht0 : 0 ≤ t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y : EuclideanSpace ℝ (Fin d)) :
    ∀ (n : ℕ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)) (W : Fin n → EuclideanSpace ℝ (Fin d)),
      ‖langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W‖ ≤ (1 - t) ^ n * ‖x₁ - x₂‖
  | 0, x₁, x₂, _ => by simp [langChain]
  | n + 1, x₁, x₂, W => by
      dsimp [langChain]
      rw [add_sub_add_right_eq_sub]
      calc ‖langMap gH₁ y t (langChain gH₁ y θ t n x₁ _) - langMap gH₁ y t (langChain gH₁ y θ t n x₂ _)‖
          ≤ (1 - t) * ‖langChain gH₁ y θ t n x₁ _ - langChain gH₁ y θ t n x₂ _‖ :=
            langMap_lip hObj ht0 htM y _ _
        _ ≤ (1 - t) * ((1 - t) ^ n * ‖x₁ - x₂‖) :=
            mul_le_mul_of_nonneg_left (langChain_contraction hObj ht0 htM y n x₁ x₂ _)
              (by linarith [show t ≤ 1 / 4 by nlinarith [hObj.hL₂]])
        _ = (1 - t) ^ (n + 1) * ‖x₁ - x₂‖ := by rw [pow_succ']; ring

/-- Shift identity: `langChain (n + 1) x₀ W = langChain n (T_t(x₀) + √(2 t θ) W₀) (tail W)`. -/
private lemma langChain_succ_left (gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d))
    (y : EuclideanSpace ℝ (Fin d)) (θ t : ℝ) :
    ∀ (n : ℕ) (x₀ : EuclideanSpace ℝ (Fin d)) (W : Fin (n + 1) → EuclideanSpace ℝ (Fin d)),
      langChain gH₁ y θ t (n + 1) x₀ W =
        langChain gH₁ y θ t n (langMap gH₁ y t x₀ + Real.sqrt (2 * t * θ) • W 0)
          (fun i : Fin n => W i.succ)
  | 0, x₀, W => rfl
  | n + 1, x₀, W => by
      have ih := langChain_succ_left gH₁ y θ t n x₀ (fun i : Fin (n + 1) => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
      change langMap gH₁ y t (langChain gH₁ y θ t (n + 1) x₀ (fun i => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)) +
        Real.sqrt (2 * t * θ) • W ⟨n + 1, Nat.lt_succ_self (n + 1)⟩ = _
      rw [ih]; rfl

/-- Integrability of `‖langChain n x₀ W‖^2` and `‖langChain n x₀ W‖` under `gaussPi d n`,
plus uniform second-moment bound `E[‖X_n - x†‖²] ≤ (1 - t)^(2n) ‖x₀ - x†‖² + 2 θ d`! -/
lemma langChain_sq_integrable_and_bound {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    {y x_min : EuclideanSpace ℝ (Fin d)} (hxmin : potVGrad gH₁ y x_min = 0) :
    ∀ (n : ℕ) (x₀ : EuclideanSpace ℝ (Fin d)),
      Integrable (fun W => ‖langChain gH₁ y θ t n x₀ W - x_min‖ ^ 2) (gaussPi d n) ∧
      Integrable (fun W => langChain gH₁ y θ t n x₀ W) (gaussPi d n) ∧
      ∫ W, ‖langChain gH₁ y θ t n x₀ W - x_min‖ ^ 2 ∂gaussPi d n ≤
        (1 - t) ^ (2 * n) * ‖x₀ - x_min‖ ^ 2 + 2 * θ * (d : ℝ) := by
  have hL₂ := hObj.hL₂
  have ht4 : t ≤ 1 / 4 := by nlinarith
  have h1t : 0 ≤ 1 - t := by linarith
  have hfix : langMap gH₁ y t x_min = x_min := by unfold langMap; rw [hxmin, smul_zero, sub_zero]
  intro n; induction n with
  | zero =>
      intro x₀
      change Integrable (fun _ => ‖x₀ - x_min‖ ^ 2) (gaussPi d 0) ∧
        Integrable (fun _ => x₀) (gaussPi d 0) ∧ _
      refine ⟨integrable_const _, integrable_const _, ?_⟩
      simp [langChain, integral_const, probReal_univ]; positivity
  | succ n ih =>
      intro x₀
      have ⟨ih_sq, ih_vec, ih_bd⟩ := ih x₀
      have hmp := measurePreserving_splitFinSucc d n
      let σ := Real.sqrt (2 * t * θ)
      have hσ_sq : σ ^ 2 = 2 * t * θ := Real.sq_sqrt (by positivity)
      -- Pointwise bound on `‖X_{n+1} - x_min‖² ≤ 2 (1-t)² ‖X_n - x_min‖² + 2 σ² ‖W_n‖²`:
      have hpt_sq : ∀ p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d),
          ‖(langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min) + σ • p.2‖ ^ 2 =
            ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min‖ ^ 2 +
            2 * σ * inner ℝ (langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min) p.2 +
            σ ^ 2 * ‖p.2‖ ^ 2 := fun p => by
        rw [norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _), mul_pow]; ring
      have hdom_prod : Integrable (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          2 * ‖langChain gH₁ y θ t n x₀ p.1 - x_min‖ ^ 2 + 2 * σ ^ 2 * ‖p.2‖ ^ 2) ((gaussPi d n).prod (stdGauss d)) :=
        ((ih_sq.const_mul 2).comp_fst (stdGauss d)).add (((stdGauss_integrable_norm_pow d 2).const_mul (2 * σ ^ 2)).comp_snd (gaussPi d n))
      have hcont_step : Continuous (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) + σ • p.2) :=
        ((continuous_langMap hObj y t).comp
          ((langChain_continuous hObj y θ t n).comp (continuous_const.prodMk continuous_fst))).add
          ((continuous_const_smul σ).comp continuous_snd)
      have hprod_sq_int : Integrable (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) + σ • p.2 - x_min‖ ^ 2) ((gaussPi d n).prod (stdGauss d)) :=
        Integrable.mono' hdom_prod (((hcont_step.sub continuous_const).norm.pow 2).aestronglyMeasurable)
          (Filter.Eventually.of_forall fun p => by
            rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _), add_sub_right_comm]
            have h1 := norm_add_le (langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min) (σ • p.2)
            have hlip : ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min‖ ≤
                ‖langChain gH₁ y θ t n x₀ p.1 - x_min‖ := by
              conv_lhs => rw [← hfix]
              exact le_trans (langMap_lip hObj ht0.le htM y _ _)
                (mul_le_of_le_one_left (norm_nonneg _) (by linarith : 1 - t ≤ 1))
            have h2 : ‖σ • p.2‖ = σ * ‖p.2‖ := by rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)]
            have h3 : ‖(langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min) + σ • p.2‖ ≤
                ‖langChain gH₁ y θ t n x₀ p.1 - x_min‖ + σ * ‖p.2‖ := by linarith
            have hsq := sq_le_sq' (by
              linarith [norm_nonneg ((langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) - x_min) + σ • p.2),
                norm_nonneg (langChain gH₁ y θ t n x₀ p.1 - x_min),
                mul_nonneg (Real.sqrt_nonneg (2 * t * θ)) (norm_nonneg p.2)]) h3
            nlinarith [sq_nonneg (‖langChain gH₁ y θ t n x₀ p.1 - x_min‖ - σ * ‖p.2‖)])
      have hsq_int : Integrable (fun W => ‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ ^ 2) (gaussPi d (n + 1)) := by
        have hcomp : (fun W => ‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ ^ 2) =
            (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
              ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) + σ • p.2 - x_min‖ ^ 2) ∘ splitFinSucc d n := rfl
        rw [hcomp]
        exact (MeasureTheory.integrable_map_measure (by rw [hmp.map_eq]; exact hprod_sq_int.aestronglyMeasurable)
          (splitFinSucc d n).measurable.aemeasurable).mp (by rwa [hmp.map_eq])
      have hvec_int : Integrable (fun W => langChain gH₁ y θ t (n + 1) x₀ W) (gaussPi d (n + 1)) := by
        refine Integrable.mono' ((integrable_const (‖x_min‖ + 1)).add hsq_int)
          ((langChain_continuous hObj y θ t (n + 1)).comp (continuous_const.prodMk continuous_id)).aestronglyMeasurable
          (Filter.Eventually.of_forall fun W => ?_)
        have h1 : ‖langChain gH₁ y θ t (n + 1) x₀ W‖ ≤ ‖x_min‖ + ‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ := by
          have := norm_add_le x_min (langChain gH₁ y θ t (n + 1) x₀ W - x_min)
          rwa [add_sub_cancel] at this
        have h2 : ‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ ≤ 1 + ‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ ^ 2 := by
          nlinarith [sq_nonneg (‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ - 1)]
        dsimp only [Pi.add_apply]; linarith
      -- Compute exact expectation via Fubini on `splitFinSucc`:
      have hmap := MeasureTheory.integral_map (μ := gaussPi d (n + 1)) (splitFinSucc d n).measurable.aemeasurable
        (by rw [hmp.map_eq]; exact hprod_sq_int.aestronglyMeasurable)
        (f := fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) + σ • p.2 - x_min‖ ^ 2)
      rw [hmp.map_eq] at hmap
      have heval : ∫ W, ‖langChain gH₁ y θ t (n + 1) x₀ W - x_min‖ ^ 2 ∂gaussPi d (n + 1) =
          (∫ W₁, ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2 ∂gaussPi d n) + 2 * t * θ * (d : ℝ) := by
        change ∫ W, (fun p : (Fin n → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ p.1) + σ • p.2 - x_min‖ ^ 2) (splitFinSucc d n W) ∂gaussPi d (n + 1) = _
        rw [← hmap, MeasureTheory.integral_prod _ hprod_sq_int]
        have hinner : ∀ W₁ : Fin n → EuclideanSpace ℝ (Fin d),
            ∫ w₂, ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) + σ • w₂ - x_min‖ ^ 2 ∂stdGauss d =
              ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2 + 2 * t * θ * (d : ℝ) := fun W₁ => by
          have hrew : (fun w₂ => ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) + σ • w₂ - x_min‖ ^ 2) =
              fun w₂ => ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2 +
                2 * σ * inner ℝ (langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min) w₂ + σ ^ 2 * ‖w₂‖ ^ 2 :=
            funext fun w₂ => by rw [add_sub_right_comm]; exact hpt_sq (W₁, w₂)
          rw [hrew]
          have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
            (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
          have hint_in : Integrable (fun w₂ => inner ℝ (langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min) w₂) (stdGauss d) :=
            Integrable.mono' (hn1.const_mul _)
              (innerSL ℝ _).continuous.aestronglyMeasurable (Filter.Eventually.of_forall fun w₂ => by
                rw [Real.norm_eq_abs]; exact abs_real_inner_le_norm _ _)
          have h12 : Integrable (fun w₂ => ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2 +
              2 * σ * inner ℝ (langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min) w₂) (stdGauss d) :=
            (integrable_const _).add (hint_in.const_mul _)
          rw [integral_add h12 ((stdGauss_integrable_norm_pow d 2).const_mul _),
            integral_add (integrable_const _) (hint_in.const_mul _), integral_const, probReal_univ, one_smul,
            integral_const_mul, stdGauss_integral_inner, mul_zero, add_zero, integral_const_mul,
            stdGauss_integral_norm_sq d, hσ_sq]
        simp_rw [hinner]
        have hT_int : Integrable (fun W₁ => ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2) (gaussPi d n) :=
          Integrable.mono' ih_sq
            ((((continuous_langMap hObj y t).comp
              ((langChain_continuous hObj y θ t n).comp (continuous_const.prodMk continuous_id))).sub continuous_const).norm.pow 2).aestronglyMeasurable
            (Filter.Eventually.of_forall fun W₁ => by
              rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
              conv_lhs => rw [← hfix]
              have h1 := langMap_lip hObj ht0.le htM y (langChain gH₁ y θ t n x₀ W₁) x_min
              have h2 := le_trans h1 (mul_le_of_le_one_left (norm_nonneg _) (by linarith : 1 - t ≤ 1))
              exact sq_le_sq' (by
                linarith [norm_nonneg (langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - langMap gH₁ y t x_min),
                  norm_nonneg (langChain gH₁ y θ t n x₀ W₁ - x_min)]) h2)
        rw [integral_add hT_int (integrable_const _), integral_const, probReal_univ, one_smul]
      have hcontr : ∫ W₁, ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2 ∂gaussPi d n ≤
          (1 - t) ^ 2 * ∫ W₁, ‖langChain gH₁ y θ t n x₀ W₁ - x_min‖ ^ 2 ∂gaussPi d n := by
        rw [← integral_const_mul]
        have hT_int : Integrable (fun W₁ => ‖langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - x_min‖ ^ 2) (gaussPi d n) :=
          Integrable.mono' ih_sq
            ((((continuous_langMap hObj y t).comp
              ((langChain_continuous hObj y θ t n).comp (continuous_const.prodMk continuous_id))).sub continuous_const).norm.pow 2).aestronglyMeasurable
            (Filter.Eventually.of_forall fun W₁ => by
              rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
              conv_lhs => rw [← hfix]
              have h1 := le_trans (langMap_lip hObj ht0.le htM y (langChain gH₁ y θ t n x₀ W₁) x_min)
                (mul_le_of_le_one_left (norm_nonneg _) (by linarith : 1 - t ≤ 1))
              exact sq_le_sq' (by
                linarith [norm_nonneg (langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - langMap gH₁ y t x_min),
                  norm_nonneg (langChain gH₁ y θ t n x₀ W₁ - x_min)]) h1)
        refine integral_mono hT_int (ih_sq.const_mul _) fun W₁ => ?_
        conv_lhs => rw [← hfix]
        have h1 := langMap_lip hObj ht0.le htM y (langChain gH₁ y θ t n x₀ W₁) x_min
        have hsq := sq_le_sq' (by
          linarith [norm_nonneg (langMap gH₁ y t (langChain gH₁ y θ t n x₀ W₁) - langMap gH₁ y t x_min),
            mul_nonneg h1t (norm_nonneg (langChain gH₁ y θ t n x₀ W₁ - x_min))]) h1
        rwa [mul_pow] at hsq
      refine ⟨hsq_int, hvec_int, ?_⟩
      rw [heval]
      have h1 : (1 - t) ^ 2 * ((1 - t) ^ (2 * n) * ‖x₀ - x_min‖ ^ 2 + 2 * θ * (d : ℝ)) + 2 * t * θ * (d : ℝ) ≤
          (1 - t) ^ (2 * (n + 1)) * ‖x₀ - x_min‖ ^ 2 + 2 * θ * (d : ℝ) := by
        have hpow : (1 - t) ^ 2 * (1 - t) ^ (2 * n) = (1 - t) ^ (2 * (n + 1)) := by
          rw [← pow_add]; congr 1; omega
        have hgeom : (1 - t) ^ 2 * (2 * θ * (d : ℝ)) + 2 * t * θ * (d : ℝ) ≤ 2 * θ * (d : ℝ) := by
          have : 2 * θ * (d : ℝ) - ((1 - t) ^ 2 * (2 * θ * (d : ℝ)) + 2 * t * θ * (d : ℝ)) =
              2 * t * (1 - t) * θ * (d : ℝ) := by ring
          have hnn : 0 ≤ 2 * t * (1 - t) * θ * (d : ℝ) := by positivity
          linarith
        nlinarith only [hpow, hgeom, sq_nonneg ‖x₀ - x_min‖]
      have h2 := mul_le_mul_of_nonneg_left ih_bd (sq_nonneg (1 - t))
      linarith only [hcontr, h1, h2]

/-- Shift-expectation distance bound for `tendsto_langMean_stat`. -/
private lemma langMean_shift_bound {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    {y x_min : EuclideanSpace ℝ (Fin d)} (hxmin : potVGrad gH₁ y x_min = 0)
    (x₀ : EuclideanSpace ℝ (Fin d)) (n : ℕ) :
    ∀ (k : ℕ) (z : EuclideanSpace ℝ (Fin d)),
      ‖langMean gH₁ y θ t n x₀ - langMean gH₁ y θ t (n + k) z‖ ≤
        (1 - t) ^ n * ∫ W_k, ‖x₀ - langChain gH₁ y θ t k z W_k‖ ∂gaussPi d k := by
  have hmean_lip : ∀ (x₁ x₂ : EuclideanSpace ℝ (Fin d)),
      ‖langMean gH₁ y θ t n x₁ - langMean gH₁ y θ t n x₂‖ ≤ (1 - t) ^ n * ‖x₁ - x₂‖ := fun x₁ x₂ => by
    have h1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin n x₁).2.1
    have h2 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin n x₂).2.1
    unfold langMean; rw [← integral_sub h1 h2]
    calc ‖∫ W, (langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W) ∂gaussPi d n‖
        ≤ ∫ W, ‖langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W‖ ∂gaussPi d n :=
          norm_integral_le_integral_norm _
      _ ≤ ∫ _W, (1 - t) ^ n * ‖x₁ - x₂‖ ∂gaussPi d n :=
          integral_mono (h1.sub h2).norm (integrable_const _) fun W => langChain_contraction hObj ht0.le htM y n x₁ x₂ W
      _ = (1 - t) ^ n * ‖x₁ - x₂‖ := by simp
  intro k; induction k with
  | zero => intro z; simp [langChain, hmean_lip x₀ z]
  | succ k ihk =>
      intro z
      have hmp0 := measurePreserving_splitFinZero d (n + k)
      have hmp0k := measurePreserving_splitFinZero d k
      let σ := Real.sqrt (2 * t * θ)
      have hint_nk := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin (n + k + 1) z).2.1
      have hrew1 : (fun W : Fin (n + k + 1) → EuclideanSpace ℝ (Fin d) =>
          langChain gH₁ y θ t (n + k + 1) z W) =
          (fun p : EuclideanSpace ℝ (Fin d) × (Fin (n + k) → EuclideanSpace ℝ (Fin d)) =>
            langChain gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • p.1) p.2) ∘ splitFinZero d (n + k) :=
        funext fun W => langChain_succ_left gH₁ y θ t (n + k) z W
      have hprod1 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × (Fin (n + k) → EuclideanSpace ℝ (Fin d)) =>
          langChain gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • p.1) p.2) ((stdGauss d).prod (gaussPi d (n + k))) := by
        have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (Fin (n + k) → EuclideanSpace ℝ (Fin d)) =>
            langChain gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • p.1) p.2) :=
          (langChain_continuous hObj y θ t (n + k)).comp
            ((continuous_const.add ((continuous_const_smul σ).comp continuous_fst)).prodMk continuous_snd)
        rw [← hmp0.map_eq]
        exact (MeasureTheory.integrable_map_measure (by rw [hmp0.map_eq]; exact hcont.aestronglyMeasurable)
          (splitFinZero d (n + k)).measurable.aemeasurable).mpr (hrew1 ▸ hint_nk)
      have hmap1 := MeasureTheory.integral_map (μ := gaussPi d (n + k + 1)) (splitFinZero d (n + k)).measurable.aemeasurable
        (by rw [hmp0.map_eq]; exact hprod1.aestronglyMeasurable)
        (f := fun p : EuclideanSpace ℝ (Fin d) × (Fin (n + k) → EuclideanSpace ℝ (Fin d)) =>
          langChain gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • p.1) p.2)
      rw [hmp0.map_eq] at hmap1
      have hL1 : langMean gH₁ y θ t (n + (k + 1)) z =
          ∫ w₀, langMean gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • w₀) ∂stdGauss d := by
        change ∫ W, langChain gH₁ y θ t (n + k + 1) z W ∂gaussPi d (n + k + 1) = _
        rw [hrew1]; simp only [Function.comp_def]; rw [← hmap1, MeasureTheory.integral_prod _ hprod1]; rfl
      have hconst1 : langMean gH₁ y θ t n x₀ = ∫ _w₀, langMean gH₁ y θ t n x₀ ∂stdGauss d := by
        rw [integral_const, probReal_univ, one_smul]
      have hint_k1 : Integrable (fun W : Fin (k + 1) → EuclideanSpace ℝ (Fin d) =>
          ‖x₀ - langChain gH₁ y θ t (k + 1) z W‖) (gaussPi d (k + 1)) :=
        ((integrable_const x₀).sub (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin (k + 1) z).2.1).norm
      have hrew2 : (fun W : Fin (k + 1) → EuclideanSpace ℝ (Fin d) =>
          ‖x₀ - langChain gH₁ y θ t (k + 1) z W‖) =
          (fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
            ‖x₀ - langChain gH₁ y θ t k (langMap gH₁ y t z + σ • p.1) p.2‖) ∘ splitFinZero d k :=
        funext fun W => by rw [langChain_succ_left]; rfl
      have hprod2 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
          ‖x₀ - langChain gH₁ y θ t k (langMap gH₁ y t z + σ • p.1) p.2‖) ((stdGauss d).prod (gaussPi d k)) := by
        have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
            ‖x₀ - langChain gH₁ y θ t k (langMap gH₁ y t z + σ • p.1) p.2‖) :=
          (continuous_const.sub ((langChain_continuous hObj y θ t k).comp
            ((continuous_const.add ((continuous_const_smul σ).comp continuous_fst)).prodMk continuous_snd))).norm
        rw [← hmp0k.map_eq]
        exact (MeasureTheory.integrable_map_measure (by rw [hmp0k.map_eq]; exact hcont.aestronglyMeasurable)
          (splitFinZero d k).measurable.aemeasurable).mpr (hrew2 ▸ hint_k1)
      have hmap2 := MeasureTheory.integral_map (μ := gaussPi d (k + 1)) (splitFinZero d k).measurable.aemeasurable
        (by rw [hmp0k.map_eq]; exact hprod2.aestronglyMeasurable)
        (f := fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
          ‖x₀ - langChain gH₁ y θ t k (langMap gH₁ y t z + σ • p.1) p.2‖)
      rw [hmp0k.map_eq] at hmap2
      have hR2 : ∫ W, ‖x₀ - langChain gH₁ y θ t (k + 1) z W‖ ∂gaussPi d (k + 1) =
          ∫ w₀, (∫ Wk, ‖x₀ - langChain gH₁ y θ t k (langMap gH₁ y t z + σ • w₀) Wk‖ ∂gaussPi d k) ∂stdGauss d := by
        rw [hrew2]; simp only [Function.comp_def]; rw [← hmap2, MeasureTheory.integral_prod _ hprod2]
      have hmean1_int : Integrable (fun w₀ => langMean gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • w₀)) (stdGauss d) :=
        hprod1.integral_prod_left
      rw [hL1, hconst1, ← integral_sub (integrable_const _) hmean1_int, hR2, ← integral_const_mul]
      calc ‖∫ w₀, (langMean gH₁ y θ t n x₀ - langMean gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • w₀)) ∂stdGauss d‖
          ≤ ∫ w₀, ‖langMean gH₁ y θ t n x₀ - langMean gH₁ y θ t (n + k) (langMap gH₁ y t z + σ • w₀)‖ ∂stdGauss d :=
            norm_integral_le_integral_norm _
        _ ≤ ∫ w₀, (1 - t) ^ n * (∫ Wk, ‖x₀ - langChain gH₁ y θ t k (langMap gH₁ y t z + σ • w₀) Wk‖ ∂gaussPi d k) ∂stdGauss d :=
            integral_mono ((integrable_const _).sub hmean1_int).norm
              (hprod2.integral_prod_left.const_mul _) fun w₀ => ihk (langMap gH₁ y t z + σ • w₀)

/-- One-step mean difference bound for `tendsto_langMean_stat`. -/
private lemma langMean_step_diff {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    {y x_min0 : EuclideanSpace ℝ (Fin d)} (hxmin0 : potVGrad gH₁ y x_min0 = 0) (n : ℕ) :
    ‖langMean gH₁ y θ t (n + 1) x_min0 - langMean gH₁ y θ t n x_min0‖ ≤
      (1 - t) ^ n * Real.sqrt (2 * t * θ * (d : ℝ)) := by
  have hL₂ := hObj.hL₂
  have ht4 : t ≤ 1 / 4 := by nlinarith
  have h1t : 0 ≤ 1 - t := by linarith
  have hmean_lip : ∀ (x₁ x₂ : EuclideanSpace ℝ (Fin d)),
      ‖langMean gH₁ y θ t n x₁ - langMean gH₁ y θ t n x₂‖ ≤ (1 - t) ^ n * ‖x₁ - x₂‖ := fun x₁ x₂ => by
    have h1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin0 n x₁).2.1
    have h2 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin0 n x₂).2.1
    unfold langMean; rw [← integral_sub h1 h2]
    calc ‖∫ W, (langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W) ∂gaussPi d n‖
        ≤ ∫ W, ‖langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W‖ ∂gaussPi d n :=
          norm_integral_le_integral_norm _
      _ ≤ ∫ _W, (1 - t) ^ n * ‖x₁ - x₂‖ ∂gaussPi d n :=
          integral_mono (h1.sub h2).norm (integrable_const _) fun W => langChain_contraction hObj ht0.le htM y n x₁ x₂ W
      _ = (1 - t) ^ n * ‖x₁ - x₂‖ := by simp
  have hmp := measurePreserving_splitFinZero d n
  have hfix : langMap gH₁ y t x_min0 = x_min0 := by unfold langMap; rw [hxmin0, smul_zero, sub_zero]
  let σ := Real.sqrt (2 * t * θ)
  have hint_s := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin0 (n + 1) x_min0).2.1
  have hrew : (fun W : Fin (n + 1) → EuclideanSpace ℝ (Fin d) => langChain gH₁ y θ t (n + 1) x_min0 W) =
      (fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
        langChain gH₁ y θ t n (x_min0 + σ • p.1) p.2) ∘ splitFinZero d n := funext fun W => by
    rw [langChain_succ_left, hfix]; rfl
  have hprod_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
      langChain gH₁ y θ t n (x_min0 + σ • p.1) p.2) ((stdGauss d).prod (gaussPi d n)) := by
    have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
        langChain gH₁ y θ t n (x_min0 + σ • p.1) p.2) :=
      (langChain_continuous hObj y θ t n).comp
        ((continuous_const.add ((continuous_const_smul σ).comp continuous_fst)).prodMk continuous_snd)
    rw [← hmp.map_eq]
    exact (MeasureTheory.integrable_map_measure (by rw [hmp.map_eq]; exact hcont.aestronglyMeasurable)
      (splitFinZero d n).measurable.aemeasurable).mpr (hrew ▸ hint_s)
  have hmap := MeasureTheory.integral_map (μ := gaussPi d (n + 1)) (splitFinZero d n).measurable.aemeasurable
    (by rw [hmp.map_eq]; exact hprod_int.aestronglyMeasurable)
    (f := fun p : EuclideanSpace ℝ (Fin d) × (Fin n → EuclideanSpace ℝ (Fin d)) =>
      langChain gH₁ y θ t n (x_min0 + σ • p.1) p.2)
  rw [hmp.map_eq] at hmap
  have hL_eq : langMean gH₁ y θ t (n + 1) x_min0 =
      ∫ w₀, langMean gH₁ y θ t n (x_min0 + σ • w₀) ∂stdGauss d := by
    unfold langMean
    rw [hrew]; simp only [Function.comp_def]; rw [← hmap, MeasureTheory.integral_prod _ hprod_int]
  rw [hL_eq]
  have hconst_eq : langMean gH₁ y θ t n x_min0 = ∫ _w₀, langMean gH₁ y θ t n x_min0 ∂stdGauss d := by
    rw [integral_const, probReal_univ, one_smul]
  have hmean_int : Integrable (fun w₀ => langMean gH₁ y θ t n (x_min0 + σ • w₀)) (stdGauss d) :=
    hprod_int.integral_prod_left
  have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
    (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
  rw [hconst_eq, ← integral_sub hmean_int (integrable_const _)]
  calc ‖∫ w₀, (langMean gH₁ y θ t n (x_min0 + σ • w₀) - langMean gH₁ y θ t n x_min0) ∂stdGauss d‖
      ≤ ∫ w₀, ‖langMean gH₁ y θ t n (x_min0 + σ • w₀) - langMean gH₁ y θ t n x_min0‖ ∂stdGauss d :=
        norm_integral_le_integral_norm _
    _ ≤ ∫ w₀, ((1 - t) ^ n * σ) * ‖w₀‖ ∂stdGauss d := by
        refine integral_mono (hmean_int.sub (integrable_const _)).norm (hn1.const_mul _) fun w₀ => ?_
        have h1 := hmean_lip (x_min0 + σ • w₀) x_min0
        rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)] at h1
        linarith only [h1, show (1 - t) ^ n * (σ * ‖w₀‖) = (1 - t) ^ n * σ * ‖w₀‖ by ring]
    _ = ((1 - t) ^ n * σ) * ∫ w₀, ‖w₀‖ ∂stdGauss d := integral_const_mul _ _
    _ ≤ ((1 - t) ^ n * σ) * Real.sqrt (d : ℝ) :=
        mul_le_mul_of_nonneg_left (stdGauss_integral_norm_le d) (by positivity)
    _ = (1 - t) ^ n * Real.sqrt (2 * t * θ * (d : ℝ)) := by
        dsimp [σ]; rw [mul_assoc, ← Real.sqrt_mul (by positivity)]

/-- Existence of the stationary limit `μ_star` of `langMean gH₁ y θ t n x_min0` via
coordinatewise `ℝ`-Cauchy completeness (fast kernel check, zero `WithLp` `whnf`). -/
private lemma exists_tendsto_langMean_min {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    {y x_min0 : EuclideanSpace ℝ (Fin d)} (hxmin0 : potVGrad gH₁ y x_min0 = 0) :
    ∃ μ_star : EuclideanSpace ℝ (Fin d),
      Tendsto (fun n => langMean gH₁ y θ t n x_min0) atTop (nhds μ_star) := by
  have h1t_lt1 : 1 - t < 1 := by linarith
  have hcauchy_coord : ∀ i : Fin d, ∃ c : ℝ, Tendsto (fun n => (langMean gH₁ y θ t n x_min0) i) atTop (nhds c) := fun i => by
    have hc : CauchySeq (fun n => (langMean gH₁ y θ t n x_min0) i) := by
      refine cauchySeq_of_le_geometric (1 - t) (Real.sqrt (2 * t * θ * (d : ℝ))) h1t_lt1 fun n => ?_
      rw [Real.dist_eq, abs_sub_comm, ← PiLp.sub_apply, ← Real.norm_eq_abs]
      calc ‖(langMean gH₁ y θ t (n + 1) x_min0 - langMean gH₁ y θ t n x_min0) i‖
          ≤ ‖langMean gH₁ y θ t (n + 1) x_min0 - langMean gH₁ y θ t n x_min0‖ := PiLp.norm_apply_le _ i
        _ ≤ Real.sqrt (2 * t * θ * (d : ℝ)) * (1 - t) ^ n := by
            rw [mul_comm]; exact langMean_step_diff hObj hθ ht0 htM hxmin0 n
    exact cauchySeq_tendsto_of_complete hc
  choose c_star hc_star using hcauchy_coord
  let μ_star : EuclideanSpace ℝ (Fin d) := WithLp.toLp 2 c_star
  refine ⟨μ_star, tendsto_iff_norm_sub_tendsto_zero.mpr ?_⟩
  have hsq_tend : Tendsto (fun n => ‖langMean gH₁ y θ t n x_min0 - μ_star‖ ^ 2) atTop (nhds 0) := by
    have hsum_eq : ∀ n, ‖langMean gH₁ y θ t n x_min0 - μ_star‖ ^ 2 =
        ∑ i : Fin d, ((langMean gH₁ y θ t n x_min0) i - c_star i) ^ 2 := fun n => by
      rw [EuclideanSpace.norm_sq_eq]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [Real.norm_eq_abs, sq_abs, PiLp.sub_apply]
    simp_rw [hsum_eq]
    have hcoord0 : ∀ i : Fin d, Tendsto (fun n => ((langMean gH₁ y θ t n x_min0) i - c_star i) ^ 2) atTop (nhds 0) := fun i => by
      have h1 : Tendsto (fun n => (langMean gH₁ y θ t n x_min0) i - c_star i) atTop (nhds 0) := by
        have h := (hc_star i).sub (tendsto_const_nhds (x := c_star i))
        rwa [sub_self] at h
      have h2 := h1.pow 2
      simpa [zero_pow (by norm_num : (2 : ℕ) ≠ 0)] using h2
    have hsum := tendsto_finsetSum Finset.univ fun i _ => hcoord0 i
    simpa using hsum
  have hsqrt := (Real.continuous_sqrt.tendsto 0).comp hsq_tend
  rw [Real.sqrt_zero] at hsqrt
  exact hsqrt.congr fun n => Real.sqrt_sq (norm_nonneg _)

/-- Exact convergence of `langMean gH₁ y θ t n x₀` to `langStatMean gH₁ y θ t` for EVERY `x₀`,
with rate `(1 - t)^n * (‖x₀ - x†‖ + √(2 θ d))`! -/
theorem tendsto_langMean_stat {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x₀ : EuclideanSpace ℝ (Fin d)) :
    Tendsto (fun n => langMean gH₁ y θ t n x₀) atTop (nhds (langStatMean gH₁ y θ t)) ∧
    ∀ {x_min : EuclideanSpace ℝ (Fin d)}, potVGrad gH₁ y x_min = 0 → ∀ n : ℕ,
      ‖langMean gH₁ y θ t n x₀ - langStatMean gH₁ y θ t‖ ≤
        (1 - t) ^ n * (‖x₀ - x_min‖ + Real.sqrt (2 * θ * (d : ℝ))) := by
  have hL₂ := hObj.hL₂
  have ht4 : t ≤ 1 / 4 := by nlinarith
  have h1t : 0 ≤ 1 - t := by linarith
  have h1t_lt1 : 1 - t < 1 := by linarith
  obtain ⟨x_min0, hxmin0, _, _⟩ := exists_potV_minimizer hObj y
  have hmean_lip : ∀ (n : ℕ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)),
      ‖langMean gH₁ y θ t n x₁ - langMean gH₁ y θ t n x₂‖ ≤ (1 - t) ^ n * ‖x₁ - x₂‖ := fun n x₁ x₂ => by
    have h1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin0 n x₁).2.1
    have h2 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin0 n x₂).2.1
    unfold langMean
    rw [← integral_sub h1 h2]
    calc ‖∫ W, (langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W) ∂gaussPi d n‖
        ≤ ∫ W, ‖langChain gH₁ y θ t n x₁ W - langChain gH₁ y θ t n x₂ W‖ ∂gaussPi d n :=
          norm_integral_le_integral_norm _
      _ ≤ ∫ _W, (1 - t) ^ n * ‖x₁ - x₂‖ ∂gaussPi d n :=
          integral_mono (h1.sub h2).norm (integrable_const _) fun W => langChain_contraction hObj ht0.le htM y n x₁ x₂ W
      _ = (1 - t) ^ n * ‖x₁ - x₂‖ := by simp
  obtain ⟨μ_star, hμ_star⟩ := exists_tendsto_langMean_min hObj hθ ht0 htM hxmin0
  have htend_any : ∀ z : EuclideanSpace ℝ (Fin d),
      Tendsto (fun n => langMean gH₁ y θ t n z) atTop (nhds μ_star) := fun z => by
    have hdiff0 : Tendsto (fun n => ‖langMean gH₁ y θ t n z - langMean gH₁ y θ t n x_min0‖) atTop (nhds 0) := by
      refine squeeze_zero (fun n => norm_nonneg _) (fun n => hmean_lip n z x_min0) ?_
      have h0 := (tendsto_pow_atTop_nhds_zero_of_lt_one h1t h1t_lt1).mul_const ‖z - x_min0‖
      rwa [zero_mul] at h0
    have hsub0 : Tendsto (fun n => langMean gH₁ y θ t n z - langMean gH₁ y θ t n x_min0) atTop (nhds 0) :=
      tendsto_zero_iff_norm_tendsto_zero.mpr hdiff0
    have hsum := hsub0.add hμ_star
    rw [zero_add] at hsum
    exact hsum.congr fun n => sub_add_cancel _ _
  have hstat_eq : langStatMean gH₁ y θ t = μ_star := (htend_any y).limUnder_eq
  rw [hstat_eq]
  refine ⟨htend_any x₀, fun {x_min} hxmin n => ?_⟩
  -- Compare `langMean n x₀` against `langMean (n + m) x_min` and let `m → ∞`!
  have hdist_m : ∀ m : ℕ, ‖langMean gH₁ y θ t n x₀ - langMean gH₁ y θ t (n + m) x_min‖ ≤
      (1 - t) ^ n * (‖x₀ - x_min‖ + Real.sqrt (2 * θ * (d : ℝ))) := fun m => by
    have h1 := langMean_shift_bound hObj hθ ht0 htM hxmin x₀ n m x_min
    have ⟨hsq_m, hvec_m, hbd_m⟩ := langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin m x_min
    rw [sub_self, norm_zero, zero_pow (by norm_num), mul_zero, zero_add] at hbd_m
    have hnorm_m : ∫ Wm, ‖langChain gH₁ y θ t m x_min Wm - x_min‖ ∂gaussPi d m ≤ Real.sqrt (2 * θ * (d : ℝ)) := by
      have hsq_j := sq_integral_le_integral_sq (P := gaussPi d m)
        (f := fun Wm => ‖langChain gH₁ y θ t m x_min Wm - x_min‖) (hvec_m.sub (integrable_const x_min)).norm hsq_m
      have h := Real.sqrt_le_sqrt (le_trans hsq_j hbd_m)
      rwa [Real.sqrt_sq (integral_nonneg fun _ => norm_nonneg _)] at h
    have htri_int : ∫ Wm, ‖x₀ - langChain gH₁ y θ t m x_min Wm‖ ∂gaussPi d m ≤
        ‖x₀ - x_min‖ + Real.sqrt (2 * θ * (d : ℝ)) := by
      have hpt : ∀ Wm, ‖x₀ - langChain gH₁ y θ t m x_min Wm‖ ≤
          ‖x₀ - x_min‖ + ‖langChain gH₁ y θ t m x_min Wm - x_min‖ := fun Wm => by
        rw [norm_sub_rev (langChain gH₁ y θ t m x_min Wm) x_min]
        have heq : x₀ - langChain gH₁ y θ t m x_min Wm = (x₀ - x_min) + (x_min - langChain gH₁ y θ t m x_min Wm) := by abel
        rw [heq]; exact norm_add_le _ _
      have hnorm_int : Integrable (fun Wm => ‖langChain gH₁ y θ t m x_min Wm - x_min‖) (gaussPi d m) :=
        (hvec_m.sub (integrable_const x_min)).norm
      calc ∫ Wm, ‖x₀ - langChain gH₁ y θ t m x_min Wm‖ ∂gaussPi d m
          ≤ ∫ Wm, (‖x₀ - x_min‖ + ‖langChain gH₁ y θ t m x_min Wm - x_min‖) ∂gaussPi d m :=
            integral_mono ((integrable_const x₀).sub hvec_m).norm
              ((integrable_const _).add hnorm_int) hpt
        _ = ‖x₀ - x_min‖ + ∫ Wm, ‖langChain gH₁ y θ t m x_min Wm - x_min‖ ∂gaussPi d m := by
            rw [integral_add (integrable_const _) hnorm_int,
              integral_const, probReal_univ, one_smul]
        _ ≤ ‖x₀ - x_min‖ + Real.sqrt (2 * θ * (d : ℝ)) := by linarith
    exact le_trans h1 (mul_le_mul_of_nonneg_left htri_int (pow_nonneg h1t n))
  have hadd_n : Tendsto (fun m => n + m) atTop atTop :=
    (tendsto_add_atTop_nat n).congr fun m => Nat.add_comm m n
  have htend_m : Tendsto (fun m => ‖langMean gH₁ y θ t n x₀ - langMean gH₁ y θ t (n + m) x_min‖) atTop
      (nhds ‖langMean gH₁ y θ t n x₀ - μ_star‖) :=
    ((tendsto_const_nhds.sub ((htend_any x_min).comp hadd_n)).norm)
  exact le_of_tendsto htend_m (Filter.Eventually.of_forall hdist_m)

/-- One-step energy descent for the Langevin chain started at `x_min`:
`(s / M) * E[‖∇ V(X_j)‖²] ≤ a_j - a_{j+1} + 2 s θ d`. -/
private lemma langChain_grad_sq_descent {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ s : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (hs0 : 0 < s) (hsM : s * (1 + L₂) ≤ 1 / 4)
    {y x_min : EuclideanSpace ℝ (Fin d)} (hxmin : potVGrad gH₁ y x_min = 0) (j : ℕ) :
    let M := 1 + L₂
    (s / M) * (∫ W, ‖potVGrad gH₁ y (langChain gH₁ y θ s j x_min W)‖ ^ 2 ∂gaussPi d j) ≤
      (∫ W, ‖langChain gH₁ y θ s j x_min W - x_min‖ ^ 2 ∂gaussPi d j) -
      (∫ W, ‖langChain gH₁ y θ s (j + 1) x_min W - x_min‖ ^ 2 ∂gaussPi d (j + 1)) +
      2 * s * θ * (d : ℝ) := by
  intro M
  have hL₂ := hObj.hL₂
  have hM1 : 1 ≤ M := by dsimp [M]; linarith
  have hM0 : 0 < M := by linarith
  have hs4 : s ≤ 1 / 4 := by dsimp [M] at *; nlinarith
  have hmp := measurePreserving_splitFinSucc d j
  have ⟨hsq_j, _, _⟩ := langChain_sq_integrable_and_bound hObj hθ hs0 hsM hxmin j x_min
  have ⟨hsq_j1, _, _⟩ := langChain_sq_integrable_and_bound hObj hθ hs0 hsM hxmin (j + 1) x_min
  let σs := Real.sqrt (2 * s * θ)
  have hσs_sq : σs ^ 2 = 2 * s * θ := Real.sq_sqrt (by positivity)
  have hfix : langMap gH₁ y s x_min = x_min := by unfold langMap; rw [hxmin, smul_zero, sub_zero]
  have hT_int : Integrable (fun W₁ => ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min‖ ^ 2) (gaussPi d j) :=
    Integrable.mono' hsq_j
      ((((continuous_langMap hObj y s).comp
        ((langChain_continuous hObj y θ s j).comp (continuous_const.prodMk continuous_id))).sub continuous_const).norm.pow 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun W₁ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        have h1 := langMap_lip hObj hs0.le hsM y (langChain gH₁ y θ s j x_min W₁) x_min
        rw [hfix] at h1
        have h2 := le_trans h1 (mul_le_of_le_one_left (norm_nonneg _) (by linarith : 1 - s ≤ 1))
        exact sq_le_sq' (by
          linarith [norm_nonneg (langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min),
            norm_nonneg (langChain gH₁ y θ s j x_min W₁ - x_min)]) h2)
  have ha_next : (∫ W, ‖langChain gH₁ y θ s (j + 1) x_min W - x_min‖ ^ 2 ∂gaussPi d (j + 1)) =
      (∫ W₁, ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min‖ ^ 2 ∂gaussPi d j) + 2 * s * θ * (d : ℝ) := by
    have hprod_int : Integrable (fun p : (Fin j → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
        ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min p.1) + σs • p.2 - x_min‖ ^ 2) ((gaussPi d j).prod (stdGauss d)) := by
      have hcont : Continuous (fun p : (Fin j → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
          ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min p.1) + σs • p.2 - x_min‖ ^ 2) :=
        ((((continuous_langMap hObj y s).comp
          ((langChain_continuous hObj y θ s j).comp (continuous_const.prodMk continuous_fst))).add
          ((continuous_const_smul σs).comp continuous_snd)).sub continuous_const).norm.pow 2
      rw [← hmp.map_eq]
      exact (MeasureTheory.integrable_map_measure (by rw [hmp.map_eq]; exact hcont.aestronglyMeasurable)
        (splitFinSucc d j).measurable.aemeasurable).mpr hsq_j1
    have hmap := MeasureTheory.integral_map (μ := gaussPi d (j + 1)) (splitFinSucc d j).measurable.aemeasurable
      (by rw [hmp.map_eq]; exact hprod_int.aestronglyMeasurable)
      (f := fun p : (Fin j → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
        ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min p.1) + σs • p.2 - x_min‖ ^ 2)
    rw [hmp.map_eq] at hmap
    change ∫ W, (fun p : (Fin j → EuclideanSpace ℝ (Fin d)) × EuclideanSpace ℝ (Fin d) =>
      ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min p.1) + σs • p.2 - x_min‖ ^ 2) (splitFinSucc d j W) ∂gaussPi d (j + 1) = _
    rw [← hmap, MeasureTheory.integral_prod _ hprod_int]
    have hinner : ∀ W₁, ∫ w₂, ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) + σs • w₂ - x_min‖ ^ 2 ∂stdGauss d =
        ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min‖ ^ 2 + 2 * s * θ * (d : ℝ) := fun W₁ => by
      have hrew : (fun w₂ => ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) + σs • w₂ - x_min‖ ^ 2) =
          fun w₂ => ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min‖ ^ 2 +
            2 * σs * inner ℝ (langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min) w₂ + σs ^ 2 * ‖w₂‖ ^ 2 :=
        funext fun w₂ => by
          rw [add_sub_right_comm, norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
            abs_of_nonneg (Real.sqrt_nonneg _), mul_pow]; ring
      rw [hrew]
      have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
        (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
      have hint_in : Integrable (fun w₂ => inner ℝ (langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min) w₂) (stdGauss d) :=
        Integrable.mono' (hn1.const_mul _)
          (innerSL ℝ _).continuous.aestronglyMeasurable (Filter.Eventually.of_forall fun w₂ => by
            rw [Real.norm_eq_abs]; exact abs_real_inner_le_norm _ _)
      have h12 : Integrable (fun w₂ => ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min‖ ^ 2 +
          2 * σs * inner ℝ (langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min) w₂) (stdGauss d) :=
        (integrable_const _).add (hint_in.const_mul _)
      rw [integral_add h12 ((stdGauss_integrable_norm_pow d 2).const_mul _),
        integral_add (integrable_const _) (hint_in.const_mul _), integral_const, probReal_univ, one_smul,
        integral_const_mul, stdGauss_integral_inner, mul_zero, add_zero, integral_const_mul,
        stdGauss_integral_norm_sq d, hσs_sq]
    simp_rw [hinner]
    rw [integral_add hT_int (integrable_const _), integral_const, probReal_univ, one_smul]
  have hpt_desc : ∀ x : EuclideanSpace ℝ (Fin d),
      ‖langMap gH₁ y s x - x_min‖ ^ 2 + (s / M) * ‖potVGrad gH₁ y x‖ ^ 2 ≤ ‖x - x_min‖ ^ 2 := fun x => by
    have hsp : langMap gH₁ y s x - x_min = (x - x_min) - s • potVGrad gH₁ y x := by unfold langMap; abel
    rw [hsp, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos hs0, mul_pow, real_inner_smul_right, real_inner_comm]
    have hc := (potV_cocoercive hObj y x x_min).2
    rw [hxmin, sub_zero] at hc
    have hM_ineq : s ^ 2 + s / M ≤ 2 * s / M := by
      have hs1 : s ≤ 1 / M := by rw [le_div_iff₀ hM0]; dsimp [M] at *; linarith
      have hs2 : s ^ 2 ≤ s / M := by
        have h := mul_le_mul_of_nonneg_left hs1 hs0.le
        linarith only [h, show s * s = s ^ 2 by ring, show s * (1 / M) = s / M by ring]
      linarith only [hs2, show s / M + s / M = 2 * s / M by ring]
    have h1 : (2 * s / M) * ‖potVGrad gH₁ y x‖ ^ 2 ≤ 2 * s * inner ℝ (potVGrad gH₁ y x) (x - x_min) := by
      have := mul_le_mul_of_nonneg_left hc (div_nonneg (by positivity : 0 ≤ 2 * s) hM0.le)
      rw [show (2 * s / M) * (M * inner ℝ (potVGrad gH₁ y x) (x - x_min)) =
        2 * s * inner ℝ (potVGrad gH₁ y x) (x - x_min) by field_simp [hM0.ne']] at this
      exact this
    nlinarith only [hM_ineq, h1, sq_nonneg ‖potVGrad gH₁ y x‖]
  have hg_int : Integrable (fun W₁ => ‖potVGrad gH₁ y (langChain gH₁ y θ s j x_min W₁)‖ ^ 2) (gaussPi d j) := by
    refine Integrable.mono' (hsq_j.const_mul (M ^ 2))
      (((hObj.continuous_grad.add (continuous_id.sub continuous_const)).comp
        ((langChain_continuous hObj y θ s j).comp (continuous_const.prodMk continuous_id))).norm.pow 2).aestronglyMeasurable
      (Filter.Eventually.of_forall fun W₁ => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        have hlip : ‖potVGrad gH₁ y (langChain gH₁ y θ s j x_min W₁)‖ ≤ M * ‖langChain gH₁ y θ s j x_min W₁ - x_min‖ := by
          rw [show potVGrad gH₁ y (langChain gH₁ y θ s j x_min W₁) =
            (gH₁ (langChain gH₁ y θ s j x_min W₁) - gH₁ x_min) + (langChain gH₁ y θ s j x_min W₁ - x_min) by
            have : gH₁ x_min + (x_min - y) = 0 := hxmin
            unfold potVGrad; rw [← sub_zero (gH₁ _ + _), ← this]; abel]
          have htri := norm_add_le (gH₁ (langChain gH₁ y θ s j x_min W₁) - gH₁ x_min) (langChain gH₁ y θ s j x_min W₁ - x_min)
          have hl := hObj.grad_lip (langChain gH₁ y θ s j x_min W₁) x_min
          dsimp [M]; linarith
        have hsq := sq_le_sq' (by
          linarith [norm_nonneg (potVGrad gH₁ y (langChain gH₁ y θ s j x_min W₁)),
            mul_nonneg hM0.le (norm_nonneg (langChain gH₁ y θ s j x_min W₁ - x_min))]) hlip
        rwa [mul_pow] at hsq)
  have hsum_int : Integrable (fun W₁ => ‖langMap gH₁ y s (langChain gH₁ y θ s j x_min W₁) - x_min‖ ^ 2 +
      (s / M) * ‖potVGrad gH₁ y (langChain gH₁ y θ s j x_min W₁)‖ ^ 2) (gaussPi d j) :=
    hT_int.add (hg_int.const_mul (s / M))
  have hint_m := integral_mono hsum_int hsq_j fun W₁ => hpt_desc _
  rw [integral_add hT_int (hg_int.const_mul (s / M)), integral_const_mul] at hint_m
  linarith only [ha_next, hint_m]

/-- Deterministic 1-step contraction for the dyadic paired Langevin step (`t` vs `t/2`). -/
private lemma dyadic_pairedStep_bound {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (_hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y x z w₁ w₂ : EuclideanSpace ℝ (Fin d)) :
    let s := t / 2
    let M := 1 + L₂
    let z' := langMap gH₁ y s z + Real.sqrt (2 * s * θ) • w₁
    let z'' := langMap gH₁ y s z' + Real.sqrt (2 * s * θ) • w₂
    let x' := langMap gH₁ y t x + Real.sqrt (2 * t * θ) • ((Real.sqrt 2)⁻¹ • (w₁ + w₂))
    ‖x' - z''‖ ^ 2 ≤ (1 - t / 2) * ‖x - z‖ ^ 2 + t * M * ‖z' - z‖ ^ 2 := by
  intro s M z' z'' x'
  have hL₂ := hObj.hL₂
  have hM1 : 1 ≤ M := by dsimp [M]; linarith
  have hM0 : 0 < M := by linarith
  have hnoise : Real.sqrt (2 * t * θ) • ((Real.sqrt 2)⁻¹ • (w₁ + w₂)) =
      Real.sqrt (2 * s * θ) • w₁ + Real.sqrt (2 * s * θ) • w₂ := by
    rw [smul_smul, smul_add]
    have hsc : Real.sqrt (2 * t * θ) * (Real.sqrt 2)⁻¹ = Real.sqrt (2 * s * θ) := by
      have h1 : 2 * t * θ = 2 * (2 * s * θ) := by dsimp [s]; ring
      rw [h1, Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 2), mul_comm (Real.sqrt 2), mul_assoc,
        mul_inv_cancel₀ (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)).ne', mul_one]
    rw [hsc]
  set b₁ := potVGrad gH₁ y x - potVGrad gH₁ y z
  set b₂ := potVGrad gH₁ y x - potVGrad gH₁ y z'
  have hdiff_eq : x' - z'' = (x - z) - (t / 2) • (b₁ + b₂) := by
    dsimp [x', z'']; rw [hnoise]; dsimp [z', b₁, b₂, langMap, s]; module
  rw [hdiff_eq, norm_sub_sq_real, norm_smul, Real.norm_eq_abs, abs_of_pos (by positivity : 0 < t / 2),
    real_inner_smul_right, real_inner_comm (b₁ + b₂) (x - z), inner_add_left]
  have hc1 := (potV_cocoercive hObj y x z).1
  have hc2 := (potV_cocoercive hObj y x z').1
  change (1 / 2 : ℝ) * ‖x - z‖ ^ 2 + (1 / (2 * M)) * ‖b₁‖ ^ 2 ≤ inner ℝ b₁ (x - z) at hc1
  change (1 / 2 : ℝ) * ‖x - z'‖ ^ 2 + (1 / (2 * M)) * ‖b₂‖ ^ 2 ≤ inner ℝ b₂ (x - z') at hc2
  have hyoung : -((1 / (4 * M)) * ‖b₂‖ ^ 2 + M * ‖z' - z‖ ^ 2) ≤ inner ℝ b₂ (z' - z) := by
    have hcs := abs_real_inner_le_norm b₂ (z' - z)
    have hsq : 0 ≤ (‖b₂‖ / (2 * Real.sqrt M) - Real.sqrt M * ‖z' - z‖) ^ 2 := sq_nonneg _
    have hexp : (‖b₂‖ / (2 * Real.sqrt M) - Real.sqrt M * ‖z' - z‖) ^ 2 =
        (1 / (4 * M)) * ‖b₂‖ ^ 2 + M * ‖z' - z‖ ^ 2 - ‖b₂‖ * ‖z' - z‖ := by
      rw [sub_sq, div_pow, mul_pow, mul_pow, Real.sq_sqrt hM0.le]
      have hs0' : Real.sqrt M ≠ 0 := (Real.sqrt_pos.mpr hM0).ne'
      field_simp [hs0', hM0.ne']; ring
    linarith only [neg_abs_le (inner ℝ b₂ (z' - z)), hcs, hsq, hexp]
  have hb2_in : (1 / (4 * M)) * ‖b₂‖ ^ 2 - M * ‖z' - z‖ ^ 2 ≤ inner ℝ b₂ (x - z) := by
    have hsp : inner ℝ b₂ (x - z) = inner ℝ b₂ (x - z') + inner ℝ b₂ (z' - z) := by
      rw [← inner_add_right, show (x - z') + (z' - z) = x - z by abel]
    have hM_half : 1 / (2 * M) - 1 / (4 * M) = 1 / (4 * M) := by field_simp [hM0.ne']; ring
    nlinarith only [hsp, hc2, hyoung, hM_half, sq_nonneg ‖x - z'‖, sq_nonneg ‖b₂‖]
  have hsum_b : ‖b₁ + b₂‖ ^ 2 ≤ 2 * ‖b₁‖ ^ 2 + 2 * ‖b₂‖ ^ 2 := by
    have h1 := norm_add_sq_real b₁ b₂; have h2 := norm_sub_sq_real b₁ b₂
    nlinarith only [h1, h2, sq_nonneg ‖b₁ - b₂‖]
  have ht_b : (t / 2) ^ 2 * (2 * ‖b₁‖ ^ 2 + 2 * ‖b₂‖ ^ 2) ≤ t * ((1 / (2 * M)) * ‖b₁‖ ^ 2 + (1 / (4 * M)) * ‖b₂‖ ^ 2) := by
    have h1 : t / 2 ≤ 1 / (4 * M) := by
      rw [div_le_div_iff₀ (by norm_num) (by positivity)]; dsimp [M] at *; linarith
    have hM_le : 1 / (4 * M) ≤ 1 / (2 * M) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]; linarith
    have h1' : t / 2 ≤ 1 / (2 * M) := le_trans h1 hM_le
    have hb1 : (t / 2) ^ 2 * (2 * ‖b₁‖ ^ 2) ≤ t * ((1 / (2 * M)) * ‖b₁‖ ^ 2) := by
      rw [show (t / 2) ^ 2 * (2 * ‖b₁‖ ^ 2) = t * ((t / 2) * ‖b₁‖ ^ 2) by ring]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h1' (sq_nonneg _)) ht0.le
    have hb2 : (t / 2) ^ 2 * (2 * ‖b₂‖ ^ 2) ≤ t * ((1 / (4 * M)) * ‖b₂‖ ^ 2) := by
      rw [show (t / 2) ^ 2 * (2 * ‖b₂‖ ^ 2) = t * ((t / 2) * ‖b₂‖ ^ 2) by ring]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h1 (sq_nonneg _)) ht0.le
    linarith only [hb1, hb2]
  have h1 : t * ((1 / 2 : ℝ) * ‖x - z‖ ^ 2 + (1 / (2 * M)) * ‖b₁‖ ^ 2 + (1 / (4 * M)) * ‖b₂‖ ^ 2 - M * ‖z' - z‖ ^ 2) ≤
      t * (inner ℝ b₁ (x - z) + inner ℝ b₂ (x - z)) :=
    mul_le_mul_of_nonneg_left (by linarith only [hc1, hb2_in]) ht0.le
  have h2 : (t / 2) ^ 2 * ‖b₁ + b₂‖ ^ 2 ≤ (t / 2) ^ 2 * (2 * ‖b₁‖ ^ 2 + 2 * ‖b₂‖ ^ 2) :=
    mul_le_mul_of_nonneg_left hsum_b (sq_nonneg _)
  nlinarith only [h1, h2, ht_b]

/-- Geometric sum and summation-by-parts bounds for `r = 1 - t/2`. -/
private lemma dyadic_geom_and_parts_bound {t B : ℝ} (ht0 : 0 < t) (ht4 : t ≤ 1 / 4) (hB : 0 ≤ B)
    (aSeq : ℕ → ℝ) (ha0 : aSeq 0 = 0) (ha_bd : ∀ j, 0 ≤ aSeq j ∧ aSeq j ≤ B) (n : ℕ) :
    let r := 1 - t / 2
    (∑ k ∈ Finset.range n, r ^ (n - 1 - k) ≤ 2 / t) ∧
    (∑ k ∈ Finset.range n, r ^ (n - 1 - k) * (aSeq (2 * k) - aSeq (2 * (k + 1))) ≤ B) := by
  intro r
  have hr0 : 0 ≤ r := by dsimp [r]; linarith
  have hr1 : r < 1 := by dsimp [r]; linarith
  have hgeom_sum : ∑ k ∈ Finset.range n, r ^ (n - 1 - k) ≤ 2 / t := by
    have hmul : (t / 2) * ∑ k ∈ Finset.range n, r ^ (n - 1 - k) = 1 - r ^ n := by
      cases n with
      | zero => simp
      | succ m =>
          rw [Finset.mul_sum]
          have htel : ∀ k ∈ Finset.range (m + 1), (t / 2) * r ^ (m - k) = r ^ (m - k) - r ^ (m + 1 - k) := fun k hk => by
            have hkm : k ≤ m := Nat.lt_succ_iff.mp (Finset.mem_range.mp hk)
            have he : m + 1 - k = (m - k) + 1 := by omega
            rw [he, pow_succ']; dsimp [r]; ring
          have hsum_eq : ∑ k ∈ Finset.range (m + 1), (t / 2) * r ^ (m + 1 - 1 - k) =
              ∑ k ∈ Finset.range (m + 1), (r ^ (m - k) - r ^ (m + 1 - k)) :=
            Finset.sum_congr rfl fun k hk => by simpa using htel k hk
          rw [hsum_eq]
          have hgen : ∀ j : ℕ, ∑ k ∈ Finset.range j, (r ^ (j - 1 - k) - r ^ (j - k)) = 1 - r ^ j := by
            intro j; induction j with
            | zero => simp
            | succ j ihj =>
                rw [Finset.sum_range_succ]
                have hshift : ∑ k ∈ Finset.range j, (r ^ (j - k) - r ^ (j + 1 - k)) =
                    r * ∑ k ∈ Finset.range j, (r ^ (j - 1 - k) - r ^ (j - k)) := by
                  rw [Finset.mul_sum]
                  refine Finset.sum_congr rfl fun k hk => ?_
                  have hkj : k < j := Finset.mem_range.mp hk
                  have e1 : j - k = (j - 1 - k) + 1 := by omega
                  have e2 : j + 1 - k = (j - k) + 1 := by omega
                  rw [e2, pow_succ', e1, pow_succ']; ring
                simp only [Nat.add_sub_cancel, Nat.sub_self, pow_zero, show j + 1 - j = 1 by omega, pow_one]
                rw [hshift, ihj, pow_succ']; ring
          simpa using hgen (m + 1)
    rw [le_div_iff₀ ht0]
    linarith [pow_nonneg hr0 n]
  have hparts : ∑ k ∈ Finset.range n, r ^ (n - 1 - k) * (aSeq (2 * k) - aSeq (2 * (k + 1))) ≤ B := by
    cases n with
    | zero => simpa using hB
    | succ m =>
        have hrew_p : ∑ k ∈ Finset.range (m + 1), r ^ (m - k) * (aSeq (2 * k) - aSeq (2 * (k + 1))) =
            r ^ m * aSeq 0 - aSeq (2 * (m + 1)) +
            ∑ k ∈ Finset.range m, (r ^ (m - (k + 1)) - r ^ (m - k)) * aSeq (2 * (k + 1)) := by
          have h1 : ∑ k ∈ Finset.range (m + 1), r ^ (m - k) * (aSeq (2 * k) - aSeq (2 * (k + 1))) =
              (∑ k ∈ Finset.range (m + 1), r ^ (m - k) * aSeq (2 * k)) -
              (∑ k ∈ Finset.range (m + 1), r ^ (m - k) * aSeq (2 * (k + 1))) := by
            rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun _ _ => by ring
          rw [h1, Finset.sum_range_succ' (fun k => r ^ (m - k) * aSeq (2 * k)),
            Finset.sum_range_succ (fun k => r ^ (m - k) * aSeq (2 * (k + 1)))]
          simp only [Nat.sub_zero, Nat.sub_self, pow_zero, one_mul, mul_zero]
          have h2 : (∑ k ∈ Finset.range m, r ^ (m - (k + 1)) * aSeq (2 * (k + 1))) -
              (∑ k ∈ Finset.range m, r ^ (m - k) * aSeq (2 * (k + 1))) =
              ∑ k ∈ Finset.range m, (r ^ (m - (k + 1)) - r ^ (m - k)) * aSeq (2 * (k + 1)) := by
            rw [← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun _ _ => by ring
          linarith only [h2]
        have hsum_bd : ∑ k ∈ Finset.range m, (r ^ (m - (k + 1)) - r ^ (m - k)) * aSeq (2 * (k + 1)) ≤
            ∑ k ∈ Finset.range m, (r ^ (m - (k + 1)) - r ^ (m - k)) * B := by
          refine Finset.sum_le_sum fun k hk => ?_
          have hkm : k < m := Finset.mem_range.mp hk
          have hmono : r ^ (m - k) ≤ r ^ (m - (k + 1)) := pow_le_pow_of_le_one hr0 hr1.le (by omega)
          exact mul_le_mul_of_nonneg_left (ha_bd _).2 (sub_nonneg.mpr hmono)
        have hsum_tel_all : ∀ m' : ℕ, ∑ k ∈ Finset.range m', (r ^ (m' - (k + 1)) - r ^ (m' - k)) = 1 - r ^ m' := by
          intro m'; induction m' with
          | zero => simp
          | succ j ihj =>
              rw [Finset.sum_range_succ]
              have hsh : ∑ k ∈ Finset.range j, (r ^ (j + 1 - (k + 1)) - r ^ (j + 1 - k)) =
                  r * ∑ k ∈ Finset.range j, (r ^ (j - (k + 1)) - r ^ (j - k)) := by
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl fun k hk => ?_
                have hkj : k < j := Finset.mem_range.mp hk
                have e1 : j + 1 - (k + 1) = (j - (k + 1)) + 1 := by omega
                have e2 : j + 1 - k = (j - k) + 1 := by omega
                rw [e1, e2, pow_succ', pow_succ']; ring
              simp only [Nat.sub_self, pow_zero, show j + 1 - j = 1 by omega, pow_one]
              rw [hsh, ihj, pow_succ']; ring
        have h_eval : ∑ k ∈ Finset.range m, (r ^ (m - (k + 1)) - r ^ (m - k)) * B = (1 - r ^ m) * B := by
          rw [← Finset.sum_mul, hsum_tel_all m]
        simp only [Nat.add_sub_cancel]
        rw [hrew_p, ha0, mul_zero, zero_sub]
        have hm1 : 0 ≤ aSeq (2 * (m + 1)) := (ha_bd _).1
        have hrm : 0 ≤ r ^ m := pow_nonneg hr0 m
        have hprod_le : (1 - r ^ m) * B ≤ B := by
          calc (1 - r ^ m) * B ≤ 1 * B := mul_le_mul_of_nonneg_right (by linarith) hB
            _ = B := one_mul _
        linarith only [hsum_bd, h_eval, hm1, hprod_le]
  exact ⟨hgeom_sum, hparts⟩

/-- Dyadic halving step bound (`main.tex` lines 1584–1595):
`‖langStatMean t - langStatMean (t / 2)‖ ≤ 3 * √(t * (1 + L₂) * θ * d)`. -/
theorem langStatMean_dyadic_diff {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y : EuclideanSpace ℝ (Fin d)) :
    ‖langStatMean gH₁ y θ t - langStatMean gH₁ y θ (t / 2)‖ ≤
      3 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ)) := by
  set M := 1 + L₂
  set s := t / 2
  have hL₂ := hObj.hL₂
  have hM1 : 1 ≤ M := by dsimp [M]; linarith
  have hM0 : 0 < M := by linarith
  have hs0 : 0 < s := by dsimp [s]; positivity
  have hsM : s * M ≤ 1 / 8 := by dsimp [s, M]; linarith
  have hsM_4 : s * (1 + L₂) ≤ 1 / 4 := by dsimp [M] at hsM; linarith
  have ht4 : t ≤ 1 / 4 := by nlinarith
  obtain ⟨x_min, hxmin, _, _⟩ := exists_potV_minimizer hObj y
  -- Define paired `k`-step chain `(X_k, Z_k)` driven by `2 k` i.i.d. Gaussians `ω : Fin (2 * k) → E`!
  -- `W_full i = (1/√2) • (ω (2i) + ω (2i+1))` gives `X_k` (step `t`, `k` steps), while `ω` gives `Z_k` (step `s = t/2`, `2k` steps)!
  let pairedStep : (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) →
      (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) →
      (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) := fun xz ww =>
    let x := xz.1; let z := xz.2
    let z' := langMap gH₁ y s z + Real.sqrt (2 * s * θ) • ww.1
    let z'' := langMap gH₁ y s z' + Real.sqrt (2 * s * θ) • ww.2
    let x' := langMap gH₁ y t x + Real.sqrt (2 * t * θ) • ((Real.sqrt 2)⁻¹ • (ww.1 + ww.2))
    (x', z'')
  let pairedChain : ∀ k : ℕ, (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) →
      EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) :=
    Nat.rec (fun _ => (x_min, x_min)) (fun k prev W =>
      pairedStep (prev (fun i : Fin k => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)) (W ⟨k, Nat.lt_succ_self k⟩))
  let pairGauss : Measure (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) := (stdGauss d).prod (stdGauss d)
  let pairPi : ∀ k : ℕ, Measure (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) :=
    fun k => Measure.pi fun _ : Fin k => pairGauss
  have hprob_pi : ∀ k, IsProbabilityMeasure (pairPi k) := fun k => by dsimp [pairPi, pairGauss]; infer_instance
  have hdet_step : ∀ (x z w₁ w₂ : EuclideanSpace ℝ (Fin d)),
      let z' := langMap gH₁ y s z + Real.sqrt (2 * s * θ) • w₁
      ‖(pairedStep (x, z) (w₁, w₂)).1 - (pairedStep (x, z) (w₁, w₂)).2‖ ^ 2 ≤
        (1 - t / 2) * ‖x - z‖ ^ 2 + t * M * ‖z' - z‖ ^ 2 := fun x z w₁ w₂ =>
    dyadic_pairedStep_bound hObj hθ ht0 htM y x z w₁ w₂
  -- Marginal identification: under `pairPi k`, `(pairedChain k W).1` has the exact mean `langMean t k x_min`,
  -- and `(pairedChain k W).2` has the exact mean `langMean s (2*k) x_min` and same law as `langChain s (2*k) x_min`!
  -- Let's check exact law equivalence via measurable maps `projFull : (Fin k → E × E) → (Fin k → E)` and `projHalf : (Fin k → E × E) → (Fin (2*k) → E)`!
  let projFull : ∀ k : ℕ, (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) →
      (Fin k → EuclideanSpace ℝ (Fin d)) := fun k W i => (Real.sqrt 2)⁻¹ • ((W i).1 + (W i).2)
  let projHalf : ∀ k : ℕ, (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) →
      (Fin (2 * k) → EuclideanSpace ℝ (Fin d)) := fun k W j =>
    if j.1 % 2 = 0 then (W ⟨j.1 / 2, by have := j.2; omega⟩).1 else (W ⟨j.1 / 2, by have := j.2; omega⟩).2
  have hmp_full : ∀ k, MeasurePreserving (projFull k) (pairPi k) (gaussPi d k) := fun k => by
    have h1 : MeasurePreserving (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        (Real.sqrt 2)⁻¹ • (p.1 + p.2)) pairGauss (stdGauss d) := by
      have hab : ((Real.sqrt 2)⁻¹) ^ 2 + ((Real.sqrt 2)⁻¹) ^ 2 = 1 := by
        rw [inv_pow, Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]; norm_num
      have hlaw := stdGauss_add_indep (d := d) hab
      have heq : (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => (Real.sqrt 2)⁻¹ • (p.1 + p.2)) =
          fun p => (Real.sqrt 2)⁻¹ • p.1 + (Real.sqrt 2)⁻¹ • p.2 := funext fun p => smul_add _ _ _
      refine ⟨(continuous_const_smul _).measurable.comp (continuous_fst.add continuous_snd).measurable, ?_⟩
      rw [heq]; exact hlaw
    exact MeasureTheory.measurePreserving_pi _ _ (fun _ => h1)
  have hmp_half : ∀ k, MeasurePreserving (projHalf k) (pairPi k) (gaussPi d (2 * k)) := fun k => by
    let e2 : Fin (2 * k) ≃ Fin k × Fin 2 :=
      { toFun := fun j => (⟨j.1 / 2, by have := j.2; omega⟩, ⟨j.1 % 2, Nat.mod_lt _ (by norm_num)⟩)
        invFun := fun p => ⟨2 * p.1.1 + p.2.1, by have := p.1.2; have := p.2.2; omega⟩
        left_inv := fun j => by ext; dsimp only; omega
        right_inv := fun ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ => by ext <;> dsimp only <;> omega }
    have hm_half : Measurable (projHalf k) := measurable_pi_iff.mpr fun j => by
      dsimp only [projHalf]; split_ifs
      · exact measurable_fst.comp (measurable_pi_apply _)
      · exact measurable_snd.comp (measurable_pi_apply _)
    refine ⟨hm_half, ?_⟩
    symm; refine Measure.pi_eq fun s hs => ?_
    rw [Measure.map_apply hm_half (MeasurableSet.univ_pi hs)]
    have hpre : projHalf k ⁻¹' Set.univ.pi s =
        Set.univ.pi fun i : Fin k => s ⟨2 * i.1, by have := i.2; omega⟩ ×ˢ s ⟨2 * i.1 + 1, by have := i.2; omega⟩ := by
      ext W; simp only [Set.mem_preimage, Set.mem_univ_pi, Set.mem_prod]; constructor
      · intro h i
        have h0 := h ⟨2 * i.1, by have := i.2; omega⟩
        have h1 := h ⟨2 * i.1 + 1, by have := i.2; omega⟩
        dsimp only [projHalf] at h0 h1
        have hm0 : (2 * i.1) % 2 = 0 := by omega
        have hd0 : (2 * i.1) / 2 = i.1 := by omega
        have hm1 : (2 * i.1 + 1) % 2 ≠ 0 := by omega
        have hd1 : (2 * i.1 + 1) / 2 = i.1 := by omega
        have hi0 : (⟨2 * i.1 / 2, by have := i.2; omega⟩ : Fin k) = i := by ext; dsimp only; exact hd0
        have hi1 : (⟨(2 * i.1 + 1) / 2, by have := i.2; omega⟩ : Fin k) = i := by ext; dsimp only; exact hd1
        simp only [hm0, ↓reduceIte, hi0] at h0
        simp only [hm1, ↓reduceIte, hi1] at h1
        exact ⟨h0, h1⟩
      · intro h j
        dsimp only [projHalf]
        have hi := h ⟨j.1 / 2, by have := j.2; omega⟩
        split_ifs with hmod
        · convert hi.1 using 2; ext; dsimp only; omega
        · convert hi.2 using 2; ext; dsimp only; omega
    rw [hpre, Measure.pi_pi]
    have hpair : ∀ i : Fin k, pairGauss (s ⟨2 * i.1, by have := i.2; omega⟩ ×ˢ s ⟨2 * i.1 + 1, by have := i.2; omega⟩) =
        stdGauss d (s ⟨2 * i.1, by have := i.2; omega⟩) * stdGauss d (s ⟨2 * i.1 + 1, by have := i.2; omega⟩) :=
      fun i => Measure.prod_prod _ _
    simp_rw [hpair]
    have heq := Fintype.prod_equiv e2.symm
      (fun p : Fin k × Fin 2 => stdGauss d (s (e2.symm p)))
      (fun j : Fin (2 * k) => stdGauss d (s j))
      (fun p => rfl)
    rw [← heq, Fintype.prod_prod_type]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [Fin.prod_univ_two]; rfl
  -- Exact coordinate identities of `pairedChain k`:
  have hpc_eq : ∀ (k : ℕ) (W : Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)),
      (pairedChain k W).1 = langChain gH₁ y θ t k x_min (projFull k W) ∧
      (pairedChain k W).2 = langChain gH₁ y θ s (2 * k) x_min (projHalf k W) := by
    intro k; induction k with
    | zero => intro _; exact ⟨rfl, rfl⟩
    | succ k ih =>
        intro W
        have ⟨h1, h2⟩ := ih (fun i : Fin k => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        refine ⟨?_, ?_⟩
        · change (pairedStep (pairedChain k _) (W ⟨k, Nat.lt_succ_self k⟩)).1 = _
          dsimp [pairedStep, langChain]; rw [h1]
        · change (pairedStep (pairedChain k _) (W ⟨k, Nat.lt_succ_self k⟩)).2 = _
          have h2s : 2 * (k + 1) = (2 * k + 1) + 1 := by omega
          have hchain2 : langChain gH₁ y θ s (2 * (k + 1)) x_min (projHalf (k + 1) W) =
              langMap gH₁ y s (langMap gH₁ y s (langChain gH₁ y θ s (2 * k) x_min (projHalf k (fun i => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩))) +
                Real.sqrt (2 * s * θ) • (W ⟨k, Nat.lt_succ_self k⟩).1) +
              Real.sqrt (2 * s * θ) • (W ⟨k, Nat.lt_succ_self k⟩).2 := by
            have hstep2 : ∀ (n : ℕ) (f1 : Fin (n + 2) → EuclideanSpace ℝ (Fin d)),
                langChain gH₁ y θ s (n + 2) x_min f1 =
                  langMap gH₁ y s (langMap gH₁ y s (langChain gH₁ y θ s n x_min (fun i => f1 ⟨i.1, by omega⟩)) +
                    Real.sqrt (2 * s * θ) • f1 ⟨n, by omega⟩) +
                  Real.sqrt (2 * s * θ) • f1 ⟨n + 1, by omega⟩ := fun _ _ => rfl
            have hraw := hstep2 (2 * k) (projHalf (k + 1) W)
            have hpref : (fun i : Fin (2 * k) => projHalf (k + 1) W ⟨i.1, by omega⟩) =
                projHalf k (fun i => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩) := funext fun i => rfl
            have heven : projHalf (k + 1) W ⟨2 * k, by omega⟩ = (W ⟨k, Nat.lt_succ_self k⟩).1 := by
              dsimp [projHalf]
              have hdiv : (2 * k) / 2 = k := by omega
              simp [hdiv]
            have hodd : projHalf (k + 1) W ⟨2 * k + 1, by omega⟩ = (W ⟨k, Nat.lt_succ_self k⟩).2 := by
              dsimp [projHalf]
              have hdiv : (2 * k + 1) / 2 = k := by omega
              simp [hdiv]
            rw [hpref, heven, hodd] at hraw
            exact hraw
          dsimp only [pairedStep]
          rw [hchain2, h2]
  -- Now define `a_j := E[‖langChain s j x_min - x_min‖²]` and `g_j := E[‖∇ V(langChain s j x_min)‖²]`!
  let aSeq : ℕ → ℝ := fun j => ∫ W, ‖langChain gH₁ y θ s j x_min W - x_min‖ ^ 2 ∂gaussPi d j
  let gSeq : ℕ → ℝ := fun j => ∫ W, ‖potVGrad gH₁ y (langChain gH₁ y θ s j x_min W)‖ ^ 2 ∂gaussPi d j
  have ha_bd : ∀ j, 0 ≤ aSeq j ∧ aSeq j ≤ 2 * θ * (d : ℝ) := fun j => by
    refine ⟨integral_nonneg fun _ => sq_nonneg _, ?_⟩
    have h := (langChain_sq_integrable_and_bound hObj hθ hs0 hsM_4 hxmin j x_min).2.2
    simpa [aSeq] using h
  -- One-step energy descent for `aSeq`: `(s / M) * gSeq j ≤ aSeq j - aSeq (j + 1) + 2 * s * θ * d`!
  have ha_desc : ∀ j : ℕ, (s / M) * gSeq j ≤ aSeq j - aSeq (j + 1) + 2 * s * θ * (d : ℝ) := fun j =>
    langChain_grad_sq_descent hObj hθ hs0 hsM_4 hxmin j
  -- Now track `D_k := E[‖(pairedChain k W).1 - (pairedChain k W).2‖²]`!
  let DSeq : ℕ → ℝ := fun k => ∫ W, ‖(pairedChain k W).1 - (pairedChain k W).2‖ ^ 2 ∂pairPi k
  have hD_int : ∀ k, Integrable (fun W => ‖(pairedChain k W).1 - (pairedChain k W).2‖ ^ 2) (pairPi k) := fun k => by
    have h1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin k x_min).1
    have h2 := (langChain_sq_integrable_and_bound hObj hθ hs0 hsM_4 hxmin (2 * k) x_min).1
    have h1p : Integrable (fun W => ‖(pairedChain k W).1 - x_min‖ ^ 2) (pairPi k) := by
      have heq : (fun W => ‖(pairedChain k W).1 - x_min‖ ^ 2) =
          (fun U => ‖langChain gH₁ y θ t k x_min U - x_min‖ ^ 2) ∘ projFull k :=
        funext fun W => by dsimp only [Function.comp_apply]; rw [(hpc_eq k W).1]
      rw [heq]; exact (MeasureTheory.integrable_map_measure (by rw [(hmp_full k).map_eq]; exact h1.aestronglyMeasurable)
        (hmp_full k).measurable.aemeasurable).mp (by rwa [(hmp_full k).map_eq])
    have h2p : Integrable (fun W => ‖(pairedChain k W).2 - x_min‖ ^ 2) (pairPi k) := by
      have heq : (fun W => ‖(pairedChain k W).2 - x_min‖ ^ 2) =
          (fun U => ‖langChain gH₁ y θ s (2 * k) x_min U - x_min‖ ^ 2) ∘ projHalf k :=
        funext fun W => by dsimp only [Function.comp_apply]; rw [(hpc_eq k W).2]
      rw [heq]; exact (MeasureTheory.integrable_map_measure (by rw [(hmp_half k).map_eq]; exact h2.aestronglyMeasurable)
        (hmp_half k).measurable.aemeasurable).mp (by rwa [(hmp_half k).map_eq])
    have hcont : Continuous (fun W => ‖(pairedChain k W).1 - (pairedChain k W).2‖ ^ 2) := by
      have h1c : Continuous (fun W => (pairedChain k W).1) := by
        have heq : (fun W => (pairedChain k W).1) = (fun U => langChain gH₁ y θ t k x_min U) ∘ projFull k :=
          funext fun W => (hpc_eq k W).1
        rw [heq]
        exact ((langChain_continuous hObj y θ t k).comp (continuous_const.prodMk continuous_id)).comp
          (continuous_pi fun i => (continuous_const_smul _).comp ((continuous_fst.comp (continuous_apply i)).add
            (continuous_snd.comp (continuous_apply i))))
      have h2c : Continuous (fun W => (pairedChain k W).2) := by
        have heq : (fun W => (pairedChain k W).2) = (fun U => langChain gH₁ y θ s (2 * k) x_min U) ∘ projHalf k :=
          funext fun W => (hpc_eq k W).2
        rw [heq]
        exact ((langChain_continuous hObj y θ s (2 * k)).comp (continuous_const.prodMk continuous_id)).comp
          (continuous_pi fun j => by
            dsimp [projHalf]; split_ifs
            · exact continuous_fst.comp (continuous_apply _)
            · exact continuous_snd.comp (continuous_apply _))
      exact (h1c.sub h2c).norm.pow 2
    refine Integrable.mono' ((h1p.const_mul 2).add (h2p.const_mul 2)) hcont.aestronglyMeasurable
      (Filter.Eventually.of_forall fun W => by
        rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
        have htri : ‖(pairedChain k W).1 - (pairedChain k W).2‖ ≤
            ‖(pairedChain k W).1 - x_min‖ + ‖(pairedChain k W).2 - x_min‖ := by
          have : (pairedChain k W).1 - (pairedChain k W).2 = ((pairedChain k W).1 - x_min) - ((pairedChain k W).2 - x_min) := by abel
          rw [this]; exact norm_sub_le _ _
        have hsq := sq_le_sq' (by
          linarith [norm_nonneg ((pairedChain k W).1 - (pairedChain k W).2),
            norm_nonneg ((pairedChain k W).1 - x_min), norm_nonneg ((pairedChain k W).2 - x_min)]) htri
        dsimp only [Pi.add_apply]
        nlinarith [sq_nonneg (‖(pairedChain k W).1 - x_min‖ - ‖(pairedChain k W).2 - x_min‖)])
  -- Recursive inequality on `DSeq`: `DSeq (k + 1) ≤ (1 - t/2) * DSeq k + t * M * (s^2 * gSeq (2k) + 2 s θ d)`!
  have hD_step : ∀ k : ℕ, DSeq (k + 1) ≤ (1 - t / 2) * DSeq k + t * M * (s ^ 2 * gSeq (2 * k) + 2 * s * θ * (d : ℝ)) := fun k => by
    -- Split `pairPi (k + 1)` into `(pairPi k).prod pairGauss` via `MeasurableEquiv.piFinSuccAbove ... (Fin.last k)`!
    let eS : (Fin (k + 1) → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) ≃ᵐ
        (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) ×
        (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) :=
      (MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d))
        (Fin.last k)).trans (MeasurableEquiv.prodComm)
    have hmpS : MeasurePreserving eS (pairPi (k + 1)) ((pairPi k).prod pairGauss) :=
      (Measure.measurePreserving_swap (μ := pairGauss) (ν := pairPi k)).comp
        (MeasureTheory.measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => pairGauss) (Fin.last k))
    have hrew : (fun W => ‖(pairedChain (k + 1) W).1 - (pairedChain (k + 1) W).2‖ ^ 2) =
        (fun p : (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) ×
            (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) =>
          ‖(pairedStep (pairedChain k p.1) p.2).1 - (pairedStep (pairedChain k p.1) p.2).2‖ ^ 2) ∘ eS := funext fun W => by
      have h1 : (eS W).1 = fun i : Fin k => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩ := funext fun i => by
        dsimp [eS, MeasurableEquiv.piFinSuccAbove, Fin.succAbove]
        exact congrArg W (Fin.ext (by simp [Fin.castSucc]))
      have h2 : (eS W).2 = W ⟨k, Nat.lt_succ_self k⟩ := rfl
      dsimp only [Function.comp_apply]; rw [h1, h2]
    have hprod_int : Integrable (fun p : (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) ×
          (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) =>
        ‖(pairedStep (pairedChain k p.1) p.2).1 - (pairedStep (pairedChain k p.1) p.2).2‖ ^ 2) ((pairPi k).prod pairGauss) := by
      have hcomp2 : (fun p => ‖(pairedStep (pairedChain k p.1) p.2).1 - (pairedStep (pairedChain k p.1) p.2).2‖ ^ 2) =
          (fun W => ‖(pairedChain (k + 1) W).1 - (pairedChain (k + 1) W).2‖ ^ 2) ∘ eS.symm := funext fun p => by
        rw [hrew]; simp
      have haesm : AEStronglyMeasurable (fun p : (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) ×
            (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) =>
          ‖(pairedStep (pairedChain k p.1) p.2).1 - (pairedStep (pairedChain k p.1) p.2).2‖ ^ 2) ((pairPi k).prod pairGauss) := by
        rw [hcomp2]; exact (hD_int (k + 1)).aestronglyMeasurable.comp_quasiMeasurePreserving hmpS.symm.quasiMeasurePreserving
      rw [← hmpS.map_eq]
      exact (MeasureTheory.integrable_map_measure (by rwa [hmpS.map_eq]) eS.measurable.aemeasurable).mpr (hrew ▸ hD_int (k + 1))
    have hmap := MeasureTheory.integral_map (μ := pairPi (k + 1)) eS.measurable.aemeasurable
      (by rw [hmpS.map_eq]; exact hprod_int.aestronglyMeasurable)
      (f := fun p : (Fin k → EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) ×
          (EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d)) =>
        ‖(pairedStep (pairedChain k p.1) p.2).1 - (pairedStep (pairedChain k p.1) p.2).2‖ ^ 2)
    rw [hmpS.map_eq] at hmap
    have hL_eq : DSeq (k + 1) = ∫ W₁, (∫ ww, ‖(pairedStep (pairedChain k W₁) ww).1 - (pairedStep (pairedChain k W₁) ww).2‖ ^ 2 ∂pairGauss) ∂pairPi k := by
      dsimp [DSeq]; rw [hrew]; simp only [Function.comp_def]; rw [← hmap, MeasureTheory.integral_prod _ hprod_int]
    -- Apply `hdet_step` pointwise inside `∫ ww ∂pairGauss`!
    let σs := Real.sqrt (2 * s * θ)
    have hσs_sq : σs ^ 2 = 2 * s * θ := Real.sq_sqrt (by positivity)
    have hinner : ∀ W₁, ∫ ww, ‖(pairedStep (pairedChain k W₁) ww).1 - (pairedStep (pairedChain k W₁) ww).2‖ ^ 2 ∂pairGauss ≤
        (1 - t / 2) * ‖(pairedChain k W₁).1 - (pairedChain k W₁).2‖ ^ 2 +
        t * M * (s ^ 2 * ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2 + 2 * s * θ * (d : ℝ)) := fun W₁ => by
      set x := (pairedChain k W₁).1; set z := (pairedChain k W₁).2
      have hdom_ww : Integrable (fun ww : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          (1 - t / 2) * ‖x - z‖ ^ 2 + t * M * ‖(-s) • potVGrad gH₁ y z + σs • ww.1‖ ^ 2) pairGauss := by
        have h1 : Integrable (fun w₁ : EuclideanSpace ℝ (Fin d) => ‖(-s) • potVGrad gH₁ y z + σs • w₁‖ ^ 2) (stdGauss d) :=
          Integrable.mono' ((integrable_const (2 * ‖(-s) • potVGrad gH₁ y z‖ ^ 2)).add
            ((stdGauss_integrable_norm_pow d 2).const_mul (2 * σs ^ 2)))
            ((continuous_const.add (continuous_const_smul σs)).norm.pow 2).aestronglyMeasurable
            (Filter.Eventually.of_forall fun w₁ => by
              rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
              have htri := norm_add_le ((-s) • potVGrad gH₁ y z) (σs • w₁)
              rw [norm_smul σs w₁, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)] at htri
              have hsq := sq_le_sq' (by
                linarith [norm_nonneg ((-s) • potVGrad gH₁ y z + σs • w₁),
                  norm_nonneg ((-s) • potVGrad gH₁ y z),
                  mul_nonneg (Real.sqrt_nonneg (2 * s * θ)) (norm_nonneg w₁)]) htri
              dsimp only [Pi.add_apply]
              nlinarith [sq_nonneg (‖(-s) • potVGrad gH₁ y z‖ - σs * ‖w₁‖)])
        exact (integrable_const _).add ((h1.comp_fst (stdGauss d)).const_mul _)
      have hdet_ww : ∀ ww : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
          ‖(pairedStep (x, z) ww).1 - (pairedStep (x, z) ww).2‖ ^ 2 ≤
            (1 - t / 2) * ‖x - z‖ ^ 2 + t * M * ‖(-s) • potVGrad gH₁ y z + σs • ww.1‖ ^ 2 := fun ww => by
        have h := hdet_step x z ww.1 ww.2
        dsimp only at h
        have hzp : langMap gH₁ y s z + σs • ww.1 - z = (-s) • potVGrad gH₁ y z + σs • ww.1 := by
          unfold langMap; module
        rwa [hzp] at h
      have hstep_int : Integrable (fun ww : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          ‖(pairedStep (x, z) ww).1 - (pairedStep (x, z) ww).2‖ ^ 2) pairGauss := by
        have hcont : Continuous (fun ww : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
            ‖(pairedStep (x, z) ww).1 - (pairedStep (x, z) ww).2‖ ^ 2) := by
          have hT := continuous_langMap hObj y s
          have hc1 : Continuous (fun ww : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => (pairedStep (x, z) ww).1) :=
            continuous_const.add ((continuous_const_smul _).comp ((continuous_const_smul _).comp (continuous_fst.add continuous_snd)))
          have hc2 : Continuous (fun ww : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => (pairedStep (x, z) ww).2) :=
            (hT.comp (continuous_const.add ((continuous_const_smul _).comp continuous_fst))).add
              ((continuous_const_smul _).comp continuous_snd)
          exact (hc1.sub hc2).norm.pow 2
        exact Integrable.mono' hdom_ww hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun ww => by
          rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]; exact hdet_ww ww)
      calc ∫ ww, ‖(pairedStep (x, z) ww).1 - (pairedStep (x, z) ww).2‖ ^ 2 ∂pairGauss
          ≤ ∫ ww, ((1 - t / 2) * ‖x - z‖ ^ 2 + t * M * ‖(-s) • potVGrad gH₁ y z + σs • ww.1‖ ^ 2) ∂pairGauss :=
            integral_mono hstep_int hdom_ww hdet_ww
        _ = (1 - t / 2) * ‖x - z‖ ^ 2 + t * M * ∫ w₁, ‖(-s) • potVGrad gH₁ y z + σs • w₁‖ ^ 2 ∂stdGauss d := by
            have h1 : Integrable (fun w₁ : EuclideanSpace ℝ (Fin d) => ‖(-s) • potVGrad gH₁ y z + σs • w₁‖ ^ 2) (stdGauss d) :=
              Integrable.mono' ((integrable_const (2 * ‖(-s) • potVGrad gH₁ y z‖ ^ 2)).add
                ((stdGauss_integrable_norm_pow d 2).const_mul (2 * σs ^ 2)))
                ((continuous_const.add (continuous_const_smul σs)).norm.pow 2).aestronglyMeasurable
                (Filter.Eventually.of_forall fun w₁ => by
                  rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
                  have htri := norm_add_le ((-s) • potVGrad gH₁ y z) (σs • w₁)
                  rw [norm_smul σs w₁, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)] at htri
                  have hsq := sq_le_sq' (by
                    linarith [norm_nonneg ((-s) • potVGrad gH₁ y z + σs • w₁),
                      norm_nonneg ((-s) • potVGrad gH₁ y z),
                      mul_nonneg (Real.sqrt_nonneg (2 * s * θ)) (norm_nonneg w₁)]) htri
                  dsimp only [Pi.add_apply]
                  nlinarith [sq_nonneg (‖(-s) • potVGrad gH₁ y z‖ - σs * ‖w₁‖)])
            rw [integral_add (integrable_const _) ((h1.comp_fst (stdGauss d)).const_mul _),
              integral_const, probReal_univ, one_smul, integral_const_mul]
            congr 2
            have hmp1 := MeasureTheory.measurePreserving_fst (μ := stdGauss d) (ν := stdGauss d)
            have hm := MeasureTheory.integral_map (μ := pairGauss) hmp1.measurable.aemeasurable
              (by rw [hmp1.map_eq]; exact h1.aestronglyMeasurable)
              (f := fun w₁ => ‖(-s) • potVGrad gH₁ y z + σs • w₁‖ ^ 2)
            rw [hmp1.map_eq] at hm; exact hm.symm
        _ = (1 - t / 2) * ‖x - z‖ ^ 2 + t * M * (s ^ 2 * ‖potVGrad gH₁ y z‖ ^ 2 + 2 * s * θ * (d : ℝ)) := by
            congr 2
            have hrew : (fun w₁ => ‖(-s) • potVGrad gH₁ y z + σs • w₁‖ ^ 2) =
                fun w₁ => s ^ 2 * ‖potVGrad gH₁ y z‖ ^ 2 +
                  2 * σs * inner ℝ ((-s) • potVGrad gH₁ y z) w₁ + σs ^ 2 * ‖w₁‖ ^ 2 := funext fun w₁ => by
              rw [norm_add_sq_real, norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs,
                abs_neg, abs_of_pos hs0, abs_of_nonneg (Real.sqrt_nonneg _), mul_pow, mul_pow,
                real_inner_smul_right]; ring
            rw [hrew]
            have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
              (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
            have hint_in : Integrable (fun w₁ => inner ℝ ((-s) • potVGrad gH₁ y z) w₁) (stdGauss d) :=
              Integrable.mono' (hn1.const_mul _)
                (innerSL ℝ _).continuous.aestronglyMeasurable (Filter.Eventually.of_forall fun w₁ => by
                  rw [Real.norm_eq_abs]; exact abs_real_inner_le_norm _ _)
            have h12 : Integrable (fun w₁ => s ^ 2 * ‖potVGrad gH₁ y z‖ ^ 2 +
                2 * σs * inner ℝ ((-s) • potVGrad gH₁ y z) w₁) (stdGauss d) :=
              (integrable_const _).add (hint_in.const_mul _)
            rw [integral_add h12 ((stdGauss_integrable_norm_pow d 2).const_mul _),
              integral_add (integrable_const _) (hint_in.const_mul _), integral_const, probReal_univ, one_smul,
              integral_const_mul, stdGauss_integral_inner, mul_zero, add_zero, integral_const_mul,
              stdGauss_integral_norm_sq d, hσs_sq]
    have hg_pair_int : Integrable (fun W₁ => ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2) (pairPi k) := by
      have h2 := (langChain_sq_integrable_and_bound hObj hθ hs0 hsM_4 hxmin (2 * k) x_min).1
      have hg2 : Integrable (fun U => ‖potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U)‖ ^ 2) (gaussPi d (2 * k)) :=
        Integrable.mono' (h2.const_mul (M ^ 2))
          (((hObj.continuous_grad.add (continuous_id.sub continuous_const)).comp
            ((langChain_continuous hObj y θ s (2 * k)).comp (continuous_const.prodMk continuous_id))).norm.pow 2).aestronglyMeasurable
          (Filter.Eventually.of_forall fun U => by
            rw [Real.norm_eq_abs, abs_of_nonneg (sq_nonneg _)]
            have hlip : ‖potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U)‖ ≤
                M * ‖langChain gH₁ y θ s (2 * k) x_min U - x_min‖ := by
              rw [show potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U) =
                (gH₁ (langChain gH₁ y θ s (2 * k) x_min U) - gH₁ x_min) + (langChain gH₁ y θ s (2 * k) x_min U - x_min) by
                have : gH₁ x_min + (x_min - y) = 0 := hxmin
                unfold potVGrad; rw [← sub_zero (gH₁ _ + _), ← this]; abel]
              have htri := norm_add_le (gH₁ (langChain gH₁ y θ s (2 * k) x_min U) - gH₁ x_min)
                (langChain gH₁ y θ s (2 * k) x_min U - x_min)
              have hl := hObj.grad_lip (langChain gH₁ y θ s (2 * k) x_min U) x_min
              dsimp [M]; linarith
            have hsq := sq_le_sq' (by
              linarith [norm_nonneg (potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U)),
                mul_nonneg hM0.le (norm_nonneg (langChain gH₁ y θ s (2 * k) x_min U - x_min))]) hlip
            rwa [mul_pow] at hsq)
      have heq : (fun W₁ => ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2) =
          (fun U => ‖potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U)‖ ^ 2) ∘ projHalf k :=
        funext fun W₁ => by dsimp only [Function.comp_apply]; rw [(hpc_eq k W₁).2]
      rw [heq]
      exact (MeasureTheory.integrable_map_measure (by rw [(hmp_half k).map_eq]; exact hg2.aestronglyMeasurable)
        (hmp_half k).measurable.aemeasurable).mp (by rwa [(hmp_half k).map_eq])
    have hg_pair_eq : ∫ W₁, ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2 ∂pairPi k = gSeq (2 * k) := by
      have heq : (fun W₁ => ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2) =
          (fun U => ‖potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U)‖ ^ 2) ∘ projHalf k :=
        funext fun W₁ => by dsimp only [Function.comp_apply]; rw [(hpc_eq k W₁).2]
      have hmap := MeasureTheory.integral_map (μ := pairPi k) (hmp_half k).measurable.aemeasurable
        (by rw [(hmp_half k).map_eq]
            exact (((hObj.continuous_grad.add (continuous_id.sub continuous_const)).comp
              ((langChain_continuous hObj y θ s (2 * k)).comp (continuous_const.prodMk continuous_id))).norm.pow 2).aestronglyMeasurable)
        (f := fun U => ‖potVGrad gH₁ y (langChain gH₁ y θ s (2 * k) x_min U)‖ ^ 2)
      rw [(hmp_half k).map_eq] at hmap
      rw [heq]; exact hmap.symm
    rw [hL_eq]
    have hg_term_int : Integrable (fun W₁ => s ^ 2 * ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2 +
        2 * s * θ * (d : ℝ)) (pairPi k) :=
      (hg_pair_int.const_mul (s ^ 2)).add (integrable_const _)
    have hrhs_int : Integrable (fun W₁ => (1 - t / 2) * ‖(pairedChain k W₁).1 - (pairedChain k W₁).2‖ ^ 2 +
        t * M * (s ^ 2 * ‖potVGrad gH₁ y (pairedChain k W₁).2‖ ^ 2 + 2 * s * θ * (d : ℝ))) (pairPi k) :=
      ((hD_int k).const_mul (1 - t / 2)).add (hg_term_int.const_mul (t * M))
    have hmono := integral_mono hprod_int.integral_prod_left hrhs_int hinner
    rw [integral_add ((hD_int k).const_mul _) (hg_term_int.const_mul _),
      integral_const_mul, integral_const_mul, integral_add (hg_pair_int.const_mul _) (integrable_const _),
      integral_const_mul, integral_const, probReal_univ, one_smul, hg_pair_eq] at hmono
    exact hmono
  -- Combine `hD_step` with `ha_desc` (summation by parts!): for ALL `n`, `DSeq n ≤ 9 * t * M * θ * d`!
  have hD_unif : ∀ n : ℕ, DSeq n ≤ 9 * t * M * θ * (d : ℝ) := fun n => by
    -- Notice from `ha_desc (2*k)` and `ha_desc (2*k + 1)` (`gSeq (2*k + 1) ≥ 0`):
    -- `(s / M) * gSeq (2*k) ≤ aSeq (2*k) - aSeq (2*k + 2) + 4 * s * θ * d`!
    -- Multiply by `s * M ≤ 1/8`: `s^2 * gSeq (2*k) ≤ (1/8) * (aSeq (2*k) - aSeq (2*k + 2)) + 4 * s^2 * M * θ * d ≤ (aSeq (2*k) - aSeq (2*k + 2)) / 8 + (t/4) * θ * d`!
    have hg_pair_bd : ∀ k, s ^ 2 * gSeq (2 * k) + 2 * s * θ * (d : ℝ) ≤
        (s * M) * (aSeq (2 * k) - aSeq (2 * (k + 1))) + 2 * t * θ * (d : ℝ) := fun k => by
      have hd1 := ha_desc (2 * k)
      have hd2 := ha_desc (2 * k + 1)
      have hg2_nn : 0 ≤ gSeq (2 * k + 1) := integral_nonneg fun _ => sq_nonneg _
      have hcomb : (s / M) * gSeq (2 * k) ≤ aSeq (2 * k) - aSeq (2 * (k + 1)) + 4 * s * θ * (d : ℝ) := by
        rw [show 2 * (k + 1) = 2 * k + 1 + 1 by omega]
        have : 0 ≤ (s / M) * gSeq (2 * k + 1) := mul_nonneg (div_nonneg hs0.le hM0.le) hg2_nn
        linarith only [hd1, hd2, this]
      have hmul := mul_le_mul_of_nonneg_left hcomb (mul_nonneg hs0.le hM0.le)
      have hcancel : s * M * (s / M * gSeq (2 * k)) = s ^ 2 * gSeq (2 * k) := by field_simp [hM0.ne']
      rw [hcancel] at hmul
      have h4s : s * M * (4 * s * θ * (d : ℝ)) ≤ t * θ * (d : ℝ) := by
        have h1 : 4 * s * M ≤ 1 := by linarith
        have h2 : s * M * (4 * s * θ * (d : ℝ)) = (4 * s * M) * (s * θ * (d : ℝ)) := by ring
        have hpos : 0 ≤ s * θ * (d : ℝ) := by positivity
        have hle := mul_le_mul_of_nonneg_right h1 hpos
        rw [h2]; rw [one_mul] at hle
        dsimp [s] at hle ⊢; linarith [show (0 : ℝ) ≤ (t / 2) * θ * (d : ℝ) by positivity]
      dsimp [s] at hmul h4s ⊢
      linarith only [hmul, h4s, show 2 * (t / 2) * θ * (d : ℝ) = t * θ * (d : ℝ) by ring]
    -- Unroll `DSeq n` (`DSeq 0 = 0`):
    have hD_sum : ∀ m : ℕ, DSeq m ≤
        ∑ k ∈ Finset.range m, (1 - t / 2) ^ (m - 1 - k) * (t * M * ((s * M) * (aSeq (2 * k) - aSeq (2 * (k + 1))) + 2 * t * θ * (d : ℝ))) := by
      intro m; induction m with
      | zero => simp [DSeq, pairedChain]
      | succ m ihm =>
          have hst := hD_step m
          have hgb := hg_pair_bd m
          have h1 : DSeq (m + 1) ≤ (1 - t / 2) * DSeq m +
              t * M * ((s * M) * (aSeq (2 * m) - aSeq (2 * (m + 1))) + 2 * t * θ * (d : ℝ)) :=
            le_trans hst (add_le_add le_rfl (mul_le_mul_of_nonneg_left hgb (by positivity)))
          have h12_nn : 0 ≤ 1 - t / 2 := by linarith
          have h2 := mul_le_mul_of_nonneg_left ihm h12_nn
          rw [Finset.mul_sum] at h2
          rw [Finset.sum_range_succ]
          have hterm_eq : ∑ k ∈ Finset.range m, (1 - t / 2) *
                ((1 - t / 2) ^ (m - 1 - k) * (t * M * ((s * M) * (aSeq (2 * k) - aSeq (2 * (k + 1))) + 2 * t * θ * (d : ℝ)))) =
              ∑ k ∈ Finset.range m, (1 - t / 2) ^ (m + 1 - 1 - k) *
                (t * M * ((s * M) * (aSeq (2 * k) - aSeq (2 * (k + 1))) + 2 * t * θ * (d : ℝ))) := by
            refine Finset.sum_congr rfl fun k hk => ?_
            have hkm : k < m := Finset.mem_range.mp hk
            have hexp : m + 1 - 1 - k = (m - 1 - k) + 1 := by omega
            rw [hexp, pow_succ']; ring
          have hlast : (1 - t / 2) ^ (m + 1 - 1 - m) = 1 := by simp
          rw [hlast, one_mul]
          linarith only [h1, h2, hterm_eq]
    have hD_n := hD_sum n
    -- Split the sum into the telescoping `aSeq` part and the geometric `2 t θ d` part!
    let r := 1 - t / 2
    have hr0 : 0 ≤ r := by dsimp [r]; linarith
    have hr1 : r < 1 := by dsimp [r]; linarith
    have hsplit : ∑ k ∈ Finset.range n, r ^ (n - 1 - k) * (t * M * ((s * M) * (aSeq (2 * k) - aSeq (2 * (k + 1))) + 2 * t * θ * (d : ℝ))) =
        (t * M * (s * M)) * (∑ k ∈ Finset.range n, r ^ (n - 1 - k) * (aSeq (2 * k) - aSeq (2 * (k + 1)))) +
        (2 * t ^ 2 * M * θ * (d : ℝ)) * (∑ k ∈ Finset.range n, r ^ (n - 1 - k)) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun k _ => by ring
    have ha0 : aSeq 0 = 0 := by simp [aSeq, langChain]
    have ⟨hgeom_sum, hparts⟩ := dyadic_geom_and_parts_bound ht0 ht4 (by positivity : 0 ≤ 2 * θ * (d : ℝ)) aSeq ha0 ha_bd n
    rw [hsplit] at hD_n
    have hb1 : (t * M * (s * M)) * (∑ k ∈ Finset.range n, r ^ (n - 1 - k) * (aSeq (2 * k) - aSeq (2 * (k + 1)))) ≤
        t * M * θ * (d : ℝ) := by
      have h1 : (t * M * (s * M)) * (∑ k ∈ Finset.range n, r ^ (n - 1 - k) * (aSeq (2 * k) - aSeq (2 * (k + 1)))) ≤
          (t * M * (s * M)) * (2 * θ * (d : ℝ)) := mul_le_mul_of_nonneg_left hparts (by positivity)
      have h2 : (t * M * θ * (d : ℝ)) * (s * M * 2) ≤ (t * M * θ * (d : ℝ)) * 1 :=
        mul_le_mul_of_nonneg_left (by linarith : s * M * 2 ≤ 1) (by positivity)
      linarith only [h1, h2, show (t * M * (s * M)) * (2 * θ * (d : ℝ)) = (t * M * θ * (d : ℝ)) * (s * M * 2) by ring]
    have hb2 : (2 * t ^ 2 * M * θ * (d : ℝ)) * (∑ k ∈ Finset.range n, r ^ (n - 1 - k)) ≤
        4 * t * M * θ * (d : ℝ) := by
      have h1 := mul_le_mul_of_nonneg_left hgeom_sum (show 0 ≤ 2 * t ^ 2 * M * θ * (d : ℝ) by positivity)
      have h2 : (2 * t ^ 2 * M * θ * (d : ℝ)) * (2 / t) = 4 * t * M * θ * (d : ℝ) := by field_simp [ht0.ne']; ring
      linarith only [h1, h2]
    linarith only [hD_n, hb1, hb2, show 0 ≤ t * M * θ * (d : ℝ) by positivity]
  -- Extract `‖langMean t n x_min - langMean s (2n) x_min‖ ≤ 3 √(t M θ d)` and let `n → ∞`!
  have hmean_n : ∀ n : ℕ, ‖langMean gH₁ y θ t n x_min - langMean gH₁ y θ s (2 * n) x_min‖ ≤
      3 * Real.sqrt (t * M * θ * (d : ℝ)) := fun n => by
    have h1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin n x_min).2.1
    have h2 := (langChain_sq_integrable_and_bound hObj hθ hs0 hsM_4 hxmin (2 * n) x_min).2.1
    have hm1 : langMean gH₁ y θ t n x_min = ∫ W, (pairedChain n W).1 ∂pairPi n := by
      have hmap := MeasureTheory.integral_map (μ := pairPi n) (hmp_full n).measurable.aemeasurable
        (by rw [(hmp_full n).map_eq]; exact h1.aestronglyMeasurable) (f := langChain gH₁ y θ t n x_min)
      rw [(hmp_full n).map_eq] at hmap; unfold langMean; rw [hmap]
      refine integral_congr_ae (Filter.Eventually.of_forall fun W => (hpc_eq n W).1.symm)
    have hm2 : langMean gH₁ y θ s (2 * n) x_min = ∫ W, (pairedChain n W).2 ∂pairPi n := by
      have hmap := MeasureTheory.integral_map (μ := pairPi n) (hmp_half n).measurable.aemeasurable
        (by rw [(hmp_half n).map_eq]; exact h2.aestronglyMeasurable) (f := langChain gH₁ y θ s (2 * n) x_min)
      rw [(hmp_half n).map_eq] at hmap; unfold langMean; rw [hmap]
      refine integral_congr_ae (Filter.Eventually.of_forall fun W => (hpc_eq n W).2.symm)
    have hint1 : Integrable (fun W => (pairedChain n W).1) (pairPi n) := by
      have heq : (fun W => (pairedChain n W).1) = (langChain gH₁ y θ t n x_min) ∘ projFull n := funext fun W => (hpc_eq n W).1
      rw [heq]; exact (MeasureTheory.integrable_map_measure (by rw [(hmp_full n).map_eq]; exact h1.aestronglyMeasurable)
        (hmp_full n).measurable.aemeasurable).mp (by rwa [(hmp_full n).map_eq])
    have hint2 : Integrable (fun W => (pairedChain n W).2) (pairPi n) := by
      have heq : (fun W => (pairedChain n W).2) = (langChain gH₁ y θ s (2 * n) x_min) ∘ projHalf n := funext fun W => (hpc_eq n W).2
      rw [heq]; exact (MeasureTheory.integrable_map_measure (by rw [(hmp_half n).map_eq]; exact h2.aestronglyMeasurable)
        (hmp_half n).measurable.aemeasurable).mp (by rwa [(hmp_half n).map_eq])
    have h1_int : Integrable (fun W => (pairedChain n W).1) (pairPi n) := hint1
    have h2_int : Integrable (fun W => (pairedChain n W).2) (pairPi n) := hint2
    rw [hm1, hm2, ← integral_sub h1_int h2_int]
    have hnorm := norm_integral_le_integral_norm (μ := pairPi n) (fun W => (pairedChain n W).1 - (pairedChain n W).2)
    have hj := sq_integral_le_integral_sq (P := pairPi n) (f := fun W => ‖(pairedChain n W).1 - (pairedChain n W).2‖)
      (h1_int.sub h2_int).norm (hD_int n)
    have hsq := Real.sqrt_le_sqrt (le_trans hj (hD_unif n))
    rw [Real.sqrt_sq (integral_nonneg fun _ => norm_nonneg _),
      show 9 * t * M * θ * (d : ℝ) = 3 ^ 2 * (t * M * θ * (d : ℝ)) by ring,
      Real.sqrt_mul (by norm_num : (0 : ℝ) ≤ 3 ^ 2), Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 3)] at hsq
    exact le_trans hnorm hsq
  have ht1 := (tendsto_langMean_stat hObj hθ ht0 htM y x_min).1
  have ht2 := ((tendsto_langMean_stat hObj hθ hs0 hsM_4 y x_min).1).comp
    (Filter.tendsto_atTop_atTop_of_monotone (fun _ _ h => Nat.mul_le_mul_left 2 h) (fun b => ⟨b, by omega⟩))
  exact le_of_tendsto (ht1.sub ht2).norm (Filter.Eventually.of_forall hmean_n)

/-- Change of variables from `stdGauss × stdGauss` to `volume × volume` for the joint law
`(X, Y)` with `X ~ Π_y` and `Y = T_t(X) + √(2 t θ) Z` (density `p_t`). -/
private lemma gibbs_langevin_cov {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t)
    (y : EuclideanSpace ℝ (Fin d))
    (Φ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ)
    (hΦ_meas : Measurable (Function.uncurry Φ))
    (hΦ_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (Real.exp (-H₁ (y + Real.sqrt θ • p.1) / θ) / potZ H₁ θ y) *
        Φ (y + Real.sqrt θ • p.1)
          (langMap gH₁ y t (y + Real.sqrt θ • p.1) + Real.sqrt (2 * t * θ) • p.2))
      ((stdGauss d).prod (stdGauss d))) :
    let p_t : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ := fun x u =>
      ((potZ H₁ θ y)⁻¹ * (2 * Real.pi * θ) ^ (-(d : ℝ) / 2) * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2)) *
        Real.exp (-potV H₁ y x / θ - ‖u - langMap gH₁ y t x‖ ^ 2 / (4 * t * θ))
    Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      p_t q.1 q.2 * Φ q.1 q.2) (volume.prod volume) ∧
    ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        (Real.exp (-H₁ (y + Real.sqrt θ • p.1) / θ) / potZ H₁ θ y) *
          Φ (y + Real.sqrt θ • p.1)
            (langMap gH₁ y t (y + Real.sqrt θ • p.1) + Real.sqrt (2 * t * θ) • p.2)
      ∂((stdGauss d).prod (stdGauss d)) =
      ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        p_t q.1 q.2 * Φ q.1 q.2 ∂(volume.prod volume) := by
  intro p_t
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  let σ_x : ℝ := Real.sqrt θ
  let σ_y : ℝ := Real.sqrt (2 * t * θ)
  have hσx_pos : 0 < σ_x := Real.sqrt_pos.mpr hθ
  have hσy_pos : 0 < σ_y := Real.sqrt_pos.mpr (by positivity)
  have hp_pos : ∀ x u, 0 < p_t x u := fun x u => by
    dsimp [p_t]
    have h1 : 0 < (2 * Real.pi * θ) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
    have h2 : 0 < (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
    positivity
  have hjac_pt : ∀ (w z : EuclideanSpace ℝ (Fin d)),
      (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) * stdGaussDensity d w * stdGaussDensity d z =
        (σ_x ^ d * σ_y ^ d) * p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) := fun w z => by
    dsimp [p_t, stdGaussDensity, potV]
    have hnorm1 : ‖(y + σ_x • w) - y‖ ^ 2 = θ * ‖w‖ ^ 2 := by
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hσx_pos, mul_pow, Real.sq_sqrt hθ.le]
    have hnorm2 : ‖(langMap gH₁ y t (y + σ_x • w) + σ_y • z) - langMap gH₁ y t (y + σ_x • w)‖ ^ 2 =
        (2 * t * θ) * ‖z‖ ^ 2 := by
      rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hσy_pos, mul_pow, Real.sq_sqrt (by positivity)]
    rw [hnorm1, hnorm2]
    have hexp : Real.exp (-(H₁ (y + σ_x • w) + 1 / 2 * (θ * ‖w‖ ^ 2)) / θ - 2 * t * θ * ‖z‖ ^ 2 / (4 * t * θ)) =
        Real.exp (-H₁ (y + σ_x • w) / θ) * Real.exp (-‖w‖ ^ 2 / 2) * Real.exp (-‖z‖ ^ 2 / 2) := by
      rw [← Real.exp_add, ← Real.exp_add]; congr 1; field_simp [hθ.ne', ht0.ne']; ring
    rw [hexp]
    have hpref : (σ_x ^ d * σ_y ^ d) * ((2 * Real.pi * θ) ^ (-(d : ℝ) / 2) * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2)) =
        (2 * Real.pi) ^ (-(d : ℝ) / 2) * (2 * Real.pi) ^ (-(d : ℝ) / 2) := by
      have h1 : σ_x ^ d * (2 * Real.pi * θ) ^ (-(d : ℝ) / 2) = (2 * Real.pi) ^ (-(d : ℝ) / 2) := by
        rw [Real.mul_rpow (by positivity) hθ.le, ← mul_assoc, mul_comm (σ_x ^ d), mul_assoc]
        have hθ_c : σ_x ^ d * θ ^ (-(d : ℝ) / 2) = 1 := by
          dsimp [σ_x]; rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul hθ.le, ← Real.rpow_add hθ]
          have : (1 / 2 : ℝ) * (d : ℝ) + -(d : ℝ) / 2 = 0 := by ring
          rw [this, Real.rpow_zero]
        rw [hθ_c, mul_one]
      have h2 : σ_y ^ d * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2) = (2 * Real.pi) ^ (-(d : ℝ) / 2) := by
        rw [show 4 * Real.pi * t * θ = (2 * Real.pi) * (2 * t * θ) by ring,
          Real.mul_rpow (by positivity) (by positivity), ← mul_assoc, mul_comm (σ_y ^ d), mul_assoc]
        have hty_c : σ_y ^ d * (2 * t * θ) ^ (-(d : ℝ) / 2) = 1 := by
          dsimp [σ_y]; rw [Real.sqrt_eq_rpow, ← Real.rpow_natCast, ← Real.rpow_mul (by positivity),
            ← Real.rpow_add (by positivity)]
          have : (1 / 2 : ℝ) * (d : ℝ) + -(d : ℝ) / 2 = 0 := by ring
          rw [this, Real.rpow_zero]
        rw [hty_c, mul_one]
      calc (σ_x ^ d * σ_y ^ d) * ((2 * Real.pi * θ) ^ (-(d : ℝ) / 2) * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2))
          = (σ_x ^ d * (2 * Real.pi * θ) ^ (-(d : ℝ) / 2)) * (σ_y ^ d * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2)) := by ring
        _ = (2 * Real.pi) ^ (-(d : ℝ) / 2) * (2 * Real.pi) ^ (-(d : ℝ) / 2) := by rw [h1, h2]
    have hrhs_rew : (σ_x ^ d * σ_y ^ d) *
        ((potZ H₁ θ y)⁻¹ * (2 * Real.pi * θ) ^ (-(d : ℝ) / 2) * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2) *
          (Real.exp (-H₁ (y + σ_x • w) / θ) * Real.exp (-‖w‖ ^ 2 / 2) * Real.exp (-‖z‖ ^ 2 / 2))) =
        (potZ H₁ θ y)⁻¹ * ((σ_x ^ d * σ_y ^ d) * ((2 * Real.pi * θ) ^ (-(d : ℝ) / 2) * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2))) *
          (Real.exp (-H₁ (y + σ_x • w) / θ) * Real.exp (-‖w‖ ^ 2 / 2) * Real.exp (-‖z‖ ^ 2 / 2)) := by ring
    rw [hrhs_rew, hpref]; ring
  have heq_iter : ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
          Φ (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) ∂((stdGauss d).prod (stdGauss d)) =
      ∫ x, ∫ u, p_t x u * Φ x u ∂volume ∂volume := by
    rw [MeasureTheory.integral_prod _ hΦ_int]
    have hinner_eq : ∀ w : EuclideanSpace ℝ (Fin d),
        ∫ z, (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) *
            Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) ∂stdGauss d =
          (stdGaussDensity d w)⁻¹ * σ_x ^ d *
            ∫ u, p_t (y + σ_x • w) u * Φ (y + σ_x • w) u ∂volume := fun w => by
      rw [integral_stdGauss_eq_volume]; simp only [smul_eq_mul]
      have hpt_z : ∀ z, stdGaussDensity d z * ((Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) *
            Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)) =
          (stdGaussDensity d w)⁻¹ * σ_x ^ d * (σ_y ^ d *
            (p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) *
              Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z))) := fun z => by
        have hdw_ne := (stdGaussDensity_pos d w).ne'
        have hj := hjac_pt w z
        have h1 : stdGaussDensity d w * (stdGaussDensity d z * (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y)) =
            σ_x ^ d * σ_y ^ d * p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) := by
          calc _ = (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) * stdGaussDensity d w * stdGaussDensity d z := by ring
            _ = _ := hj
        have h2 : stdGaussDensity d z * (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) =
            (stdGaussDensity d w)⁻¹ * (σ_x ^ d * σ_y ^ d *
              p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)) := by
          rw [← h1, ← mul_assoc, inv_mul_cancel₀ hdw_ne, one_mul]
        calc _ = (stdGaussDensity d z * (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y)) *
              Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) := by ring
          _ = ((stdGaussDensity d w)⁻¹ * (σ_x ^ d * σ_y ^ d *
                p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z))) *
              Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) := by rw [h2]
          _ = _ := by ring
      simp_rw [hpt_z]
      rw [integral_const_mul, integral_const_mul]
      congr 1
      set c0 := langMap gH₁ y t (y + σ_x • w)
      have hsc := Measure.integral_comp_smul_of_nonneg (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (fun v => p_t (y + σ_x • w) (c0 + v) * Φ (y + σ_x • w) (c0 + v)) σ_y (hR := hσy_pos.le)
      have hfd : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := finrank_euclideanSpace_fin
      rw [hfd, smul_eq_mul] at hsc
      have htr := MeasureTheory.integral_add_left_eq_self (μ := volume)
        (fun u => p_t (y + σ_x • w) u * Φ (y + σ_x • w) u) c0
      rw [htr] at hsc
      have hmul := congrArg (fun r => σ_y ^ d * r) hsc
      rw [← mul_assoc, mul_inv_cancel₀ (pow_pos hσy_pos d).ne', one_mul] at hmul
      exact hmul
    change ∫ w, (∫ z, (Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) *
        Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) ∂stdGauss d) ∂stdGauss d = _
    simp_rw [hinner_eq]
    rw [integral_stdGauss_eq_volume]; simp only [smul_eq_mul]
    have hcancel_w : ∀ w, stdGaussDensity d w * ((stdGaussDensity d w)⁻¹ * σ_x ^ d *
          ∫ u, p_t (y + σ_x • w) u * Φ (y + σ_x • w) u ∂volume) =
        σ_x ^ d * ∫ u, p_t (y + σ_x • w) u * Φ (y + σ_x • w) u ∂volume := fun w => by
      have hdw_ne := (stdGaussDensity_pos d w).ne'
      field_simp [hdw_ne]
    simp_rw [hcancel_w]
    rw [integral_const_mul]
    have hsc := Measure.integral_comp_smul_of_nonneg (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
      (fun v => ∫ u, p_t (y + v) u * Φ (y + v) u ∂volume) σ_x (hR := hσx_pos.le)
    have hfd : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := finrank_euclideanSpace_fin
    rw [hfd, smul_eq_mul] at hsc
    have htr := MeasureTheory.integral_add_left_eq_self (μ := volume)
      (fun x => ∫ u, p_t x u * Φ x u ∂volume) y
    rw [htr] at hsc
    have hmul := congrArg (fun r => σ_x ^ d * r) hsc
    rw [← mul_assoc, mul_inv_cancel₀ (pow_pos hσx_pos d).ne', one_mul] at hmul
    rw [hmul]
  have hpΦ_int : Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      p_t q.1 q.2 * Φ q.1 q.2) (volume.prod volume) := by
    have hp_cont : Continuous (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => p_t q.1 q.2) := by
      dsimp [p_t]
      have hT := continuous_langMap hObj y t
      have hV : Continuous (potV H₁ y) :=
        hObj.continuous.add (continuous_const.mul ((continuous_id.sub continuous_const).norm.pow 2))
      exact continuous_const.mul (Real.continuous_exp.comp
        ((((hV.comp continuous_fst).neg).div_const θ).sub
          ((((continuous_snd.sub (hT.comp continuous_fst)).norm.pow 2)).div_const _)))
    have hm_prod : AEStronglyMeasurable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        p_t q.1 q.2 * Φ q.1 q.2) (volume.prod volume) :=
      (hp_cont.measurable.mul hΦ_meas).aestronglyMeasurable
    rw [MeasureTheory.integrable_prod_iff hm_prod]
    have hnorm_ae := (MeasureTheory.integrable_prod_iff hΦ_int.norm.aestronglyMeasurable).mp hΦ_int.norm
    have h1_ae : ∀ᵐ x ∂(volume : Measure (EuclideanSpace ℝ (Fin d))),
        Integrable (fun u => p_t x u * Φ x u) volume := by
      have hm_aff : Measurable (fun x : EuclideanSpace ℝ (Fin d) => σ_x⁻¹ • (x - y)) :=
        ((continuous_const_smul σ_x⁻¹).comp (continuous_id.sub continuous_const)).measurable
      have hmp_aff : QuasiMeasurePreserving (fun x : EuclideanSpace ℝ (Fin d) => σ_x⁻¹ • (x - y)) volume (stdGauss d) := by
        refine ⟨hm_aff, Measure.AbsolutelyContinuous.mk fun s hs h0 => ?_⟩
        have hvol0 : volume s = 0 := by
          rw [stdGauss_eq_withDensity d, withDensity_apply _ hs] at h0
          have hae := (lintegral_eq_zero_iff (ENNReal.continuous_ofReal.measurable.comp (continuous_stdGaussDensity d).measurable)).mp h0
          have : ∀ᵐ w ∂(volume.restrict s), False := by
            filter_upwards [hae] with w hw
            have hpos := stdGaussDensity_pos d w
            dsimp only [Function.comp_apply, Pi.zero_apply] at hw
            rw [ENNReal.ofReal_eq_zero] at hw; linarith
          simpa [Measure.restrict_apply_univ] using ae_iff.mp this
        rw [Measure.map_apply hm_aff hs]
        have h1' : (fun x : EuclideanSpace ℝ (Fin d) => σ_x⁻¹ • (x - y)) ⁻¹' s =
            (fun x => x + (-y)) ⁻¹' ((fun x => σ_x⁻¹ • x) ⁻¹' s) := by
          ext x; simp [sub_eq_add_neg]
        rw [h1', measure_preimage_add_right, Measure.addHaar_preimage_smul volume (inv_ne_zero hσx_pos.ne') s, hvol0, mul_zero]
      filter_upwards [hmp_aff.ae hnorm_ae.1] with x hx
      set w := σ_x⁻¹ • (x - y)
      have hwx : y + σ_x • w = x := by dsimp [w]; rw [smul_smul, mul_inv_cancel₀ hσx_pos.ne', one_smul, add_sub_cancel]
      rw [hwx] at hx
      rw [stdGauss_eq_withDensity d, integrable_withDensity_iff
        ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at hx
      have hx_u : Integrable (fun z : EuclideanSpace ℝ (Fin d) =>
          p_t x (langMap gH₁ y t x + σ_y • z) * |Φ x (langMap gH₁ y t x + σ_y • z)|) volume := by
        have hc : (fun z : EuclideanSpace ℝ (Fin d) =>
            p_t x (langMap gH₁ y t x + σ_y • z) * |Φ x (langMap gH₁ y t x + σ_y • z)|) =
            fun z => (stdGaussDensity d w * (σ_x ^ d * σ_y ^ d)⁻¹) *
              (‖Real.exp (-H₁ x / θ) / potZ H₁ θ y * Φ x (langMap gH₁ y t x + σ_y • z)‖ *
                (ENNReal.ofReal (stdGaussDensity d z)).toReal) := funext fun z => by
          rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d z), Real.norm_eq_abs, abs_mul,
            abs_of_pos (div_pos (Real.exp_pos _) hZp)]
          have hj := hjac_pt w z; rw [hwx] at hj
          have hne1 : σ_x ^ d * σ_y ^ d ≠ 0 := by positivity
          have hp_eq : p_t x (langMap gH₁ y t x + σ_y • z) =
              (σ_x ^ d * σ_y ^ d)⁻¹ * ((Real.exp (-H₁ x / θ) / potZ H₁ θ y) * stdGaussDensity d w * stdGaussDensity d z) := by
            rw [hj, ← mul_assoc, inv_mul_cancel₀ hne1, one_mul]
          rw [hp_eq]; ring
        rw [hc]; exact hx.const_mul _
      have hx_u2 : Integrable (fun u : EuclideanSpace ℝ (Fin d) => p_t x u * |Φ x u|) volume := by
        have h1' := hx_u.comp_smul (inv_ne_zero hσy_pos.ne')
        have h2' : Integrable (fun v : EuclideanSpace ℝ (Fin d) => p_t x (langMap gH₁ y t x + v) * |Φ x (langMap gH₁ y t x + v)|) volume :=
          h1'.congr (Filter.Eventually.of_forall fun v => by dsimp only; rw [smul_smul, mul_inv_cancel₀ hσy_pos.ne', one_smul])
        have h3' := h2'.comp_sub_right (langMap gH₁ y t x)
        exact h3'.congr (Filter.Eventually.of_forall fun u => by dsimp only; rw [add_sub_cancel])
      exact Integrable.mono' hx_u2 ((hp_cont.measurable.comp (measurable_const.prodMk measurable_id)).mul
        (hΦ_meas.comp (measurable_const.prodMk measurable_id))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun u => by rw [Real.norm_eq_abs, abs_mul, abs_of_pos (hp_pos x u)])
    refine ⟨h1_ae, ?_⟩
    have h2_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        stdGaussDensity d w * ∫ z, ‖(Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) *
          Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)‖ ∂stdGauss d) volume := by
      have h1' := hnorm_ae.2
      rw [stdGauss_eq_withDensity d, integrable_withDensity_iff
        ((continuous_stdGaussDensity d).measurable.ennreal_ofReal)
        (Filter.Eventually.of_forall fun _ => ENNReal.ofReal_lt_top)] at h1'
      exact h1'.congr (Filter.Eventually.of_forall fun w => by
        dsimp only; rw [ENNReal.toReal_ofReal (stdGaussDensity_nonneg d w), ← stdGauss_eq_withDensity d, mul_comm]
        simp only [norm_norm]; rfl)
    have h2_eq : ∀ w : EuclideanSpace ℝ (Fin d),
        stdGaussDensity d w * ∫ z, ‖(Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) *
            Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)‖ ∂stdGauss d =
        σ_x ^ d * ∫ u, ‖p_t (y + σ_x • w) u * Φ (y + σ_x • w) u‖ ∂volume := fun w => by
      rw [integral_stdGauss_eq_volume]; simp only [smul_eq_mul]
      have hpt_z : ∀ z, stdGaussDensity d w * (stdGaussDensity d z *
            ‖(Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) *
              Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)‖) =
          σ_x ^ d * (σ_y ^ d * ‖p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z) *
            Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)‖) := fun z => by
        rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp),
          abs_of_pos (hp_pos _ _)]
        have hj := hjac_pt w z
        calc _ = ((Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y) * stdGaussDensity d w * stdGaussDensity d z) *
              |Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)| := by ring
          _ = ((σ_x ^ d * σ_y ^ d) * p_t (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)) *
              |Φ (y + σ_x • w) (langMap gH₁ y t (y + σ_x • w) + σ_y • z)| := by rw [hj]
          _ = _ := by ring
      rw [← integral_const_mul]; simp_rw [hpt_z]; rw [integral_const_mul, integral_const_mul]
      congr 1
      set c0 := langMap gH₁ y t (y + σ_x • w)
      have hsc := Measure.integral_comp_smul_of_nonneg (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
        (fun v => ‖p_t (y + σ_x • w) (c0 + v) * Φ (y + σ_x • w) (c0 + v)‖) σ_y (hR := hσy_pos.le)
      have hfd : Module.finrank ℝ (EuclideanSpace ℝ (Fin d)) = d := finrank_euclideanSpace_fin
      rw [hfd, smul_eq_mul] at hsc
      have htr := MeasureTheory.integral_add_left_eq_self (μ := volume)
        (fun u => ‖p_t (y + σ_x • w) u * Φ (y + σ_x • w) u‖) c0
      rw [htr] at hsc
      have hmul := congrArg (fun r => σ_y ^ d * r) hsc
      rw [← mul_assoc, mul_inv_cancel₀ (pow_pos hσy_pos d).ne', one_mul] at hmul
      exact hmul
    have h3_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
        ∫ u, ‖p_t (y + σ_x • w) u * Φ (y + σ_x • w) u‖ ∂volume) volume := by
      have h := (h2_int.congr (Filter.Eventually.of_forall h2_eq)).const_mul (σ_x ^ d)⁻¹
      exact h.congr (Filter.Eventually.of_forall fun w => by
        dsimp only; rw [← mul_assoc, inv_mul_cancel₀ (pow_pos hσx_pos d).ne', one_mul])
    have h4_int : Integrable (fun v : EuclideanSpace ℝ (Fin d) =>
        ∫ u, ‖p_t (y + v) u * Φ (y + v) u‖ ∂volume) volume :=
      (h3_int.comp_smul (inv_ne_zero hσx_pos.ne')).congr (Filter.Eventually.of_forall fun v => by
        dsimp only; rw [smul_smul, mul_inv_cancel₀ hσx_pos.ne', one_smul])
    exact (h4_int.comp_sub_right y).congr (Filter.Eventually.of_forall fun x => by dsimp only; rw [add_sub_cancel])
  exact ⟨hpΦ_int, heq_iter.trans (MeasureTheory.integral_prod _ hpΦ_int).symm⟩

/-- Pointwise Metropolis–Hastings log-ratio bound (`main.tex` lines 1601–1606) for `mh_one_step_defect`. -/
private lemma potV_mh_log_ratio_bound {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d))
    {t : ℝ} (ht0 : 0 < t) (x u : EuclideanSpace ℝ (Fin d)) :
    let M := 1 + L₂
    |(potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u)) / θ +
      (t / (4 * θ)) * (‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2)| ≤
    (M / θ) * ‖u - x‖ ^ 2 + (t * M / (2 * θ)) * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖) := by
  intro M
  have hL₂ := hObj.hL₂; have hM1 : 1 ≤ M := by dsimp [M]; linarith
  have hM0 : 0 < M := by linarith
  have hV_lip : ∀ a b, ‖potVGrad gH₁ y a - potVGrad gH₁ y b‖ ≤ M * ‖a - b‖ := fun a b => by
    have hsp : potVGrad gH₁ y a - potVGrad gH₁ y b = (gH₁ a - gH₁ b) + (a - b) := by unfold potVGrad; abel
    rw [hsp]
    have htri := norm_add_le (gH₁ a - gH₁ b) (a - b)
    have hl := hObj.grad_lip a b
    dsimp [M]; linarith
  have hV_fd : ∀ z, HasFDerivAt (potV H₁ y) (innerSL ℝ (potVGrad gH₁ y z)) z := fun z => by
    unfold potV
    exact ((hObj.hasFDeriv z).add (hasFDerivAt_half_norm_sq_sub y z)).congr_fderiv (by
      ext v; unfold potVGrad; simp only [add_apply, innerSL_apply_apply, inner_add_left])
  have h1 : |potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u)| ≤
      M * ‖u - x‖ ^ 2 := by
    let φ : ℝ → ℝ := fun r => potV H₁ y (x + r • (u - x))
    have hφ_d : ∀ r, HasDerivAt φ (inner ℝ (potVGrad gH₁ y (x + r • (u - x))) (u - x)) r := fun r => by
      have hl : HasDerivAt (fun s : ℝ => x + s • (u - x)) (u - x) r := by
        simpa [one_smul] using ((hasDerivAt_id r).smul_const (u - x)).const_add x
      exact ((hV_fd _).comp_hasDerivAt r hl).congr_deriv (by rw [innerSL_apply_apply])
    have hcont : Continuous (fun r : ℝ => inner ℝ (potVGrad gH₁ y (x + r • (u - x))) (u - x)) :=
      ((hObj.continuous_grad.add (continuous_id.sub continuous_const)).comp
        (continuous_const.add (continuous_id.smul continuous_const))).inner continuous_const
    have hftc := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun r _ => hφ_d r) (hcont.intervalIntegrable 0 1)
    have h0 : φ 0 = potV H₁ y x := by simp [φ]
    have h1' : φ 1 = potV H₁ y u := by simp [φ]
    rw [h0, h1'] at hftc
    have havg : (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u) =
        ∫ _r in (0 : ℝ)..1, (1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y x + potVGrad gH₁ y u) (u - x) := by
      rw [intervalIntegral.integral_const, sub_zero, one_smul, real_inner_comm]
    have heq_int : potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u) =
        ∫ r in (0 : ℝ)..1, ((1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y (x + r • (u - x))) (u - x) +
          (1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y u - potVGrad gH₁ y (x + r • (u - x))) (u - x)) := by
      have hsub : potV H₁ y x - potV H₁ y u = -(∫ r in (0 : ℝ)..1, inner ℝ (potVGrad gH₁ y (x + r • (u - x))) (u - x)) := by
        linarith
      rw [hsub, havg, add_comm (-∫ r in (0 : ℝ)..1, inner ℝ (potVGrad gH₁ y (x + r • (u - x))) (u - x)),
        ← sub_eq_add_neg, ← intervalIntegral.integral_sub intervalIntegrable_const (hcont.intervalIntegrable 0 1)]
      refine intervalIntegral.integral_congr fun r _ => ?_
      rw [inner_add_left, inner_sub_left, inner_sub_left]; ring
    rw [heq_int]
    have hcont2 : Continuous (fun r : ℝ =>
        (1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y (x + r • (u - x))) (u - x) +
        (1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y u - potVGrad gH₁ y (x + r • (u - x))) (u - x)) := by
      have hg : Continuous (fun r : ℝ => potVGrad gH₁ y (x + r • (u - x))) :=
        (hObj.continuous_grad.add (continuous_id.sub continuous_const)).comp
          (continuous_const.add (continuous_id.smul continuous_const))
      exact (continuous_const.mul ((continuous_const.sub hg).inner continuous_const)).add
        (continuous_const.mul ((continuous_const.sub hg).inner continuous_const))
    calc |∫ r in (0 : ℝ)..1, _| ≤ ∫ r in (0 : ℝ)..1,
          |(1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y (x + r • (u - x))) (u - x) +
           (1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y u - potVGrad gH₁ y (x + r • (u - x))) (u - x)| :=
          intervalIntegral.abs_integral_le_integral_abs zero_le_one
      _ ≤ ∫ _r in (0 : ℝ)..1, (M * ‖u - x‖ ^ 2) := by
          refine intervalIntegral.integral_mono_on zero_le_one (hcont2.abs.intervalIntegrable 0 1)
            intervalIntegrable_const fun r hr => ?_
          have hr0 : 0 ≤ r := hr.1; have hr1 : r ≤ 1 := hr.2
          have ha : |inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y (x + r • (u - x))) (u - x)| ≤ M * ‖u - x‖ ^ 2 := by
            calc _ ≤ ‖potVGrad gH₁ y x - potVGrad gH₁ y (x + r • (u - x))‖ * ‖u - x‖ := abs_real_inner_le_norm _ _
              _ ≤ (M * ‖x - (x + r • (u - x))‖) * ‖u - x‖ := mul_le_mul_of_nonneg_right (hV_lip _ _) (norm_nonneg _)
              _ = (M * (r * ‖u - x‖)) * ‖u - x‖ := by
                  rw [sub_add_cancel_left, norm_neg, norm_smul, Real.norm_eq_abs, abs_of_nonneg hr0]
              _ ≤ (M * (1 * ‖u - x‖)) * ‖u - x‖ := by
                  have h1' := mul_le_mul_of_nonneg_right hr1 (norm_nonneg (u - x))
                  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1' hM0.le) (norm_nonneg (u - x))
              _ = M * ‖u - x‖ ^ 2 := by ring
          have hb : |inner ℝ (potVGrad gH₁ y u - potVGrad gH₁ y (x + r • (u - x))) (u - x)| ≤ M * ‖u - x‖ ^ 2 := by
            calc _ ≤ ‖potVGrad gH₁ y u - potVGrad gH₁ y (x + r • (u - x))‖ * ‖u - x‖ := abs_real_inner_le_norm _ _
              _ ≤ (M * ‖u - (x + r • (u - x))‖) * ‖u - x‖ := mul_le_mul_of_nonneg_right (hV_lip _ _) (norm_nonneg _)
              _ = (M * ((1 - r) * ‖u - x‖)) * ‖u - x‖ := by
                  rw [show u - (x + r • (u - x)) = (1 - r) • (u - x) by module,
                    norm_smul, Real.norm_eq_abs, abs_of_nonneg (by linarith)]
              _ ≤ (M * (1 * ‖u - x‖)) * ‖u - x‖ := by
                  have h1' : (1 - r) * ‖u - x‖ ≤ 1 * ‖u - x‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
                  exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left h1' hM0.le) (norm_nonneg (u - x))
              _ = M * ‖u - x‖ ^ 2 := by ring
          have htri := abs_add_le
            ((1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y x - potVGrad gH₁ y (x + r • (u - x))) (u - x))
            ((1 / 2 : ℝ) * inner ℝ (potVGrad gH₁ y u - potVGrad gH₁ y (x + r • (u - x))) (u - x))
          rw [abs_mul, abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)] at htri
          linarith only [htri, ha, hb]
      _ = M * ‖u - x‖ ^ 2 := by simp
  have h2 : |‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2| ≤
      2 * M * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖) := by
    have hfac : ‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2 =
        (‖potVGrad gH₁ y x‖ - ‖potVGrad gH₁ y u‖) * (‖potVGrad gH₁ y x‖ + ‖potVGrad gH₁ y u‖) := by ring
    rw [hfac, abs_mul, abs_of_nonneg (add_nonneg (norm_nonneg _) (norm_nonneg _))]
    have hd1 : |‖potVGrad gH₁ y x‖ - ‖potVGrad gH₁ y u‖| ≤ M * ‖u - x‖ := by
      calc _ ≤ ‖potVGrad gH₁ y x - potVGrad gH₁ y u‖ := abs_norm_sub_norm_le _ _
        _ ≤ M * ‖x - u‖ := hV_lip x u
        _ = M * ‖u - x‖ := by rw [norm_sub_rev]
    have hu_n : ‖potVGrad gH₁ y u‖ ≤ ‖potVGrad gH₁ y x‖ + M * ‖u - x‖ := by
      have hl := hV_lip u x
      have htri : ‖potVGrad gH₁ y u‖ ≤ ‖potVGrad gH₁ y x‖ + ‖potVGrad gH₁ y u - potVGrad gH₁ y x‖ := by
        have := norm_add_le (potVGrad gH₁ y x) (potVGrad gH₁ y u - potVGrad gH₁ y x)
        rwa [add_sub_cancel] at this
      linarith
    calc |‖potVGrad gH₁ y x‖ - ‖potVGrad gH₁ y u‖| * (‖potVGrad gH₁ y x‖ + ‖potVGrad gH₁ y u‖)
        ≤ (M * ‖u - x‖) * (2 * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖)) :=
          mul_le_mul hd1 (by linarith [norm_nonneg (potVGrad gH₁ y x), mul_nonneg hM0.le (norm_nonneg (u - x))])
            (add_nonneg (norm_nonneg _) (norm_nonneg _)) (by positivity)
      _ = 2 * M * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖) := by ring
  have htri := abs_add_le
    ((potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u)) / θ)
    ((t / (4 * θ)) * (‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2))
  rw [abs_div, abs_of_pos hθ, abs_mul, abs_of_pos (div_pos ht0 (by positivity))] at htri
  have ha : |potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u)| / θ ≤
      (M / θ) * ‖u - x‖ ^ 2 := by
    rw [show (M / θ) * ‖u - x‖ ^ 2 = (M * ‖u - x‖ ^ 2) / θ by ring]
    exact div_le_div_of_nonneg_right h1 hθ.le
  have hb : (t / (4 * θ)) * |‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2| ≤
      (t * M / (2 * θ)) * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖) := by
    calc _ ≤ (t / (4 * θ)) * (2 * M * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖)) :=
          mul_le_mul_of_nonneg_left h2 (by positivity)
      _ = (t * M / (2 * θ)) * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖) := by ring
  linarith only [htri, ha, hb]

/-- Symmetric-minimum Metropolis–Hastings volume integral bound (extracted from `mh_one_step_defect`). -/
private lemma mh_symm_vol_bound
    (p_t R : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ)
    (g0 : EuclideanSpace ℝ (Fin d) → ℝ)
    (hp_cont : Continuous (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => p_t q.1 q.2))
    (hp_pos : ∀ x u, 0 < p_t x u)
    (hp_ratio : ∀ x u, p_t u x = p_t x u * Real.exp (R x u))
    (hg0_lip : ∀ x u, |g0 x - g0 u| ≤ ‖x - u‖)
    (hΦ_meas : Measurable (Function.uncurry fun x u : EuclideanSpace ℝ (Fin d) => g0 u - g0 x))
    (hpΦ_int_vol : Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      p_t q.1 q.2 * (g0 q.2 - g0 q.1)) (volume.prod volume))
    (hR_vol_int : Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      p_t q.1 q.2 * (|R q.1 q.2| * ‖q.2 - q.1‖)) (volume.prod volume)) :
    |∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        p_t q.1 q.2 * (g0 q.2 - g0 q.1) ∂(volume.prod volume)| ≤
      ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        p_t q.1 q.2 * (|R q.1 q.2| * ‖q.2 - q.1‖) ∂(volume.prod volume) := by
  have hmin_int : Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      min (p_t q.1 q.2) (p_t q.2 q.1) * (g0 q.2 - g0 q.1)) (volume.prod volume) :=
    Integrable.mono' hpΦ_int_vol.norm
      (((hp_cont.min (hp_cont.comp continuous_swap)).measurable.mul hΦ_meas).aestronglyMeasurable)
      (Filter.Eventually.of_forall fun q => by
        rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_mul, abs_mul,
          abs_of_pos (lt_min (hp_pos q.1 q.2) (hp_pos q.2 q.1)), abs_of_pos (hp_pos q.1 q.2)]
        exact mul_le_mul_of_nonneg_right (min_le_left _ _) (abs_nonneg _))
  have hmin_zero : ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
      min (p_t q.1 q.2) (p_t q.2 q.1) * (g0 q.2 - g0 q.1) ∂(volume.prod volume) = 0 := by
    have hsw := Measure.measurePreserving_swap (μ := (volume : Measure (EuclideanSpace ℝ (Fin d))))
      (ν := (volume : Measure (EuclideanSpace ℝ (Fin d))))
    have hmap := MeasureTheory.integral_map (μ := volume.prod volume) continuous_swap.measurable.aemeasurable
      (by rw [hsw.map_eq]; exact hmin_int.aestronglyMeasurable)
      (f := fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => min (p_t q.1 q.2) (p_t q.2 q.1) * (g0 q.2 - g0 q.1))
    rw [hsw.map_eq] at hmap
    have hneg : ∫ q, min (p_t q.2 q.1) (p_t q.1 q.2) * (g0 q.1 - g0 q.2) ∂(volume.prod volume) =
        -(∫ q, min (p_t q.1 q.2) (p_t q.2 q.1) * (g0 q.2 - g0 q.1) ∂(volume.prod volume)) := by
      rw [← integral_neg]; refine integral_congr_ae (Filter.Eventually.of_forall fun q => by dsimp only; rw [min_comm]; ring)
    change _ = ∫ q, min (p_t q.2 q.1) (p_t q.1 q.2) * (g0 q.1 - g0 q.2) ∂(volume.prod volume) at hmap
    linarith only [hmap, hneg]
  have hdiff_pt : ∀ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
      |(p_t q.1 q.2 - min (p_t q.1 q.2) (p_t q.2 q.1)) * (g0 q.2 - g0 q.1)| ≤
        p_t q.1 q.2 * (|R q.1 q.2| * ‖q.2 - q.1‖) := fun q => by
    rw [abs_mul, abs_of_nonneg (sub_nonneg.mpr (min_le_left _ _))]
    have h1 : p_t q.1 q.2 - min (p_t q.1 q.2) (p_t q.2 q.1) ≤ p_t q.1 q.2 * |R q.1 q.2| := by
      rcases le_total (p_t q.1 q.2) (p_t q.2 q.1) with hle | hge
      · rw [min_eq_left hle, sub_self]; exact mul_nonneg (hp_pos _ _).le (abs_nonneg _)
      · rw [min_eq_right hge, hp_ratio q.1 q.2]
        have hR0 : R q.1 q.2 ≤ 0 := by
          have : p_t q.1 q.2 * Real.exp (R q.1 q.2) ≤ p_t q.1 q.2 * 1 := by
            rw [mul_one, ← hp_ratio q.1 q.2]; exact hge
          exact Real.exp_le_one_iff.mp (le_of_mul_le_mul_left this (hp_pos _ _))
        have h1e : 1 - Real.exp (R q.1 q.2) ≤ -R q.1 q.2 := by linarith [Real.add_one_le_exp (R q.1 q.2)]
        rw [show p_t q.1 q.2 - p_t q.1 q.2 * Real.exp (R q.1 q.2) = p_t q.1 q.2 * (1 - Real.exp (R q.1 q.2)) by ring,
          abs_of_nonpos hR0]
        exact mul_le_mul_of_nonneg_left h1e (hp_pos _ _).le
    calc _ ≤ (p_t q.1 q.2 * |R q.1 q.2|) * ‖q.2 - q.1‖ :=
          mul_le_mul h1 (hg0_lip q.2 q.1) (abs_nonneg _) (mul_nonneg (hp_pos _ _).le (abs_nonneg _))
      _ = p_t q.1 q.2 * (|R q.1 q.2| * ‖q.2 - q.1‖) := by ring
  have hsub_eq : ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        p_t q.1 q.2 * (g0 q.2 - g0 q.1) ∂(volume.prod volume) =
      ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        (p_t q.1 q.2 - min (p_t q.1 q.2) (p_t q.2 q.1)) * (g0 q.2 - g0 q.1) ∂(volume.prod volume) := by
    have h1 := integral_sub hpΦ_int_vol hmin_int
    rw [hmin_zero, sub_zero] at h1
    rw [← h1]; refine integral_congr_ae (Filter.Eventually.of_forall fun q => by ring)
  rw [hsub_eq]
  exact le_trans abs_integral_le_integral_abs
    (integral_mono ((hpΦ_int_vol.sub hmin_int).congr (Filter.Eventually.of_forall fun q => by dsimp only [Pi.sub_apply]; ring)).abs
      hR_vol_int hdiff_pt)

/-- Difference-of-expectations identity for `mh_one_step_defect` (extracted to keep kernel `whnf` fast). -/
private lemma gibbs_langevin_diff_eq {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t)
    (y : EuclideanSpace ℝ (Fin d)) {g : EuclideanSpace ℝ (Fin d) → ℝ}
    (hg_lip : ∀ x z, |g x - g z| ≤ ‖x - z‖)
    (hΦ_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (Real.exp (-H₁ (y + Real.sqrt θ • p.1) / θ) / potZ H₁ θ y) *
        ((g (langMap gH₁ y t (y + Real.sqrt θ • p.1) + Real.sqrt (2 * t * θ) • p.2) - g y) -
          (g (y + Real.sqrt θ • p.1) - g y))) ((stdGauss d).prod (stdGauss d))) :
    ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        (Real.exp (-H₁ (y + Real.sqrt θ • p.1) / θ) / potZ H₁ θ y) *
          ((g (langMap gH₁ y t (y + Real.sqrt θ • p.1) + Real.sqrt (2 * t * θ) • p.2) - g y) -
            (g (y + Real.sqrt θ • p.1) - g y)) ∂((stdGauss d).prod (stdGauss d)) =
      (∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
        (∫ z, g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) ∂stdGauss d) ∂stdGauss d) -
      (∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * g (y + Real.sqrt θ • w) ∂stdGauss d) := by
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  have hσx_pos : 0 < Real.sqrt θ := Real.sqrt_pos.mpr hθ
  have hσy_pos : 0 < Real.sqrt (2 * t * θ) := Real.sqrt_pos.mpr (by positivity)
  have hg_cont : Continuous g := Metric.continuous_iff.mpr fun x ε hε => ⟨ε, hε, fun z hz => by
    rw [Real.dist_eq]; rw [dist_eq_norm] at hz; exact lt_of_le_of_lt (hg_lip z x) hz⟩
  rw [MeasureTheory.integral_prod _ hΦ_int]
  have hX_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * g (y + Real.sqrt θ • w)) (stdGauss d) := by
    refine Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul ((potZ H₁ θ y)⁻¹ * (|g y| + Real.sqrt θ)))
      (((Real.continuous_exp.comp (((hObj.continuous.comp
        (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).div_const _).mul
        (hg_cont.comp (continuous_const.add (continuous_const_smul (Real.sqrt θ))))).aestronglyMeasurable
      (Filter.Eventually.of_forall fun w => by
        rw [Real.norm_eq_abs, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp), pow_one]
        have he1 : Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y ≤ (potZ H₁ θ y)⁻¹ := by
          rw [div_eq_mul_inv]; exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
            (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
        have hg_w : |g (y + Real.sqrt θ • w)| ≤ (|g y| + Real.sqrt θ) * (1 + ‖w‖) := by
          have h1 := hg_lip (y + Real.sqrt θ • w) y
          rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hσx_pos] at h1
          have htri := abs_add_le (g (y + Real.sqrt θ • w) - g y) (g y)
          rw [sub_add_cancel] at htri
          nlinarith only [htri, h1, abs_nonneg (g y), hσx_pos, norm_nonneg w]
        calc _ ≤ (potZ H₁ θ y)⁻¹ * ((|g y| + Real.sqrt θ) * (1 + ‖w‖)) :=
              mul_le_mul he1 hg_w (abs_nonneg _) (inv_pos.mpr hZp).le
          _ = (potZ H₁ θ y)⁻¹ * (|g y| + Real.sqrt θ) * (1 + ‖w‖) := by ring)
  have hinner_s : ∀ w, ∫ z, (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y) *
        ((g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) - g y) -
          (g (y + Real.sqrt θ • w) - g y)) ∂stdGauss d =
      (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y) *
        (∫ z, g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) ∂stdGauss d) -
      (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y) * g (y + Real.sqrt θ • w) := fun w => by
    have hint_g : Integrable (fun z => g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z)) (stdGauss d) :=
      Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (|g (langMap gH₁ y t (y + Real.sqrt θ • w))| + Real.sqrt (2 * t * θ)))
        (hg_cont.comp (continuous_const.add (continuous_const_smul (Real.sqrt (2 * t * θ))))).aestronglyMeasurable
        (Filter.Eventually.of_forall fun z => by
          rw [Real.norm_eq_abs, pow_one]
          have h1 := hg_lip (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) (langMap gH₁ y t (y + Real.sqrt θ • w))
          rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hσy_pos] at h1
          have htri := abs_add_le (g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) - g (langMap gH₁ y t (y + Real.sqrt θ • w)))
            (g (langMap gH₁ y t (y + Real.sqrt θ • w)))
          rw [sub_add_cancel] at htri
          nlinarith only [htri, h1, abs_nonneg (g (langMap gH₁ y t (y + Real.sqrt θ • w))), hσy_pos, norm_nonneg z])
    have hsub0 : ∀ z, (g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) - g y) - (g (y + Real.sqrt θ • w) - g y) =
        g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) - g (y + Real.sqrt θ • w) := fun _ => by ring
    simp_rw [hsub0]
    rw [integral_const_mul, integral_sub hint_g (integrable_const _), integral_const, probReal_univ, one_smul]; ring
  simp_rw [hinner_s]
  have hY_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
      ∫ z, g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) ∂stdGauss d) (stdGauss d) := by
    have h := hΦ_int.integral_prod_left.add hX_int
    exact h.congr (Filter.Eventually.of_forall fun w => by dsimp only [Pi.add_apply]; rw [hinner_s w]; ring)
  rw [integral_sub hY_int hX_int]

/-- Metropolis–Hastings 1-step reversibility defect on Gibbs measure `Π_y` (`main.tex` lines 1597–1613):
for fixed `hObj, θ, y`, there is a constant `C` (independent of `t`) such that for every `1`-Lipschitz
function `g : ℝ^d → ℝ` and every `t ∈ (0, 1 / (4 (1 + L₂))]`,
`|E_{X ~ Π_y, Z ~ N(0,I)}[g(T_t(X) + √(2 t θ) Z)] - E_{X ~ Π_y}[g(X)]| ≤ C * t^{3/2}`! -/
private lemma mh_one_step_defect {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ {t : ℝ}, 0 < t → t * (1 + L₂) ≤ 1 / 4 →
        ∀ {g : EuclideanSpace ℝ (Fin d) → ℝ}, (∀ x z, |g x - g z| ≤ ‖x - z‖) →
          |∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
              (∫ z, g (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) ∂stdGauss d) ∂stdGauss d -
            ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * g (y + Real.sqrt θ • w) ∂stdGauss d| ≤
            C * t * Real.sqrt t := by
  set M := 1 + L₂
  have hL₂ := hObj.hL₂; have hM1 : 1 ≤ M := by dsimp [M]; linarith
  have hM0 : 0 < M := by linarith
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  have hsq_θ : 0 < Real.sqrt θ := Real.sqrt_pos.mpr hθ
  have hR_bound : ∀ (t : ℝ), 0 < t → ∀ (x u : EuclideanSpace ℝ (Fin d)),
      |(potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u)) / θ +
        (t / (4 * θ)) * (‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2)| ≤
      (M / θ) * ‖u - x‖ ^ 2 + (t * M / (2 * θ)) * ‖u - x‖ * (‖potVGrad gH₁ y x‖ + M * ‖u - x‖) :=
    fun _ ht0 x u => potV_mh_log_ratio_bound hObj hθ y ht0 x u
  -- Define finite constant `C` using Gaussian moments `E[‖w‖^k]` (`k = 0, 1, 2, 3`)!
  let M3 : ℝ := ∫ z, (1 + ‖z‖) ^ 3 ∂stdGauss d
  let W3 : ℝ := ∫ w, (1 + ‖w‖) ^ 3 ∂stdGauss d
  have hM3_nn : 0 ≤ M3 := integral_nonneg fun _ => by positivity
  have hW3_nn : 0 ≤ W3 := integral_nonneg fun _ => by positivity
  let B_gx : ℝ := L₁ + Real.sqrt θ
  have hBgx_nn : 0 ≤ B_gx := add_nonneg hObj.hL₁ (Real.sqrt_nonneg θ)
  let B_step : ℝ := B_gx + Real.sqrt (2 * θ)
  have hBstep_nn : 0 ≤ B_step := add_nonneg hBgx_nn (Real.sqrt_nonneg _)
  let C : ℝ := (potZ H₁ θ y)⁻¹ * ((M / θ) * (8 * B_step ^ 3) + (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step))) * W3 * M3
  refine ⟨C, by positivity, fun {t} ht0 htM {g} hg_lip => ?_⟩
  have ht1 : t ≤ 1 := by nlinarith
  have hsq_t : 0 < Real.sqrt t := Real.sqrt_pos.mpr ht0
  -- Rewrite BOTH integrals as Lebesgue integrals over `ℝ^d × ℝ^d` with joint density `p_t(x, u)`!
  -- Wait: for `X = y + √θ w` and `Y = T_t(X) + √(2 t θ) z`:
  -- `dx = θ^{d/2} dw`, `du = (2 t θ)^{d/2} dz`, so
  -- `stdGaussDensity d w * exp(-H₁(y + √θ w)/θ) / Z * stdGaussDensity d z = p_t(x, u) * θ^{d/2} * (2 t θ)^{d/2}`!
  let σ_x : ℝ := Real.sqrt θ
  let σ_y : ℝ := Real.sqrt (2 * t * θ)
  have hσx_pos : 0 < σ_x := hsq_θ
  have hσy_pos : 0 < σ_y := Real.sqrt_pos.mpr (by positivity)
  let p_t : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ := fun x u =>
    ((potZ H₁ θ y)⁻¹ * (2 * Real.pi * θ) ^ (-(d : ℝ) / 2) * (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2)) *
      Real.exp (-potV H₁ y x / θ - ‖u - langMap gH₁ y t x‖ ^ 2 / (4 * t * θ))
  have hp_pos : ∀ x u, 0 < p_t x u := fun x u => by
    dsimp [p_t]
    have h1 : 0 < (2 * Real.pi * θ) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
    have h2 : 0 < (4 * Real.pi * t * θ) ^ (-(d : ℝ) / 2) := Real.rpow_pos_of_pos (by positivity) _
    positivity
  -- Exact log-ratio identity `p_t(u, x) / p_t(x, u) = exp(R(x, u))`!
  let R : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ := fun x u =>
    (potV H₁ y x - potV H₁ y u + (1 / 2 : ℝ) * inner ℝ (u - x) (potVGrad gH₁ y x + potVGrad gH₁ y u)) / θ +
      (t / (4 * θ)) * (‖potVGrad gH₁ y x‖ ^ 2 - ‖potVGrad gH₁ y u‖ ^ 2)
  have hp_ratio : ∀ x u, p_t u x = p_t x u * Real.exp (R x u) := fun x u => by
    dsimp [p_t, R]
    rw [mul_assoc _ (Real.exp _) (Real.exp _), ← Real.exp_add]
    congr 2
    -- Pure algebra: expand `‖u - T_t(x)‖² - ‖x - T_t(u)‖²`!
    have h1 : ‖u - langMap gH₁ y t x‖ ^ 2 =
        ‖u - x‖ ^ 2 + 2 * t * inner ℝ (u - x) (potVGrad gH₁ y x) + t ^ 2 * ‖potVGrad gH₁ y x‖ ^ 2 := by
      have : u - langMap gH₁ y t x = (u - x) + t • potVGrad gH₁ y x := by unfold langMap; abel
      rw [this, norm_add_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs, abs_of_pos ht0, mul_pow]; ring
    have h2 : ‖x - langMap gH₁ y t u‖ ^ 2 =
        ‖u - x‖ ^ 2 - 2 * t * inner ℝ (u - x) (potVGrad gH₁ y u) + t ^ 2 * ‖potVGrad gH₁ y u‖ ^ 2 := by
      have : x - langMap gH₁ y t u = -(u - x) + t • potVGrad gH₁ y u := by unfold langMap; abel
      rw [this, norm_add_sq_real, norm_neg, inner_neg_left, real_inner_smul_right, norm_smul,
        Real.norm_eq_abs, abs_of_pos ht0, mul_pow]; ring
    rw [h1, h2, inner_add_right]
    field_simp [hθ.ne', ht0.ne']; ring
  -- Subtract constant `g y` (does not change LHS!) so `|g(x)| ≤ ‖x - y‖`!
  let g0 : EuclideanSpace ℝ (Fin d) → ℝ := fun x => g x - g y
  have hg0_lip : ∀ x u, |g0 x - g0 u| ≤ ‖x - u‖ := fun x u => by
    dsimp [g0]; rw [sub_sub_sub_cancel_right]; exact hg_lip x u
  have hg0_bd : ∀ x, |g0 x| ≤ ‖x - y‖ := fun x => by
    simpa [g0] using hg_lip x y
  -- Apply `gibbs_langevin_cov` for change of variables from `stdGauss × stdGauss` to `volume × volume`:
  have hcov : ∀ Φ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d) → ℝ,
      Measurable (Function.uncurry Φ) →
      Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
          Φ (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)) ((stdGauss d).prod (stdGauss d)) →
      Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
        p_t q.1 q.2 * Φ q.1 q.2) (volume.prod volume) ∧
      ∫ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
          (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
            Φ (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) ∂((stdGauss d).prod (stdGauss d)) =
        ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
          p_t q.1 q.2 * Φ q.1 q.2 ∂(volume.prod volume) := fun Φ hΦ_meas hΦ_int =>
    gibbs_langevin_cov hObj hθ ht0 y Φ hΦ_meas hΦ_int
  -- Now apply `hcov` to `Φ(x, u) := g0 u - g0 x`!
  have hΦ_meas : Measurable (Function.uncurry fun x u : EuclideanSpace ℝ (Fin d) => g0 u - g0 x) := by
    have hg0_cont : Continuous g0 := by
      rw [Metric.continuous_iff]; intro x ε hε
      refine ⟨ε, hε, fun z hz => ?_⟩
      rw [Real.dist_eq]; rw [dist_eq_norm] at hz; exact lt_of_le_of_lt (hg0_lip z x) hz
    exact (hg0_cont.comp continuous_snd).measurable.sub (hg0_cont.comp continuous_fst).measurable
  -- Bound `‖Y - X‖` and `‖∇ V(X)‖` in terms of `(1 + ‖w‖) * (1 + ‖z‖)`:
  have hgx_bd : ∀ w, ‖potVGrad gH₁ y (y + σ_x • w)‖ ≤ B_gx * (1 + ‖w‖) := fun w => by
    unfold potVGrad; rw [add_sub_cancel_left]
    have htri := norm_add_le (gH₁ (y + σ_x • w)) (σ_x • w)
    rw [norm_smul, Real.norm_eq_abs, abs_of_pos hσx_pos] at htri
    have h1 := hObj.grad_bound (y + σ_x • w)
    dsimp [B_gx]; nlinarith only [htri, h1, hObj.hL₁, hσx_pos, norm_nonneg w]
  have hstep_bd : ∀ w z, ‖(langMap gH₁ y t (y + σ_x • w) + σ_y • z) - (y + σ_x • w)‖ ≤
      Real.sqrt t * B_step * (1 + ‖w‖) * (1 + ‖z‖) := fun w z => by
    have hsp : (langMap gH₁ y t (y + σ_x • w) + σ_y • z) - (y + σ_x • w) =
        (-t) • potVGrad gH₁ y (y + σ_x • w) + σ_y • z := by unfold langMap; module
    rw [hsp]
    have htri := norm_add_le ((-t) • potVGrad gH₁ y (y + σ_x • w)) (σ_y • z)
    rw [norm_smul, norm_smul, Real.norm_eq_abs, Real.norm_eq_abs, abs_neg, abs_of_pos ht0, abs_of_pos hσy_pos] at htri
    have htsq : t ≤ Real.sqrt t := by
      have := Real.le_sqrt_of_sq_le (show t ^ 2 ≤ t by nlinarith); linarith
    have hσy_eq : σ_y = Real.sqrt t * Real.sqrt (2 * θ) := by
      dsimp [σ_y]; rw [show 2 * t * θ = t * (2 * θ) by ring, Real.sqrt_mul ht0.le]
    have h1 : t * ‖potVGrad gH₁ y (y + σ_x • w)‖ ≤ Real.sqrt t * B_gx * (1 + ‖w‖) * (1 + ‖z‖) := by
      have hgx := hgx_bd w
      have h1z : 1 ≤ 1 + ‖z‖ := by linarith [norm_nonneg z]
      calc t * ‖potVGrad gH₁ y (y + σ_x • w)‖
          ≤ Real.sqrt t * (B_gx * (1 + ‖w‖)) := mul_le_mul htsq hgx (norm_nonneg _) hsq_t.le
        _ = (Real.sqrt t * B_gx * (1 + ‖w‖)) * 1 := by ring
        _ ≤ (Real.sqrt t * B_gx * (1 + ‖w‖)) * (1 + ‖z‖) := mul_le_mul_of_nonneg_left h1z (by positivity)
    have h2 : σ_y * ‖z‖ ≤ Real.sqrt t * Real.sqrt (2 * θ) * (1 + ‖w‖) * (1 + ‖z‖) := by
      rw [hσy_eq]
      have h1w : 1 ≤ 1 + ‖w‖ := by linarith [norm_nonneg w]
      have hz1 : ‖z‖ ≤ 1 + ‖z‖ := by linarith
      calc (Real.sqrt t * Real.sqrt (2 * θ)) * ‖z‖
          = (Real.sqrt t * Real.sqrt (2 * θ)) * 1 * ‖z‖ := by ring
        _ ≤ (Real.sqrt t * Real.sqrt (2 * θ)) * (1 + ‖w‖) * (1 + ‖z‖) :=
            mul_le_mul (mul_le_mul_of_nonneg_left h1w (by positivity)) hz1 (norm_nonneg z) (by positivity)
    dsimp [B_step]; linarith only [htri, h1, h2]
  -- Integrability of `g0(Y) - g0(X)` and `|g0(Y) - g0(X)| * |R(X, Y)|` under `stdGauss × stdGauss`:
  have hdom_prod3 : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) ((stdGauss d).prod (stdGauss d)) :=
    (integrable_pow_one_add_norm d 3).mul_prod (integrable_pow_one_add_norm d 3)
  have hΦ_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
        (g0 (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) - g0 (y + σ_x • p.1))) ((stdGauss d).prod (stdGauss d)) := by
    refine Integrable.mono' (hdom_prod3.const_mul ((potZ H₁ θ y)⁻¹ * (Real.sqrt t * B_step))) ?_ ?_
    · have hcont_e : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) :=
        (Real.continuous_exp.comp (((hObj.continuous.comp
          (continuous_const.add (continuous_const_smul σ_x))).comp continuous_fst).neg.div_const θ)).div_const _
      have hT := continuous_langMap hObj y t
      have hY : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) :=
        (hT.comp (continuous_const.add ((continuous_const_smul σ_x).comp continuous_fst))).add
          ((continuous_const_smul σ_y).comp continuous_snd)
      have hX : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => y + σ_x • p.1) :=
        continuous_const.add ((continuous_const_smul σ_x).comp continuous_fst)
      exact (hcont_e.measurable.mul (hΦ_meas.comp (hX.measurable.prodMk hY.measurable))).aestronglyMeasurable
    · filter_upwards with p
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp)]
      have he1 : Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y ≤ (potZ H₁ θ y)⁻¹ := by
        rw [div_eq_mul_inv]; exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
          (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + σ_x • p.1)]) hθ.le))
      have hg_d := le_trans (hg0_lip _ _) (hstep_bd p.1 p.2)
      have h1p1 : 1 + ‖p.1‖ ≤ (1 + ‖p.1‖) ^ 3 := by
        have h := show 1 ≤ 1 + ‖p.1‖ by linarith [norm_nonneg p.1]
        nlinarith only [h, sq_nonneg (1 + ‖p.1‖)]
      have h1p2 : 1 + ‖p.2‖ ≤ (1 + ‖p.2‖) ^ 3 := by
        have h := show 1 ≤ 1 + ‖p.2‖ by linarith [norm_nonneg p.2]
        nlinarith only [h, sq_nonneg (1 + ‖p.2‖)]
      calc _ ≤ (potZ H₁ θ y)⁻¹ * (Real.sqrt t * B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖)) :=
            mul_le_mul he1 hg_d (abs_nonneg _) (inv_pos.mpr hZp).le
        _ ≤ (potZ H₁ θ y)⁻¹ * (Real.sqrt t * B_step) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by
            have hprod : (1 + ‖p.1‖) * (1 + ‖p.2‖) ≤ (1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3 :=
              mul_le_mul h1p1 h1p2 (by positivity) (by positivity)
            have hmul := mul_le_mul_of_nonneg_left hprod (show 0 ≤ (potZ H₁ θ y)⁻¹ * (Real.sqrt t * B_step) by positivity)
            linarith only [hmul, show (potZ H₁ θ y)⁻¹ * (Real.sqrt t * B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖)) =
              (potZ H₁ θ y)⁻¹ * (Real.sqrt t * B_step) * ((1 + ‖p.1‖) * (1 + ‖p.2‖)) by ring]
  -- Identify the LHS difference with `∫ p, p_t p.1 p.2 * (g0 p.2 - g0 p.1) ∂(volume × volume)`!
  have hLHS_eq : (∫ w, Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y *
        (∫ z, g (langMap gH₁ y t (y + σ_x • w) + σ_y • z) ∂stdGauss d) ∂stdGauss d -
      ∫ w, Real.exp (-H₁ (y + σ_x • w) / θ) / potZ H₁ θ y * g (y + σ_x • w) ∂stdGauss d) =
      ∫ q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
        p_t q.1 q.2 * (g0 q.2 - g0 q.1) ∂(volume.prod volume) := by
    rw [← gibbs_langevin_diff_eq hObj hθ ht0 y hg_lip hΦ_int]
    exact (hcov (fun x u => g0 u - g0 x) hΦ_meas hΦ_int).2
  rw [hLHS_eq]
  -- Subtract the symmetric part via `mh_symm_vol_bound`!
  have hpΦ_int_vol : Integrable (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      p_t q.1 q.2 * (g0 q.2 - g0 q.1)) (volume.prod volume) :=
    (hcov (fun x u => g0 u - g0 x) hΦ_meas hΦ_int).1
  have hp_cont : Continuous (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => p_t q.1 q.2) := by
    dsimp [p_t]
    have hT := continuous_langMap hObj y t
    have hV : Continuous (potV H₁ y) :=
      hObj.continuous.add (continuous_const.mul ((continuous_id.sub continuous_const).norm.pow 2))
    exact continuous_const.mul (Real.continuous_exp.comp
      ((((hV.comp continuous_fst).neg).div_const θ).sub
        ((((continuous_snd.sub (hT.comp continuous_fst)).norm.pow 2)).div_const _)))
  -- Pointwise bound on `stdGauss × stdGauss` by `C_raw * t * √t * (1 + ‖w‖)^3 * (1 + ‖z‖)^3`!
  have hR_pt_bound : ∀ p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d),
      (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
        (|R (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)| *
          ‖(langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) - (y + σ_x • p.1)‖) ≤
      ((potZ H₁ θ y)⁻¹ * ((M / θ) * (8 * B_step ^ 3) + (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step))) *
        (t * Real.sqrt t)) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := fun p => by
    have he1 : Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y ≤ (potZ H₁ θ y)⁻¹ := by
      rw [div_eq_mul_inv]; exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
        (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + σ_x • p.1)]) hθ.le))
    set Δ := ‖(langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) - (y + σ_x • p.1)‖
    have hΔ : Δ ≤ Real.sqrt t * B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖) := hstep_bd p.1 p.2
    have hΔ_nn : 0 ≤ Δ := norm_nonneg _
    have hgx := hgx_bd p.1
    have hRb := hR_bound t ht0 (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)
    have hsq_t1 : Real.sqrt t ≤ 1 := by rw [Real.sqrt_le_one]; exact ht1
    have h1p1 : 1 ≤ 1 + ‖p.1‖ := by linarith [norm_nonneg p.1]
    have h1p2 : 1 ≤ 1 + ‖p.2‖ := by linarith [norm_nonneg p.2]
    have hΔ3 : Δ ^ 3 ≤ (t * Real.sqrt t) * B_step ^ 3 * (1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3 := by
      have hpow := pow_le_pow_left₀ hΔ_nn hΔ 3
      have hst3 : Real.sqrt t ^ 3 = t * Real.sqrt t := by rw [pow_succ, Real.sq_sqrt ht0.le]
      rw [mul_pow, mul_pow, mul_pow, hst3] at hpow; exact hpow
    have hΔ2 : Δ ^ 2 ≤ t * B_step ^ 2 * (1 + ‖p.1‖) ^ 2 * (1 + ‖p.2‖) ^ 2 := by
      have hpow := pow_le_pow_left₀ hΔ_nn hΔ 2
      rw [mul_pow, mul_pow, mul_pow, Real.sq_sqrt ht0.le] at hpow; exact hpow
    have hprod_term : (t * M / (2 * θ)) * Δ ^ 2 * (‖potVGrad gH₁ y (y + σ_x • p.1)‖ + M * Δ) ≤
        (M / (2 * θ)) * (B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by
      have hsum_le : ‖potVGrad gH₁ y (y + σ_x • p.1)‖ + M * Δ ≤ (B_gx + M * B_step) * (1 + ‖p.1‖) * (1 + ‖p.2‖) := by
        have hgx2 : ‖potVGrad gH₁ y (y + σ_x • p.1)‖ ≤ B_gx * (1 + ‖p.1‖) * (1 + ‖p.2‖) :=
          le_trans hgx (le_mul_of_one_le_right (by positivity) h1p2)
        have hMΔ : M * Δ ≤ M * B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖) := by
          have hΔ1 : Δ ≤ B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖) := by
            calc Δ ≤ Real.sqrt t * (B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖)) := by linarith only [hΔ]
              _ ≤ 1 * (B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖)) := mul_le_mul_of_nonneg_right hsq_t1 (by positivity)
              _ = _ := one_mul _
          calc M * Δ ≤ M * (B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖)) := mul_le_mul_of_nonneg_left hΔ1 hM0.le
            _ = M * B_step * (1 + ‖p.1‖) * (1 + ‖p.2‖) := by ring
        linarith only [hgx2, hMΔ]
      have htsq_le : t ^ 2 ≤ t * Real.sqrt t := by
        calc t ^ 2 = t * (Real.sqrt t * Real.sqrt t) := by rw [sq, Real.mul_self_sqrt ht0.le]
          _ ≤ t * (Real.sqrt t * 1) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsq_t1 (Real.sqrt_nonneg t)) ht0.le
          _ = t * Real.sqrt t := by ring
      calc (t * M / (2 * θ)) * Δ ^ 2 * (‖potVGrad gH₁ y (y + σ_x • p.1)‖ + M * Δ)
          ≤ (t * M / (2 * θ)) * (t * B_step ^ 2 * (1 + ‖p.1‖) ^ 2 * (1 + ‖p.2‖) ^ 2) *
              ((B_gx + M * B_step) * (1 + ‖p.1‖) * (1 + ‖p.2‖)) :=
            mul_le_mul (mul_le_mul_of_nonneg_left hΔ2 (by positivity)) hsum_le (by positivity) (by positivity)
        _ = (M / (2 * θ)) * (B_step ^ 2 * (B_gx + M * B_step)) * (t ^ 2) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by ring
        _ ≤ (M / (2 * θ)) * (B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left htsq_le (by positivity)) (by positivity)
    have htot_R : |R (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)| * Δ ≤
        ((M / θ) * (8 * B_step ^ 3) + (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step))) *
          (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by
      have h1 : |R (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)| * Δ ≤
          (M / θ) * Δ ^ 3 + (t * M / (2 * θ)) * Δ ^ 2 * (‖potVGrad gH₁ y (y + σ_x • p.1)‖ + M * Δ) := by
        have hm := mul_le_mul_of_nonneg_right hRb hΔ_nn
        linarith only [hm, show ((M / θ) * Δ ^ 2 + (t * M / (2 * θ)) * Δ * (‖potVGrad gH₁ y (y + σ_x • p.1)‖ + M * Δ)) * Δ =
          (M / θ) * Δ ^ 3 + (t * M / (2 * θ)) * Δ ^ 2 * (‖potVGrad gH₁ y (y + σ_x • p.1)‖ + M * Δ) by ring]
      have hA : (M / θ) * Δ ^ 3 ≤ (M / θ) * (8 * B_step ^ 3) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by
        have h1' := mul_le_mul_of_nonneg_left hΔ3 (div_nonneg hM0.le hθ.le)
        have hnn : 0 ≤ (M / θ) * B_step ^ 3 * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by positivity
        linarith only [h1', hnn, show (M / θ) * (t * Real.sqrt t * B_step ^ 3 * (1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) =
          (M / θ) * B_step ^ 3 * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) by ring,
          show (M / θ) * (8 * B_step ^ 3) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) =
          8 * ((M / θ) * B_step ^ 3 * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3)) by ring]
      have hB : (M / (2 * θ)) * (B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) ≤
          (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by
        have hnn : 0 ≤ (M / (2 * θ)) * (B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) := by positivity
        linarith only [hnn, show (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) =
          8 * ((M / (2 * θ)) * (B_step ^ 2 * (B_gx + M * B_step)) * (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3)) by ring]
      linarith only [h1, hA, hprod_term, hB]
    calc _ ≤ (potZ H₁ θ y)⁻¹ * (((M / θ) * (8 * B_step ^ 3) + (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step))) *
            (t * Real.sqrt t) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3)) :=
          mul_le_mul he1 htot_R (by positivity) (inv_pos.mpr hZp).le
      _ = _ := by ring
  have hR_int_std : Integrable (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
      (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
        (|R (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)| *
          ‖(langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) - (y + σ_x • p.1)‖)) ((stdGauss d).prod (stdGauss d)) := by
    refine Integrable.mono' (hdom_prod3.const_mul
      ((potZ H₁ θ y)⁻¹ * ((M / θ) * (8 * B_step ^ 3) + (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step))) * (t * Real.sqrt t))) ?_ ?_
    · have hcont_e : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) :=
        (Real.continuous_exp.comp (((hObj.continuous.comp
          (continuous_const.add (continuous_const_smul σ_x))).comp continuous_fst).neg.div_const θ)).div_const _
      have hT := continuous_langMap hObj y t
      have hV : Continuous (potV H₁ y) :=
        hObj.continuous.add (continuous_const.mul ((continuous_id.sub continuous_const).norm.pow 2))
      have hVg : Continuous (potVGrad gH₁ y) := hObj.continuous_grad.add (continuous_id.sub continuous_const)
      have hY : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) :=
        (hT.comp (continuous_const.add ((continuous_const_smul σ_x).comp continuous_fst))).add
          ((continuous_const_smul σ_y).comp continuous_snd)
      have hX : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => y + σ_x • p.1) :=
        continuous_const.add ((continuous_const_smul σ_x).comp continuous_fst)
      have hR_c : Continuous (fun p : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) =>
          R (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)) := by
        dsimp [R]
        exact ((((hV.comp hX).sub (hV.comp hY)).add (continuous_const.mul
          ((hY.sub hX).inner ((hVg.comp hX).add (hVg.comp hY))))).div_const θ).add
          (continuous_const.mul ((((hVg.comp hX).norm.pow 2).sub ((hVg.comp hY).norm.pow 2))))
      exact (hcont_e.mul (hR_c.abs.mul (hY.sub hX).norm)).aestronglyMeasurable
    · filter_upwards with p
      rw [Real.norm_eq_abs, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp),
        abs_of_nonneg (mul_nonneg (abs_nonneg _) (norm_nonneg _))]
      exact hR_pt_bound p
  -- Apply `hcov` to `Φ_R(x, u) := |R x u| * ‖u - x‖`!
  have hR_meas : Measurable (Function.uncurry fun x u : EuclideanSpace ℝ (Fin d) => |R x u| * ‖u - x‖) := by
    have hV : Continuous (potV H₁ y) :=
      hObj.continuous.add (continuous_const.mul ((continuous_id.sub continuous_const).norm.pow 2))
    have hVg : Continuous (potVGrad gH₁ y) := hObj.continuous_grad.add (continuous_id.sub continuous_const)
    have hRc : Continuous (fun q : EuclideanSpace ℝ (Fin d) × EuclideanSpace ℝ (Fin d) => R q.1 q.2) := by
      dsimp [R]
      exact ((((hV.comp continuous_fst).sub (hV.comp continuous_snd)).add (continuous_const.mul
        ((continuous_snd.sub continuous_fst).inner ((hVg.comp continuous_fst).add (hVg.comp continuous_snd))))).div_const θ).add
        (continuous_const.mul ((((hVg.comp continuous_fst).norm.pow 2).sub ((hVg.comp continuous_snd).norm.pow 2))))
    exact (hRc.abs.mul (continuous_snd.sub continuous_fst).norm).measurable
  have ⟨hR_vol_int, hR_vol_eq⟩ := hcov (fun x u => |R x u| * ‖u - x‖) hR_meas hR_int_std
  calc |∫ q, p_t q.1 q.2 * (g0 q.2 - g0 q.1) ∂(volume.prod volume)|
      ≤ ∫ q, p_t q.1 q.2 * (|R q.1 q.2| * ‖q.2 - q.1‖) ∂(volume.prod volume) :=
        mh_symm_vol_bound p_t R g0 hp_cont hp_pos hp_ratio hg0_lip hΦ_meas hpΦ_int_vol hR_vol_int
    _ = ∫ p, (Real.exp (-H₁ (y + σ_x • p.1) / θ) / potZ H₁ θ y) *
          (|R (y + σ_x • p.1) (langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2)| *
            ‖(langMap gH₁ y t (y + σ_x • p.1) + σ_y • p.2) - (y + σ_x • p.1)‖) ∂((stdGauss d).prod (stdGauss d)) :=
        hR_vol_eq.symm
    _ ≤ ∫ p, ((potZ H₁ θ y)⁻¹ * ((M / θ) * (8 * B_step ^ 3) + (M / (2 * θ)) * (8 * B_step ^ 2 * (B_gx + M * B_step))) *
          (t * Real.sqrt t)) * ((1 + ‖p.1‖) ^ 3 * (1 + ‖p.2‖) ^ 3) ∂((stdGauss d).prod (stdGauss d)) :=
        integral_mono hR_int_std (hdom_prod3.const_mul _) hR_pt_bound
    _ = C * t * Real.sqrt t := by
        rw [integral_const_mul,
          MeasureTheory.integral_prod_mul (f := fun x : EuclideanSpace ℝ (Fin d) => (1 + ‖x‖) ^ 3)
            (g := fun x : EuclideanSpace ℝ (Fin d) => (1 + ‖x‖) ^ 3)]
        dsimp [C, W3, M3]; ring

/-- Qualitative `O(√t)` convergence of `langStatMean` to `gibbsMean` as `t ↓ 0` (`main.tex` lines 1597–1615). -/
private lemma langStatMean_sub_gibbsMean_le_sqrt {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y : EuclideanSpace ℝ (Fin d)) :
    ∃ C : ℝ, 0 ≤ C ∧
      ∀ {t : ℝ}, 0 < t → t * (1 + L₂) ≤ 1 / 4 →
        ‖langStatMean gH₁ y θ t - gibbsMean H₁ θ y‖ ≤ C * Real.sqrt t := by
  obtain ⟨C₀, hC₀_nn, hmh⟩ := mh_one_step_defect hObj hθ y
  have hZp := (potZ_pos_and_le_one hObj hθ y).1
  have hsq_θ : 0 < Real.sqrt θ := Real.sqrt_pos.mpr hθ
  refine ⟨Real.sqrt (d : ℝ) * C₀, by positivity, fun {t} ht0 htM => ?_⟩
  have hL₂ := hObj.hL₂
  have ht4 : t ≤ 1 / 4 := by nlinarith
  have h1t_pos : 0 < 1 - t := by linarith
  have h1t_lt1 : 1 - t < 1 := by linarith
  obtain ⟨x_min, hxmin, _, _⟩ := exists_potV_minimizer hObj y
  -- Helper: `langMean (k + 1) x = ∫ z, langMean k (langMap x + √(2 t θ) z) ∂stdGauss d`!
  have hstep_rec : ∀ (k : ℕ) (x : EuclideanSpace ℝ (Fin d)),
      langMean gH₁ y θ t (k + 1) x =
        ∫ z, langMean gH₁ y θ t k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z) ∂stdGauss d := fun k x => by
    have hmp := measurePreserving_splitFinZero d k
    let σ := Real.sqrt (2 * t * θ)
    have hint_s := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin (k + 1) x).2.1
    have hrew : (fun W : Fin (k + 1) → EuclideanSpace ℝ (Fin d) => langChain gH₁ y θ t (k + 1) x W) =
        (fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
          langChain gH₁ y θ t k (langMap gH₁ y t x + σ • p.1) p.2) ∘ splitFinZero d k :=
      funext fun W => langChain_succ_left gH₁ y θ t k x W
    have hprod_int : Integrable (fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
        langChain gH₁ y θ t k (langMap gH₁ y t x + σ • p.1) p.2) ((stdGauss d).prod (gaussPi d k)) := by
      have hcont : Continuous (fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
          langChain gH₁ y θ t k (langMap gH₁ y t x + σ • p.1) p.2) :=
        (langChain_continuous hObj y θ t k).comp
          ((continuous_const.add ((continuous_const_smul σ).comp continuous_fst)).prodMk continuous_snd)
      rw [← hmp.map_eq]
      exact (MeasureTheory.integrable_map_measure (by rw [hmp.map_eq]; exact hcont.aestronglyMeasurable)
        (splitFinZero d k).measurable.aemeasurable).mpr (hrew ▸ hint_s)
    have hmap := MeasureTheory.integral_map (μ := gaussPi d (k + 1)) (splitFinZero d k).measurable.aemeasurable
      (by rw [hmp.map_eq]; exact hprod_int.aestronglyMeasurable)
      (f := fun p : EuclideanSpace ℝ (Fin d) × (Fin k → EuclideanSpace ℝ (Fin d)) =>
        langChain gH₁ y θ t k (langMap gH₁ y t x + σ • p.1) p.2)
    rw [hmp.map_eq] at hmap
    unfold langMean; rw [hrew]; simp only [Function.comp_def]; rw [← hmap, MeasureTheory.integral_prod _ hprod_int]
  -- Helper: `langMean k` is `(1 - t)^k`-Lipschitz!
  have hmean_lip : ∀ (k : ℕ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)),
      ‖langMean gH₁ y θ t k x₁ - langMean gH₁ y θ t k x₂‖ ≤ (1 - t) ^ k * ‖x₁ - x₂‖ := fun k x₁ x₂ => by
    have h1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin k x₁).2.1
    have h2 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxmin k x₂).2.1
    unfold langMean; rw [← integral_sub h1 h2]
    calc _ ≤ ∫ W, ‖langChain gH₁ y θ t k x₁ W - langChain gH₁ y θ t k x₂ W‖ ∂gaussPi d k :=
          norm_integral_le_integral_norm _
      _ ≤ ∫ _W, (1 - t) ^ k * ‖x₁ - x₂‖ ∂gaussPi d k :=
          integral_mono (h1.sub h2).norm (integrable_const _) fun W => langChain_contraction hObj ht0.le htM y k x₁ x₂ W
      _ = (1 - t) ^ k * ‖x₁ - x₂‖ := by simp
  -- Coordinate-wise bound `|⟨langStatMean - gibbsMean, e_i⟩| ≤ C₀ * √t`!
  have hcoord : ∀ i : Fin d,
      |inner ℝ (langStatMean gH₁ y θ t - gibbsMean H₁ θ y) (EuclideanSpace.single i (1 : ℝ))| ≤ C₀ * Real.sqrt t := fun i => by
    let ei := EuclideanSpace.single i (1 : ℝ)
    have hei_norm : ‖ei‖ = 1 := by
      have hsq : ‖ei‖ ^ 2 = 1 := by
        rw [EuclideanSpace.norm_sq_eq]
        have h1 : ∀ j : Fin d, ‖ei j‖ ^ 2 = if j = i then 1 else 0 := fun j => by simp [ei, EuclideanSpace.single]
        simp only [h1, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
      have h := congrArg Real.sqrt hsq
      rw [Real.sqrt_sq (norm_nonneg _), Real.sqrt_one] at h; exact h
    let P_op : ℕ → EuclideanSpace ℝ (Fin d) → ℝ := fun k x => inner ℝ (langMean gH₁ y θ t k x) ei
    let E_gibbs : ℕ → ℝ := fun k =>
      ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * P_op k (y + Real.sqrt θ • w) ∂stdGauss d
    have hPop_lip : ∀ (k : ℕ) (x₁ x₂ : EuclideanSpace ℝ (Fin d)),
        |P_op k x₁ - P_op k x₂| ≤ (1 - t) ^ k * ‖x₁ - x₂‖ := fun k x₁ x₂ => by
      dsimp [P_op]; rw [← inner_sub_left]
      calc _ ≤ ‖langMean gH₁ y θ t k x₁ - langMean gH₁ y θ t k x₂‖ * ‖ei‖ := abs_real_inner_le_norm _ _
        _ = ‖langMean gH₁ y θ t k x₁ - langMean gH₁ y θ t k x₂‖ := by rw [hei_norm, mul_one]
        _ ≤ (1 - t) ^ k * ‖x₁ - x₂‖ := hmean_lip k x₁ x₂
    have hPop_rec : ∀ (k : ℕ) (x : EuclideanSpace ℝ (Fin d)),
        P_op (k + 1) x = ∫ z, P_op k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z) ∂stdGauss d := fun k x => by
      dsimp [P_op]; rw [hstep_rec k x]
      have hcont_m : Continuous (fun z : EuclideanSpace ℝ (Fin d) =>
          langMean gH₁ y θ t k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z)) := by
        have hlm_cont : Continuous (langMean gH₁ y θ t k) := Metric.continuous_iff.mpr fun u ε hε =>
          ⟨ε / ((1 - t) ^ k + 1), by positivity, fun v hv => by
            rw [dist_eq_norm] at hv ⊢
            calc _ ≤ (1 - t) ^ k * ‖v - u‖ := hmean_lip k v u
              _ ≤ ((1 - t) ^ k + 1) * ‖v - u‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
              _ < ((1 - t) ^ k + 1) * (ε / ((1 - t) ^ k + 1)) := mul_lt_mul_of_pos_left hv (by positivity)
              _ = ε := mul_div_cancel₀ ε (by positivity)⟩
        exact hlm_cont.comp (continuous_const.add (continuous_const_smul _))
      have hint_m : Integrable (fun z => langMean gH₁ y θ t k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z)) (stdGauss d) :=
        Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul
            (‖langMean gH₁ y θ t k (langMap gH₁ y t x)‖ + (1 - t) ^ k * Real.sqrt (2 * t * θ)))
          hcont_m.aestronglyMeasurable (Filter.Eventually.of_forall fun z => by
            rw [pow_one]
            have h1 := hmean_lip k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z) (langMap gH₁ y t x)
            rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_nonneg (Real.sqrt_nonneg _)] at h1
            have htri : ‖langMean gH₁ y θ t k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z)‖ ≤
                ‖langMean gH₁ y θ t k (langMap gH₁ y t x)‖ + (1 - t) ^ k * (Real.sqrt (2 * t * θ) * ‖z‖) := by
              have := norm_add_le (langMean gH₁ y θ t k (langMap gH₁ y t x))
                (langMean gH₁ y θ t k (langMap gH₁ y t x + Real.sqrt (2 * t * θ) • z) - langMean gH₁ y θ t k (langMap gH₁ y t x))
              rw [add_sub_cancel] at this; linarith
            nlinarith [htri, norm_nonneg (langMean gH₁ y θ t k (langMap gH₁ y t x)),
              pow_nonneg h1t_pos.le k, Real.sqrt_nonneg (2 * t * θ), norm_nonneg z])
      exact (((innerSL ℝ).flip ei).integral_comp_comm hint_m).symm
    -- One-step MH defect for `P_op k`: `|E_gibbs (k + 1) - E_gibbs k| ≤ (1 - t)^k * C₀ * t * √t`!
    have hstep_defect : ∀ k : ℕ, |E_gibbs (k + 1) - E_gibbs k| ≤ (1 - t) ^ k * (C₀ * t * Real.sqrt t) := fun k => by
      have hpow_pos : 0 < (1 - t) ^ k := pow_pos h1t_pos k
      let gk : EuclideanSpace ℝ (Fin d) → ℝ := fun x => ((1 - t) ^ k)⁻¹ * P_op k x
      have hgk_lip : ∀ x₁ x₂, |gk x₁ - gk x₂| ≤ ‖x₁ - x₂‖ := fun x₁ x₂ => by
        dsimp [gk]; rw [← mul_sub, abs_mul, abs_of_pos (inv_pos.mpr hpow_pos)]
        calc _ ≤ ((1 - t) ^ k)⁻¹ * ((1 - t) ^ k * ‖x₁ - x₂‖) :=
              mul_le_mul_of_nonneg_left (hPop_lip k x₁ x₂) (inv_pos.mpr hpow_pos).le
          _ = ‖x₁ - x₂‖ := by rw [← mul_assoc, inv_mul_cancel₀ hpow_pos.ne', one_mul]
      have hmh_k := hmh ht0 htM hgk_lip
      have hscale : (1 - t) ^ k * (∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
            (∫ z, gk (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) ∂stdGauss d) ∂stdGauss d -
          ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * gk (y + Real.sqrt θ • w) ∂stdGauss d) =
          E_gibbs (k + 1) - E_gibbs k := by
        dsimp only [E_gibbs, gk]
        have h1 : ∀ w, ∫ z, ((1 - t) ^ k)⁻¹ * P_op k (langMap gH₁ y t (y + Real.sqrt θ • w) + Real.sqrt (2 * t * θ) • z) ∂stdGauss d =
            ((1 - t) ^ k)⁻¹ * P_op (k + 1) (y + Real.sqrt θ • w) := fun w => by
          rw [integral_const_mul, ← hPop_rec k]
        simp_rw [h1]
        have h2 : ∀ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
              (((1 - t) ^ k)⁻¹ * P_op (k + 1) (y + Real.sqrt θ • w)) =
            ((1 - t) ^ k)⁻¹ * (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
              P_op (k + 1) (y + Real.sqrt θ • w)) := fun w => by ring
        have h3 : ∀ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
              (((1 - t) ^ k)⁻¹ * P_op k (y + Real.sqrt θ • w)) =
            ((1 - t) ^ k)⁻¹ * (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
              P_op k (y + Real.sqrt θ • w)) := fun w => by ring
        simp_rw [h2, h3]
        rw [integral_const_mul, integral_const_mul, ← mul_sub, ← mul_assoc, mul_inv_cancel₀ hpow_pos.ne', one_mul]
      rw [← hscale, abs_mul, abs_of_pos hpow_pos]
      exact mul_le_mul_of_nonneg_left hmh_k hpow_pos.le
    -- Telescope `k = 0 .. N - 1`: `|E_gibbs N - E_gibbs 0| ≤ C₀ * √t`!
    have htele : ∀ N : ℕ, |E_gibbs N - E_gibbs 0| ≤ C₀ * Real.sqrt t := fun N => by
      have hsum_eq : E_gibbs N - E_gibbs 0 = ∑ k ∈ Finset.range N, (E_gibbs (k + 1) - E_gibbs k) :=
        (Finset.sum_range_sub E_gibbs N).symm
      rw [hsum_eq]
      have hgeom : ∑ k ∈ Finset.range N, (1 - t) ^ k ≤ 1 / t := by
        rw [geom_sum_eq (by linarith)]
        have hrew : ((1 - t) ^ N - 1) / (1 - t - 1) = (1 - (1 - t) ^ N) / t := by field_simp [ht0.ne']; ring
        rw [hrew]; exact div_le_div_of_nonneg_right (by linarith [pow_nonneg h1t_pos.le N]) ht0.le
      calc |∑ k ∈ Finset.range N, (E_gibbs (k + 1) - E_gibbs k)|
          ≤ ∑ k ∈ Finset.range N, |E_gibbs (k + 1) - E_gibbs k| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ k ∈ Finset.range N, (1 - t) ^ k * (C₀ * t * Real.sqrt t) :=
            Finset.sum_le_sum fun k _ => hstep_defect k
        _ = (∑ k ∈ Finset.range N, (1 - t) ^ k) * (C₀ * t * Real.sqrt t) := (Finset.sum_mul _ _ _).symm
        _ ≤ (1 / t) * (C₀ * t * Real.sqrt t) := mul_le_mul_of_nonneg_right hgeom (by positivity)
        _ = C₀ * Real.sqrt t := by field_simp [ht0.ne']
    -- Identify `E_gibbs 0 = inner ℝ (gibbsMean H₁ θ y) ei`!
    have hE0 : E_gibbs 0 = inner ℝ (gibbsMean H₁ θ y) ei := by
      dsimp [E_gibbs, P_op, langMean, langChain, gibbsMean]
      have hvec_int : Integrable (fun w : EuclideanSpace ℝ (Fin d) =>
          Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • (y + Real.sqrt θ • w)) (stdGauss d) := by
        have hcont : Continuous (fun w : EuclideanSpace ℝ (Fin d) =>
            Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) • (y + Real.sqrt θ • w)) :=
          (Real.continuous_exp.comp (((hObj.continuous.comp
            (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).smul
            (continuous_const.add (continuous_const_smul (Real.sqrt θ)))
        refine Integrable.mono' ((integrable_pow_one_add_norm d 1).const_mul (‖y‖ + Real.sqrt θ))
          hcont.aestronglyMeasurable (Filter.Eventually.of_forall fun w => by
            rw [norm_smul, Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), pow_one]
            have he1 : Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) ≤ 1 :=
              Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)
            have hn : ‖y + Real.sqrt θ • w‖ ≤ (‖y‖ + Real.sqrt θ) * (1 + ‖w‖) := by
              have htri := norm_add_le y (Real.sqrt θ • w)
              rw [norm_smul, Real.norm_eq_abs, abs_of_pos hsq_θ] at htri
              nlinarith [htri, norm_nonneg y, hsq_θ, norm_nonneg w]
            exact le_trans (mul_le_of_le_one_left (norm_nonneg _) he1) hn)
      have hcomm := (((innerSL ℝ).flip ei).integral_comp_comm hvec_int).symm
      change inner ℝ (∫ w, _ ∂stdGauss d) ei = ∫ w, inner ℝ (Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) •
        (y + Real.sqrt θ • w)) ei ∂stdGauss d at hcomm
      rw [real_inner_smul_left, hcomm, ← integral_const_mul]
      refine integral_congr_ae (Filter.Eventually.of_forall fun w => ?_)
      dsimp only; rw [integral_const, probReal_univ, one_smul, real_inner_smul_left]; ring
    -- Show `E_gibbs N → inner ℝ (langStatMean gH₁ y θ t) ei` as `N → ∞`!
    have hEN_tend : Tendsto E_gibbs atTop (nhds (inner ℝ (langStatMean gH₁ y θ t) ei)) := by
      have hgap : ∀ N : ℕ, |E_gibbs N - P_op N y| ≤
          (1 - t) ^ N * ((potZ H₁ θ y)⁻¹ * Real.sqrt θ * ∫ w, ‖w‖ ∂stdGauss d) := fun N => by
        have hw_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y) (stdGauss d) := by
          have hc : Continuous (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y) :=
            (Real.continuous_exp.comp (((hObj.continuous.comp
              (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).div_const _
          exact Integrable.of_bound hc.aestronglyMeasurable (potZ H₁ θ y)⁻¹ (Filter.Eventually.of_forall fun w => by
            rw [Real.norm_eq_abs, abs_of_pos (div_pos (Real.exp_pos _) hZp), div_eq_mul_inv]
            exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
              (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le)))
        have hw_sum : ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y ∂stdGauss d = 1 := by
          rw [integral_div]; exact div_self hZp.ne'
        have hPy : P_op N y = ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * P_op N y ∂stdGauss d := by
          rw [integral_mul_const, hw_sum, one_mul]
        have hPN_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
            (P_op N (y + Real.sqrt θ • w) - P_op N y)) (stdGauss d) := by
          have hP_cont : Continuous (fun w => P_op N (y + Real.sqrt θ • w) - P_op N y) := by
            have hc1 : Continuous (P_op N) := Metric.continuous_iff.mpr fun u ε hε =>
              ⟨ε / ((1 - t) ^ N + 1), by positivity, fun v hv => by
                rw [Real.dist_eq]; rw [dist_eq_norm] at hv
                calc _ ≤ (1 - t) ^ N * ‖v - u‖ := hPop_lip N v u
                  _ ≤ ((1 - t) ^ N + 1) * ‖v - u‖ := mul_le_mul_of_nonneg_right (by linarith) (norm_nonneg _)
                  _ < ((1 - t) ^ N + 1) * (ε / ((1 - t) ^ N + 1)) := mul_lt_mul_of_pos_left hv (by positivity)
                  _ = ε := mul_div_cancel₀ ε (by positivity)⟩
            exact (hc1.comp (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).sub continuous_const
          have hwe : Continuous (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y) :=
            (Real.continuous_exp.comp (((hObj.continuous.comp
              (continuous_const.add (continuous_const_smul (Real.sqrt θ)))).neg).div_const θ)).div_const _
          have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
            (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
          refine Integrable.mono' (hn1.const_mul
              ((potZ H₁ θ y)⁻¹ * ((1 - t) ^ N * Real.sqrt θ))) (hwe.mul hP_cont).aestronglyMeasurable
            (Filter.Eventually.of_forall fun w => by
              rw [Real.norm_eq_abs, abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp)]
              have he1 : Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y ≤ (potZ H₁ θ y)⁻¹ := by
                rw [div_eq_mul_inv]; exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
                  (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
              have hl := hPop_lip N (y + Real.sqrt θ • w) y
              rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hsq_θ] at hl
              calc _ ≤ (potZ H₁ θ y)⁻¹ * ((1 - t) ^ N * (Real.sqrt θ * ‖w‖)) := mul_le_mul he1 hl (abs_nonneg _) (inv_pos.mpr hZp).le
                _ = (potZ H₁ θ y)⁻¹ * ((1 - t) ^ N * Real.sqrt θ) * ‖w‖ := by ring)
        have hE_int : Integrable (fun w => Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y * P_op N (y + Real.sqrt θ • w)) (stdGauss d) :=
          (hPN_int.add (hw_int.mul_const (P_op N y))).congr (Filter.Eventually.of_forall fun w => by dsimp only [Pi.add_apply]; ring)
        have hdiff_eq : E_gibbs N - P_op N y = ∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
            (P_op N (y + Real.sqrt θ • w) - P_op N y) ∂stdGauss d := by
          dsimp [E_gibbs]; conv_lhs => rw [hPy]
          rw [← integral_sub hE_int (hw_int.mul_const (P_op N y))]
          refine integral_congr_ae (Filter.Eventually.of_forall fun w => by dsimp only [Pi.sub_apply]; ring)
        rw [hdiff_eq]
        have hn1 : Integrable (fun w : EuclideanSpace ℝ (Fin d) => ‖w‖) (stdGauss d) :=
          (stdGauss_integrable_norm_pow d 1).congr (Filter.Eventually.of_forall fun w => by simp)
        calc |∫ w, Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
                (P_op N (y + Real.sqrt θ • w) - P_op N y) ∂stdGauss d|
            ≤ ∫ w, |Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y *
                (P_op N (y + Real.sqrt θ • w) - P_op N y)| ∂stdGauss d := abs_integral_le_integral_abs
          _ ≤ ∫ w, ((1 - t) ^ N * ((potZ H₁ θ y)⁻¹ * Real.sqrt θ)) * ‖w‖ ∂stdGauss d := by
              refine integral_mono hPN_int.abs (hn1.const_mul _) fun w => ?_
              rw [abs_mul, abs_of_pos (div_pos (Real.exp_pos _) hZp)]
              have he1 : Real.exp (-H₁ (y + Real.sqrt θ • w) / θ) / potZ H₁ θ y ≤ (potZ H₁ θ y)⁻¹ := by
                rw [div_eq_mul_inv]; exact mul_le_of_le_one_left (inv_pos.mpr hZp).le
                  (Real.exp_le_one_iff.mpr (div_nonpos_of_nonpos_of_nonneg (by linarith [hObj.nonneg (y + Real.sqrt θ • w)]) hθ.le))
              have hl := hPop_lip N (y + Real.sqrt θ • w) y
              rw [add_sub_cancel_left, norm_smul, Real.norm_eq_abs, abs_of_pos hsq_θ] at hl
              calc _ ≤ (potZ H₁ θ y)⁻¹ * ((1 - t) ^ N * (Real.sqrt θ * ‖w‖)) := mul_le_mul he1 hl (abs_nonneg _) (inv_pos.mpr hZp).le
                _ = _ := by ring
          _ = (1 - t) ^ N * ((potZ H₁ θ y)⁻¹ * Real.sqrt θ * ∫ w, ‖w‖ ∂stdGauss d) := by rw [integral_const_mul]; ring
      have hP_tend : Tendsto (fun N => P_op N y) atTop (nhds (inner ℝ (langStatMean gH₁ y θ t) ei)) :=
        ((innerSL ℝ).flip ei).continuous.continuousAt.tendsto.comp (tendsto_langMean_stat hObj hθ ht0 htM y y).1
      have hdiff_tend : Tendsto (fun N => E_gibbs N - P_op N y) atTop (nhds 0) :=
        tendsto_zero_iff_norm_tendsto_zero.mpr (squeeze_zero (fun _ => norm_nonneg _)
          (fun N => by simpa [Real.norm_eq_abs] using hgap N)
          (by simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one h1t_pos.le h1t_lt1).mul_const _))
      simpa using hdiff_tend.add hP_tend
    have habs_tend : Tendsto (fun N => |E_gibbs N - E_gibbs 0|) atTop
        (nhds |inner ℝ (langStatMean gH₁ y θ t - gibbsMean H₁ θ y) ei|) := by
      have heq : inner ℝ (langStatMean gH₁ y θ t - gibbsMean H₁ θ y) ei =
          inner ℝ (langStatMean gH₁ y θ t) ei - E_gibbs 0 := by rw [hE0, inner_sub_left]
      rw [heq]; exact (hEN_tend.sub tendsto_const_nhds).abs
    exact le_of_tendsto habs_tend (Filter.Eventually.of_forall htele)
  -- Combine coordinates: `‖v‖² = ∑_i |⟨v, e_i⟩|² ≤ d * (C₀ √t)²`!
  have hsq : ‖langStatMean gH₁ y θ t - gibbsMean H₁ θ y‖ ^ 2 ≤ (Real.sqrt (d : ℝ) * C₀ * Real.sqrt t) ^ 2 := by
    rw [EuclideanSpace.norm_sq_eq]
    have hsum : ∑ i : Fin d, ‖(langStatMean gH₁ y θ t - gibbsMean H₁ θ y) i‖ ^ 2 ≤
        ∑ _i : Fin d, (C₀ * Real.sqrt t) ^ 2 := Finset.sum_le_sum fun i _ => by
      have hi := hcoord i
      rw [EuclideanSpace.inner_single_right, conj_trivial, one_mul] at hi
      rw [Real.norm_eq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hi 2
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    have hrhs : (Real.sqrt (d : ℝ) * C₀ * Real.sqrt t) ^ 2 = (d : ℝ) * (C₀ * Real.sqrt t) ^ 2 := by
      rw [mul_pow, mul_pow, Real.sq_sqrt (Nat.cast_nonneg d)]; ring
    linarith only [hsum, hrhs]
  have h := Real.sqrt_le_sqrt hsq
  rwa [Real.sqrt_sq (norm_nonneg _), Real.sqrt_sq (by positivity)] at h

/-- **Main Langevin Bias Bound (`eq:bias`, `main.tex` line 1585)**:
For any smooth convex `H₁`, `θ > 0`, and step size `0 < t` with `t * (1 + L₂) ≤ 1 / 4`,
the stationary Langevin mean satisfies
`‖langStatMean gH₁ y θ t - gibbsMean H₁ θ y‖ ≤ 12 * √(t * (1 + L₂) * θ * d)`. -/
theorem norm_langStatMean_sub_gibbsMean_le {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ t : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (ht0 : 0 < t) (htM : t * (1 + L₂) ≤ 1 / 4)
    (y : EuclideanSpace ℝ (Fin d)) :
    ‖langStatMean gH₁ y θ t - gibbsMean H₁ θ y‖ ≤
      12 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ)) := by
  have hL₂ := hObj.hL₂
  have hM0 : 0 < 1 + L₂ := by linarith
  obtain ⟨C, hC_nn, hsqrt⟩ := langStatMean_sub_gibbsMean_le_sqrt hObj hθ y
  let tk : ℕ → ℝ := fun k => t / (2 : ℝ) ^ k
  have htk_pos : ∀ k, 0 < tk k := fun k => div_pos ht0 (pow_pos (by norm_num) k)
  have htk_M : ∀ k, tk k * (1 + L₂) ≤ 1 / 4 := fun k => by
    have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ k := one_le_pow₀ (by norm_num)
    have hle : tk k ≤ t := div_le_self ht0.le h1
    nlinarith
  have htk_half : ∀ k, tk (k + 1) = tk k / 2 := fun k => by
    dsimp [tk]; rw [pow_succ, div_div]
  -- Telescope `m` dyadic halvings: `‖μ_t - μ_{t / 2^m}‖ ≤ 12 * √(t (1 + L₂) θ d)`!
  have htele : ∀ m : ℕ, ‖langStatMean gH₁ y θ t - langStatMean gH₁ y θ (tk m)‖ ≤
      12 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ)) := fun m => by
    have hsum_eq : langStatMean gH₁ y θ t - langStatMean gH₁ y θ (tk m) =
        ∑ k ∈ Finset.range m, (langStatMean gH₁ y θ (tk k) - langStatMean gH₁ y θ (tk (k + 1))) := by
      have h1 := Finset.sum_range_sub (fun k => -langStatMean gH₁ y θ (tk k)) m
      have h0 : tk 0 = t := by simp [tk]
      rw [h0] at h1
      calc langStatMean gH₁ y θ t - langStatMean gH₁ y θ (tk m)
          = -langStatMean gH₁ y θ (tk m) - -langStatMean gH₁ y θ t := by abel
        _ = ∑ k ∈ Finset.range m, (-langStatMean gH₁ y θ (tk (k + 1)) - -langStatMean gH₁ y θ (tk k)) := h1.symm
        _ = ∑ k ∈ Finset.range m, (langStatMean gH₁ y θ (tk k) - langStatMean gH₁ y θ (tk (k + 1))) :=
            Finset.sum_congr rfl fun k _ => by abel
    rw [hsum_eq]
    have hstep : ∀ k : ℕ, ‖langStatMean gH₁ y θ (tk k) - langStatMean gH₁ y θ (tk (k + 1))‖ ≤
        (3 / 4 : ℝ) ^ k * (3 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) := fun k => by
      rw [htk_half k]
      have hd := langStatMean_dyadic_diff hObj hθ (htk_pos k) (htk_M k) y
      have hsq_rew : Real.sqrt (tk k * (1 + L₂) * θ * (d : ℝ)) =
          ((Real.sqrt 2)⁻¹) ^ k * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ)) := by
        dsimp [tk]
        have hsq2 : Real.sqrt ((2 : ℝ) ^ k) = (Real.sqrt 2) ^ k := by
          rw [← Real.sqrt_sq (pow_nonneg (Real.sqrt_nonneg 2) k), ← pow_mul, mul_comm k 2, pow_mul,
            Real.sq_sqrt (by norm_num : (0 : ℝ) ≤ 2)]
        rw [show t / (2 : ℝ) ^ k * (1 + L₂) * θ * (d : ℝ) = ((2 : ℝ) ^ k)⁻¹ * (t * (1 + L₂) * θ * (d : ℝ)) by ring,
          Real.sqrt_mul (by positivity), Real.sqrt_inv, hsq2, inv_pow]
      have hinv_le : (Real.sqrt 2)⁻¹ ≤ 3 / 4 := by
        rw [inv_le_comm₀ (Real.sqrt_pos.mpr (by norm_num)) (by norm_num)]
        have hsq : (4 / 3 : ℝ) ^ 2 ≤ (Real.sqrt 2) ^ 2 := by rw [Real.sq_sqrt (by norm_num)]; norm_num
        have h := Real.sqrt_le_sqrt hsq
        rw [Real.sqrt_sq (by norm_num), Real.sqrt_sq (Real.sqrt_nonneg 2)] at h
        have h43 : (3 / 4 : ℝ)⁻¹ = 4 / 3 := by norm_num
        rw [h43]; exact h
      have hpow_le : ((Real.sqrt 2)⁻¹) ^ k ≤ (3 / 4 : ℝ) ^ k :=
        pow_le_pow_left₀ (by positivity) hinv_le k
      rw [hsq_rew] at hd
      calc _ ≤ 3 * (((Real.sqrt 2)⁻¹) ^ k * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) := hd
        _ ≤ 3 * ((3 / 4 : ℝ) ^ k * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) :=
            mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hpow_le (Real.sqrt_nonneg _)) (by norm_num)
        _ = (3 / 4 : ℝ) ^ k * (3 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) := by ring
    have hgeom : ∑ k ∈ Finset.range m, (3 / 4 : ℝ) ^ k ≤ 4 := by
      rw [geom_sum_eq (by norm_num)]
      have hrew : ((3 / 4 : ℝ) ^ m - 1) / (3 / 4 - 1) = 4 * (1 - (3 / 4 : ℝ) ^ m) := by ring
      have hnn : 0 ≤ (3 / 4 : ℝ) ^ m := by positivity
      linarith
    calc ‖∑ k ∈ Finset.range m, (langStatMean gH₁ y θ (tk k) - langStatMean gH₁ y θ (tk (k + 1)))‖
        ≤ ∑ k ∈ Finset.range m, ‖langStatMean gH₁ y θ (tk k) - langStatMean gH₁ y θ (tk (k + 1))‖ :=
          norm_sum_le _ _
      _ ≤ ∑ k ∈ Finset.range m, (3 / 4 : ℝ) ^ k * (3 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) :=
          Finset.sum_le_sum fun k _ => hstep k
      _ = (∑ k ∈ Finset.range m, (3 / 4 : ℝ) ^ k) * (3 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) :=
          (Finset.sum_mul _ _ _).symm
      _ ≤ 4 * (3 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ))) :=
          mul_le_mul_of_nonneg_right hgeom (by positivity)
      _ = 12 * Real.sqrt (t * (1 + L₂) * θ * (d : ℝ)) := by ring
  -- Take `m → ∞` using `langStatMean_sub_gibbsMean_le_sqrt`:
  have htend_tk : Tendsto (fun m => langStatMean gH₁ y θ (tk m)) atTop (nhds (gibbsMean H₁ θ y)) := by
    refine tendsto_iff_norm_sub_tendsto_zero.mpr (squeeze_zero (fun _ => norm_nonneg _)
      (fun m => hsqrt (htk_pos m) (htk_M m)) ?_)
    have h0 : Tendsto (fun m : ℕ => Real.sqrt (tk m)) atTop (nhds 0) := by
      have htk0 : Tendsto tk atTop (nhds 0) := by
        have : tk = fun m => t * ((1 / 2 : ℝ) ^ m) := funext fun m => by dsimp [tk]; rw [one_div, inv_pow, div_eq_mul_inv]
        rw [this]; simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num : (1 / 2 : ℝ) < 1)).const_mul t
      simpa [Function.comp_def] using (Real.continuous_sqrt.tendsto 0).comp htk0
    simpa using h0.const_mul C
  have hnorm_tend : Tendsto (fun m => ‖langStatMean gH₁ y θ t - langStatMean gH₁ y θ (tk m)‖) atTop
      (nhds ‖langStatMean gH₁ y θ t - gibbsMean H₁ θ y‖) :=
    (tendsto_const_nhds.sub htend_tk).norm
  exact le_of_tendsto hnorm_tend (Filter.Eventually.of_forall htele)

/-- **1-Lipschitzness of the Gibbs mean `x̄_y`** (via synchronous Gaussian coupling of Langevin chains + `t ↓ 0`):
for all `y₁, y₂`, `‖gibbsMean H₁ θ y₁ - gibbsMean H₁ θ y₂‖ ≤ ‖y₁ - y₂‖`! -/
theorem gibbsMean_lipschitz {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) (y₁ y₂ : EuclideanSpace ℝ (Fin d)) :
    ‖gibbsMean H₁ θ y₁ - gibbsMean H₁ θ y₂‖ ≤ ‖y₁ - y₂‖ := by
  have hL₂ := hObj.hL₂
  have hM0 : 0 < 1 + L₂ := by linarith
  -- Step 1: For ANY `t ∈ (0, 1 / (4 M)]`, synchronous coupling gives `‖langChain y₁ n y₁ W - langChain y₂ n y₂ W‖ ≤ ‖y₁ - y₂‖`!
  have hsync : ∀ {t : ℝ}, 0 < t → t * (1 + L₂) ≤ 1 / 4 →
      ∀ (n : ℕ) (W : Fin n → EuclideanSpace ℝ (Fin d)),
        ‖langChain gH₁ y₁ θ t n y₁ W - langChain gH₁ y₂ θ t n y₂ W‖ ≤ ‖y₁ - y₂‖ := by
    intro t ht0 htM n
    have ht4 : t ≤ 1 / 4 := by nlinarith
    have h1t : 0 ≤ 1 - t := by linarith
    induction n with
    | zero => intro _; simp [langChain]
    | succ n ih =>
        intro W
        dsimp [langChain]
        rw [add_sub_add_right_eq_sub]
        set x₁ := langChain gH₁ y₁ θ t n y₁ (fun i : Fin n => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        set x₂ := langChain gH₁ y₂ θ t n y₂ (fun i : Fin n => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        have hsplit : langMap gH₁ y₁ t x₁ - langMap gH₁ y₂ t x₂ =
            (langMap gH₁ y₁ t x₁ - langMap gH₁ y₁ t x₂) + t • (y₁ - y₂) := by
          unfold langMap potVGrad; module
        rw [hsplit]
        have h1 := langMap_lip hObj ht0.le htM y₁ x₁ x₂
        have h2 := ih (fun i : Fin n => W ⟨i.1, Nat.lt_succ_of_lt i.2⟩)
        have htri := norm_add_le (langMap gH₁ y₁ t x₁ - langMap gH₁ y₁ t x₂) (t • (y₁ - y₂))
        rw [norm_smul, Real.norm_eq_abs, abs_of_pos ht0] at htri
        nlinarith only [htri, h1, h2, h1t, ht0]
  -- Step 2: Integrate over `gaussPi d n`, let `n → ∞` -> `‖langStatMean y₁ t - langStatMean y₂ t‖ ≤ ‖y₁ - y₂‖`!
  have hstat_lip : ∀ {t : ℝ}, 0 < t → t * (1 + L₂) ≤ 1 / 4 →
      ‖langStatMean gH₁ y₁ θ t - langStatMean gH₁ y₂ θ t‖ ≤ ‖y₁ - y₂‖ := fun {t} ht0 htM => by
    obtain ⟨xm₁, hxm₁, _, _⟩ := exists_potV_minimizer hObj y₁
    obtain ⟨xm₂, hxm₂, _, _⟩ := exists_potV_minimizer hObj y₂
    have hfin : ∀ n : ℕ, ‖langMean gH₁ y₁ θ t n y₁ - langMean gH₁ y₂ θ t n y₂‖ ≤ ‖y₁ - y₂‖ := fun n => by
      have hi1 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxm₁ n y₁).2.1
      have hi2 := (langChain_sq_integrable_and_bound hObj hθ ht0 htM hxm₂ n y₂).2.1
      unfold langMean; rw [← integral_sub hi1 hi2]
      calc _ ≤ ∫ W, ‖langChain gH₁ y₁ θ t n y₁ W - langChain gH₁ y₂ θ t n y₂ W‖ ∂gaussPi d n :=
            norm_integral_le_integral_norm _
        _ ≤ ∫ _W, ‖y₁ - y₂‖ ∂gaussPi d n :=
            integral_mono (hi1.sub hi2).norm (integrable_const _) fun W => hsync ht0 htM n W
        _ = ‖y₁ - y₂‖ := by simp
    have ht1 := (tendsto_langMean_stat hObj hθ ht0 htM y₁ y₁).1
    have ht2 := (tendsto_langMean_stat hObj hθ ht0 htM y₂ y₂).1
    exact le_of_tendsto (ht1.sub ht2).norm (Filter.Eventually.of_forall hfin)
  -- Step 3: Let `t_k = (4 * (1 + L₂))⁻¹ / 2^k → 0` via `norm_langStatMean_sub_gibbsMean_le`!
  let tk : ℕ → ℝ := fun k => (4 * (1 + L₂))⁻¹ / (2 : ℝ) ^ k
  have htk_pos : ∀ k, 0 < tk k := fun k => div_pos (inv_pos.mpr (by positivity)) (pow_pos (by norm_num) k)
  have htk_M : ∀ k, tk k * (1 + L₂) ≤ 1 / 4 := fun k => by
    dsimp [tk]
    have h1 : (1 : ℝ) ≤ (2 : ℝ) ^ k := one_le_pow₀ (by norm_num)
    have hle : (4 * (1 + L₂))⁻¹ / (2 : ℝ) ^ k ≤ (4 * (1 + L₂))⁻¹ := div_le_self (by positivity) h1
    calc _ ≤ (4 * (1 + L₂))⁻¹ * (1 + L₂) := mul_le_mul_of_nonneg_right hle hM0.le
      _ = 1 / 4 := by field_simp [hM0.ne']
  have htend_tk : ∀ y, Tendsto (fun k => langStatMean gH₁ y θ (tk k)) atTop (nhds (gibbsMean H₁ θ y)) := fun y => by
    refine tendsto_iff_norm_sub_tendsto_zero.mpr (squeeze_zero (fun _ => norm_nonneg _)
      (fun k => norm_langStatMean_sub_gibbsMean_le hObj hθ (htk_pos k) (htk_M k) y) ?_)
    have htk0 : Tendsto (fun k => tk k * (1 + L₂) * θ * (d : ℝ)) atTop (nhds 0) := by
      have : (fun k => tk k * (1 + L₂) * θ * (d : ℝ)) =
          fun k => ((4 * (1 + L₂))⁻¹ * (1 + L₂) * θ * (d : ℝ)) * ((1 / 2 : ℝ) ^ k) := funext fun k => by
        dsimp [tk]; rw [one_div, inv_pow]; ring
      rw [this]; simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num) (by norm_num : (1 / 2 : ℝ) < 1)).const_mul _
    simpa using ((Real.continuous_sqrt.tendsto 0).comp htk0).const_mul 12
  exact le_of_tendsto ((htend_tk y₁).sub (htend_tk y₂)).norm
    (Filter.Eventually.of_forall fun k => hstat_lip (htk_pos k) (htk_M k))

/-- **Global convexity and subgradient inequality of the smooth free-energy potential `J`**
(`main.tex` lines 1500–1506): `∇ J(y) = y - x̄_y` is monotone, hence `J` is globally convex! -/
theorem potJ_convexOn {H₁ : EuclideanSpace ℝ (Fin d) → ℝ}
    {gH₁ : EuclideanSpace ℝ (Fin d) → EuclideanSpace ℝ (Fin d)} {L₁ L₂ θ : ℝ}
    (hObj : SmoothConvexObj H₁ gH₁ L₁ L₂) (hθ : 0 < θ) :
    ConvexOn ℝ Set.univ (potJ H₁ θ) ∧
    ∀ y y' : EuclideanSpace ℝ (Fin d),
      potJ H₁ θ y + inner ℝ (y - gibbsMean H₁ θ y) (y' - y) ≤ potJ H₁ θ y' := by
  -- Monotonicity of `∇ J(y) = y - gibbsMean y`:
  have hmono : ∀ y₁ y₂ : EuclideanSpace ℝ (Fin d),
      0 ≤ inner ℝ ((y₁ - gibbsMean H₁ θ y₁) - (y₂ - gibbsMean H₁ θ y₂)) (y₁ - y₂) := fun y₁ y₂ => by
    have hsp : (y₁ - gibbsMean H₁ θ y₁) - (y₂ - gibbsMean H₁ θ y₂) =
        (y₁ - y₂) - (gibbsMean H₁ θ y₁ - gibbsMean H₁ θ y₂) := by abel
    rw [hsp, inner_sub_left, real_inner_self_eq_norm_sq]
    have hcs : inner ℝ (gibbsMean H₁ θ y₁ - gibbsMean H₁ θ y₂) (y₁ - y₂) ≤ ‖y₁ - y₂‖ ^ 2 := by
      calc _ ≤ |inner ℝ (gibbsMean H₁ θ y₁ - gibbsMean H₁ θ y₂) (y₁ - y₂)| := le_abs_self _
        _ ≤ ‖gibbsMean H₁ θ y₁ - gibbsMean H₁ θ y₂‖ * ‖y₁ - y₂‖ := abs_real_inner_le_norm _ _
        _ ≤ ‖y₁ - y₂‖ * ‖y₁ - y₂‖ := mul_le_mul_of_nonneg_right (gibbsMean_lipschitz hObj hθ y₁ y₂) (norm_nonneg _)
        _ = ‖y₁ - y₂‖ ^ 2 := (sq _).symm
    linarith
  -- 1D directional derivative `φ'(r)` along any line `y₁ + r • (y₂ - y₁)` is monotone nondecreasing!
  have h1d : ∀ (y₁ y₂ : EuclideanSpace ℝ (Fin d)),
      let φ : ℝ → ℝ := fun r => potJ H₁ θ (y₁ + r • (y₂ - y₁))
      let φ' : ℝ → ℝ := fun r => inner ℝ ((y₁ + r • (y₂ - y₁)) - gibbsMean H₁ θ (y₁ + r • (y₂ - y₁))) (y₂ - y₁)
      (∀ r, HasDerivAt φ (φ' r) r) ∧ (∀ r₁ r₂, r₁ ≤ r₂ → φ' r₁ ≤ φ' r₂) := fun y₁ y₂ => by
    refine ⟨fun r => ?_, fun r₁ r₂ hr => ?_⟩
    · have hl : HasDerivAt (fun s : ℝ => y₁ + s • (y₂ - y₁)) (y₂ - y₁) r := by
        simpa [one_smul] using ((hasDerivAt_id r).smul_const (y₂ - y₁)).const_add y₁
      exact ((hasFDerivAt_potJ hObj hθ _).comp_hasDerivAt r hl).congr_deriv (by rw [innerSL_apply_apply])
    · rcases eq_or_lt_of_le hr with rfl | hlt
      · exact le_rfl
      · have hpos : 0 < r₂ - r₁ := sub_pos.mpr hlt
        set u₁ := y₁ + r₁ • (y₂ - y₁)
        set u₂ := y₁ + r₂ • (y₂ - y₁)
        have hu : u₂ - u₁ = (r₂ - r₁) • (y₂ - y₁) := by dsimp [u₁, u₂]; module
        have hm := hmono u₂ u₁
        rw [hu, real_inner_smul_right, inner_sub_left] at hm
        have hge : 0 ≤ inner ℝ (u₂ - gibbsMean H₁ θ u₂) (y₂ - y₁) - inner ℝ (u₁ - gibbsMean H₁ θ u₁) (y₂ - y₁) := by
          nlinarith only [hm, hpos]
        linarith
  -- Prove both `ConvexOn` and `subgrad` directly via Mean Value Theorem on `φ`!
  refine ⟨⟨convex_univ, fun y₁ _ y₂ _ a b ha hb hab => ?_⟩, fun y₁ y₂ => ?_⟩
  · have hpt : a • y₁ + b • y₂ = y₁ + b • (y₂ - y₁) := by
      have ha_eq : a = 1 - b := by linarith
      rw [ha_eq]; module
    rw [hpt]; simp only [smul_eq_mul]
    rcases eq_or_lt_of_le hb with rfl | hb_pos
    · have ha1 : a = 1 := by linarith
      rw [ha1]; simp
    · rcases eq_or_lt_of_le ha with rfl | ha_pos
      · have hb1 : b = 1 := by linarith
        rw [hb1]; simp
      · have hb_lt1 : b < 1 := by linarith
        have ⟨hφ_d, hφ_m⟩ := h1d y₁ y₂
        let φ : ℝ → ℝ := fun r => potJ H₁ θ (y₁ + r • (y₂ - y₁))
        obtain ⟨c₁, hc₁, hs₁⟩ := exists_hasDerivAt_eq_slope φ _ hb_pos
          (fun r _ => (hφ_d r).continuousAt.continuousWithinAt) (fun r _ => hφ_d r)
        obtain ⟨c₂, hc₂, hs₂⟩ := exists_hasDerivAt_eq_slope φ _ (show b < 1 from hb_lt1)
          (fun r _ => (hφ_d r).continuousAt.continuousWithinAt) (fun r _ => hφ_d r)
        have hmono_c := hφ_m c₁ c₂ (by linarith [hc₁.2, hc₂.1])
        dsimp only at hmono_c
        have h1 : φ b - φ 0 = b * inner ℝ ((y₁ + c₁ • (y₂ - y₁)) - gibbsMean H₁ θ (y₁ + c₁ • (y₂ - y₁))) (y₂ - y₁) := by
          rw [sub_zero] at hs₁; field_simp [hb_pos.ne'] at hs₁; linarith
        have h2 : φ 1 - φ b = a * inner ℝ ((y₁ + c₂ • (y₂ - y₁)) - gibbsMean H₁ θ (y₁ + c₂ • (y₂ - y₁))) (y₂ - y₁) := by
          have h1b : 1 - b = a := by linarith
          rw [h1b] at hs₂; field_simp [ha_pos.ne'] at hs₂; linarith
        have hφ0 : φ 0 = potJ H₁ θ y₁ := by simp [φ]
        have hφ1 : φ 1 = potJ H₁ θ y₂ := by simp [φ]
        have hφb : φ b = potJ H₁ θ (y₁ + b • (y₂ - y₁)) := rfl
        have hab_d := mul_le_mul_of_nonneg_left hmono_c (mul_nonneg ha hb)
        have ha1 : a * (φ b - φ 0) = a * b * inner ℝ ((y₁ + c₁ • (y₂ - y₁)) - gibbsMean H₁ θ (y₁ + c₁ • (y₂ - y₁))) (y₂ - y₁) := by
          rw [h1]; ring
        have hb2 : b * (φ 1 - φ b) = a * b * inner ℝ ((y₁ + c₂ • (y₂ - y₁)) - gibbsMean H₁ θ (y₁ + c₂ • (y₂ - y₁))) (y₂ - y₁) := by
          rw [h2]; ring
        have hab_phi : (a + b) * φ b = φ b := by rw [hab, one_mul]
        rw [hφ0, hφb] at ha1
        rw [hφ1, hφb] at hb2
        rw [hφb] at hab_phi
        linarith only [ha1, hb2, hab_d, hab_phi]
  · have ⟨hφ_d, hφ_m⟩ := h1d y₁ y₂
    let φ : ℝ → ℝ := fun r => potJ H₁ θ (y₁ + r • (y₂ - y₁))
    obtain ⟨c, hc, hs⟩ := exists_hasDerivAt_eq_slope φ _ zero_lt_one
      (fun r _ => (hφ_d r).continuousAt.continuousWithinAt) (fun r _ => hφ_d r)
    rw [sub_zero, div_one] at hs
    have hmono_c := hφ_m 0 c hc.1.le
    have hφ0 : φ 0 = potJ H₁ θ y₁ := by simp [φ]
    have hφ1 : φ 1 = potJ H₁ θ y₂ := by simp [φ]
    simp only [zero_smul, add_zero] at hmono_c
    linarith

end PureLangevinAndConvexity

end ML2BCO
